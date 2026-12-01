"""The SGLang MoE expert-GEMM wedge (`sglang_tnd/moe.py`).

The linear wedge rejects 3-D weights by construction, so on a sparse-MoE model
it skips the layers holding most of the FLOPs — GLM-5.2 is 256 routed + 1
shared experts at top-8. This module covers them.

THE SEAM IS NOT vLLM's, and that is what these tests are mostly about. vLLM:
``apply(layer, x, topk_weights, topk_ids, shared_experts, ...) -> Tensor``.
SGLang v0.5.17 (`fused_moe_triton/layer.py:1513`):
``apply(layer=..., dispatch_output=...) -> CombineInput``. A port of the vLLM
wrapper would have the wrong arity and return a bare tensor where
``dispatcher.combine()`` expects a NamedTuple.

Everything here runs without SGLang, torch or a GPU: the module resolves both
its kernel and SGLang's CombineInput type lazily, which is exactly what makes
it testable with stubs.
"""

import importlib.util
import sys
import types
import unittest

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from _module_stub_hygiene import refresh_pristine, stub_module  # noqa: E402
from collections import namedtuple
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MOE_PY = REPO / "integrations" / "sglang-tnd" / "sglang_tnd" / "moe.py"

# Modules `_load` replaces with stubs. Captured ONCE, at import, before any
# test has run -- `_load`'s own per-call save is taken after the first call has
# already stubbed things, so it cannot restore the pristine state.
_STUBBED_MODULES = (
    "torch", "tnd", "tnd.kernels", "tnd.kernels.fused_moe_triton",
    "sglang", "sglang.srt", "sglang.srt.layers",
    "sglang.srt.layers.moe", "sglang.srt.layers.moe.token_dispatcher",
    "sglang.srt.layers.moe.token_dispatcher.standard",
)
_PRISTINE_MODULES = {k: sys.modules.get(k) for k in _STUBBED_MODULES}


def tearDownModule():
    """Put `sys.modules` back.

    Without this the torch stub outlives the file and any later test that
    imports the real torch fails at setup -- `pytest tests/test_sglang_tnd_moe.py
    tests/test_delivery_fp8_sm90_auto.py` produced 10 setup ERRORs that vanish
    when either file runs alone. `_load` writes its save to `mod._restore` and
    nothing has ever read it.
    """
    for name, original in _PRISTINE_MODULES.items():
        if original is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = original

StandardDispatchOutput = namedtuple(
    "StandardDispatchOutput",
    "hidden_states hidden_states_scale topk_output hidden_states_pre_quant",
    defaults=(None, None, None, None),
)
# DELIBERATELY FIELD-IDENTICAL to StandardDispatchOutput. A thin stub would
# let the class guard be deleted without any test failing: the payload would
# then be rejected by the later topk_output check instead, for the wrong
# reason. The realistic hazard IS a dispatcher whose payload duck-types the
# same and whose combine() wants a different CombineInput type, so the stub
# has to be indistinguishable except by class name. (Caught by mutation
# testing: removing the guard survived against the thin version.)
DeepEPDispatchOutput = namedtuple(
    "DeepEPDispatchOutput",
    "hidden_states hidden_states_scale topk_output hidden_states_pre_quant",
    defaults=(None, None, None, None),
)
TopKOutput = namedtuple("TopKOutput", "topk_weights topk_ids")
StandardCombineInput = namedtuple("StandardCombineInput", "hidden_states")


class _FakeTensor:
    def __init__(self, shape, dtype="bf16"):
        self.shape = shape
        self.dtype = dtype
        self.device = "cpu"

    def dim(self):
        return len(self.shape)

    def to(self, dtype):
        # Support _ue8m0_to_fp32's .to(torch.int32) call in the stubbed env.
        # Returns a fake tensor with the requested dtype string.
        return _FakeTensor(self.shape, dtype=str(dtype))

    def clone(self):
        return _FakeTensor(self.shape, dtype=self.dtype)

    def __sub__(self, other):
        # Support _ue8m0_to_fp32's (raw - 127) in the stubbed env.
        return _FakeTensor(self.shape, dtype=self.dtype)


class _Cfg:
    def __init__(self, **kw):
        self.activation = kw.get("activation", "silu")
        self.apply_router_weight_on_input = kw.get("arwoi", False)
        self.is_gated = kw.get("is_gated", True)
        self.num_fused_shared_experts = kw.get("nfse", 0)
        self.no_combine = kw.get("no_combine", False)
        self.gemm1_alpha = kw.get("gemm1_alpha", None)
        self.gemm1_clamp_limit = kw.get("gemm1_clamp_limit", None)
        self.swiglu_limit = kw.get("swiglu_limit", None)
        self.routed_scaling_factor = kw.get("rsf", None)


class _Method:
    def __init__(self):
        self.calls = []

    def apply(self, layer=None, dispatch_output=None, **kw):
        self.calls.append("stock")
        return ("STOCK", dispatch_output)


class _Layer:
    def __init__(self, cfg=None, ep=1, w13=None, w2=None):
        self.moe_runner_config = cfg or _Cfg()
        self.moe_ep_size = ep
        self.w13_weight = w13 if w13 is not None else _FakeTensor((256, 4096, 2048))
        self.w2_weight = w2 if w2 is not None else _FakeTensor((256, 2048, 2048))
        self.quant_method = _Method()


def _load(fused_experts=None, have_combine=True, torch_dtypes=True):
    """Import moe.py with torch/tnd/sglang stubbed to order."""
    # A later-collected file may have imported the REAL module since our
    # snapshot; re-capture it or teardown pops a C extension (see
    # _module_stub_hygiene).
    refresh_pristine(_PRISTINE_MODULES, _STUBBED_MODULES)
    torch_stub = stub_module("torch")
    if torch_dtypes:
        torch_stub.float16 = "fp16"
        torch_stub.bfloat16 = "bf16"
        torch_stub.float8_e4m3fn = "fp8_e4m3fn"
        torch_stub.float32 = "fp32"
        torch_stub.uint8 = "uint8"
        torch_stub.int32 = "int32"
        # _ue8m0_to_fp32 calls torch.pow(torch.tensor(2.0, ...), raw - 127).
        # In the stubbed env, return a _FakeTensor with fp32 dtype so the
        # rest of the flow (eligibility, engage marker) works.
        torch_stub.pow = lambda base, exp: _FakeTensor((1,), dtype="fp32")
        torch_stub.tensor = lambda val, **kw: _FakeTensor((1,), dtype="fp32")
    saved = {k: sys.modules.get(k) for k in
             ("torch", "tnd", "tnd.kernels", "tnd.kernels.fused_moe_triton",
              "sglang", "sglang.srt", "sglang.srt.layers",
              "sglang.srt.layers.moe", "sglang.srt.layers.moe.token_dispatcher",
              "sglang.srt.layers.moe.token_dispatcher.standard")}
    sys.modules["torch"] = torch_stub

    if fused_experts is not None:
        for name in ("tnd", "tnd.kernels"):
            sys.modules[name] = stub_module(name)
        m = stub_module("tnd.kernels.fused_moe_triton")
        m.fused_experts = fused_experts
        sys.modules["tnd.kernels.fused_moe_triton"] = m
    else:
        sys.modules.pop("tnd.kernels.fused_moe_triton", None)

    if have_combine:
        for name in ("sglang", "sglang.srt", "sglang.srt.layers",
                     "sglang.srt.layers.moe",
                     "sglang.srt.layers.moe.token_dispatcher"):
            sys.modules[name] = stub_module(name)
        std = stub_module("sglang.srt.layers.moe.token_dispatcher.standard")
        std.StandardCombineInput = StandardCombineInput
        sys.modules["sglang.srt.layers.moe.token_dispatcher.standard"] = std
    else:
        sys.modules.pop("sglang.srt.layers.moe.token_dispatcher.standard", None)

    spec = importlib.util.spec_from_file_location("_sgl_moe_probe", MOE_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod._restore = saved
    return mod


def _dispatch(hs="HS", tw="TW", ti="TI", scale=None, pre=None):
    return StandardDispatchOutput(hs, scale, TopKOutput(tw, ti), pre)


class SeamShapeTest(unittest.TestCase):
    """The wrapper must speak SGLang's calling convention, not vLLM's."""

    def test_wrapped_apply_returns_a_combine_input_not_a_tensor(self):
        moe = _load(fused_experts=lambda *a, **k: "OUT")
        layer = _Layer()
        ok, reason = moe.wrap_fused_moe(layer)
        self.assertTrue(ok, reason)
        out = layer.quant_method.apply(layer=layer, dispatch_output=_dispatch())
        # dispatcher.combine() consumes a CombineInput; a bare tensor here is
        # the bug a vLLM-shaped port would ship.
        self.assertIsInstance(out, StandardCombineInput)
        self.assertEqual(out.hidden_states, "OUT")

    def test_kernel_receives_dispatch_output_fields(self):
        seen = {}

        def fake(x, w13, w2, tw, ti):
            seen.update(x=x, w13=w13, w2=w2, tw=tw, ti=ti)
            return "OUT"

        moe = _load(fused_experts=fake)
        layer = _Layer()
        moe.wrap_fused_moe(layer)
        layer.quant_method.apply(layer=layer,
                                 dispatch_output=_dispatch("H", "W", "I"))
        self.assertEqual(seen["x"], "H")
        self.assertEqual(seen["tw"], "W")
        self.assertEqual(seen["ti"], "I")
        self.assertIs(seen["w13"], layer.w13_weight)
        self.assertIs(seen["w2"], layer.w2_weight)

    def test_double_wrap_is_refused(self):
        # SGLang may share one method instance across layers; nesting the
        # fallback closures would make a stock fallback call the wrapper again.
        moe = _load(fused_experts=lambda *a, **k: "OUT")
        layer = _Layer()
        self.assertTrue(moe.wrap_fused_moe(layer)[0])
        ok, reason = moe.wrap_fused_moe(layer)
        self.assertFalse(ok)
        self.assertIn("already wrapped", reason)


class EligibilityTest(unittest.TestCase):
    """Each clause names a capability the kernel genuinely lacks."""

    def _falls_back(self, layer=None, dispatch=None):
        moe = _load(fused_experts=lambda *a, **k: "OUT")
        layer = layer or _Layer()
        moe.wrap_fused_moe(layer)
        out = layer.quant_method.apply(
            layer=layer, dispatch_output=dispatch or _dispatch())
        return isinstance(out, tuple) and out and out[0] == "STOCK"

    def test_eligible_case_engages(self):
        self.assertFalse(self._falls_back())

    def test_non_standard_dispatcher_falls_back(self):
        # Duck-typing would let this through on a matching attribute name and
        # then return the wrong CombineInput type to combine().
        payload = DeepEPDispatchOutput("H", None, TopKOutput("TW", "TI"), None)
        self.assertTrue(self._falls_back(dispatch=payload))

    def test_prequantized_activations_fall_back(self):
        self.assertTrue(self._falls_back(dispatch=_dispatch(scale="S")))
        self.assertTrue(self._falls_back(dispatch=_dispatch(pre=("q", "s"))))

    def test_non_silu_activation_falls_back(self):
        self.assertTrue(self._falls_back(_Layer(_Cfg(activation="gelu"))))

    def test_silu_enum_is_accepted(self):
        # The vLLM twin shipped a bug here: a plain string compare rejected
        # SILU itself when the value became an enum, silently routing every
        # MoE layer to stock (DeepSeek-V2-Lite cell C2, 2026-07-28).
        class Act:
            value = "SILU"

        self.assertFalse(self._falls_back(_Layer(_Cfg(activation=Act()))))

    def test_router_weight_on_input_falls_back(self):
        self.assertTrue(self._falls_back(_Layer(_Cfg(arwoi=True))))

    def test_expert_parallel_falls_back(self):
        # The kernel indexes experts directly; EP remaps them.
        self.assertTrue(self._falls_back(_Layer(ep=8)))

    def test_fused_shared_experts_are_served(self):
        # v0.5.17 topk.py (standard path): the fused shared expert is an
        # extra topk column with an id into the APPENDED w13/w2 slots and
        # weight 1/rsf, rsf later applied to all columns — which composes
        # identically with this wrapper's rsf mirroring. Refusing it kept
        # the wedge off every DeepSeek/GLM config that fuses.
        seen = {}

        def fake(x, w13, w2, tw, ti):
            seen.update(ti=ti)
            return "OUT"

        moe = _load(fused_experts=fake)
        layer = _Layer(_Cfg(nfse=1))
        moe.wrap_fused_moe(layer)
        out = layer.quant_method.apply(
            layer=layer,
            dispatch_output=_dispatch(ti="IDS-WITH-APPENDED-SLOTS"))
        self.assertIsInstance(out, StandardCombineInput)
        # ids pass through untouched: the kernel indexes the appended
        # shared-expert slots directly.
        self.assertEqual(seen["ti"], "IDS-WITH-APPENDED-SLOTS")

    def test_epilogue_knobs_fall_back(self):
        for kw in ({"gemm1_alpha": 1.0}, {"gemm1_clamp_limit": 7.0},
                   {"swiglu_limit": 7.0}):
            with self.subTest(**kw):
                self.assertTrue(self._falls_back(_Layer(_Cfg(**kw))))

    def test_routed_scaling_factor_of_one_is_fine(self):
        self.assertFalse(self._falls_back(_Layer(_Cfg(rsf=1.0))))

    def test_routed_scaling_factor_scales_the_output(self):
        # SGLang's own triton runner multiplies the reduced output by rsf, so
        # the wrapper mirrors it rather than refusing (GLM-5.2/DeepSeek-V3
        # ship 2.5; a refusal would keep the wedge off the target model).
        moe = _load(fused_experts=lambda *a, **k: 2.0)
        layer = _Layer(_Cfg(rsf=2.5))
        moe.wrap_fused_moe(layer)
        out = layer.quant_method.apply(layer=layer, dispatch_output=_dispatch())
        self.assertIsInstance(out, StandardCombineInput)
        self.assertEqual(out.hidden_states, 5.0)

    def test_routed_scaling_factor_of_one_does_not_touch_the_output(self):
        # 1.0 must be the identity, not a multiply — `out * 1.0` on a real
        # tensor is an extra kernel launch per layer per step.
        moe = _load(fused_experts=lambda *a, **k: "OUT")
        layer = _Layer(_Cfg(rsf=1.0))
        moe.wrap_fused_moe(layer)
        out = layer.quant_method.apply(layer=layer, dispatch_output=_dispatch())
        self.assertEqual(out.hidden_states, "OUT")  # "OUT" * 1.0 would raise

    def test_prequantized_expert_weights_fall_back(self):
        # A quantized format the kernel does not consume (NVFP4/INT8/unknown
        # fp8 spelling) is refused by name. Serving it would be arithmetically
        # wrong, not merely unaccelerated.
        w13 = _FakeTensor((256, 4096, 2048), dtype="nvfp4_packed_uint8")
        self.assertTrue(self._falls_back(_Layer(w13=w13)))

    def test_odd_w13_and_rank_mismatch_fall_back(self):
        self.assertTrue(self._falls_back(
            _Layer(w13=_FakeTensor((256, 4095, 2048)))))
        self.assertTrue(self._falls_back(
            _Layer(w13=_FakeTensor((256, 4096)))))
        self.assertTrue(self._falls_back(
            _Layer(w13=_FakeTensor((128, 4096, 2048)))))

    def test_ue8m0_scales_eligible(self):
        # uint8 (ue8m0) scales should now be eligible, not refused.
        moe = _load(fused_experts=lambda *a, **k: "OUT")
        layer = _fp8_layer(scale_dtype="uint8")
        ok, reason = moe.moe_eligible(layer, _dispatch())
        self.assertTrue(ok, f"ue8m0 scales should be eligible: {reason}")


def _fp8_layer(cfg=None, *, s13="default", s2="default",
               w13_shape=(256, 4096, 2048), w2_shape=(256, 2048, 2048),
               scale_dtype="fp32", w2_dtype="fp8_e4m3fn"):
    """A block-FP8 expert layer shaped like SGLang v0.5.17's Fp8MoEMethod
    block-quant registration: e4m3 payloads + fp32 [E, N/128, K/128] grids
    under w13_weight_scale_inv / w2_weight_scale_inv."""
    layer = _Layer(cfg,
                   w13=_FakeTensor(w13_shape, dtype="fp8_e4m3fn"),
                   w2=_FakeTensor(w2_shape, dtype=w2_dtype))
    if s13 == "default":
        e, n, k = w13_shape
        s13 = _FakeTensor((e, n // 128, k // 128), dtype=scale_dtype)
    if s2 == "default":
        e, n, k = w2_shape
        s2 = _FakeTensor((e, n // 128, k // 128), dtype=scale_dtype)
    layer.w13_weight_scale_inv = s13
    layer.w2_weight_scale_inv = s2
    return layer


class BlockFp8Test(unittest.TestCase):
    """Phase 3c: e4m3 experts + 128x128 fp32 block scales go through the
    kernel's WEIGHT_FP8 arm with the checkpoint's own scales; every other
    quantized layout is refused by name."""

    def _apply(self, layer, fused_experts):
        moe = _load(fused_experts=fused_experts)
        moe.wrap_fused_moe(layer)
        return moe, layer.quant_method.apply(layer=layer,
                                             dispatch_output=_dispatch())

    def test_block_fp8_engages_and_passes_the_checkpoint_scales(self):
        seen = {}

        def fake(x, w13, w2, tw, ti, scales=None):
            seen.update(x=x, scales=scales)
            return "OUT"

        layer = _fp8_layer()
        moe, out = self._apply(layer, fake)
        self.assertIsInstance(out, StandardCombineInput)
        self.assertEqual(out.hidden_states, "OUT")
        self.assertIsNotNone(seen["scales"], "the WEIGHT_FP8 arm needs the "
                             "checkpoint's own scale grids")
        self.assertIs(seen["scales"][0], layer.w13_weight_scale_inv)
        self.assertIs(seen["scales"][1], layer.w2_weight_scale_inv)
        # Activations pass through unquantized (standard dispatcher hands the
        # model dtype; quantization was the runner's job and we replace it).
        self.assertEqual(seen["x"], "HS")
        self.assertTrue(moe.moe_counters()["moe_engaged"])

    def test_bf16_path_does_not_grow_a_scales_argument(self):
        # The bf16 call must stay 5-positional: a scales kwarg appearing there
        # would mean _fp8_scales misfired on a full-precision layer.
        def fake(x, w13, w2, tw, ti):  # no **kw — a 6th arg raises TypeError
            return "OUT"

        moe, out = self._apply(_Layer(), fake)
        self.assertEqual(out.hidden_states, "OUT")

    def _refused(self, layer, needle):
        moe = _load(fused_experts=lambda *a, **k: "OUT")
        ok, reason = moe.moe_eligible(layer, _dispatch())
        self.assertFalse(ok)
        self.assertIn(needle, reason)

    def test_missing_scales_refused_by_name(self):
        self._refused(_fp8_layer(s13=None), "w13_weight_scale_inv")

    def test_ue8m0_scales_engage_via_conversion(self):
        # On Blackwell, SGLang's DeepGEMM rewrites fp32 scales to ue8m0 (uint8).
        # The wedge now converts ue8m0 → fp32 (2^(raw-127)) and engages.
        seen = {}

        def fake(x, w13, w2, tw, ti, scales=None):
            seen["scales"] = scales
            return "OUT"

        layer = _fp8_layer(scale_dtype="uint8")
        moe, out = self._apply(layer, fake)
        self.assertIsInstance(out, StandardCombineInput)
        self.assertEqual(out.hidden_states, "OUT")
        self.assertIsNotNone(seen["scales"],
                             "ue8m0 scales must be converted and passed")
        self.assertTrue(moe.moe_counters()["moe_engaged"])

    def test_non_fp32_non_uint8_scales_refused(self):
        # A dtype that is neither fp32 nor uint8 (ue8m0) is still refused.
        self._refused(_fp8_layer(scale_dtype="int8"), "not fp32 or ue8m0")

    def test_snapshot_scales_preferred_over_live(self):
        # When a pre-rewrite snapshot exists, it is used instead of the live
        # (possibly rewritten) tensors.
        seen = {}

        def fake(x, w13, w2, tw, ti, scales=None):
            seen["scales"] = scales
            return "OUT"

        layer = _fp8_layer()
        snap_s13 = _FakeTensor((256, 32, 16), dtype="fp32")
        snap_s2 = _FakeTensor((256, 16, 16), dtype="fp32")
        layer._tnd_fp8_scale_snapshot = (snap_s13, snap_s2)
        moe, out = self._apply(layer, fake)
        self.assertIs(seen["scales"][0], snap_s13,
                      "snapshot scales must be passed, not the live ones")
        self.assertIs(seen["scales"][1], snap_s2)
        self.assertTrue(moe.moe_counters()["moe_engaged"])

    def test_snapshot_with_uint8_live_scales_engages(self):
        # The Blackwell case: live scales are uint8 (ue8m0, rewritten by
        # DeepGEMM), but a pre-rewrite snapshot exists. The snapshot is used.
        seen = {}

        def fake(x, w13, w2, tw, ti, scales=None):
            seen["scales"] = scales
            return "OUT"

        layer = _fp8_layer(scale_dtype="uint8")
        snap_s13 = _FakeTensor((256, 32, 16), dtype="fp32")
        snap_s2 = _FakeTensor((256, 16, 16), dtype="fp32")
        layer._tnd_fp8_scale_snapshot = (snap_s13, snap_s2)
        moe, out = self._apply(layer, fake)
        self.assertIs(seen["scales"][0], snap_s13,
                      "snapshot must win over live uint8")
        self.assertTrue(moe.moe_counters()["moe_engaged"])

    def test_engage_marker_names_ue8m0_conversion(self):
        # The engage marker should name "ue8m0-converted" when scales came
        # from the conversion path (no snapshot, live uint8).
        import io, contextlib
        layer = _fp8_layer(scale_dtype="uint8")

        def fake(x, w13, w2, tw, ti, scales=None):
            return "OUT"

        moe = _load(fused_experts=fake)
        moe.wrap_fused_moe(layer)
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            layer.quant_method.apply(layer=layer, dispatch_output=_dispatch())
        self.assertIn("ue8m0-converted", buf.getvalue())

    def test_engage_marker_names_snapshot(self):
        # The engage marker should name "pre-rewrite snapshot" when a
        # snapshot was used.
        import io, contextlib
        layer = _fp8_layer()
        layer._tnd_fp8_scale_snapshot = (
            _FakeTensor((256, 32, 16), dtype="fp32"),
            _FakeTensor((256, 16, 16), dtype="fp32"),
        )

        def fake(x, w13, w2, tw, ti, scales=None):
            return "OUT"

        moe = _load(fused_experts=fake)
        moe.wrap_fused_moe(layer)
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            layer.quant_method.apply(layer=layer, dispatch_output=_dispatch())
        self.assertIn("pre-rewrite snapshot", buf.getvalue())

    def test_per_tensor_scale_refused(self):
        self._refused(_fp8_layer(s13=_FakeTensor((256,), dtype="fp32")),
                      "per-tensor")

    def test_ceil_padded_grid_refused(self):
        # A grid one block larger than N/128 means the dims were not
        # 128-aligned at quantization time.
        self._refused(_fp8_layer(s13=_FakeTensor((256, 33, 16), dtype="fp32")),
                      "does not match the exact")

    def test_unaligned_dims_refused(self):
        self._refused(
            _fp8_layer(w13_shape=(256, 4160, 2048),
                       s13=_FakeTensor((256, 33, 16), dtype="fp32")),
            "not multiples of 128")

    def test_mixed_residency_refused(self):
        self._refused(_fp8_layer(w2_dtype="bf16"), "mixed-residency")

    def test_fp8_failure_still_latches(self):
        def boom(*a, **k):
            raise RuntimeError("WEIGHT_FP8 arm exploded")

        layer = _fp8_layer()
        moe, out = self._apply(layer, boom)
        self.assertEqual(out[0], "STOCK")
        self.assertTrue(moe.moe_counters()["moe_latched"])


def _nvfp4_layer(cfg=None, *, drop=None, grid_dtype="fp8_e4m3fn",
                 g_dtype="fp32", w2_dtype="uint8"):
    """A ModelOpt-shaped NVFP4 expert layer: packed uint8 payloads, e4m3
    per-16 grids, fp32 scale_2 ([E, 2] on the gated w13, [E] on w2)."""
    layer = _Layer(cfg,
                   w13=_FakeTensor((256, 4096, 1024), dtype="uint8"),
                   w2=_FakeTensor((256, 2048, 1024), dtype=w2_dtype))
    layer.w13_weight_scale = _FakeTensor((256, 4096, 128), dtype=grid_dtype)
    layer.w2_weight_scale = _FakeTensor((256, 2048, 128), dtype=grid_dtype)
    layer.w13_weight_scale_2 = _FakeTensor((256, 2), dtype=g_dtype)
    layer.w2_weight_scale_2 = _FakeTensor((256,), dtype=g_dtype)
    for name in (drop or ()):
        delattr(layer, name)
        setattr(layer, name, None)
    return layer


class NvFp4WedgeTest(unittest.TestCase):
    """NVFP4 checkpoints route through fused_experts_nvfp4 with the adapted
    bundle; a malformed export is a NAMED SKIP, never a latch."""

    def _load_nvfp4(self, nvfp4_fn=None, map_fn=None):
        moe = _load(fused_experts=lambda *a, **k: "BF16-OUT")
        stub = sys.modules["tnd.kernels.fused_moe_triton"]
        stub.fused_experts_nvfp4 = nvfp4_fn or (lambda *a, **k: "NVFP4-OUT")
        stub.map_modelopt_nvfp4_bundle = map_fn or (
            lambda w, s, g: (w, s, ("expanded", g)))
        return moe

    def test_nvfp4_layer_engages_through_the_adapter(self):
        seen = {}

        def fake_nvfp4(x, p1, s1, g1, p2, s2, g2, tw, ti):
            seen.update(x=x, p1=p1, g1=g1, p2=p2, tw=tw, ti=ti)
            return "NVFP4-OUT"

        moe = self._load_nvfp4(nvfp4_fn=fake_nvfp4)
        layer = _nvfp4_layer()
        ok, reason = moe.wrap_fused_moe(layer)
        self.assertTrue(ok, reason)
        out = layer.quant_method.apply(layer=layer, dispatch_output=_dispatch())
        self.assertIsInstance(out, StandardCombineInput)
        self.assertEqual(out.hidden_states, "NVFP4-OUT")
        self.assertEqual(seen["x"], "HS")
        self.assertIs(seen["p1"], layer.w13_weight)
        self.assertEqual(seen["g1"], ("expanded", layer.w13_weight_scale_2))
        self.assertTrue(moe.moe_counters()["moe_engaged"])

    def test_bundle_is_adapted_once_and_cached_on_the_layer(self):
        calls = {"n": 0}

        def counting_map(w, s, g):
            calls["n"] += 1
            return (w, s, g)

        moe = self._load_nvfp4(map_fn=counting_map)
        layer = _nvfp4_layer()
        moe.wrap_fused_moe(layer)
        layer.quant_method.apply(layer=layer, dispatch_output=_dispatch())
        layer.quant_method.apply(layer=layer, dispatch_output=_dispatch())
        self.assertEqual(calls["n"], 2, "w13 + w2, once each — then cached")

    def test_malformed_export_is_a_named_skip_not_a_latch(self):
        def rejecting_map(w, s, g):
            raise RuntimeError("weight_scale_2 shape (256, 3) is neither")

        kernel_called = {"n": 0}

        def never(*a, **k):
            kernel_called["n"] += 1
            return "NVFP4-OUT"

        moe = self._load_nvfp4(nvfp4_fn=never, map_fn=rejecting_map)
        layer = _nvfp4_layer()
        moe.wrap_fused_moe(layer)
        out = layer.quant_method.apply(layer=layer, dispatch_output=_dispatch())
        self.assertEqual(out[0], "STOCK")
        self.assertEqual(kernel_called["n"], 0)
        self.assertFalse(moe.moe_counters()["moe_latched"],
                         "a refused bundle never engaged, so it must not "
                         "read as engaged-then-broke")

    def test_incomplete_scale_set_refused_by_name(self):
        moe = self._load_nvfp4()
        ok, reason = moe.moe_eligible(
            _nvfp4_layer(drop=("w13_weight_scale_2",)), _dispatch())
        self.assertFalse(ok)
        self.assertIn("incomplete", reason)

    def test_wrong_grid_dtype_refused(self):
        moe = self._load_nvfp4()
        ok, reason = moe.moe_eligible(
            _nvfp4_layer(grid_dtype="fp32"), _dispatch())
        self.assertFalse(ok)
        self.assertIn("not e4m3", reason)

    def test_mixed_residency_refused(self):
        moe = self._load_nvfp4()
        ok, reason = moe.moe_eligible(
            _nvfp4_layer(w2_dtype="bf16"), _dispatch())
        self.assertFalse(ok)
        self.assertIn("mixed-residency", reason)

    def test_nvfp4_kernel_failure_latches(self):
        def boom(*a, **k):
            raise RuntimeError("nvfp4 arm exploded")

        moe = self._load_nvfp4(nvfp4_fn=boom)
        layer = _nvfp4_layer()
        moe.wrap_fused_moe(layer)
        out = layer.quant_method.apply(layer=layer, dispatch_output=_dispatch())
        self.assertEqual(out[0], "STOCK")
        self.assertTrue(moe.moe_counters()["moe_latched"])


class FailLoudTest(unittest.TestCase):
    def test_kernel_failure_latches_and_emits_the_gate_substring(self):
        calls = {"n": 0}

        def boom(*a, **k):
            calls["n"] += 1
            raise RuntimeError("grouped GEMM exploded")

        moe = _load(fused_experts=boom)
        layer = _Layer()
        moe.wrap_fused_moe(layer)
        first = layer.quant_method.apply(layer=layer, dispatch_output=_dispatch())
        self.assertEqual(first[0], "STOCK")
        self.assertTrue(moe.moe_counters()["moe_latched"])
        # Latched: the kernel must not be retried on later calls.
        layer.quant_method.apply(layer=layer, dispatch_output=_dispatch())
        self.assertEqual(calls["n"], 1)
        # The gate greps this exact substring.
        self.assertIn("latched to dequant fallback", moe.LATCH_MARKER)

    def test_engagement_marker_matches_the_gate(self):
        moe = _load(fused_experts=lambda *a, **k: "OUT")
        # Byte-identical to the vLLM plugin's marker so the existing
        # ALL_OP_MARKERS entry covers both arms.
        self.assertEqual(moe.ENGAGE_MARKER,
                         "[TND-ENGAGE][moe] moe_fused_experts LIVE")
        layer = _Layer()
        moe.wrap_fused_moe(layer)
        self.assertFalse(moe.moe_counters()["moe_engaged"])
        layer.quant_method.apply(layer=layer, dispatch_output=_dispatch())
        self.assertTrue(moe.moe_counters()["moe_engaged"])

    def test_missing_kernel_refuses_to_wrap(self):
        moe = _load(fused_experts=None)
        ok, reason = moe.wrap_fused_moe(_Layer())
        self.assertFalse(ok)
        self.assertIn("fused_moe_triton unavailable", reason)

    def test_missing_sglang_combine_type_refuses_to_wrap(self):
        # Returning a bare tensor because the NamedTuple was unavailable would
        # break combine() at runtime instead of here.
        moe = _load(fused_experts=lambda *a, **k: "OUT", have_combine=False)
        ok, reason = moe.wrap_fused_moe(_Layer())
        self.assertFalse(ok)
        self.assertIn("StandardCombineInput unavailable", reason)

    def test_opt_out_env(self):
        import os
        saved = os.environ.get("TND_SGLANG_MOE")
        os.environ["TND_SGLANG_MOE"] = "0"
        try:
            moe = _load(fused_experts=lambda *a, **k: "OUT")
            ok, reason = moe.wrap_fused_moe(_Layer())
            self.assertFalse(ok)
            self.assertIn("TND_SGLANG_MOE=0", reason)
        finally:
            if saved is None:
                os.environ.pop("TND_SGLANG_MOE", None)
            else:
                os.environ["TND_SGLANG_MOE"] = saved


class RebindTest(unittest.TestCase):
    def test_rebind_finds_expert_modules_by_duck_typing(self):
        moe = _load(fused_experts=lambda *a, **k: "OUT")
        expert, plain = _Layer(), object()

        class Model:
            def named_modules(self):
                return [("m.experts", expert), ("m.mlp.down_proj", plain)]

        wrapped, seen = moe.rebind_fused_moe(Model())
        self.assertEqual((wrapped, seen), (1, 1))


class WiringTest(unittest.TestCase):
    def test_apply_patch_calls_the_moe_rebind(self):
        src = (REPO / "integrations" / "sglang-tnd" / "sglang_tnd"
               / "patch.py").read_text()
        self.assertIn("_moe.rebind_fused_moe(model)", src)
        # MoE wraps must not inflate the projection count the engagement
        # diagnostics reason about.
        self.assertNotIn("wrapped += moe_wrapped", src)


if __name__ == "__main__":
    unittest.main()
