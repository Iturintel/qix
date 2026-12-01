"""Expert parallelism and dispatcher coverage for the SGLang MoE wedge.

SGLang's own GLM-5.2 recipe is `--tp 8 --dp 8 --enable-dp-attention
--moe-a2a-backend deepep`. Until 2026-08-24 `sglang_tnd/moe.py` refused
`moe_ep_size > 1` outright, so against a best-config baseline the wedge did not
run at all. These tests pin the two halves of lifting that refusal:

**The mapping.** Under EP the layer's `w13_weight`/`w2_weight` hold only this
rank's expert slice, indexed `0..n_local-1`. SGLang v0.5.17's
`StandardDispatcher.dispatch` has ALREADY rewritten `topk_ids` into that space
before `apply` is reached, with **-1** for "that expert lives on another rank"
(and for dp-attention pad rows). The wedge adds no offset of its own; it
neutralizes the -1 so the kernel — which has no drop arm and whose aligner
would write out of bounds — sees only in-range ids with a zero router weight on
the slots that must not contribute.

**The dispatchers.** Only `StandardDispatchOutput` is served. DeepEP-normal,
DeepEP-LL, FlashInfer and AscendTP each carry a different payload AND a
different combine contract, and SGLang's own permute registry pairs none of
them with a per-token grouped GEMM. Each is refused by name, and the tests
assert the refusal says which one it was — a generic "unsupported dispatcher"
line is what lets the wrong payload through next release.

Everything here runs with no sglang, no torch and no GPU, on the same stub
pattern as `tests/test_sglang_tnd_moe.py`.
"""

import contextlib
import importlib.util
import io
import sys
import types
import unittest

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from _module_stub_hygiene import refresh_pristine, stub_module  # noqa: E402
from collections import namedtuple
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MOE_PY = REPO / "integrations" / "sglang-tnd" / "sglang_tnd" / "moe.py"

# Captured ONCE, at import, before any test has stubbed anything -- a per-call
# save inside `_load` is taken after the first call already replaced them.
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
    imports the real torch fails at setup.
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
# Every non-standard payload SGLang v0.5.17 can hand `apply`, spelled with the
# SAME fields as the standard one. A thin stub would let the class-name guard be
# deleted with no test failing: the payload would then be rejected further down
# for the wrong reason. The realistic hazard IS a payload that duck-types the
# same and whose combine() wants a different CombineInput type.
DeepEPNormalDispatchOutput = namedtuple(
    "DeepEPNormalDispatchOutput",
    "hidden_states hidden_states_scale topk_output hidden_states_pre_quant",
    defaults=(None, None, None, None),
)
DeepEPLLDispatchOutput = namedtuple(
    "DeepEPLLDispatchOutput",
    "hidden_states hidden_states_scale topk_output hidden_states_pre_quant",
    defaults=(None, None, None, None),
)
FlashinferDispatchOutput = namedtuple(
    "FlashinferDispatchOutput",
    "hidden_states hidden_states_scale topk_output hidden_states_pre_quant",
    defaults=(None, None, None, None),
)
AscendTPDispatchOutput = namedtuple(
    "AscendTPDispatchOutput",
    "hidden_states hidden_states_scale topk_output hidden_states_pre_quant",
    defaults=(None, None, None, None),
)
TopKOutput = namedtuple("TopKOutput", "topk_weights topk_ids")
StandardCombineInput = namedtuple("StandardCombineInput", "hidden_states")


class _Arr:
    """A 2-D array carrying just the surface `_ep_localize` uses.

    Real enough to check the ARITHMETIC of the drop mask rather than only that
    some function was called: comparisons, `&`, `~` and a non-mutating
    `masked_fill` over a `[T, top_k]` grid.
    """

    def __init__(self, rows, dtype="int32"):
        self.rows = [list(r) for r in rows]
        self.dtype = dtype

    @property
    def shape(self):
        return (len(self.rows), len(self.rows[0]) if self.rows else 0)

    def dim(self):
        return 2

    def _map(self, fn, dtype=None):
        return _Arr([[fn(v) for v in r] for r in self.rows], dtype or self.dtype)

    def __ge__(self, other):
        return self._map(lambda v: v >= other, "bool")

    def __lt__(self, other):
        return self._map(lambda v: v < other, "bool")

    def __and__(self, other):
        return _Arr([[bool(a) and bool(b) for a, b in zip(r1, r2)]
                     for r1, r2 in zip(self.rows, other.rows)], "bool")

    def __invert__(self):
        return self._map(lambda v: not v, "bool")

    def masked_fill(self, mask, value):
        return _Arr([[value if m else v for v, m in zip(row, mrow)]
                     for row, mrow in zip(self.rows, mask.rows)], self.dtype)

    def tolist(self):
        return [list(r) for r in self.rows]

    def __repr__(self):
        return f"_Arr({self.rows!r})"


class _FakeTensor:
    def __init__(self, shape, dtype="bf16"):
        self.shape = shape
        self.dtype = dtype
        self.device = "cpu"

    def dim(self):
        return len(self.shape)

    def to(self, dtype):
        return _FakeTensor(self.shape, dtype=str(dtype))


class _Cfg:
    def __init__(self, **kw):
        self.activation = kw.get("activation", "silu")
        self.apply_router_weight_on_input = kw.get("arwoi", False)
        self.is_gated = kw.get("is_gated", True)
        self.num_fused_shared_experts = kw.get("nfse", 0)
        self.no_combine = kw.get("no_combine", False)
        self.gemm1_alpha = None
        self.gemm1_clamp_limit = None
        self.swiglu_limit = None
        self.routed_scaling_factor = kw.get("rsf", None)


class _Dispatcher:
    """The three `StandardDispatcher` flags that decide whether `dispatch`
    rewrote `topk_ids` into local ids, plus the mapping table itself."""

    def __init__(self, *, skip=False, aiter=False, mapped=True):
        self.skip_local_expert_mapping = skip
        self.use_aiter_moe_runner = aiter
        self.local_expert_mapping = "LOCAL-EXPERT-MAPPING" if mapped else None


class _Method:
    def __init__(self):
        self.calls = []

    def apply(self, layer=None, dispatch_output=None, **kw):
        self.calls.append("stock")
        return ("STOCK", dispatch_output)


class _Layer:
    """An EP-sharded FusedMoE: 32 of the model's 256 experts live here."""

    def __init__(self, cfg=None, *, ep=8, n_local=32, dispatcher="default",
                 w13=None, w2=None):
        self.moe_runner_config = cfg or _Cfg()
        self.moe_ep_size = ep
        self.moe_ep_rank = 1
        self.num_local_experts = n_local
        self.w13_weight = w13 if w13 is not None else _FakeTensor(
            (n_local, 4096, 2048))
        self.w2_weight = w2 if w2 is not None else _FakeTensor(
            (n_local, 2048, 2048))
        self.quant_method = _Method()
        if dispatcher == "default":
            dispatcher = _Dispatcher()
        if dispatcher is not None:
            self.dispatcher = dispatcher


def _load(fused_experts=None):
    """Import moe.py with torch/tnd/sglang stubbed to order."""
    # A later-collected file may have imported the REAL module since our
    # snapshot; re-capture it or teardown pops a C extension (see
    # _module_stub_hygiene).
    refresh_pristine(_PRISTINE_MODULES, _STUBBED_MODULES)
    torch_stub = stub_module("torch")
    torch_stub.float16 = "fp16"
    torch_stub.bfloat16 = "bf16"
    torch_stub.float8_e4m3fn = "fp8_e4m3fn"
    torch_stub.float32 = "fp32"
    torch_stub.uint8 = "uint8"
    torch_stub.int32 = "int32"
    torch_stub.pow = lambda base, exp: _FakeTensor((1,), dtype="fp32")
    torch_stub.tensor = lambda val, **kw: _FakeTensor((1,), dtype="fp32")
    sys.modules["torch"] = torch_stub

    for name in ("tnd", "tnd.kernels"):
        sys.modules[name] = stub_module(name)
    m = stub_module("tnd.kernels.fused_moe_triton")
    m.fused_experts = fused_experts or (lambda *a, **k: "OUT")
    sys.modules["tnd.kernels.fused_moe_triton"] = m

    for name in ("sglang", "sglang.srt", "sglang.srt.layers",
                 "sglang.srt.layers.moe",
                 "sglang.srt.layers.moe.token_dispatcher"):
        sys.modules[name] = stub_module(name)
    std = stub_module("sglang.srt.layers.moe.token_dispatcher.standard")
    std.StandardCombineInput = StandardCombineInput
    sys.modules["sglang.srt.layers.moe.token_dispatcher.standard"] = std

    spec = importlib.util.spec_from_file_location("_sgl_ep_probe", MOE_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Four tokens, top-2. Rank 1 of 8 holds local experts 0..31.
#   token 0: both slots local
#   token 1: one local, one -1 (the expert lives on another rank)
#   token 2: both -1 (a dp-attention pad row, or a token that routed away)
#   token 3: one local, one id 32 == E_local (out of slice; must not index OOB)
EP_IDS = [[3, 17], [5, -1], [-1, -1], [9, 32]]
EP_WTS = [[0.6, 0.4], [0.7, 0.3], [0.5, 0.5], [0.8, 0.2]]
EP_IDS_MASKED = [[3, 17], [5, 0], [0, 0], [9, 0]]
EP_WTS_MASKED = [[0.6, 0.4], [0.7, 0], [0, 0], [0.8, 0]]


def _ep_dispatch():
    return StandardDispatchOutput(
        "HS", None, TopKOutput(_Arr(EP_WTS, "fp32"), _Arr(EP_IDS)), None)


def _dispatch(hs="HS", tw="TW", ti="TI"):
    return StandardDispatchOutput(hs, None, TopKOutput(tw, ti), None)


class EpLocalIdMappingTest(unittest.TestCase):
    """`_ep_localize` in isolation: the arithmetic of the drop mask."""

    def setUp(self):
        self.moe = _load()

    def test_in_slice_ids_and_weights_are_untouched(self):
        ids, wts = self.moe._ep_localize(
            _Arr([[0, 31], [7, 12]]), _Arr([[0.5, 0.5], [0.9, 0.1]], "fp32"), 32)
        self.assertEqual(ids.tolist(), [[0, 31], [7, 12]])
        self.assertEqual(wts.tolist(), [[0.5, 0.5], [0.9, 0.1]])

    def test_drop_sentinel_is_pinned_to_a_real_expert_with_zero_weight(self):
        # -1 is SGLang's "that expert lives on another rank" marker. The kernel
        # aligner has no -1 arm: `tokens_cnts[off + (-1)]` is an out-of-bounds
        # write, not a skip. Pinning to expert 0 keeps it in bounds and the
        # zeroed router weight makes GEMM2's epilogue kill the contribution.
        ids, wts = self.moe._ep_localize(
            _Arr(EP_IDS), _Arr(EP_WTS, "fp32"), 32)
        self.assertEqual(ids.tolist(), EP_IDS_MASKED)
        self.assertEqual(wts.tolist(), EP_WTS_MASKED)

    def test_an_id_at_or_past_the_slice_end_is_pinned_too(self):
        # E_local == 32, so ids 32 and 99 are NOT this rank's. Without the
        # upper bound they index past w13's expert dim.
        ids, wts = self.moe._ep_localize(
            _Arr([[31, 32], [99, 0]]), _Arr([[1.0, 1.0], [1.0, 1.0]], "fp32"), 32)
        self.assertEqual(ids.tolist(), [[31, 0], [0, 0]])
        self.assertEqual(wts.tolist(), [[1.0, 0], [0, 1.0]])

    def test_every_returned_id_is_a_valid_index_into_the_local_slice(self):
        # The property that matters, stated directly: whatever comes in, what
        # goes to the kernel indexes w13[0 : E_local].
        ids, _ = self.moe._ep_localize(
            _Arr([[-5, -1, 0, 31, 32, 255]]), _Arr([[1.0] * 6], "fp32"), 32)
        for value in ids.tolist()[0]:
            self.assertTrue(0 <= value < 32, f"{value} is out of the local slice")

    def test_the_dispatchers_own_tensors_are_not_mutated(self):
        # `topk_output` stays live downstream; an in-place masked_fill_ here
        # would corrupt the host's state after we handed control back.
        src_ids, src_wts = _Arr(EP_IDS), _Arr(EP_WTS, "fp32")
        ids, wts = self.moe._ep_localize(src_ids, src_wts, 32)
        self.assertEqual(src_ids.tolist(), EP_IDS)
        self.assertEqual(src_wts.tolist(), EP_WTS)
        self.assertIsNot(ids, src_ids)
        self.assertIsNot(wts, src_wts)


class EpThroughTheWrapperTest(unittest.TestCase):
    """What the kernel actually receives on an EP-sharded layer."""

    def _run(self, layer, dispatch):
        seen = {}

        def fake(x, w13, w2, tw, ti, scales=None, **kw):
            seen.update(x=x, w13=w13, w2=w2, tw=tw, ti=ti, scales=scales,
                        drop=kw.get("drop_out_of_slice", "<absent>"))
            return "OUT"

        moe = _load(fused_experts=fake)
        ok, reason = moe.wrap_fused_moe(layer)
        self.assertTrue(ok, reason)
        out = layer.quant_method.apply(layer=layer, dispatch_output=dispatch)
        return moe, out, seen

    def test_ep_layer_engages_and_takes_the_drop_arm(self):
        """bf16 at ep>1 hands the kernel RAW ids plus `drop_out_of_slice`.

        Pinning was the first design and it is still correct -- it is just
        expensive: a pinned slot keeps a valid expert id, so the aligner gives
        it a block and the kernel really multiplies it, about 8x sglang's
        expert-GEMM FLOPs at ep_size 8. The drop arm gives it no block at all.
        Pinning survives only where no drop arm exists: NVFP4, below.
        """
        moe, out, seen = self._run(_Layer(), _ep_dispatch())
        self.assertIsInstance(out, StandardCombineInput)
        self.assertEqual(out.hidden_states, "OUT")
        self.assertIs(seen["drop"], True)
        self.assertEqual(seen["ti"].tolist(), EP_IDS,
                         "the drop arm folds the sentinel itself; the wrapper "
                         "must not pre-mask, or nothing is left to drop")
        self.assertEqual(seen["tw"].tolist(), EP_WTS)
        self.assertTrue(moe.moe_counters()["moe_engaged"])

    def test_the_pin_arm_still_zeroes_off_rank_weights(self):
        """The pin contract, asserted where it still applies.

        `_ep_localize` is now reached only by the NVFP4 arm, which has no
        `drop_out_of_slice`. Its property is unchanged: a slot the mask touched
        must contribute nothing, and GEMM2's MUL_ROUTED_WEIGHT makes weight 0
        an exact zero in the reduce. Asserted directly on the function rather
        than through a wrapper, because the wrapper no longer routes bf16
        through it.
        """
        moe = _load()
        ids, wts = moe._ep_localize(_Arr(EP_IDS), _Arr(EP_WTS, "fp32"), 32)
        for row_in, row_w in zip(EP_IDS, wts.tolist()):
            for original, weight in zip(row_in, row_w):
                if not (0 <= original < 32):
                    self.assertEqual(weight, 0)
        self.assertEqual(ids.tolist(), EP_IDS_MASKED)

    def test_ep_one_never_sets_the_drop_flag(self):
        """At ep==1 the kernel call must be signature-identical to before.

        Not `drop_out_of_slice=False` -- absent. An explicit False is
        behaviourally the same and still changes the call, which is what turns
        into "did the ep=1 path move?" later.
        """
        _, _, seen = self._run(_Layer(ep=1, n_local=256), _dispatch(tw="TW", ti="TI"))
        self.assertEqual(seen["drop"], "<absent>")

    def test_ep_one_hands_the_dispatchers_tensors_through_untouched(self):
        # The non-EP path must be byte-identical to what it was before EP was
        # served -- same objects, no mask allocated.
        d = _dispatch(tw="TW", ti="TI")
        _, _, seen = self._run(_Layer(ep=1, n_local=256), d)
        self.assertIs(seen["tw"], d.topk_output.topk_weights)
        self.assertIs(seen["ti"], d.topk_output.topk_ids)

    def test_block_fp8_under_ep_gets_both_the_scales_and_the_mask(self):
        layer = _Layer(w13=_FakeTensor((32, 4096, 2048), dtype="fp8_e4m3fn"),
                       w2=_FakeTensor((32, 2048, 2048), dtype="fp8_e4m3fn"))
        layer.w13_weight_scale_inv = _FakeTensor((32, 32, 16), dtype="fp32")
        layer.w2_weight_scale_inv = _FakeTensor((32, 16, 16), dtype="fp32")
        _, out, seen = self._run(layer, _ep_dispatch())
        self.assertIsInstance(out, StandardCombineInput)
        self.assertIs(seen["scales"][0], layer.w13_weight_scale_inv)
        self.assertIs(seen["drop"], True,
                      "block-FP8 is THE realistic EP checkpoint; if the flag "
                      "does not reach fused_experts_fp8 the padded aligner is "
                      "never used and tokens_cnts is written out of bounds")
        self.assertEqual(seen["ti"].tolist(), EP_IDS)

    def test_engage_marker_names_the_ep_route(self):
        # An engagement log that cannot be told apart from an ep=1 run is not
        # evidence that the EP arm ran.
        moe = _load()
        layer = _Layer()
        moe.wrap_fused_moe(layer)
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            layer.quant_method.apply(layer=layer, dispatch_output=_ep_dispatch())
        text = buf.getvalue()
        self.assertIn(moe.ENGAGE_MARKER, text)
        self.assertIn("ep=8", text)
        self.assertIn("drop-masked", text)

    def test_engage_marker_is_still_byte_identical(self):
        # The quality gate greps this exact string; the EP wording rides in the
        # trailing prose, never in the marker.
        self.assertEqual(_load().ENGAGE_MARKER,
                         "[TND-ENGAGE][moe] moe_fused_experts LIVE")

    def test_a_broken_mask_is_a_named_skip_not_a_latch(self):
        """Localization fails BEFORE any device work, so it is a named skip.

        Reachable only through the NVFP4 arm now: bf16 and block-FP8 take the
        drop arm and never call `_ep_localize`. A uint8 `w13_weight` is what
        `_is_nvfp4` keys on, and localization runs before the bundle is
        adapted, so the exploding comparison still lands in the right place.
        The distinction being pinned is real -- a named skip means the layer
        ran stock and the arm is honest about it, whereas a latch means we
        engaged and then broke, which voids the whole run.
        """
        class _Exploding(_Arr):
            def __ge__(self, other):
                raise RuntimeError("comparison exploded")

        kernel = {"n": 0}

        def never(*a, **k):
            kernel["n"] += 1
            return "OUT"

        moe = _load(fused_experts=never)
        layer = _Layer(w13=_FakeTensor((32, 4096, 2048), dtype="uint8"))
        moe.wrap_fused_moe(layer)
        bad = StandardDispatchOutput(
            "HS", None, TopKOutput(_Arr(EP_WTS, "fp32"), _Exploding(EP_IDS)), None)
        out = layer.quant_method.apply(layer=layer, dispatch_output=bad)
        self.assertEqual(out[0], "STOCK")
        self.assertEqual(kernel["n"], 0)
        self.assertFalse(moe.moe_counters()["moe_latched"])


class EpEligibilityRefusalTest(unittest.TestCase):
    """Each EP clause names a configuration where the ids are still GLOBAL.

    Serving global ids against a local weight slice returns a wrong answer, not
    a slow one, so each of these has to stay a refusal.
    """

    def _refused(self, layer, needle, dispatch=None):
        moe = _load()
        ok, reason = moe.moe_eligible(layer, dispatch or _ep_dispatch())
        self.assertFalse(ok, f"expected a refusal, got: {reason}")
        self.assertIn(needle, reason)
        return reason

    def test_layer_without_a_dispatcher_is_refused(self):
        self._refused(_Layer(dispatcher=None), ".dispatcher")

    def test_skip_local_expert_mapping_is_refused(self):
        # flashinfer cutlass/cutedsl/trtllm/mxfp4 and hpc_ops keep global ids.
        self._refused(_Layer(dispatcher=_Dispatcher(skip=True)),
                      "skip_local_expert_mapping")

    def test_aiter_runner_is_refused(self):
        # The aiter runner gets an expert MASK, not a remap, so ids stay global.
        self._refused(_Layer(dispatcher=_Dispatcher(aiter=True)),
                      "use_aiter_moe_runner")

    def test_unmapped_ids_are_refused(self):
        # `dispatch` builds local_expert_mapping lazily and only for a standard
        # TopKOutput; None means the remap branch never ran.
        self._refused(_Layer(dispatcher=_Dispatcher(mapped=False)),
                      "local_expert_mapping is None")

    def test_expert_slice_disagreement_is_refused(self):
        # The drop mask's upper bound is w13's expert dim. If the layer thinks
        # it holds a different number, one of the two is wrong.
        self._refused(_Layer(n_local=32, w13=_FakeTensor((64, 4096, 2048)),
                             w2=_FakeTensor((64, 2048, 2048))),
                      "num_local_experts")

    def test_a_healthy_ep_layer_is_eligible(self):
        moe = _load()
        ok, reason = moe.moe_eligible(_Layer(), _ep_dispatch())
        self.assertTrue(ok, reason)

    def test_the_ep_clauses_do_not_fire_at_ep_one(self):
        # A single-rank layer never went through the remap, so the dispatcher
        # flags say nothing about it and must not gate it.
        moe = _load()
        layer = _Layer(ep=1, n_local=256,
                       dispatcher=_Dispatcher(skip=True, aiter=True,
                                              mapped=False))
        layer.w13_weight = _FakeTensor((256, 4096, 2048))
        layer.w2_weight = _FakeTensor((256, 2048, 2048))
        ok, reason = moe.moe_eligible(layer, _dispatch())
        self.assertTrue(ok, reason)


class DispatcherRefusalTest(unittest.TestCase):
    """Every non-standard payload is refused BY NAME.

    A generic "unsupported dispatcher" line is what lets the next release's
    payload through: the reason has to say which one it was and what about it
    could not be served.
    """

    PAYLOADS = (
        (DeepEPNormalDispatchOutput, "DeepEPNormalDispatchOutput", "ep_scatter"),
        (DeepEPLLDispatchOutput, "DeepEPLLDispatchOutput", "masked_m"),
        (FlashinferDispatchOutput, "FlashinferDispatchOutput", "moe_output"),
        (AscendTPDispatchOutput, "AscendTPDispatchOutput", "ascend"),
    )

    def _reason(self, payload_cls, layer=None):
        moe = _load()
        payload = payload_cls("H", None, TopKOutput("TW", "TI"), None)
        ok, reason = moe.moe_eligible(layer or _Layer(ep=1, n_local=256),
                                      payload)
        self.assertFalse(ok)
        return reason

    def test_each_payload_is_refused_and_named(self):
        for cls, name, evidence in self.PAYLOADS:
            with self.subTest(payload=name):
                reason = self._reason(cls)
                self.assertIn(name, reason)
                self.assertIn(evidence, reason)

    def test_deepep_normal_cites_the_permute_pair_that_does_not_exist(self):
        reason = self._reason(DeepEPNormalDispatchOutput)
        self.assertIn("deepep_normal, triton", reason)

    def test_deepep_ll_cites_the_layout_the_kernel_cannot_take(self):
        reason = self._reason(DeepEPLLDispatchOutput)
        self.assertIn("[E_local, max_recv, K]", reason)

    def test_flashinfer_cites_both_blockers(self):
        reason = self._reason(FlashinferDispatchOutput)
        self.assertIn("GLOBAL", reason)
        self.assertIn("payload_in_workspace", reason)

    def test_an_unknown_future_payload_is_still_refused_and_named(self):
        Future = namedtuple(
            "MoriEPDispatchOutput",
            "hidden_states hidden_states_scale topk_output "
            "hidden_states_pre_quant",
            defaults=(None, None, None, None),
        )
        reason = self._reason(Future)
        self.assertIn("MoriEPDispatchOutput", reason)

    def test_only_the_standard_payload_is_served(self):
        moe = _load()
        self.assertNotIn("StandardDispatchOutput", moe._DISPATCH_REFUSALS)
        for _cls, name, _evidence in self.PAYLOADS:
            self.assertIn(name, moe._DISPATCH_REFUSALS)

    def test_eligibility_is_re_read_on_every_call(self):
        # The dispatcher's concrete type can change under load, so one
        # wrapped layer must be able to engage on a standard payload and fall
        # back on a DeepEP one without re-wrapping.
        moe = _load()
        layer = _Layer()
        moe.wrap_fused_moe(layer)
        first = layer.quant_method.apply(layer=layer,
                                         dispatch_output=_ep_dispatch())
        self.assertIsInstance(first, StandardCombineInput)
        second = layer.quant_method.apply(
            layer=layer,
            dispatch_output=DeepEPLLDispatchOutput(
                "H", None, TopKOutput("TW", "TI"), None))
        self.assertEqual(second[0], "STOCK")

    def test_a_refused_payload_never_reaches_the_kernel(self):
        kernel = {"n": 0}

        def never(*a, **k):
            kernel["n"] += 1
            return "OUT"

        moe = _load(fused_experts=never)
        layer = _Layer()
        moe.wrap_fused_moe(layer)
        for cls, _name, _evidence in self.PAYLOADS:
            layer.quant_method.apply(
                layer=layer,
                dispatch_output=cls("H", None, TopKOutput("TW", "TI"), None))
        self.assertEqual(kernel["n"], 0)
        self.assertFalse(moe.moe_counters()["moe_engaged"])


if __name__ == "__main__":
    unittest.main()
