"""Quantise-at-load block-FP8 (W8A16) for bf16/fp16 linears.

`TND_SGLANG_BLOCKFP8_FROM_BF16=1` (default OFF). The route this pins: SGLang's
own best Blackwell config (`nvfp4_online`) converts ROUTED EXPERTS ONLY, so on
GLM-5.2 every MLA projection, the shared expert and every non-MoE MLP serve at
bf16. The wedge can quantise those ONCE at load into the block-FP8 bundle
`blockfp8_linear` already consumes, release the bf16 source, and serve W8A16 —
16 -> ~8.25 bits/element of weight stream on tensors sglang does not touch.

Properties, one class each:

  1. NUMERICS — `blockfp8_quantize_weight` matches the kernel contract and the
     named convention (SGLang v0.5.17 `Fp8LinearMethod` block path:
     `weight_scale_inv` = amax/448 dequant multiplier, un-transposed
     [N/128, K/128] grid; amax clamp per DeepGEMM `per_block_cast_to_fp8`).
     Round-trip bounds hold; an all-zero block does not divide by zero.
  2. the route quantises once at wrap time, releases the source through the
     Phase 0a machinery, and a released module has no stock path;
  3. a checkpoint that ARRIVED block-quantised is untouched — never
     re-quantised, never released, marker wording unchanged;
  4. mode and placement discipline — no e4m3 kernel under an INT8-labelled
     arm, placement-stock roles stay stock;
  5. every refusal (narrow, misaligned, release impossible, quantiser error)
     falls through to the route the module takes with the flag off;
  6. flag off (the default) is today's behaviour — the quantiser is never
     called and every route lands where it landed yesterday.

The numeric class runs against REAL torch (the quantiser is pure torch,
AST-extracted so no triton is needed — same idiom as
`test_fp8_blockfp8_linear.TileConfigTest`). Everything else reuses the stub
harness `test_sglang_tnd_abi` installs, the way
`test_sglang_tnd_weight_release.py` and `test_sglang_tnd_decode_m.py` do, and
really executes `_wrap_linear`. Stub `sys.modules` entries are created via
`_module_stub_hygiene.stub_module` and snapshotted fresh in each `setUp`, so a
stale snapshot can never pop a real module (the 24-failure lesson).
"""

from __future__ import annotations

import os
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _blockfp8_source_extract  # noqa: E402
from _module_stub_hygiene import stub_module  # noqa: E402
from test_sglang_tnd_abi import _StubbedPackageTest  # noqa: E402

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PATCH_SRC = os.path.join(_REPO, "integrations", "sglang-tnd", "sglang_tnd",
                          "patch.py")
_FLAG = "TND_SGLANG_BLOCKFP8_FROM_BF16"


# ---------------------------------------------------------------------------
# 1. Numerics — real torch, no triton, no stub harness.
# ---------------------------------------------------------------------------

def _real_torch():
    """Import REAL torch or skip; fail loudly on a leaked stub."""
    try:
        import torch
    except Exception as exc:  # pragma: no cover - CI without torch
        raise unittest.SkipTest(f"torch unavailable: {exc}")
    if not callable(getattr(torch, "randn", None)):
        raise AssertionError(
            "sys.modules['torch'] is a leaked test stub; a previous test "
            "file's teardown did not restore the real module")
    if getattr(torch, "float8_e4m3fn", None) is None:
        raise unittest.SkipTest("this torch has no float8_e4m3fn")
    return torch


def _load_quantiser_ns():
    """AST-extract the pure-torch pieces of `fp8_linear_triton`.

    The module imports triton at top level, which CPU CI hosts do not have.
    `blockfp8_quantize_weight` and `blockfp8_linear_eligible` reference only
    `torch`, `FP8_BLOCK` and `E4M3_MAX`, so they execute standalone — the
    same idiom `test_fp8_blockfp8_linear.TileConfigTest` uses for `_config`.
    """
    torch = _real_torch()
    # `FP8_BLOCK` is re-exported by the kernel file, not assigned in it, since
    # #758 moved it to the triton-free sibling. This loop used to look only for
    # a local assignment; its guard below WOULD have said so, but the whole
    # class skips without torch, so on a CPU-only CI host it said nothing at
    # all. The shared helper follows the re-export.
    ns = _blockfp8_source_extract.namespace(
        assigns={"FP8_BLOCK", "E4M3_MAX"},
        funcs={"blockfp8_quantize_weight", "blockfp8_linear_eligible"},
        extra_globals={"torch": torch})
    return torch, ns


class QuantiserNumericsTest(unittest.TestCase):
    """The quantiser produces exactly the bundle the kernel serves."""

    @classmethod
    def setUpClass(cls):
        cls.torch, cls.ns = _load_quantiser_ns()
        # staticmethod: a bare function stored on the class would rebind as
        # an instance method and swallow `self` as the weight argument.
        cls.quantise = staticmethod(cls.ns["blockfp8_quantize_weight"])
        cls.eligible = staticmethod(cls.ns["blockfp8_linear_eligible"])
        cls.BLOCK = cls.ns["FP8_BLOCK"]

    def _dequant(self, payload, scale):
        t = self.torch
        sc = scale.repeat_interleave(self.BLOCK, 0)
        sc = sc.repeat_interleave(self.BLOCK, 1)
        return payload.to(t.float32) * sc, sc

    def test_bundle_passes_the_kernels_own_eligibility_gate(self):
        """The contract coupling: what the quantiser emits, the gate accepts.

        This is the drift guard — if either side changes its layout, this
        fails before any GPU sees the bundle.
        """
        t = self.torch
        w = t.randn(256, 384, dtype=t.bfloat16)
        payload, scale = self.quantise(w)
        ok, reason = self.eligible(payload, scale)
        self.assertTrue(ok, f"quantiser output refused by the kernel: {reason}")
        self.assertEqual(payload.dtype, t.float8_e4m3fn)
        self.assertEqual(scale.dtype, t.float32)
        self.assertEqual(tuple(scale.shape), (2, 3))

    def test_round_trip_error_is_bounded(self):
        """e4m3 has a 3-bit mantissa: half-ULP is |x| * 2^-4 for normals,
        scale * 2^-10 for subnormals. Assert the elementwise bound with a
        factor-2 margin on the subnormal term."""
        t = self.torch
        t.manual_seed(0)
        w = t.randn(256, 384, dtype=t.bfloat16) * 0.05
        payload, scale = self.quantise(w)
        deq, sc = self._dequant(payload, scale)
        w32 = w.to(t.float32)
        err = (deq - w32).abs()
        bound = w32.abs() * 2 ** -4 + sc * 2 ** -9
        n_bad = int((err > bound).sum())
        self.assertEqual(
            n_bad, 0,
            f"{n_bad} elements exceed the e4m3 rounding bound "
            f"(max err {err.max().item():.3e})")

    def test_exactly_representable_values_round_trip_exactly(self):
        """Values that are e4m3-grid points times the scale must survive
        untouched — a systematic bias (wrong rounding, off-by-one scale)
        fails here even when the statistical bound above would pass."""
        t = self.torch
        vals = t.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 240.0, 448.0, -448.0])
        sc = 1.0 / 64.0  # exact in bf16 and fp32
        w = t.zeros(128, 128, dtype=t.bfloat16)
        w[0, :9] = (vals * sc).to(t.bfloat16)
        w[1, 0] = 448.0 * sc  # pins amax so scale == sc exactly
        payload, scale = self.quantise(w)
        self.assertEqual(scale[0, 0].item(), sc)
        deq, _ = self._dequant(payload, scale)
        self.assertTrue(t.equal(deq[0, :9], vals * sc))

    def test_all_zero_block_gets_a_finite_scale_and_zero_payload(self):
        """The divide-by-zero case, closed by the amax clamp (DeepGEMM's
        1e-4 floor). Payload zeros, scale small-positive, NaN nowhere."""
        t = self.torch
        t.manual_seed(1)
        w = t.randn(256, 256, dtype=t.bfloat16)
        w[:128, :128] = 0
        payload, scale = self.quantise(w)
        p32 = payload.to(t.float32)
        self.assertEqual(p32[:128, :128].abs().sum().item(), 0.0)
        self.assertGreater(scale[0, 0].item(), 0.0)
        self.assertFalse(bool(t.isnan(p32).any()))
        self.assertFalse(bool(t.isinf(p32).any()))
        self.assertFalse(bool(t.isnan(scale).any()))

    def test_scale_is_the_dequant_multiplier_amax_over_448(self):
        """The named convention, numerically: amax=7 -> scale exactly 1/64
        (448 = 7 * 64), and the amax element maps to the format's edge.
        A quantiser storing the INVERSE (448/amax, i.e. `weight_scale`
        instead of `weight_scale_inv`) fails both assertions."""
        t = self.torch
        w = t.zeros(128, 128, dtype=t.bfloat16)
        w[3, 5] = 7.0
        payload, scale = self.quantise(w)
        self.assertEqual(scale[0, 0].item(), 1.0 / 64.0)
        self.assertEqual(payload[3, 5].to(t.float32).item(), 448.0)

    def test_the_grid_is_untransposed(self):
        """[N/128, K/128], row = N blocks — the sglang `weight_scale_inv`
        orientation. Plant distinct amaxes in blocks (0,2) and (1,0) of a
        non-square weight; a transposed grid swaps them (and cannot even
        hold shape (2,3))."""
        t = self.torch
        w = t.zeros(256, 384, dtype=t.bfloat16)
        w[0, 300] = 2.0    # block (0, 2)
        w[200, 10] = 4.0   # block (1, 0)
        _, scale = self.quantise(w)
        self.assertEqual(tuple(scale.shape), (256 // 128, 384 // 128))
        self.assertAlmostEqual(scale[0, 2].item(), 2.0 / 448.0, places=9)
        self.assertAlmostEqual(scale[1, 0].item(), 4.0 / 448.0, places=9)

    def test_misaligned_weight_raises(self):
        t = self.torch
        with self.assertRaises(RuntimeError) as ctx:
            self.quantise(t.zeros(256, 200, dtype=t.bfloat16))
        # The NAMED guard, not torch's downstream reshape error (whose
        # message also happens to contain "128").
        self.assertIn("128-aligned", str(ctx.exception))

    def test_already_quantised_dtype_raises(self):
        """A checkpoint that shipped scales must keep them; requantising an
        e4m3 payload without its grid would be silent numerics damage."""
        t = self.torch
        w = t.zeros(128, 128, dtype=t.bfloat16).to(t.float8_e4m3fn)
        with self.assertRaises(RuntimeError):
            self.quantise(w)

    def test_3d_weight_raises(self):
        t = self.torch
        with self.assertRaises(RuntimeError):
            self.quantise(t.zeros(2, 128, 128, dtype=t.bfloat16))


# ---------------------------------------------------------------------------
# Behavioural harness — the stub environment, decode_m style.
# ---------------------------------------------------------------------------

class _Act:
    """Minimal stand-in for the activation tensor: `_apply` reads only these."""

    def __init__(self, m: int, k: int = 8192):
        self.shape = (m, k)
        self._numel = m * k

    def numel(self):
        return self._numel


class _QuantAtLoadHarness(_StubbedPackageTest):
    """Really drive `_wrap_linear` with the quantise-at-load flag in play.

    Nothing here stubs `_shape_eligible`, `_m_eligible` or the dispatch: the
    route SELECTION is the subject, so the real `_wrap_linear` runs.
    """

    CAPABILITY = (9, 0)
    _ABSENT = object()
    # Value for TND_SGLANG_BLOCKFP8_FROM_BF16 BEFORE the package is imported.
    # None = unset, which is what a normal deployment looks like.
    FLAG_ENV = None

    @classmethod
    def setUpClass(cls):
        cls._saved_flag_env = os.environ.get(_FLAG)
        if cls.FLAG_ENV is None:
            os.environ.pop(_FLAG, None)
        else:
            os.environ[_FLAG] = cls.FLAG_ENV
        super().setUpClass()
        # Captured at import, before any test can touch the module global —
        # this is what makes the env-var WIRING testable, not just the flag.
        cls.FLAG_AT_IMPORT = cls.patch._BLOCKFP8_FROM_BF16

    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        if cls._saved_flag_env is None:
            os.environ.pop(_FLAG, None)
        else:
            os.environ[_FLAG] = cls._saved_flag_env

    def setUp(self):
        p = self.patch
        self._saved_cuda = getattr(self.torch, "cuda", None)
        self.torch.cuda = types.SimpleNamespace(
            is_available=lambda: True,
            get_device_capability=lambda *a, **k: self.CAPABILITY,
            synchronize=lambda *a, **k: None,
        )
        self._saved_ops = {
            name: getattr(p._ops, name, self._ABSENT)
            for name in ("tnd_ops", "select_fp8_gemm")
        }
        self._saved = (p._QUANT_ALWAYS, p._QUANT_MIN_M, p._QUANT_MIN_DIM,
                       p._WEIGHT_ONLY_M_GATE, p._RELEASE_WEIGHTS,
                       p._memory_saver_active, p._BLOCKFP8_FROM_BF16,
                       p._log)
        # Pin thresholds so an operator's environment cannot change what
        # these tests mean.
        p._QUANT_ALWAYS = False
        p._QUANT_MIN_M = 512
        p._QUANT_MIN_DIM = 8192
        p._WEIGHT_ONLY_M_GATE = False
        p._memory_saver_active = lambda: False
        # The route under test REQUIRES release; the refusal cases flip these
        # per-test.
        p._RELEASE_WEIGHTS = True
        # ON here; `FlagOffIsTodaysBehaviourTest` overrides. The env-wiring
        # half is covered via FLAG_AT_IMPORT.
        p._BLOCKFP8_FROM_BF16 = True
        self.log_lines = []
        p._log = self.log_lines.append
        self._install_triton_stub()
        self._install_quant_ops()
        self._reset()

    def tearDown(self):
        p = self.patch
        for name, value in self._saved_ops.items():
            if value is self._ABSENT:
                if hasattr(p._ops, name):
                    delattr(p._ops, name)
            else:
                setattr(p._ops, name, value)
        (p._QUANT_ALWAYS, p._QUANT_MIN_M, p._QUANT_MIN_DIM,
         p._WEIGHT_ONLY_M_GATE, p._RELEASE_WEIGHTS,
         p._memory_saver_active, p._BLOCKFP8_FROM_BF16,
         p._log) = self._saved
        if self._saved_cuda is None:
            del self.torch.cuda
        else:
            self.torch.cuda = self._saved_cuda
        self._reset()

    def _reset(self):
        p = self.patch
        p._ROUTE_QUANT = 0
        p._ROUTE_STOCK = 0
        p._ROUTE_LOGGED = False
        p._ROUTE_PLACEMENT_STOCK = 0
        p._WEIGHT_RELEASED = 0
        p._RELEASE_REFUSED = 0
        p._RELEASE_REFUSED_LOGGED = False
        p._BLOCKFP8_SKIPS.clear()

    # ---- stubs -----------------------------------------------------------

    def _install_triton_stub(self):
        """Stub `tnd.kernels.fp8_linear_triton` — the real one needs triton.

        The stub quantiser COUNTS its calls (`self.quantise_calls`) and the
        stub kernel RECORDS which weight it served (`self.served_weights`),
        so the tests can tell "served the checkpoint's own bytes" from
        "requantised bf16" the same way a benchmark log reader must.
        """
        harness = self
        self.quantise_calls = []
        self.served_weights = []
        mod = stub_module("tnd.kernels.fp8_linear_triton")

        def fake_quantise(w):
            harness.quantise_calls.append(w)
            n, k = w.shape
            payload = harness._T((n, k), "float8_e4m3fn")
            scale = harness._T((max(1, n // 128), max(1, k // 128)),
                               "float32")
            return payload, scale

        def fake_gemm(x, w, s, b=None):
            harness.served_weights.append(w)
            return "BLOCKFP8-OUT"

        mod.blockfp8_quantize_weight = fake_quantise
        mod.blockfp8_linear_eligible = lambda w, s: (True, "eligible")
        mod.blockfp8_linear = fake_gemm
        mod.nvfp4_linear_eligible = lambda w, s, g: (True, "eligible")
        mod.nvfp4_linear = lambda x, w, s, g, b=None: "NVFP4-OUT"
        # Snapshot taken NOW (fresh), restored per-test: the stale-snapshot
        # trap in _module_stub_hygiene's docstring cannot occur.
        saved = {k: sys.modules.get(k)
                 for k in ("tnd", "tnd.kernels", "tnd.kernels.fp8_linear_triton")}
        for name in ("tnd", "tnd.kernels"):
            if sys.modules.get(name) is None:
                sys.modules[name] = stub_module(name)
        sys.modules["tnd.kernels.fp8_linear_triton"] = mod
        self.addCleanup(lambda: [sys.modules.pop(k, None) if v is None
                                 else sys.modules.__setitem__(k, v)
                                 for k, v in saved.items()])
        self.triton_stub = mod
        return mod

    def _install_quant_ops(self):
        """Stub the W8A8 quantize-at-load ops — the fall-through targets."""
        p = self.patch
        # The stub quantisers echo the REAL weight shape, so the W8A8 routes'
        # own `_shape_eligible` gates stay live — a fixed wide shape here
        # would let a narrow module wrap and mask a fall-through bug.
        p._ops.tnd_ops = lambda: types.SimpleNamespace(
            int8_quantize_rows=lambda w: (
                types.SimpleNamespace(shape=tuple(w.shape)), "scale"),
            fp8_quantize_rows=lambda w: (
                types.SimpleNamespace(shape=tuple(w.shape)), "scale"),
            int8_w8a8_linear=lambda *a, **k: "INT8-OUT",
        )
        p._ops.select_fp8_gemm = lambda: (lambda *a, **k: "FP8-OUT", "sm90")

    # ---- module factories --------------------------------------------------

    def _T(self, shape, dtype):
        t = self.torch.Tensor()
        t.shape = shape
        t.dtype = dtype
        t.is_cuda = True
        t.data = t
        t.dim = lambda: len(shape)
        return t

    def _linear(self):
        nn_module = sys.modules["torch.nn"].Module

        class Inner:
            def apply(self, layer, x, bias=None):
                return ("stock", bias)

        class FakeLinear(nn_module):
            def __init__(self):
                self.quant_method = Inner()

        return FakeLinear()

    def _bf16(self, shape=(4096, 8192)):
        mod = self._linear()
        mod.weight = self._T(shape, "bfloat16")
        return mod

    def _blockfp8_checkpoint(self, shape=(4096, 8192)):
        """A checkpoint that ARRIVED quantised: e4m3 payload + fp32 grid."""
        mod = self._linear()
        mod.weight = self._T(shape, "float8_e4m3fn")
        mod.weight_scale_inv = self._T(
            (shape[0] // 128, shape[1] // 128), "float32")
        return mod

    def _wrap(self, mod, mode="fp8", role="gate_up_proj"):
        self.assertTrue(
            self.patch._wrap_linear(mod, role, mode),
            "the wedge must install before its routing can be exercised")
        return mod

    def _call(self, mod, m):
        return mod.quant_method.apply(mod, _Act(m), None)

    def _counters(self):
        return self.patch.route_counters()


# ---------------------------------------------------------------------------
# 2. The route: quantise once, release, no stock path.
# ---------------------------------------------------------------------------

class QuantiseAtLoadRouteTest(_QuantAtLoadHarness):
    def test_bf16_weight_routes_through_the_w8a16_kernel_at_decode_m(self):
        mod = self._wrap(self._bf16())
        self.assertEqual(self._call(mod, 32), "BLOCKFP8-OUT")
        self.assertEqual(self._counters()["quant"], 1)
        self.assertEqual(self._counters()["stock"], 0)

    def test_quantisation_happens_once_at_wrap_time(self):
        """The whole point of quantise-AT-LOAD: no per-call quantisation.
        Three calls, one quantiser invocation — made at wrap, before any."""
        mod = self._bf16()
        self.assertEqual(len(self.quantise_calls), 0)
        self._wrap(mod)
        self.assertEqual(len(self.quantise_calls), 1,
                         "the quantiser must run exactly once, at wrap time")
        for m in (1, 32, 1024):
            self._call(mod, m)
        self.assertEqual(len(self.quantise_calls), 1)

    def test_the_kernel_serves_the_quantised_payload_not_the_source(self):
        mod = self._wrap(self._bf16())
        self._call(mod, 32)
        self.assertEqual(len(self.served_weights), 1)
        self.assertEqual(self.served_weights[0].dtype, "float8_e4m3fn")
        self.assertIsNot(self.served_weights[0], self.quantise_calls[0])

    def test_the_source_weight_is_released_through_the_phase0a_machinery(self):
        mod = self._wrap(self._bf16())
        self.assertIsNone(
            mod.weight,
            "the bf16 source survived quantisation: both copies stay "
            "resident, the module costs 24 bits/element and the KV pool "
            "pays the difference — the exact D-076 shape")
        self.assertTrue(getattr(mod, "_tnd_weight_released", False))
        self.assertEqual(self._counters()["weight_released"], 1)

    def test_the_quantised_operands_survive_the_release(self):
        mod = self._wrap(self._bf16())
        self.assertIsNotNone(getattr(mod, "_tnd_w_blockfp8", None))
        self.assertIsNotNone(getattr(mod, "_tnd_w_scale_inv", None))

    def test_a_released_module_has_no_stock_path(self):
        """`inner.apply` reads `layer.weight`, which is gone. A throwing
        kernel must raise, not 'fall back' into an AttributeError later."""
        def boom(*a, **k):
            raise RuntimeError("kernel rejected")

        self.triton_stub.blockfp8_linear = boom
        mod = self._wrap(self._bf16())
        with self.assertRaises(RuntimeError) as ctx:
            self._call(mod, 32)
        self.assertIn("kernel rejected", str(ctx.exception))
        self.assertEqual(
            self._counters()["stock"], 0,
            "a released module must not record a stock route: there is no "
            "stock path, and counting one would hide the failure")

    def test_an_unreadable_activation_raises_rather_than_calling_stock(self):
        """Same rule as the INT8 twin: the M-measurement failure arm used to
        bail to `inner.apply`, which on a released module reads a `None`
        weight. The honest move is to let the original error out."""
        class Unreadable:
            shape = ()

            def numel(self):
                return 1

        mod = self._wrap(self._bf16())
        self.assertTrue(getattr(mod, "_tnd_weight_released", False))
        with self.assertRaises((IndexError, ZeroDivisionError)):
            mod.quant_method.apply(mod, Unreadable(), None)

    def test_the_weight_only_m_gate_cannot_strand_a_released_module(self):
        """`TND_SGLANG_WEIGHT_ONLY_M_GATE=1` sends weight-only routes back
        under `_m_eligible`. A released module must ignore it — the gate's
        'stock' answer points at a weight that no longer exists."""
        self.patch._WEIGHT_ONLY_M_GATE = True
        mod = self._wrap(self._bf16())
        self.assertFalse(self.patch._m_eligible(32), "guard: gate is shut")
        self.assertEqual(self._call(mod, 32), "BLOCKFP8-OUT")
        self.assertEqual(self._counters()["stock"], 0)

    def test_the_marker_says_quantised_at_load(self):
        """Requirement: a benchmark log must distinguish 'served the
        checkpoint's own bytes' from 'requantised bf16'."""
        mod = self._wrap(self._bf16())
        self._call(mod, 32)
        marker = [l for l in self.log_lines
                  if "blockfp8_w8a16_linear LIVE [TND-ROUTE]" in l]
        self.assertEqual(len(marker), 1, self.log_lines)
        self.assertIn("quantised-at-load", marker[0])
        self.assertIn(_FLAG, marker[0])
        self.assertNotIn("consumed in place", marker[0])


# ---------------------------------------------------------------------------
# 3. The checkpoint-arrived path is UNCHANGED.
# ---------------------------------------------------------------------------

class CheckpointArrivalIsUntouchedTest(_QuantAtLoadHarness):
    """A checkpoint that shipped quantised keeps its own scales — even with
    the flag ON, because the bundle routes are checked first."""

    def test_a_block_quantised_arrival_is_not_requantised(self):
        mod = self._wrap(self._blockfp8_checkpoint())
        self.assertEqual(
            len(self.quantise_calls), 0,
            "the wedge re-quantised a checkpoint that shipped its own "
            "scales: dequant+requant is strictly more error and more work "
            "than serving what arrived")
        self._call(mod, 32)
        self.assertIs(
            self.served_weights[0], mod.weight,
            "the kernel must serve the checkpoint's own payload tensor")

    def test_the_wrapper_itself_refuses_a_non_bf16_weight(self):
        """Defence in depth behind the dispatch order: even called DIRECTLY,
        the quantise-at-load wrapper refuses an already-quantised dtype —
        the dispatch order is the first line, not the only one."""
        mod = self._blockfp8_checkpoint()
        self.assertFalse(self.patch._wrap_linear_blockfp8_from_bf16(mod))
        self.assertEqual(len(self.quantise_calls), 0)
        none_mod = self._linear()  # no weight at all
        self.assertFalse(self.patch._wrap_linear_blockfp8_from_bf16(none_mod))

    def test_a_checkpoint_module_is_never_released(self):
        mod = self._wrap(self._blockfp8_checkpoint())
        self.assertIsNotNone(mod.weight,
                             "releasing here would free the payload itself")
        self.assertFalse(getattr(mod, "_tnd_weight_released", False))
        self.assertEqual(self._counters()["weight_released"], 0)

    def test_a_checkpoint_module_keeps_its_stock_fallback(self):
        """Pre-existing behaviour: unreleased weight-only wraps degrade to
        stock on a kernel failure. The `origin` refactor must not move it."""
        def boom(*a, **k):
            raise RuntimeError("kernel rejected")

        self.triton_stub.blockfp8_linear = boom
        mod = self._wrap(self._blockfp8_checkpoint())
        self.assertEqual(self._call(mod, 32), ("stock", None))
        self.assertEqual(self._counters()["stock"], 1)
        self.assertEqual(self._counters()["quant"], 0)

    def test_the_checkpoint_marker_wording_is_unchanged(self):
        mod = self._wrap(self._blockfp8_checkpoint())
        self._call(mod, 32)
        marker = [l for l in self.log_lines
                  if "blockfp8_w8a16_linear LIVE [TND-ROUTE]" in l]
        self.assertEqual(len(marker), 1, self.log_lines)
        self.assertIn("checkpoint-quantized weights consumed in place",
                      marker[0])
        self.assertNotIn("quantised-at-load", marker[0])


# ---------------------------------------------------------------------------
# 4. Mode and placement discipline.
# ---------------------------------------------------------------------------

class ModeAndPlacementDisciplineTest(_QuantAtLoadHarness):
    def test_int8_mode_never_takes_the_e4m3_route(self):
        """The sm_89 lesson from `_wrap_linear`'s docstring: an arm whose
        resolved mode (and published name) says INT8 must not quietly serve
        an e4m3 kernel. The flag defers to the mode."""
        mod = self._wrap(self._bf16(), mode="int8")
        self.assertEqual(len(self.quantise_calls), 0)
        self.assertIsNone(getattr(mod, "_tnd_w_blockfp8", None))
        self.assertEqual(self._call(mod, 32), "INT8-OUT")  # released -> routes

    def test_a_placement_stock_role_stays_stock(self):
        """On sm_90 the table puts down_proj on stock (measured 0.72-1.02x
        for W8A8). The flag must not resurrect it under a different kernel
        without a measurement."""
        mod = self._bf16()
        self.assertFalse(self.patch._wrap_linear(mod, "down_proj", "fp8"))
        self.assertEqual(len(self.quantise_calls), 0)
        self.assertFalse(getattr(mod, "_tnd_is_patched", False))
        self.assertEqual(self._counters()["placement_stock"], 1)

    def test_dispatch_order_checkpoint_bundles_first_mode_wrappers_last(self):
        """The route sits AFTER both checkpoint-bundle checks (an arrival
        keeps its own scales) and BEFORE the W8A8 mode wrappers (that is
        what it displaces, opt-in)."""
        src = open(_PATCH_SRC, encoding="utf-8").read()
        body = src.split("def _wrap_linear(", 1)[1]
        body = body.split("def _wrap_linear_blockfp8", 1)[0]
        i_block = body.index("_blockfp8_bundle(mod)")
        i_nv = body.index("_nvfp4_bundle(mod)")
        i_new = body.index("_BLOCKFP8_FROM_BF16")
        i_w8a8 = body.index("return _wrap_linear_fp8")
        self.assertLess(i_block, i_new,
                        "quantise-at-load must not shadow a checkpoint bundle")
        self.assertLess(i_nv, i_new,
                        "quantise-at-load must not shadow an NVFP4 bundle")
        self.assertLess(i_new, i_w8a8,
                        "quantise-at-load must be decided before the mode "
                        "wrappers, or the flag could never fire")


# ---------------------------------------------------------------------------
# 5. Refusals fall through to the flag-off route.
# ---------------------------------------------------------------------------

class RouteRefusalsFallThroughTest(_QuantAtLoadHarness):
    def test_a_narrow_gemm_is_not_quantised(self):
        """`_shape_eligible` is checked BEFORE the quantiser spends bytes."""
        mod = self._bf16(shape=(256, 512))
        self.assertFalse(self.patch._wrap_linear(mod, "gate_up_proj", "fp8"))
        self.assertEqual(len(self.quantise_calls), 0)
        self.assertFalse(getattr(mod, "_tnd_is_patched", False))

    def test_a_misaligned_weight_falls_through_to_w8a8(self):
        """K=8256 is wide enough (>= 8192) but 8256 % 128 = 64: the exact
        scale grid cannot hold it. The module takes the route it takes with
        the flag off, and the skip is named."""
        mod = self._bf16(shape=(4096, 8256))
        self.assertTrue(self.patch._wrap_linear(mod, "gate_up_proj", "fp8"))
        self.assertEqual(len(self.quantise_calls), 0)
        self.assertIsNotNone(getattr(mod, "_tnd_w_fp8", None),
                             "the W8A8 FP8 wrap must have taken over")
        self.assertIn("not 128-aligned",
                      "".join(self.patch._BLOCKFP8_SKIPS))

    def test_release_off_refuses_before_quantising(self):
        """`TND_SGLANG_RELEASE_WEIGHTS=0` means both copies would stay
        resident — the route stands down rather than repeat D-076."""
        self.patch._RELEASE_WEIGHTS = False
        mod = self._wrap(self._bf16())
        self.assertEqual(len(self.quantise_calls), 0,
                         "refusal must come BEFORE the quantiser runs")
        self.assertIsNotNone(getattr(mod, "_tnd_w_fp8", None))
        self.assertIsNotNone(mod.weight)
        self.assertIn("cannot be released",
                      "".join(self.patch._BLOCKFP8_SKIPS))

    def test_memory_saver_refuses_before_quantising(self):
        self.patch._memory_saver_active = lambda: True
        mod = self._wrap(self._bf16())
        self.assertEqual(len(self.quantise_calls), 0)
        self.assertIsNotNone(mod.weight,
                             "the memory saver owns the storage; releasing "
                             "under it breaks the restore an hour later")
        self.assertIsNone(getattr(mod, "_tnd_w_blockfp8", None))

    def test_a_failing_quantiser_keeps_the_w8a8_route(self):
        def boom(w):
            raise RuntimeError("quantiser rejected")

        self.triton_stub.blockfp8_quantize_weight = boom
        mod = self._wrap(self._bf16())
        self.assertIsNotNone(getattr(mod, "_tnd_w_fp8", None))
        self.assertIsNone(getattr(mod, "_tnd_w_blockfp8", None))


# ---------------------------------------------------------------------------
# 6. Flag off (the default) is today's behaviour.
# ---------------------------------------------------------------------------

class FlagOffIsTodaysBehaviourTest(_QuantAtLoadHarness):
    """FLAG_ENV is None (unset), and the module global is pinned False —
    the deployment default. Nothing may move."""

    def setUp(self):
        super().setUp()
        self.patch._BLOCKFP8_FROM_BF16 = False

    def test_the_flag_defaults_off_at_import(self):
        self.assertFalse(
            self.FLAG_AT_IMPORT,
            "TND_SGLANG_BLOCKFP8_FROM_BF16 must default OFF: the A100 W8A16 "
            "NO-GO stands and no Blackwell reading exists, so no armed arm "
            "may change silently")

    def test_bf16_under_fp8_mode_takes_the_w8a8_route(self):
        mod = self._wrap(self._bf16())
        self.assertEqual(len(self.quantise_calls), 0)
        self.assertIsNone(getattr(mod, "_tnd_w_blockfp8", None))
        self.assertIsNotNone(getattr(mod, "_tnd_w_fp8", None))
        self.assertEqual(self._call(mod, 1024), "FP8-OUT")

    def test_bf16_under_int8_mode_takes_the_int8_route(self):
        mod = self._wrap(self._bf16(), mode="int8")
        self.assertEqual(len(self.quantise_calls), 0)
        self.assertEqual(self._call(mod, 1024), "INT8-OUT")

    def test_checkpoint_arrivals_still_serve_in_place(self):
        mod = self._wrap(self._blockfp8_checkpoint())
        self.assertEqual(len(self.quantise_calls), 0)
        self.assertEqual(self._call(mod, 32), "BLOCKFP8-OUT")
        self.assertIsNotNone(mod.weight)


class FlagEnvWiringTest(_QuantAtLoadHarness):
    """`TND_SGLANG_BLOCKFP8_FROM_BF16=1` is read at import, so this class
    installs it BEFORE the package is imported. A test that only set the
    module global would pass against a misspelled `os.environ` key."""

    FLAG_ENV = "1"

    def test_the_environment_variable_reaches_the_flag(self):
        self.assertTrue(
            self.FLAG_AT_IMPORT,
            f"{_FLAG}=1 did not reach `_BLOCKFP8_FROM_BF16`; the opt-in "
            "would be a no-op and the A/B would compare an arm to itself")

    def test_and_the_route_actually_fires_under_it(self):
        mod = self._wrap(self._bf16())
        self.assertEqual(len(self.quantise_calls), 1)
        self.assertEqual(self._call(mod, 32), "BLOCKFP8-OUT")


if __name__ == "__main__":
    unittest.main()
