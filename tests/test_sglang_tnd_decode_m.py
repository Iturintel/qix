"""The M gate is an ACTIVATION-quant rule; weight-only routes must not obey it.

`patch.py` has four dense routes and until now all four consulted the same
`_m_eligible(m) -> m >= 512` gate. In decode M is the running batch size
(32-256), so on every decode call every route fell back to stock sglang.

The gate's stated reason -- "quantized W8A8 only beats fp16 when COMPUTE-bound"
-- is right for activation quantisation and backwards for weight-only:

  * `_wrap_linear_int8` / `_wrap_linear_fp8` (W8A8) quantize the activation and
    dequantize the accumulator on every call. That per-call cost needs a
    compute-bound M to hide, so the gate STAYS.
  * `_wrap_linear_blockfp8` (W8A16) / `_wrap_linear_nvfp4` (W4A16) quantize
    nothing per call; `x` stays bf16/fp16 and the kernel simply reads half or a
    quarter of the weight bytes. Small M is memory-bandwidth-bound, which is
    exactly where fewer weight bytes helps, so the gate GOES.

Four properties, one class each:

  1. a weight-only route runs the TND kernel at M=32, and still honours the
     SHAPE gate, which is about the GEMM's dimensions rather than about M;
  2. an activation-quant route still falls back to stock at M=32;
  3. the released-weight bypass (457d403d) still works and is a SEPARATE
     mechanism from the weight-only policy -- neither implies the other;
  4. `TND_SGLANG_WEIGHT_ONLY_M_GATE=1` restores the old behaviour on every
     route, so the A/B control arm is one environment variable.

The change these pin is ARITHMETIC, not a measurement: the Triton
`blockfp8_linear` / `nvfp4_linear` kernels have never been benchmarked at
decode-shaped M against sglang's stock GEMM. These tests assert the ROUTING, not
that the routing is faster (weight-only decode-M review, 2026-08-24).

Runs without SGLang, torch or a GPU: it reuses the stub harness that
`test_sglang_tnd_abi` installs, and really executes `_wrap_linear`.
"""

from __future__ import annotations

import os
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_sglang_tnd_abi import _StubbedPackageTest  # noqa: E402

_HATCH = "TND_SGLANG_WEIGHT_ONLY_M_GATE"


class _Act:
    """Minimal stand-in for the activation tensor: `_apply` reads only these."""

    def __init__(self, m: int, k: int = 8192):
        self.shape = (m, k)
        self._numel = m * k

    def numel(self):
        return self._numel


class _DecodeMHarness(_StubbedPackageTest):
    """Really drive `_wrap_linear` down all four dense routes, under stubs.

    Nothing here stubs `_m_eligible` or `_shape_eligible`. Both are the subject:
    a test that pinned them open would pass against a wedge that consulted the
    wrong one.
    """

    CAPABILITY = (9, 0)
    _ABSENT = object()
    # Value to install for the escape hatch BEFORE the package is imported.
    # None means "unset", which is what a normal deployment looks like.
    HATCH_ENV = None

    @classmethod
    def setUpClass(cls):
        cls._saved_hatch = os.environ.get(_HATCH)
        if cls.HATCH_ENV is None:
            os.environ.pop(_HATCH, None)
        else:
            os.environ[_HATCH] = cls.HATCH_ENV
        super().setUpClass()
        # Captured at import, before any test can monkeypatch the global. This
        # is what makes the env-var WIRING testable rather than just the flag.
        cls.GATE_AT_IMPORT = cls.patch._WEIGHT_ONLY_M_GATE

    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        if cls._saved_hatch is None:
            os.environ.pop(_HATCH, None)
        else:
            os.environ[_HATCH] = cls._saved_hatch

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
                       p._memory_saver_active)
        # Pin the thresholds so an operator's environment cannot change what
        # these tests mean.
        p._QUANT_ALWAYS = False
        p._QUANT_MIN_M = 512
        p._QUANT_MIN_DIM = 8192
        p._memory_saver_active = lambda: False
        # Default OFF: the stock path must exist for the fall-back assertions to
        # be about routing rather than about a missing weight. The released half
        # is its own class.
        p._RELEASE_WEIGHTS = False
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
         p._memory_saver_active) = self._saved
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
        """Stub `tnd.kernels.fp8_linear_triton` -- the real one needs triton."""
        mod = types.ModuleType("tnd.kernels.fp8_linear_triton")
        mod.blockfp8_linear_eligible = lambda w, s: (True, "eligible")
        mod.blockfp8_linear = lambda x, w, s, b=None: "BLOCKFP8-OUT"
        mod.nvfp4_linear_eligible = lambda w, s, g: (True, "eligible")
        mod.nvfp4_linear = lambda x, w, s, g, b=None: "NVFP4-OUT"
        saved = {k: sys.modules.get(k)
                 for k in ("tnd", "tnd.kernels", "tnd.kernels.fp8_linear_triton")}
        for name in ("tnd", "tnd.kernels"):
            sys.modules.setdefault(name, types.ModuleType(name))
        sys.modules["tnd.kernels.fp8_linear_triton"] = mod
        self.addCleanup(lambda: [sys.modules.pop(k, None) if v is None
                                 else sys.modules.__setitem__(k, v)
                                 for k, v in saved.items()])
        return mod

    def _install_quant_ops(self):
        """Stub the quantize-at-load ops the W8A8 routes call."""
        p = self.patch
        self._gemm_int8 = lambda *a, **k: "INT8-OUT"
        self._gemm_fp8 = lambda *a, **k: "FP8-OUT"
        p._ops.tnd_ops = lambda: types.SimpleNamespace(
            int8_quantize_rows=lambda w: (
                types.SimpleNamespace(shape=(4096, 8192)), "scale"),
            fp8_quantize_rows=lambda w: (
                types.SimpleNamespace(shape=(4096, 8192)), "scale"),
            int8_w8a8_linear=lambda *a, **k: self._gemm_int8(*a, **k),
        )
        p._ops.select_fp8_gemm = lambda: (
            lambda *a, **k: self._gemm_fp8(*a, **k), "sm90")

    # ---- module factories ------------------------------------------------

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

    def _blockfp8(self, shape=(4096, 8192)):
        """A checkpoint-quantized block-FP8 linear: e4m3 payload + fp32 grid."""
        mod = self._linear()
        mod.weight = self._T(shape, "float8_e4m3fn")
        mod.weight_scale_inv = self._T(
            (shape[0] // 128 or 1, shape[1] // 128 or 1), "float32")
        return mod

    def _nvfp4(self, shape=(4096, 4096)):
        """A plain-layout NVFP4 linear: packed e2m1 [N, K/2] + two scales."""
        mod = self._linear()
        mod.weight = self._T(shape, "uint8")
        mod.weight_scale = self._T((shape[0], shape[1] // 16 or 1),
                                   "float8_e4m3fn")
        s2 = self._T((1,), "float32")
        s2.numel = lambda: 1
        mod.weight_scale_2 = s2
        return mod

    def _bf16(self):
        mod = self._linear()
        mod.weight = self._T((4096, 8192), "bfloat16")
        return mod

    # ---- wraps -----------------------------------------------------------

    def _wrap(self, mod, mode):
        """Go through the real dispatcher, so route SELECTION is under test too."""
        self.assertTrue(
            self.patch._wrap_linear(mod, "gate_up_proj", mode),
            "the wedge must install before its routing can be exercised",
        )
        return mod

    def _call(self, mod, m):
        return mod.quant_method.apply(mod, _Act(m), None)

    def _counters(self):
        return self.patch.route_counters()


class WeightOnlyRunsAtDecodeMTest(_DecodeMHarness):
    """Property 1 -- W8A16 / W4A16 execute at M=32, where they should win."""

    def test_the_activation_quant_gate_is_shut_at_decode_m(self):
        """Guard against a vacuous suite.

        Every assertion below is "the weight-only route ran ANYWAY". If the
        W8A8 gate were open at M=32 they would all pass against the old code.
        """
        self.assertFalse(self.patch._m_eligible(32))
        self.assertFalse(self.GATE_AT_IMPORT,
                         "the escape hatch must default OFF")

    def test_blockfp8_runs_the_tnd_kernel_at_m_32(self):
        mod = self._wrap(self._blockfp8(), "fp8")
        self.assertEqual(
            self._call(mod, 32), "BLOCKFP8-OUT",
            "a W8A16 route fell back to stock at decode M. It quantizes no "
            "activation and reads HALF the weight bytes, so M=32 is where it "
            "has something to offer, not where it loses",
        )
        self.assertEqual(self._counters()["quant"], 1)
        self.assertEqual(self._counters()["stock"], 0)

    def test_nvfp4_runs_the_tnd_kernel_at_m_32(self):
        mod = self._wrap(self._nvfp4(), "fp8")
        self.assertEqual(self._call(mod, 32), "NVFP4-OUT")
        self.assertEqual(self._counters()["quant"], 1)
        self.assertEqual(self._counters()["stock"], 0)

    def test_weight_only_still_runs_at_prefill_m(self):
        """Nothing above M is lost -- the change adds calls, it removes none."""
        mod = self._wrap(self._blockfp8(), "fp8")
        self.assertEqual(self._call(mod, 1024), "BLOCKFP8-OUT")
        self.assertEqual(self._counters()["stock"], 0)

    def test_m_1_routes_through_the_kernel(self):
        """bs=1 decode: the extreme of the memory-bound case, not an exception."""
        mod = self._wrap(self._nvfp4(), "fp8")
        self.assertEqual(self._call(mod, 1), "NVFP4-OUT")

    def test_the_shape_gate_still_refuses_a_narrow_weight_only_gemm(self):
        """`_shape_eligible` is about the GEMM's DIMENSIONS, not about M.

        Dropping it along with the M gate would arm the wedge on narrow
        projections, which is a different claim with no evidence behind it.
        """
        narrow = self._blockfp8(shape=(256, 512))
        self.assertFalse(
            self.patch._wrap_linear(narrow, "gate_up_proj", "fp8"),
            "max(N,K)=512 is below TND_SGLANG_QUANT_MIN_DIM=8192; the width "
            "threshold must survive the M-policy split",
        )
        self.assertFalse(getattr(narrow, "_tnd_is_patched", False))

    def test_a_narrow_nvfp4_gemm_is_refused_too(self):
        narrow = self._nvfp4(shape=(256, 256))
        self.assertFalse(self.patch._wrap_linear(narrow, "gate_up_proj", "fp8"))

    def test_a_throwing_weight_only_kernel_still_falls_back_to_stock(self):
        """Running at more M values must not change what a failure does.

        These routes never release the source weight, so `inner.apply` remains
        a real path and a kernel rejection must degrade to correct output.
        """
        sys.modules["tnd.kernels.fp8_linear_triton"].blockfp8_linear = (
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("kernel rejected")))
        mod = self._wrap(self._blockfp8(), "fp8")
        self.assertEqual(self._call(mod, 32), ("stock", None))
        self.assertEqual(self._counters()["stock"], 1)
        self.assertEqual(self._counters()["quant"], 0)

    def test_weight_only_wraps_never_release_the_source_weight(self):
        """Which is what keeps the escape hatch usable on these routes.

        A released module has no stock path, so if a weight-only wrap released
        its weight, `TND_SGLANG_WEIGHT_ONLY_M_GATE=1` would strand it: the gate
        would send a decode call to `inner.apply` and find `layer.weight` gone.
        """
        self.patch._RELEASE_WEIGHTS = True
        mod = self._wrap(self._blockfp8(), "fp8")
        self.assertIsNotNone(mod.weight)
        self.assertFalse(getattr(mod, "_tnd_weight_released", False))
        self.assertEqual(self._counters()["weight_released"], 0)


class ActivationQuantStillHonoursTheGateTest(_DecodeMHarness):
    """Property 2 -- W8A8 keeps the gate. The reasoning behind it is intact."""

    def test_int8_falls_back_to_stock_at_m_32(self):
        mod = self._wrap(self._bf16(), "int8")
        self.assertEqual(
            self._call(mod, 32), ("stock", None),
            "the INT8 W8A8 route quantizes `x` on every call; at M=32 that "
            "overhead has no arithmetic to hide behind, so the gate must hold",
        )
        self.assertEqual(self._counters()["stock"], 1)
        self.assertEqual(self._counters()["quant"], 0)

    def test_fp8_falls_back_to_stock_at_m_32(self):
        mod = self._wrap(self._bf16(), "fp8")
        self.assertEqual(self._call(mod, 32), ("stock", None))
        self.assertEqual(self._counters()["stock"], 1)
        self.assertEqual(self._counters()["quant"], 0)

    def test_int8_runs_the_kernel_at_prefill_m(self):
        """The gate is a threshold, not an off switch -- M=512 must still arm."""
        mod = self._wrap(self._bf16(), "int8")
        self.assertEqual(self._call(mod, 512), "INT8-OUT")
        self.assertEqual(self._counters()["quant"], 1)

    def test_fp8_runs_the_kernel_at_prefill_m(self):
        mod = self._wrap(self._bf16(), "fp8")
        self.assertEqual(self._call(mod, 1024), "FP8-OUT")
        self.assertEqual(self._counters()["quant"], 1)

    def test_the_two_policies_disagree_at_the_same_m(self):
        """The whole change in one assertion: same M, opposite answers."""
        w8a8 = self._wrap(self._bf16(), "int8")
        w8a16 = self._wrap(self._blockfp8(), "fp8")
        self.assertEqual(self._call(w8a8, 32), ("stock", None))
        self.assertEqual(self._call(w8a16, 32), "BLOCKFP8-OUT")


class ReleasedWeightBypassIsUntouchedTest(_DecodeMHarness):
    """Property 3 -- 457d403d's bypass survives, and is a SEPARATE mechanism.

    A released module skips the M gate because it has no stock path left
    (`inner.apply` reads `layer.weight`), not because weight-only quantisation
    wins at small M. Two different reasons; conflating them would let a change
    to one silently move the other.
    """

    def setUp(self):
        super().setUp()
        self.patch._RELEASE_WEIGHTS = True

    def test_released_int8_module_routes_through_the_kernel_at_m_32(self):
        mod = self._wrap(self._bf16(), "int8")
        self.assertTrue(getattr(mod, "_tnd_weight_released", False),
                        "guard: the release must have happened")
        self.assertEqual(self._call(mod, 32), "INT8-OUT")
        self.assertEqual(self._counters()["stock"], 0)

    def test_released_fp8_module_routes_through_the_kernel_at_m_32(self):
        mod = self._wrap(self._bf16(), "fp8")
        self.assertTrue(getattr(mod, "_tnd_weight_released", False))
        self.assertEqual(self._call(mod, 32), "FP8-OUT")
        self.assertEqual(self._counters()["stock"], 0)

    def test_the_weight_only_hatch_does_not_re_gate_a_released_module(self):
        """The escape hatch must not be able to reintroduce the crash 457d403d
        removed. It names the WEIGHT-ONLY policy and touches nothing else."""
        self.patch._WEIGHT_ONLY_M_GATE = True
        mod = self._wrap(self._bf16(), "int8")
        self.assertEqual(self._call(mod, 32), "INT8-OUT")
        self.assertEqual(self._counters()["stock"], 0)

    def test_release_off_restores_the_gate_on_the_w8a8_route(self):
        """`TND_SGLANG_RELEASE_WEIGHTS=0` is still the other control arm."""
        self.patch._RELEASE_WEIGHTS = False
        mod = self._wrap(self._bf16(), "int8")
        self.assertIsNotNone(mod.weight)
        self.assertEqual(self._call(mod, 32), ("stock", None))


class EscapeHatchRestoresTheOldBehaviourTest(_DecodeMHarness):
    """Property 4 -- one environment variable is the A/B control arm.

    `TND_SGLANG_WEIGHT_ONLY_M_GATE=1` is read at import, so this class installs
    it BEFORE the package is imported. A test that only set the module global
    would pass against a misspelled `os.environ` key.
    """

    HATCH_ENV = "1"

    def test_the_environment_variable_is_wired_to_the_flag(self):
        self.assertTrue(
            self.GATE_AT_IMPORT,
            f"{_HATCH}=1 did not reach `_WEIGHT_ONLY_M_GATE`; the A/B control "
            "arm would be a no-op and the comparison would be arm-vs-arm",
        )

    def test_blockfp8_falls_back_to_stock_at_m_32(self):
        mod = self._wrap(self._blockfp8(), "fp8")
        self.assertEqual(self._call(mod, 32), ("stock", None))
        self.assertEqual(self._counters()["stock"], 1)

    def test_nvfp4_falls_back_to_stock_at_m_32(self):
        mod = self._wrap(self._nvfp4(), "fp8")
        self.assertEqual(self._call(mod, 32), ("stock", None))
        self.assertEqual(self._counters()["stock"], 1)

    def test_int8_falls_back_to_stock_at_m_32(self):
        mod = self._wrap(self._bf16(), "int8")
        self.assertEqual(self._call(mod, 32), ("stock", None))

    def test_fp8_falls_back_to_stock_at_m_32(self):
        mod = self._wrap(self._bf16(), "fp8")
        self.assertEqual(self._call(mod, 32), ("stock", None))

    def test_the_hatch_is_the_old_gate_not_an_off_switch(self):
        """With the hatch on, M=1024 must still route -- that is what "restores
        the old behaviour" means. An off switch would fail here."""
        mod = self._wrap(self._blockfp8(), "fp8")
        self.assertEqual(self._call(mod, 1024), "BLOCKFP8-OUT")
        self.assertEqual(self._counters()["quant"], 1)

    def test_the_hatch_follows_the_operator_s_threshold(self):
        """It delegates to `_m_eligible`, so `TND_SGLANG_QUANT_MIN_M` still
        applies. A second hard-coded 512 here would be a copy to keep in sync."""
        self.patch._QUANT_MIN_M = 16
        mod = self._wrap(self._blockfp8(), "fp8")
        self.assertEqual(self._call(mod, 32), "BLOCKFP8-OUT")


if __name__ == "__main__":
    unittest.main()
