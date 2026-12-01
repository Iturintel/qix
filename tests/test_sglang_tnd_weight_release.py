"""Releasing the source weight in the SGLang wedge (Phase 0a).

D-071 / PR #562 freed the bf16/fp16 original after quantisation in the vLLM and
TRT-LLM wedges. It missed `sglang-tnd`, and D-076 measured what that cost: the
accel arm served with a **36% smaller KV cache than its own control** (238,506
vs 374,501 tokens) and could not load Qwen2.5-14B on a 40 GB card at all.

The omission was documented rather than accidental -- `_wrap_linear_fp8`'s
docstring listed weight release as "tied to vLLM's loader lifecycle and has no
seam in sglang's". That premise was wrong: `apply_patch` runs AFTER
`load_model_with_memory_saver` returns, so the model is fully loaded.

Three properties are load-bearing and each has a test that fails when it breaks:

  1. a quantised module's `weight` is gone and `_tnd_weight_released` is set;
  2. a released module has NO stock path -- neither the small-M bail-out nor
     the kernel-error fallback may call `inner.apply`, which reads
     `layer.weight`;
  3. release is skipped, by name, when sglang's memory saver owns the storage.

Runs without SGLang, torch or a GPU: it reuses the stub harness that
`test_sglang_tnd_abi` already installs.
"""

from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_sglang_tnd_abi import _StubbedPackageTest  # noqa: E402


class _ReleaseHarness(_StubbedPackageTest):
    """Drive the real `_wrap_linear_int8` / `_wrap_linear_fp8` under stubs."""

    CAPABILITY = (8, 9)
    _ABSENT = object()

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
        self._saved = (p._m_eligible, p._shape_eligible, p._RELEASE_WEIGHTS,
                       p._memory_saver_active)
        # Shape/M eligibility is not the subject here.
        p._shape_eligible = lambda n, k: True
        # Deliberately CLOSED: a released module must route through the kernel
        # even though the small-M gate says it should not. That inversion is
        # the point of the change, so the gate has to say "no" for the test to
        # mean anything.
        p._m_eligible = lambda m: False
        p._memory_saver_active = lambda: False
        p._RELEASE_WEIGHTS = True
        self._reset()

    def tearDown(self):
        p = self.patch
        for name, value in self._saved_ops.items():
            if value is self._ABSENT:
                # A test that never installed this op leaves nothing to remove.
                if hasattr(p._ops, name):
                    delattr(p._ops, name)
            else:
                setattr(p._ops, name, value)
        (p._m_eligible, p._shape_eligible, p._RELEASE_WEIGHTS,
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
        p._WEIGHT_RELEASED = 0
        p._RELEASE_REFUSED = 0
        p._RELEASE_REFUSED_LOGGED = False

    def _fake_linear(self):
        nn_module = sys.modules["torch.nn"].Module

        class Inner:
            def apply(self, layer, x, bias=None):
                return ("stock", bias)

        class FakeLinear(nn_module):
            def __init__(self):
                self.weight = types.SimpleNamespace(data=object())
                self.quant_method = Inner()

        return FakeLinear()

    def _wrap_int8(self, gemm=None):
        p = self.patch
        p._ops.tnd_ops = lambda: types.SimpleNamespace(
            int8_quantize_rows=lambda w: (
                types.SimpleNamespace(shape=(4096, 8192)), "scale"),
            int8_w8a8_linear=(gemm or (lambda *a, **k: "QUANT")),
        )
        mod = self._fake_linear()
        self.assertTrue(p._wrap_linear_int8(mod))
        return mod

    def _wrap_fp8(self, gemm=None):
        p = self.patch
        p._ops.tnd_ops = lambda: types.SimpleNamespace(
            fp8_quantize_rows=lambda w: (
                types.SimpleNamespace(shape=(4096, 8192)), "scale"),
        )
        p._ops.select_fp8_gemm = lambda: (gemm or (lambda *a, **k: "QUANT"), "sm89")
        mod = self._fake_linear()
        self.assertTrue(p._wrap_linear_fp8(mod))
        return mod


class _Activation:
    """Minimal stand-in for the activation tensor: only `numel`/`shape` used."""

    shape = (32, 8192)

    def numel(self):
        return 32 * 8192


class WeightIsActuallyFreedTest(_ReleaseHarness):
    """Property 1 -- the duplicate copy is gone."""

    def test_int8_wrap_releases_the_source_weight(self):
        mod = self._wrap_int8()
        self.assertIsNone(
            mod.weight,
            "the bf16/fp16 source survived INT8 quantisation: both copies stay "
            "resident and SGLang's KV pool is short by their difference (D-076: "
            "238,506 vs 374,501 tokens)",
        )
        self.assertTrue(getattr(mod, "_tnd_weight_released", False))
        self.assertEqual(self.patch.route_counters()["weight_released"], 1)

    def test_fp8_wrap_releases_the_source_weight(self):
        mod = self._wrap_fp8()
        self.assertIsNone(mod.weight)
        self.assertTrue(getattr(mod, "_tnd_weight_released", False))
        self.assertEqual(self.patch.route_counters()["weight_released"], 1)

    def test_the_quantised_operands_survive_the_release(self):
        """Releasing the WRONG tensor would be silent until the first call."""
        mod = self._wrap_int8()
        self.assertIsNotNone(getattr(mod, "_tnd_w_s8", None))
        self.assertIsNotNone(getattr(mod, "_tnd_w_scale", None))

    def test_flag_off_keeps_the_weight_and_the_m_gate(self):
        """`TND_SGLANG_RELEASE_WEIGHTS=0` is the control arm for the A/B.

        It must restore BOTH halves of the old behaviour, not just the weight:
        release and unconditional small-M routing are one change.
        """
        self.patch._RELEASE_WEIGHTS = False
        mod = self._wrap_int8()
        self.assertIsNotNone(mod.weight)
        self.assertFalse(getattr(mod, "_tnd_weight_released", False))
        # _m_eligible is pinned False, so the old behaviour is a stock call.
        self.assertEqual(mod.quant_method.apply(mod, _Activation(), None),
                         ("stock", None))
        self.assertEqual(self.patch.route_counters()["stock"], 1)


class NoStockPathAfterReleaseTest(_ReleaseHarness):
    """Property 2 -- `inner.apply` reads `layer.weight`, so it is not a path."""

    def test_small_m_still_routes_through_the_kernel_after_release(self):
        """The M gate is pinned CLOSED; release must override it.

        This is the behavioural inversion the change exists for. Without it a
        released module would call `inner.apply` on a `None` weight, i.e. crash
        on the first decode step rather than the first prefill.
        """
        mod = self._wrap_int8()
        self.assertFalse(self.patch._m_eligible(32), "guard: gate must be shut")
        self.assertEqual(mod.quant_method.apply(mod, _Activation(), None), "QUANT")
        self.assertEqual(self.patch.route_counters()["quant"], 1)
        self.assertEqual(self.patch.route_counters()["stock"], 0)

    def test_a_throwing_kernel_raises_instead_of_falling_back(self):
        def boom(*a, **k):
            raise RuntimeError("kernel rejected")

        mod = self._wrap_int8(gemm=boom)
        with self.assertRaises(RuntimeError) as ctx:
            mod.quant_method.apply(mod, _Activation(), None)
        self.assertIn("kernel rejected", str(ctx.exception))
        self.assertEqual(
            self.patch.route_counters()["stock"], 0,
            "a released module must not record a stock route: there is no "
            "stock path, and counting one would hide the failure",
        )

    def test_fp8_throwing_kernel_raises_instead_of_falling_back(self):
        def boom(*a, **k):
            raise RuntimeError("fp8 kernel rejected")

        mod = self._wrap_fp8(gemm=boom)
        with self.assertRaises(RuntimeError):
            mod.quant_method.apply(mod, _Activation(), None)
        self.assertEqual(self.patch.route_counters()["stock"], 0)

    def test_an_unreadable_activation_raises_rather_than_calling_stock(self):
        """The `except (AttributeError, IndexError, ZeroDivisionError)` arm.

        It used to bail to `inner.apply`. On a released module that reaches a
        `None` weight, so the honest move is to let the original error out.
        """
        class Unreadable:
            shape = ()

            def numel(self):
                return 1

        mod = self._wrap_int8()
        with self.assertRaises((IndexError, ZeroDivisionError)):
            mod.quant_method.apply(mod, Unreadable(), None)


class MemorySaverRefusalTest(_ReleaseHarness):
    """Property 3 -- refuse by name when something else owns the storage."""

    def test_release_is_skipped_when_the_memory_saver_is_active(self):
        self.patch._memory_saver_active = lambda: True
        mod = self._wrap_int8()
        self.assertIsNotNone(
            mod.weight,
            "released the weight under sglang's memory saver, which PAUSES and "
            "later RESTORES weight storage -- the restore would fail an hour "
            "into a run, far from this line",
        )
        self.assertFalse(getattr(mod, "_tnd_weight_released", False))
        counters = self.patch.route_counters()
        self.assertEqual(counters["weight_released"], 0)
        self.assertEqual(counters["release_refused"], 1)

    def test_the_refusal_keeps_the_stock_path_usable(self):
        """A refusal must be a full revert to the old behaviour, not a hybrid.

        Skipping the release while still bypassing the M gate would leave the
        module quantised at every M with no measurement saying so.
        """
        self.patch._memory_saver_active = lambda: True
        mod = self._wrap_int8()
        self.assertEqual(mod.quant_method.apply(mod, _Activation(), None),
                         ("stock", None))
        self.assertEqual(self.patch.route_counters()["stock"], 1)

    def test_absent_memory_saver_module_means_not_active(self):
        """The import is a probe, not a dependency.

        `torch_memory_saver` is not installed in this environment, so the real
        `_memory_saver_active` must return False rather than raising -- if it
        raised, `_release_source_weight` would propagate and every wrap would
        die at load.
        """
        real_probe = self._saved[3]
        self.assertFalse(real_probe())


class CountersTest(_ReleaseHarness):
    """The only in-band evidence that an arm is not double-resident."""

    def test_route_counters_reports_release_state(self):
        for _ in range(3):
            self._wrap_int8()
        counters = self.patch.route_counters()
        self.assertEqual(counters["weight_released"], 3)
        self.assertEqual(counters["release_refused"], 0)
        # The pre-existing keys must survive: bench-merge-counters.py and
        # stored result JSON read them.
        for key in ("quant", "stock", "tp_refused", "placement_stock"):
            self.assertIn(key, counters)


if __name__ == "__main__":
    unittest.main()
