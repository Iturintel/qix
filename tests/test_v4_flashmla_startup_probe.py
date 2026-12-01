"""The FlashMLA start-up probe, on a CPU with the op and CUDA mocked.

`kernels/v4_flashmla_prefill.probe` runs FlashMLA's sparse prefill and the Triton
kernel it replaces (`sparse_attn_2src`) once per process, device and head count,
and keeps Triton unless FlashMLA launches, matches and is faster. Pinned here:

  * Triton when the op is absent, when the launch raises, when the output differs,
    when the output is not finite, and when FlashMLA is slower;
  * FlashMLA only when all three checks pass;
  * one measurement per device (and head count), cached; another device probes again;
  * inside a CUDA-graph capture an unprobed device keeps Triton and caches nothing;
  * the logged line carries the reason, both timings and the max error.

The real kernels on a B200 are.
"""
from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from tnd.kernels import v4_flashmla_prefill as fm  # noqa: E402

LOGGER = "tnd.kernels.v4_flashmla_prefill"


def _cuda_query(index=0, heads=64):
    """A stand-in for a bf16 ``[T, heads, 512]`` CUDA query: `decide` reads only
    its metadata."""
    q = mock.MagicMock()
    q.is_cuda = True
    q.device = torch.device("cuda", index)
    q.dtype = torch.bfloat16
    q.dim.return_value = 3
    q.shape = (4, heads, 512)
    return q


class _Rig:
    """Mocks the op, the device and the two kernels. ``fm_out`` / ``fm_raise`` set
    FlashMLA's result; ``fm_ms`` / ``tri_ms`` the timings."""

    def __init__(self, test, *, op=True, fm_out=None, fm_raise=None, fm_ms=1.0, tri_ms=3.0):
        torch.manual_seed(0)
        self.ref = torch.randn(8, 4, 16)
        self.fm_out = self.ref.clone() if fm_out is None else fm_out(self.ref)
        self.fm_raise = fm_raise
        self.ms = {"fm": fm_ms, "tri": tri_ms}
        self.measured = []
        test.addCleanup(fm.reset)
        fm.reset()
        env = {k: v for k, v in os.environ.items() if k != fm.ENV_FLAG}
        for cm in (
                mock.patch.dict(os.environ, env, clear=True),
                mock.patch.object(fm, "_op_registered", return_value=op),
                mock.patch.object(torch.cuda, "get_device_capability", return_value=(10, 0)),
                mock.patch.object(fm, "_capturing", return_value=False),
                mock.patch.object(fm, "_probe_inputs", side_effect=self._inputs),
                mock.patch.object(fm, "_run_flashmla", side_effect=self._flashmla),
                mock.patch.object(fm, "_run_triton", side_effect=lambda x: self.ref),
                mock.patch.object(fm, "_sync", return_value=None),
                mock.patch.object(fm, "_device_scope", side_effect=self._scope),
                mock.patch.object(fm, "_time_ms", side_effect=self._time)):
            cm.start()
            test.addCleanup(cm.stop)

    def _scope(self, idx):
        import contextlib
        self.scoped = getattr(self, "scoped", []) + [idx]
        return contextlib.nullcontext()

    def _inputs(self, device, heads):
        self.measured.append((device, heads))
        return {"tag": "fm"}

    def _flashmla(self, x):
        if self.fm_raise is not None:
            raise self.fm_raise
        return self.fm_out

    def _time(self, run):
        # tell the two kernels apart by what the run returns
        return self.ms["fm"] if run() is self.fm_out else self.ms["tri"]


class ProbeChoiceTest(unittest.TestCase):

    def test_triton_when_the_op_is_absent(self):
        rig = _Rig(self, op=False)
        on, why = fm.decide(_cuda_query())
        self.assertFalse(on)
        self.assertIn("is not registered", why)
        self.assertEqual([], rig.measured, "no op: nothing to probe")

    def test_triton_when_the_launch_raises(self):
        _Rig(self, fm_raise=RuntimeError("no kernel image is available"))
        on, why = fm.decide(_cuda_query())
        self.assertFalse(on)
        self.assertIn("did not launch", why)
        self.assertIn("no kernel image", why)

    def test_triton_when_the_output_differs(self):
        _Rig(self, fm_out=lambda r: r + 0.5 * r.abs().mean())
        on, why = fm.decide(_cuda_query())
        self.assertFalse(on)
        self.assertIn("differs from the Triton kernel", why)

    def test_triton_when_the_output_is_not_finite(self):
        def nan(r):
            o = r.clone()
            o[0, 0, 0] = float("nan")
            return o
        _Rig(self, fm_out=nan)
        on, why = fm.decide(_cuda_query())
        self.assertFalse(on)
        self.assertIn("non-finite", why)

    def test_triton_when_flashmla_is_slower(self):
        _Rig(self, fm_ms=4.0, tri_ms=3.0)
        on, why = fm.decide(_cuda_query())
        self.assertFalse(on)
        self.assertIn("not faster", why)

    def test_triton_when_flashmla_ties(self):
        _Rig(self, fm_ms=3.0, tri_ms=3.0)
        self.assertFalse(fm.decide(_cuda_query())[0])

    def test_flashmla_only_when_it_launches_matches_and_is_faster(self):
        # a difference inside the tolerance (bf16 rounding) still passes
        _Rig(self, fm_out=lambda r: r * (1 + 1e-3), fm_ms=1.0, tri_ms=3.0)
        on, why = fm.decide(_cuda_query())
        self.assertTrue(on, why)
        self.assertIn("faster than the Triton kernel (3.00x)", why)

    def test_a_failed_measurement_keeps_triton(self):
        rig = _Rig(self)
        with mock.patch.object(fm, "_probe_inputs", side_effect=torch.cuda.OutOfMemoryError("oom")):
            on, why = fm.decide(_cuda_query())
        self.assertFalse(on)
        self.assertIn("start-up probe failed", why)
        self.assertEqual([], rig.measured)


class ProbeCacheTest(unittest.TestCase):

    def test_measured_once_per_device_and_head_count(self):
        rig = _Rig(self)
        for _ in range(4):
            self.assertTrue(fm.decide(_cuda_query(0))[0])
        self.assertEqual(1, len(rig.measured))
        fm.decide(_cuda_query(1))
        self.assertEqual(2, len(rig.measured), "another device probes again")
        self.assertEqual(torch.device("cuda", 1), rig.measured[-1][0])
        fm.decide(_cuda_query(0, heads=32))
        self.assertEqual(3, len(rig.measured), "a tensor-parallel head count probes again")
        self.assertEqual(32, rig.measured[-1][1])
        fm.decide(_cuda_query(1))
        self.assertEqual(3, len(rig.measured))
        self.assertEqual([0, 1, 0], rig.scoped, "each probe runs with its device current")

    def test_a_capture_on_an_unprobed_device_keeps_triton_and_caches_nothing(self):
        rig = _Rig(self)
        with mock.patch.object(fm, "_capturing", return_value=True):
            on, why = fm.decide(_cuda_query())
        self.assertFalse(on)
        self.assertIn("has not run", why)
        self.assertEqual([], rig.measured)
        self.assertTrue(fm.decide(_cuda_query())[0], "the next eager call probes")
        with mock.patch.object(fm, "_capturing", return_value=True):
            self.assertTrue(fm.decide(_cuda_query())[0], "a probed device keeps its choice")
        self.assertEqual(1, len(rig.measured))

    def test_the_line_names_the_choice_timings_and_error(self):
        _Rig(self, fm_out=lambda r: r * (1 + 1e-3), fm_ms=1.0, tri_ms=3.0)
        with self.assertLogs(LOGGER, level="INFO") as logs:
            for _ in range(3):
                fm.enabled(_cuda_query())
        self.assertEqual(1, len(logs.records), [r.getMessage() for r in logs.records])
        msg = logs.records[0].getMessage()
        self.assertTrue(msg.startswith("V4 FlashMLA sparse prefill: on ("), msg)
        self.assertRegex(msg, r"flashmla 1\.000 ms, triton 3\.000 ms, max err [0-9.e-]+\)$")

    def test_the_off_line_still_carries_the_numbers(self):
        _Rig(self, fm_ms=4.0, tri_ms=3.0)
        with self.assertLogs(LOGGER, level="INFO") as logs:
            self.assertFalse(fm.enabled(_cuda_query()))
        msg = logs.records[0].getMessage()
        self.assertTrue(msg.startswith("V4 FlashMLA sparse prefill: off ("), msg)
        self.assertIn("flashmla 4.000 ms, triton 3.000 ms, max err 0)", msg)


class RunnerHookTest(unittest.TestCase):
    """`V4ForCausalLM._calibrate_flashmla_prefill`, called on a stand-in model."""

    @staticmethod
    def _model(sink):
        attn = mock.MagicMock(n_heads=64, head_dim=512, attn_sink=sink)
        block = mock.MagicMock(attn=attn)
        return mock.MagicMock(stack=mock.MagicMock(blocks=[block]))

    def _hook(self):
        from tnd.models.deepseek_v4_runner import V4ForCausalLM
        return V4ForCausalLM._calibrate_flashmla_prefill

    def test_no_cuda_sink_decides_nothing(self):
        with mock.patch.object(fm, "enabled") as en:
            self._hook()(self._model(torch.zeros(64)))
        en.assert_not_called()

    def test_a_raising_probe_warns_and_does_not_stop_the_start(self):
        sink = mock.MagicMock(is_cuda=True, device=torch.device("cpu"))
        with mock.patch.object(fm, "enabled", side_effect=RuntimeError("boom")), \
                self.assertLogs("tnd.models.deepseek_v4_runner", level="WARNING") as logs:
            self._hook()(self._model(sink))
        self.assertIn("start-up decision failed (RuntimeError: boom)", logs.output[0])


class PickTest(unittest.TestCase):
    """The pure rule, at its edges."""

    def test_rule(self):
        self.assertFalse(fm.pick(False, True, 0.0, 1.0, 2.0, "boom")[0])
        self.assertFalse(fm.pick(True, False, 0.0, 1.0, 2.0)[0])
        self.assertFalse(fm.pick(True, True, fm.PROBE_MAX_REL_ERR * 1.01, 1.0, 2.0)[0])
        self.assertFalse(fm.pick(True, True, float("nan"), 1.0, 2.0)[0])
        self.assertFalse(fm.pick(True, True, 0.0, 2.0, 2.0)[0])
        self.assertTrue(fm.pick(True, True, fm.PROBE_MAX_REL_ERR, 1.0, 2.0)[0])


if __name__ == "__main__":
    unittest.main()
