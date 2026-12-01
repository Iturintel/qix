"""Per-size choice of the dense FP8 GEMM (``TND_V4_FP8_GEMM=auto``), without a Blackwell GPU.

Part of the DeepGEMM integration (P3). The timing
itself (`v4_dense_select.measure`) needs an sm_100 GPU and runs in
`tests/test_deepgemm_gpu.py`; here it is stubbed. What runs here:

1. `pick`: the fastest route per size; a tie keeps ``mx`` (today's default).
2. `choose`: M rounds up to the next measured size; above the largest, the
   largest's route; an uncalibrated shape raises.
3. `calibrate_shape`: one candidate -> that route everywhere, unmeasured; two ->
   the measured table, stored and logged.
4. `prepare`: builds the scale layout of every route the table uses, once per
   `scale` storage, and refuses inside a capture.
5. `calibrate_modules` and the runner's `_calibrate_dense` collect the distinct
   shapes of ``auto`` layers; nothing happens without one.
6. The flag parses ``auto``; an ``auto`` layer on the CPU is the twin; the joint
   `wq_a | wkv` layer is built under ``auto``.

    python3 -m pytest tests/test_v4_dense_select.py -v
"""
from __future__ import annotations

import os
import sys
import types
import unittest
import unittest.mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from tnd.kernels import v4_dense_select as sel  # noqa: E402
from tnd.kernels.v4_fp8_linear import fp8_block_linear_torch  # noqa: E402
from tnd.models.deepseek_v4_fp8_linear import Fp8BlockLinear  # noqa: E402
from test_v4_fp8_linear import _env  # noqa: E402

CUDA = torch.cuda.is_available()


class _Clean(unittest.TestCase):
    """Every test starts and ends with an empty table."""

    def setUp(self):
        self._saved = (dict(sel._TABLE), dict(sel._TIMES))
        sel._TABLE.clear()
        sel._TIMES.clear()

    def tearDown(self):
        sel._TABLE.clear()
        sel._TIMES.clear()
        sel._TABLE.update(self._saved[0])
        sel._TIMES.update(self._saved[1])


class PickChooseTest(_Clean):

    def test_pick_takes_the_fastest_per_size(self):
        times = {1: {"mx": 8.9, "deepgemm": 7.5}, 512: {"mx": 10.0, "deepgemm": 10.7},
                 4096: {"mx": 30.0, "deepgemm": 28.5}}
        self.assertEqual({1: "deepgemm", 512: "mx", 4096: "deepgemm"}, sel.pick(times))

    def test_a_route_must_beat_mx_by_the_margin(self):
        # the 1xB200 [1536, 4096] prefill sizes that alternated under a plain minimum
        times = {1024: {"mx": 12.5, "deepgemm": 12.6}, 2048: {"mx": 19.9, "deepgemm": 18.0},
                 4096: {"mx": 29.1, "deepgemm": 29.1}, 8192: {"mx": 55.3, "deepgemm": 53.2}}
        self.assertEqual({1024: "mx", 2048: "deepgemm", 4096: "mx", 8192: "deepgemm"}, sel.pick(times))
        self.assertEqual({8: "mx"}, sel.pick({8: {"mx": 10.0, "deepgemm": 9.75}}))       # 2.5%: mx
        self.assertEqual({8: "deepgemm"}, sel.pick({8: {"mx": 10.0, "deepgemm": 9.6}}))  # 4%: dg

    def test_a_tie_keeps_mx(self):
        self.assertEqual({8: "mx"}, sel.pick({8: {"deepgemm": 5.0, "mx": 5.0}}))
        self.assertEqual({8: "deepgemm"}, sel.pick({8: {"deepgemm": 5.0, "triton": 5.0}}))

    def test_with_pdl_a_decode_size_tie_goes_to_deepgemm(self):
        # V4 decode-step gap row M2: wo_b [4096, 8192] at 4 rows measured
        # mx 12.95 / deepgemm 12.85 us (1x B200): a tie, and only DeepGEMM starts under PDL
        tie = {4: {"mx": 12.95, "deepgemm": 12.85}}
        self.assertEqual({4: "mx"}, sel.pick(tie))
        self.assertEqual({4: "deepgemm"}, sel.pick(tie, pdl=True))
        # a clear win still wins; past the decode sizes the prompt keeps mx first
        self.assertEqual({4: "mx"}, sel.pick({4: {"mx": 10.0, "deepgemm": 10.9}}, pdl=True))
        at = sel.PDL_TIE_MAX_ROWS
        self.assertEqual({at: "deepgemm", 2 * at: "mx"},
                         sel.pick({at: {"mx": 5.0, "deepgemm": 5.0}, 2 * at: {"mx": 5.0, "deepgemm": 5.0}},
                                  pdl=True))

    def test_choose_rounds_up_to_the_next_measured_size(self):
        sel._TABLE[(1536, 4096)] = {1: "deepgemm", 8: "deepgemm", 64: "mx", 512: "mx", 8192: "deepgemm"}
        for M, want in ((1, "deepgemm"), (3, "deepgemm"), (8, "deepgemm"), (9, "mx"), (64, "mx"),
                        (300, "mx"), (513, "deepgemm"), (8192, "deepgemm"), (20000, "deepgemm")):
            self.assertEqual(want, sel.choose(1536, 4096, M), M)

    def test_choose_without_a_calibration_raises(self):
        with self.assertRaises(KeyError):
            sel.choose(7, 128, 1)

    def test_runs_are_readable(self):
        self.assertEqual("1-2 deepgemm, 4-8 mx, 16 deepgemm",
                         sel._runs({1: "deepgemm", 2: "deepgemm", 4: "mx", 8: "mx", 16: "deepgemm"}))
        self.assertEqual("1 mx", sel._runs({1: "mx"}))


class CalibrateShapeTest(_Clean):

    def test_one_candidate_is_used_everywhere_unmeasured(self):
        with unittest.mock.patch.object(sel, "candidates", return_value=["triton"]), \
                unittest.mock.patch.object(sel, "measure") as m:
            t = sel.calibrate_shape(256, 512, "cpu")
        m.assert_not_called()
        self.assertEqual({r: "triton" for r in sel.CALIBRATE_ROWS}, t)
        self.assertEqual(t, sel.table(256, 512))

    def test_two_candidates_are_measured_and_stored(self):
        times = {r: {"mx": 10.0, "deepgemm": 9.0 if r <= 256 else 11.0} for r in sel.CALIBRATE_ROWS}
        with unittest.mock.patch.object(sel, "candidates", return_value=["mx", "deepgemm"]), \
                unittest.mock.patch.object(sel, "measure", return_value=times) as m, \
                self.assertLogs(sel.logger, "INFO") as log:
            t = sel.calibrate_shape(1536, 4096, "cpu")
        m.assert_called_once()
        self.assertEqual("deepgemm", t[256])
        self.assertEqual("mx", t[512])
        self.assertIn("1-256 deepgemm, 512-8192 mx", "\n".join(log.output))

    def test_no_route_raises(self):
        with unittest.mock.patch.object(sel, "candidates", return_value=[]):
            with self.assertRaises(RuntimeError):
                sel.calibrate_shape(256, 512, "cpu")


class _FakeLayer:
    """What `prepare` / `route_for` touch on a layer."""

    def __init__(self, N=256, K=512):
        self.weight = torch.zeros(N, K, dtype=torch.uint8)
        self.scale = torch.zeros(-(-N // 128), -(-K // 128), dtype=torch.uint8)
        self.built = []

    def mx_scale(self):
        self.built.append("mx")

    def dg_scale(self):
        self.built.append("deepgemm")


class PrepareTest(_Clean):

    def test_builds_the_layouts_the_table_uses_once(self):
        sel._TABLE[(256, 512)] = {1: "deepgemm", 512: "mx"}
        m = _FakeLayer()
        sel.prepare(m)
        self.assertEqual(["mx", "deepgemm"], m.built)
        sel.prepare(m)
        self.assertEqual(["mx", "deepgemm"], m.built)          # same scale storage: nothing
        m.scale = m.scale.clone()
        sel.prepare(m)
        self.assertEqual(4, len(m.built))                      # new storage: rebuilt

    def test_only_mx(self):
        sel._TABLE[(256, 512)] = {r: "mx" for r in sel.CALIBRATE_ROWS}
        m = _FakeLayer()
        sel.prepare(m)
        self.assertEqual(["mx"], m.built)

    def test_route_for_calibrates_on_first_use(self):
        m = _FakeLayer()

        def fake_cal(N, K, device):
            sel._TABLE[(N, K)] = {8: "deepgemm", 8192: "mx"}
            return sel._TABLE[(N, K)]
        with unittest.mock.patch.object(sel, "calibrate_shape", side_effect=fake_cal) as cal:
            self.assertEqual("deepgemm", sel.route_for(m, 4))
            self.assertEqual("mx", sel.route_for(m, 9))
        cal.assert_called_once()

    def test_refuses_inside_a_capture(self):
        sel._TABLE[(256, 512)] = {1: "mx"}
        with unittest.mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=True), \
                unittest.mock.patch.object(torch.cuda, "is_available", return_value=True):
            with self.assertRaises(RuntimeError):
                sel.prepare(_FakeLayer())
            with self.assertRaises(RuntimeError):
                sel.calibrate_shape(9, 128, "cpu")


@unittest.skipUnless(CUDA, "auto layers are collected only when their weight is on CUDA")
class CalibrateModulesTest(_Clean):

    def _stack(self):
        with _env(TND_V4_FP8_GEMM="auto"):
            root = torch.nn.Module()
            root.a = Fp8BlockLinear(512, 256).cuda()
            root.b = Fp8BlockLinear(512, 256).cuda()           # same shape: calibrated once
            root.c = Fp8BlockLinear(256, 384).cuda()
        with _env(TND_V4_FP8_GEMM="mx"):
            root.d = Fp8BlockLinear(1024, 128).cuda()          # not auto: left alone
        return root

    def test_each_distinct_shape_once(self):
        root = self._stack()
        seen = []

        def fake_cal(N, K, device):
            seen.append((N, K))
            sel._TABLE[(N, K)] = {r: "triton" for r in sel.CALIBRATE_ROWS}
            return sel._TABLE[(N, K)]
        with unittest.mock.patch.object(sel, "calibrate_shape", side_effect=fake_cal):
            self.assertEqual(2, sel.calibrate_modules(root))
            self.assertEqual(0, sel.calibrate_modules(root))
        self.assertEqual([(256, 512), (384, 256)], seen)

    def test_runner_hook(self):
        from tnd.models.deepseek_v4_runner import V4ForCausalLM
        fake = types.SimpleNamespace(stack=self._stack())
        with unittest.mock.patch.object(sel, "calibrate_modules", return_value=2) as cm:
            V4ForCausalLM._calibrate_dense(fake)
        cm.assert_called_once_with(fake.stack)
        with _env(TND_V4_FP8_GEMM="mx"):
            plain = types.SimpleNamespace(stack=torch.nn.Sequential(Fp8BlockLinear(512, 256).cuda()))
        with unittest.mock.patch.object(sel, "calibrate_modules") as cm:
            V4ForCausalLM._calibrate_dense(plain)
        cm.assert_not_called()

    def test_runner_hook_survives_a_failure(self):
        from tnd.models.deepseek_v4_runner import V4ForCausalLM
        fake = types.SimpleNamespace(stack=self._stack())
        with unittest.mock.patch.object(sel, "calibrate_modules", side_effect=RuntimeError("boom")):
            V4ForCausalLM._calibrate_dense(fake)                # logs, does not raise


class FlagAndModuleTest(_Clean):

    def test_flag_parses_auto(self):
        from tnd.models.deepseek_v4_fp8_linear import FP8_GEMMS, fp8_gemm_backend
        self.assertIn("auto", FP8_GEMMS)
        with _env(TND_V4_FP8_GEMM="auto"):
            self.assertEqual("auto", fp8_gemm_backend())
            self.assertEqual("auto", Fp8BlockLinear(256, 256).gemm)

    def test_cpu_path_is_the_twin(self):
        torch.manual_seed(1)
        lin = Fp8BlockLinear(256, 384, gemm="auto")
        lin.load_dense(torch.randn(384, 256) * 0.05)
        x = torch.randn(5, 256)
        self.assertTrue(torch.equal(lin(x), fp8_block_linear_torch(x, lin.weight_fp8, lin.scale)))
        self.assertEqual({}, sel._TABLE)                       # the CPU never calibrates

    def test_joint_layer_is_built_under_auto(self):
        from tnd.kernels.v4_decode_fused import concat_fp8_linears
        from tnd.models.deepseek_v4_attention import _JOINT_FP8_GEMMS
        self.assertIn("auto", _JOINT_FP8_GEMMS)
        joint = concat_fp8_linears([Fp8BlockLinear(256, 256, gemm="auto"),
                                    Fp8BlockLinear(256, 128, gemm="auto")])
        self.assertEqual(("auto", 384), (joint.gemm, joint.out_features))


if __name__ == "__main__":
    unittest.main()
