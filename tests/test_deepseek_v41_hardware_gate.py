"""DeepSeek-V4.1 decides at start-up, before any weight is read, whether this GPU
generation can run it.

Hopper (compute capability 9.x) under expert parallelism has no verified V4.1 expert
kernel: the 8x H200 run of 2026-10-26 loaded for minutes and then stopped at the first
forward in the experts' ``F.scaled_grouped_mm``. The start-up check refuses that layout
and every CUDA generation V4.1 was not verified on, lets the sm_100 family (B200 10.0,
B300 10.3) and CPU go on as before, and allows Hopper at EP world 1.

CPU only: the GPU's compute capability is mocked. The load stops at
``hf_config_for`` (patched to raise a sentinel), the step after the check.

    PYTHONPATH=python python3 -m pytest -q tests/test_deepseek_v41_hardware_gate.py
"""
from __future__ import annotations

import argparse
import ast
import inspect
import json
import os
import sys
import textwrap
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import torch  # noqa: E402

from tnd.models import deepseek_v41_serve as v41s  # noqa: E402

_FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "deepseek_v41",
                    "config.json")

# Env the gate or the log line could read; each case starts with none of them set.
_ENV = ("TND_EP_WORLD_SIZE", "TND_EP_RANK", "TND_V4_MOE_KERNEL", "TND_V41_DECODE_ROAD",
        "TND_V41_FI_DECODE", "TND_V41_MHC_FUSED", "TND_V41_DENSE_FP8",
        "TND_V41_ENGRAM_OFFLOAD", "TND_V41_FIT_CHECK")


def _raw():
    with open(_FIX) as fh:
        return json.load(fh)


class _PastTheGate(Exception):
    """Raised by the patched ``hf_config_for``: the load went past the hardware check."""


def _env(world: int = 1, **extra):
    env = {k: v for k, v in os.environ.items() if k not in _ENV}
    env["TND_V41_SERVE"] = "1"
    env["TND_EP_WORLD_SIZE"] = str(world)
    env["TND_EP_RANK"] = "0"
    env.update(extra)
    return mock.patch.dict(os.environ, env, clear=True)


def _gpu(capability):
    """A CUDA host with one GPU of ``capability``; ``None`` = no CUDA."""
    return [mock.patch("torch.cuda.is_available", return_value=capability is not None),
            mock.patch("torch.cuda.get_device_capability", return_value=capability)]


class _Patches:
    def __init__(self, patches):
        self.patches = patches

    def __enter__(self):
        for p in self.patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in reversed(self.patches):
            p.stop()
        return False


def _load_patches(capability):
    """Everything after the check that would need a GPU, the network or `transformers`."""
    def past(*_a, **_k):
        raise _PastTheGate()
    return _Patches(_gpu(capability) + [
        mock.patch.object(v41s, "check_rank_fits", lambda *a, **k: None),
        mock.patch.object(v41s, "dense_fp8_enabled", lambda device: False),
        mock.patch.object(v41s, "hf_config_for", past),
        mock.patch("tnd.models.deepseek_v4_stacked_experts.moe_kernel_name",
                   return_value="fi"),
    ])


def _load(device):
    return v41s.load_v41_for_serving("v41-fixture", _raw(), device=device)


class HardwareFamilyTest(unittest.TestCase):
    """The pure decision: capability and EP world in, family or refusal out."""

    def test_hopper_at_ep_world_one_is_allowed(self):
        self.assertEqual(v41s.hardware_family((9, 0), 1), "sm_90")

    def test_hopper_under_expert_parallelism_is_refused(self):
        for world in (2, 8):
            with self.subTest(world=world):
                with self.assertRaises(v41s.V41HardwareRefusal) as cm:
                    v41s.hardware_family((9, 0), world)
                self.assertIn("no verified expert kernel", str(cm.exception))
                self.assertIn("sm_90", str(cm.exception))

    def test_b200_and_b300_pass_at_every_world(self):
        for cap in ((10, 0), (10, 3)):
            for world in (1, 2, 4, 8):
                with self.subTest(cap=cap, world=world):
                    self.assertEqual(v41s.hardware_family(cap, world), "sm_100")

    def test_other_cuda_generations_are_refused_with_their_capability(self):
        for cap, sm in (((8, 0), "sm_80"), ((11, 0), "sm_110"), ((12, 0), "sm_120")):
            with self.subTest(cap=cap):
                with self.assertRaises(v41s.V41HardwareRefusal) as cm:
                    v41s.hardware_family(cap, 1)
                self.assertIn(f"V4.1 is unverified on {sm}", str(cm.exception))

    def test_cpu_passes(self):
        for world in (1, 2):
            with self.subTest(world=world):
                self.assertEqual(v41s.hardware_family(None, world), "cpu")


class LoadRefusesBeforeWeightsTest(unittest.TestCase):
    """`load_v41_for_serving` refuses before `hf_config_for`, the step that leads to the weights."""

    def _assert_refused(self, capability, world, text, **env):
        with _env(world, **env), _load_patches(capability):
            with self.assertRaises(Exception) as cm:
                _load("cuda:0")
        self.assertNotIsInstance(cm.exception, _PastTheGate,
                                 "the load went past the hardware check toward the weights")
        self.assertIsInstance(cm.exception, v41s.V41HardwareRefusal)
        self.assertIn(text, str(cm.exception))

    def test_hopper_ep2_is_refused(self):
        self._assert_refused((9, 0), 2, "no verified expert kernel")

    def test_the_moe_kernel_override_does_not_lift_the_refusal(self):
        for kernel in ("mx4", "tiled"):
            with self.subTest(kernel=kernel):
                self._assert_refused((9, 0), 2, "no verified expert kernel",
                                     TND_V4_MOE_KERNEL=kernel)

    def test_an_unverified_generation_is_refused(self):
        self._assert_refused((12, 0), 1, "V4.1 is unverified on sm_120")

    def test_the_refusal_is_logged(self):
        with self.assertLogs(v41s.logger, "ERROR") as logs:
            self._assert_refused((9, 0), 2, "no verified expert kernel")
        self.assertEqual(len(logs.records), 1)
        self.assertIn("no verified expert kernel", logs.output[0])


class LoadKeepsTodaysPathTest(unittest.TestCase):
    """B200, B300, Hopper at EP world 1 and CPU go on to `hf_config_for`, as before."""

    def _assert_passes(self, capability, world, device="cuda:0"):
        with _env(world), _load_patches(capability):
            with self.assertRaises(_PastTheGate):
                _load(device)

    def test_b200_and_b300(self):
        for cap in ((10, 0), (10, 3)):
            for world in (1, 4):
                with self.subTest(cap=cap, world=world):
                    self._assert_passes(cap, world)

    def test_hopper_at_ep_world_one(self):
        self._assert_passes((9, 0), 1)

    def test_cpu(self):
        for world in (1, 2):
            with self.subTest(world=world):
                self._assert_passes(None, world, device="cpu")


class RoadLineTest(unittest.TestCase):
    """The one start-up line names the GPU family and what each road may use there."""

    def _line(self, capability, world, device="cuda:0"):
        with _env(world), _load_patches(capability):
            with self.assertLogs(v41s.logger, "INFO") as logs:
                with self.assertRaises(_PastTheGate):
                    _load(device)
        lines = [m for m in logs.output if "DeepSeek-V4.1 kernels:" in m]
        self.assertEqual(len(lines), 1, logs.output)
        self.assertIn("configured roads", lines[0])
        return lines[0]

    def test_hopper_line_names_the_eligible_roads(self):
        line = self._line((9, 0), 1)
        for text in ("sm_90 (9.0)", "bf16", "not eligible", "sparse_attn_2src", "per-expert",
                     "decode road", "mHC step"):
            self.assertIn(text, line)

    def test_blackwell_line_keeps_todays_wording(self):
        line = self._line((10, 0), 4)
        self.assertIn("sm_100 (10.0)", line)
        self.assertIn("FlashInfer sparse decode allowed", line)
        self.assertNotIn("not eligible", line)

    def test_cpu_line(self):
        line = self._line(None, 1, device="cpu")
        self.assertIn("cpu", line)


class ServeChecksHardwareFirstTest(unittest.TestCase):
    """`tnd.serve` refuses for the GPU's reason before its memory check can refuse for memory."""

    @classmethod
    def setUpClass(cls):
        from tnd import serve
        cls.serve = serve

    def _args(self):
        return argparse.Namespace(model="v41-fixture", model_revision=None, device="cuda:0",
                                  gpu_memory_utilization=None, block_size=128,
                                  max_num_batched_tokens=8192, max_num_seqs=128)

    def _patches(self, capability):
        return _Patches(_gpu(capability) + [
            mock.patch.object(self.serve, "_read_config_json",
                              lambda model, revision=None: _raw())])

    def test_hopper_ep2_exits_with_the_hardware_reason(self):
        with _env(2), self._patches((9, 0)):
            with self.assertRaises(SystemExit) as cm:
                self.serve._v41_check_hardware(self._args())
        self.assertIn("no verified expert kernel", str(cm.exception))

    def test_the_fit_check_switch_does_not_skip_it(self):
        with _env(2, TND_V41_FIT_CHECK="0"), self._patches((9, 0)):
            with self.assertRaises(SystemExit):
                self.serve._v41_check_hardware(self._args())

    def test_hopper_ep1_reaches_the_memory_check(self):
        def no_room(*_a, **_k):
            raise ValueError("no room for KV")
        with _env(1), self._patches((9, 0)), \
                mock.patch.object(self.serve, "_v41_rank_budget", no_room):
            self.serve._v41_check_hardware(self._args())
            with self.assertRaises(SystemExit) as cm:
                self.serve._v41_check_fit(self._args(), total_bytes=1)
        self.assertIn("no room for KV", str(cm.exception))
        self.assertNotIn("no verified expert kernel", str(cm.exception))

    def test_blackwell_under_ep_passes(self):
        for cap in ((10, 0), (10, 3)):
            with self.subTest(cap=cap), _env(4), self._patches(cap):
                self.assertIsNone(self.serve._v41_check_hardware(self._args()))

    def test_it_does_nothing_off_the_v41_serve_path(self):
        with _env(2), self._patches((9, 0)):
            os.environ.pop("TND_V41_SERVE")
            self.assertIsNone(self.serve._v41_check_hardware(self._args()))
        with _env(2), _Patches(_gpu((9, 0)) + [mock.patch.object(
                self.serve, "_read_config_json",
                lambda model, revision=None: {"model_type": "llama"})]):
            self.assertIsNone(self.serve._v41_check_hardware(self._args()))

    def test_the_hardware_check_runs_before_the_fit_check(self):
        tree = ast.parse(textwrap.dedent(inspect.getsource(self.serve._serve_tnd)))
        lines = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                lines.setdefault(node.func.id, []).append(node.lineno)
        self.assertIn("_v41_check_hardware", lines, "_serve_tnd does not call _v41_check_hardware")
        self.assertLess(max(lines["_v41_check_hardware"]), min(lines["_v41_check_fit"]))


if __name__ == "__main__":
    unittest.main()
