"""`--tensor-parallel-size auto`, and the warning when a multi-GPU node is served
on one GPU.

The defect this guards: `--tensor-parallel-size` defaults to 1 and does not read
the node, so a 4x or 8x node served without the flag runs the whole model on ONE
GPU and reports nothing unusual - every request succeeds, the throughput is just
a fraction of the node's. CLAUDE.md calls a setting that silently slows the
engine a defect, so `auto` exists and the silent case says so out loud.
"""
from __future__ import annotations

import argparse
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))

from tnd.config import largest_tensor_parallel_size, tp_width_blocker  # noqa: E402
from tnd.serve import (  # noqa: E402
    _resolve_tp_auto,
    tensor_parallel_size_arg,
    visible_gpu_count,
    warn_if_single_gpu_on_a_multi_gpu_node,
)


class VisibleGpuCountTest(unittest.TestCase):
    def test_cuda_visible_devices_wins(self):
        # What the process will actually get, whatever torch reports.
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1,2,3"}):
            self.assertEqual(visible_gpu_count(), 4)
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2"}):
            self.assertEqual(visible_gpu_count(), 1)

    def test_empty_visible_devices_is_zero_gpus(self):
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
            self.assertEqual(visible_gpu_count(), 0)

    def test_trailing_comma_does_not_invent_a_gpu(self):
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1,"}):
            self.assertEqual(visible_gpu_count(), 2)


class TensorParallelSizeArgTest(unittest.TestCase):
    def test_an_integer_is_unchanged(self):
        self.assertEqual(tensor_parallel_size_arg("4"), 4)
        self.assertEqual(tensor_parallel_size_arg("1"), 1)

    def test_auto_takes_every_visible_gpu(self):
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7"}):
            self.assertEqual(tensor_parallel_size_arg("auto"), 8)
            self.assertEqual(tensor_parallel_size_arg("AUTO"), 8)

    def test_auto_is_marked_so_the_model_can_narrow_it(self):
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1,2"}):
            self.assertTrue(getattr(tensor_parallel_size_arg("auto"), "auto", False))
        self.assertFalse(getattr(tensor_parallel_size_arg("3"), "auto", False))

    def test_auto_with_no_gpu_is_an_argument_error(self):
        # Better than silently returning 1: the operator asked for the node.
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
            with self.assertRaises(argparse.ArgumentTypeError):
                tensor_parallel_size_arg("auto")

    def test_nonsense_is_an_argument_error(self):
        with self.assertRaises(argparse.ArgumentTypeError):
            tensor_parallel_size_arg("four")


LLAMA_8B = {"num_attention_heads": 32, "num_key_value_heads": 8, "intermediate_size": 14336,
            "hidden_size": 4096}
QWEN25_3B = {"num_attention_heads": 16, "num_key_value_heads": 2, "intermediate_size": 11008,
             "hidden_size": 2048}


class TpAutoNarrowsToAWidthTheModelSplits(unittest.TestCase):
    """Audit RT-5: `auto` took every visible GPU, so 3 GPUs refused every supported model."""

    def _resolve(self, gpus: str, cfg):
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": gpus}):
            args = argparse.Namespace(tensor_parallel_size=tensor_parallel_size_arg("auto"),
                                      model="m", model_revision=None)
        world = _resolve_tp_auto(args, read_config=lambda m, r: cfg)
        self.assertEqual(int(args.tensor_parallel_size), world)
        return world

    def test_three_gpus_run_tp2_for_a_32_head_model(self):
        with self.assertLogs("tnd.serve", level="WARNING") as logs:
            self.assertEqual(self._resolve("0,1,2", LLAMA_8B), 2)
        self.assertIn("1 GPU(s) idle", "\n".join(logs.output))

    def test_four_gpus_keep_four(self):
        self.assertEqual(self._resolve("0,1,2,3", LLAMA_8B), 4)

    def test_kv_head_replication_counts_as_a_split(self):
        self.assertEqual(self._resolve("0,1,2,3", QWEN25_3B), 4)
        self.assertEqual(tp_width_blocker(16, 2, 11008, 4), "")
        self.assertIn("num_attention_heads", tp_width_blocker(16, 2, 11008, 3))

    def test_unknown_geometry_keeps_every_gpu(self):
        self.assertEqual(self._resolve("0,1,2", None), 3)

    def test_an_explicit_world_is_left_alone(self):
        args = argparse.Namespace(tensor_parallel_size=3, model="m", model_revision=None)
        self.assertEqual(_resolve_tp_auto(args, read_config=lambda m, r: LLAMA_8B), 3)
        self.assertEqual(args.tensor_parallel_size, 3)

    def test_largest_width(self):
        self.assertEqual(largest_tensor_parallel_size(8, 28, 4, 18944), 4)  # Qwen2.5-7B
        self.assertEqual(largest_tensor_parallel_size(1, 32, 8, 14336), 1)


class SingleGpuWarningTest(unittest.TestCase):
    def test_warns_when_the_node_has_more_gpus_than_the_server_uses(self):
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1,2,3"}):
            msg = warn_if_single_gpu_on_a_multi_gpu_node(1)
        self.assertIn("4 GPUs are visible", msg)
        self.assertIn("--tensor-parallel-size 4", msg)

    def test_silent_when_the_server_already_spans_the_node(self):
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1,2,3"}):
            self.assertEqual(warn_if_single_gpu_on_a_multi_gpu_node(4), "")

    def test_silent_on_a_one_gpu_node(self):
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}):
            self.assertEqual(warn_if_single_gpu_on_a_multi_gpu_node(1), "")

    def test_silent_with_no_gpu_at_all(self):
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
            self.assertEqual(warn_if_single_gpu_on_a_multi_gpu_node(1), "")

    def test_the_warning_reaches_the_logger(self):
        log = mock.Mock()
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1"}):
            warn_if_single_gpu_on_a_multi_gpu_node(1, log)
        log.warning.assert_called_once()
        self.assertIn("2 GPUs are visible", log.warning.call_args[0][0])


if __name__ == "__main__":
    unittest.main()
