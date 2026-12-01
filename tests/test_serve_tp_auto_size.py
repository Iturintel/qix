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

from tnd.serve import (  # noqa: E402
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

    def test_auto_with_no_gpu_is_an_argument_error(self):
        # Better than silently returning 1: the operator asked for the node.
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
            with self.assertRaises(argparse.ArgumentTypeError):
                tensor_parallel_size_arg("auto")

    def test_nonsense_is_an_argument_error(self):
        with self.assertRaises(argparse.ArgumentTypeError):
            tensor_parallel_size_arg("four")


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
