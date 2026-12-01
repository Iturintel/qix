"""`--expert-parallel-size auto`, and the two ways an EP world can be wrong.

The defect this guards: EP is the ONLY multi-GPU axis DeepSeek-V4 has -- its
latent KV has no head dimension to split (`serve.py` --expert-parallel-size) --
and nothing in the engine derived the world size from the node. The number was
written out by hand in three places instead: a literal 4 in
`benchmarks/swebench/start_tnd_dep.sh:38`, a literal 8 in
`bench_scripts/ep_dp_serve.sh:18`, and `{gpus}` substituted by the benchmark
harness. The flag itself defaulted to 1, so `python -m tnd.serve --model
deepseek-ai/DeepSeek-V4-Flash` on a 4-GPU node served from ONE GPU.

Two failure shapes come with `auto` and are covered here:

  * A GPU count that does not divide the expert count. 256 experts take EP 1,
    2, 4 and 8; `256 % 6 = 4`. An operator who TYPED 6 gets an error, because
    they asked for a specific world. `auto` asked for "as wide as this node
    goes", so it steps down to 4 and says which GPUs go unused.
  * A world of N asked for by a process that can SEE N GPUs. An EP rank is a
    whole one-GPU process (`CUDA_VISIBLE_DEVICES=<rank>`), so such a process
    becomes rank 0 of N and blocks forever on a NCCL rendezvous for peers no
    one started. That hang is the expensive failure: it burns the node.
"""
from __future__ import annotations

import argparse
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))

from tnd.serve import (  # noqa: E402
    expert_parallel_size_arg,
    largest_expert_parallel_size,
    warn_if_single_gpu_on_a_multi_gpu_node,
)


class ExpertParallelSizeArgTest(unittest.TestCase):
    def test_auto_takes_the_visible_gpus(self):
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1,2,3"}):
            self.assertEqual(expert_parallel_size_arg("auto"), 4)
            self.assertEqual(expert_parallel_size_arg("AUTO"), 4)

    def test_auto_remembers_that_it_was_auto(self):
        """The reduction below must not fire for a number an operator typed."""
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1,2,3"}):
            auto = expert_parallel_size_arg("auto")
        typed = expert_parallel_size_arg("4")
        self.assertTrue(getattr(auto, "auto", False))
        self.assertFalse(getattr(typed, "auto", False))
        # Still an int for every reader downstream.
        self.assertEqual(int(auto), 4)
        self.assertIsInstance(auto, int)
        self.assertEqual(auto, typed)
        self.assertEqual(auto * 2, 8)

    def test_an_integer_passes_through(self):
        self.assertEqual(expert_parallel_size_arg("8"), 8)
        self.assertEqual(expert_parallel_size_arg(" 2 "), 2)

    def test_auto_with_no_gpu_is_an_error_not_a_one(self):
        """Resolving to 1 would serve, slowly and silently, on nothing."""
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
            with self.assertRaises(argparse.ArgumentTypeError) as caught:
                expert_parallel_size_arg("auto")
        self.assertIn("no GPU is visible", str(caught.exception))

    def test_a_word_that_is_not_auto_is_an_error(self):
        with self.assertRaises(argparse.ArgumentTypeError) as caught:
            expert_parallel_size_arg("every")
        self.assertIn("integer or 'auto'", str(caught.exception))


class LargestExpertParallelSizeTest(unittest.TestCase):
    def test_the_sizes_deepseek_v4_flash_actually_takes(self):
        # 256 routed experts.
        for gpus in (1, 2, 4, 8):
            self.assertEqual(largest_expert_parallel_size(gpus, 256), gpus)

    def test_six_gpus_step_down_to_four(self):
        """256 % 6 = 4. The contract header says no provider sells a 6-GPU
        B200/B300 offer either, but `auto` must not depend on that."""
        self.assertEqual(largest_expert_parallel_size(6, 256), 4)
        self.assertEqual(largest_expert_parallel_size(7, 256), 4)
        self.assertEqual(largest_expert_parallel_size(3, 256), 2)

    def test_a_world_wider_than_the_experts_is_capped_by_them(self):
        self.assertEqual(largest_expert_parallel_size(16, 8), 8)
        self.assertEqual(largest_expert_parallel_size(8, 3), 3)

    def test_an_unknown_expert_count_trusts_the_gpus(self):
        """config.json unreadable: the load-time check still refuses a bad
        shard, so guessing 1 here would silently halve a good node."""
        self.assertEqual(largest_expert_parallel_size(4, 0), 4)
        self.assertEqual(largest_expert_parallel_size(4, None), 4)

    def test_one_gpu_is_one(self):
        self.assertEqual(largest_expert_parallel_size(1, 256), 1)
        self.assertEqual(largest_expert_parallel_size(0, 256), 1)


class IdleGpuWarningTest(unittest.TestCase):
    def test_an_ep_world_is_not_told_to_use_tensor_parallelism(self):
        """A rank sees one GPU, so this is about the pre-launch process: an EP
        server is already using the node, and for V4 TP is not the axis the
        model's KV allows."""
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1,2,3"}):
            self.assertEqual(warn_if_single_gpu_on_a_multi_gpu_node(1, None, ep_size=4), "")
            said = warn_if_single_gpu_on_a_multi_gpu_node(1, None, ep_size=1)
        self.assertIn("4 GPUs are visible", said)
        # Both axes are offered, because which one applies depends on the model.
        self.assertIn("--tensor-parallel-size 4", said)
        self.assertIn("--expert-parallel-size 4", said)

    def test_nothing_is_said_on_a_one_gpu_node(self):
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}):
            self.assertEqual(warn_if_single_gpu_on_a_multi_gpu_node(1, None, ep_size=1), "")

    def test_the_ep_default_keeps_the_old_signature_working(self):
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1"}):
            self.assertIn("2 GPUs are visible",
                          warn_if_single_gpu_on_a_multi_gpu_node(1))


if __name__ == "__main__":
    unittest.main()
