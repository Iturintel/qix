"""The KV pool is sized from memory measured at startup, not from reserves.

Before 2026-10-18 DeepSeek-V4 held back 25 GiB for one prefill step (priced as
16,384 rows; the measured peak was 2.94-3.02 GiB at 8,192) and 8 + 8 GiB for its
graph pools (measured 3.38-3.90 and 0.33-0.65 GiB). `GenerationModelRunner.
_measure_memory` now runs dummy prefill steps and the graph captures on a probe
pool, releases them, and sizes the pool from what they took
. These tests pin the arithmetic on a fake GPU.
"""
from __future__ import annotations

import os
import sys
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))
sys.path.insert(0, _HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from tnd import memory_probe as mp  # noqa: E402
from tnd.config import compute_auto_num_gpu_blocks  # noqa: E402
from tnd.model_runner import GenerationModelRunner  # noqa: E402
from tnd.model_runner_base import BaseModelRunner  # noqa: E402

GIB = 1 << 30
MIB = 1 << 20


class ServeStepsTest(unittest.TestCase):
    """`memory_probe.serve_steps`: the serving steps the KV-growth reserve is measured on
    ."""

    def test_the_serving_steps_read_only_what_an_earlier_step_wrote(self):
        # gpt-oss-120b on 1x H100: 512-row chunks, 162 rows, 16-token blocks, 8,192 tokens;
        # the probe's walk reached a chunk from position 1024 (run 20261122015817)
        steps = mp.serve_steps(512, 162, 16, 8192, 201088, 8192, 5592, depth=1024)
        self.assertEqual([lbl for lbl, _ in steps],
                         ["prompt of 512 tokens",
                          "prompt chunk of 512 tokens from position 0",
                          "prompt chunk of 512 tokens from position 512",
                          "prompt chunk of 512 tokens from position 1024",
                          "decode at position 1536",
                          "162 one-token prompts", "decode at 162 rows",
                          "161 decode rows beside a prompt of 512 tokens"])
        written = set()
        for _, b in steps:
            n, nd, qsl = b["num_reqs"], b["num_decodes"], b["query_start_loc"]
            self.assertEqual(b["num_tokens"], int(qsl[-1]))
            self.assertLessEqual(b["num_tokens"], 8192)
            for i in range(n):
                start = int(b["positions"][qsl[i]])
                bt = b["block_table"][i]
                read = {int(bt[p // 16]) * 16 + p % 16 for p in range(start)}
                self.assertLessEqual(read, written, "a row reads a slot nothing wrote")
                self.assertEqual(i < nd, int(qsl[i + 1] - qsl[i]) == 1 and start > 0)
            written |= set(int(s) for s in b["slot_mapping"])
        self.assertLess(max(written) // 16, 5592)
        self.assertEqual(mp.serve_steps(512, 162, 16, 8192, 201088, 8192, 40)[3][0],
                         "7 decode rows beside a prompt of 512 tokens",
                         "a pool with room for 8 more blocks: 8 rows")
        self.assertEqual(len(mp.serve_steps(512, 162, 16, 8192, 201088, 512, 40)), 3,
                         "no token room beside the chunk: no mixed step")
        self.assertEqual(len(mp.serve_steps(512, 162, 16, 8192, 201088, 8192, 32, depth=1024)),
                         1, "no block beside the chunk: the prompt step only, no walk")
        self.assertEqual(mp.serve_steps(512, 0, 16, 8192, 201088, 8192, 32 + 100, depth=4096)[-1][0],
                         "decode at position 1536", "the walk is cut to the spare blocks")


if __name__ == "__main__":
    unittest.main()
