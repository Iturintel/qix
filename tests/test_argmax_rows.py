"""Greedy sampling's split argmax (`tnd.kernels.argmax_rows` row 4), CPU only.

`argmax_rows_mirror` is the kernels' two passes in torch. It must give `torch.argmax(x, -1)` exactly: the first
index of the largest value, a NaN beating every number (its first index), index 0 for an all -inf row, and a
maximum that sits on a part boundary. The kernels against torch: tests/test_v4_kernels_interpreter.py.

    python -m pytest tests/test_argmax_rows.py -q
"""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))

import torch  # noqa: E402

from tnd.kernels import argmax_rows as am  # noqa: E402


class ArgmaxRowsTest(unittest.TestCase):
    def test_ties_take_the_first_index_across_parts(self):
        g = torch.Generator().manual_seed(0)
        x = torch.randn(6, 5000, generator=g).to(torch.bfloat16)
        x[0, 10] = x[0, 4999] = 9.0            # a tie in the first and last part
        x[1, 1250] = x[1, 1249] = 7.0          # a tie across a part boundary (parts of 1,250)
        x[2, 3000] = 5.0
        for parts in (1, 3, 4, 7):
            self.assertTrue(torch.equal(am.argmax_rows_mirror(x, parts), x.argmax(-1)), parts)

    def test_nan_and_all_minus_inf_rows(self):
        x = torch.randn(3, 4096)
        x[0, 2000] = float("nan"); x[0, 3000] = float("nan"); x[0, 100] = float("inf")
        x[1] = float("-inf")
        x[2, 4095] = float("inf")
        for parts in (1, 4):
            self.assertTrue(torch.equal(am.argmax_rows_mirror(x, parts), x.argmax(-1)), parts)

    def test_cpu_and_narrow_vocab_keep_torch(self):
        self.assertFalse(am.fast_ok(torch.zeros(2, 1 << 17)))
        self.assertTrue(torch.equal(am.argmax_rows(torch.arange(12.).view(3, 4)), torch.tensor([3, 3, 3])))
        self.assertEqual(am.parts_for(4, 129280), 64)
        self.assertEqual(am.parts_for(128, 129280), 3)
        self.assertEqual(am.parts_for(1, 1000), 1)
        # the part width: a power of two, at least one block; 4 rows -> 64 parts of 2,048
        self.assertEqual(am.chunk_for(129280, 64), 2048)
        self.assertEqual(am.chunk_for(129280, 3), 65536)
        self.assertEqual(am.chunk_for(1000, 1), am.BLOCK)


if __name__ == "__main__":
    unittest.main()
