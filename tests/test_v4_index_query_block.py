"""`query_block`: rows per tile of the indexer query kernel
row Q). A decode step of 4 rows has 4 x 64 = 256 (token, head) rows; 32-row tiles gave the
kernel 8 programs on a 148-SM B200 (6.9 us, on the indexer's critical path in every CSA
layer). Below 8 tiles per program slot it takes 16-row tiles. CPU only: host arithmetic.
"""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from tnd.kernels.v4_index_prefill import query_block  # noqa: E402

PROGS = 296            # two programs per SM on a B200


class QueryBlockTest(unittest.TestCase):
    def test_a_small_decode_batch_takes_16_row_tiles(self):
        for tokens in (1, 4, 16, 36):
            with self.subTest(tokens=tokens):
                self.assertEqual(16, query_block(tokens * 64, PROGS))

    def test_the_boundaries_keep_the_wider_tiles(self):
        self.assertEqual(16, query_block(8 * PROGS - 1, PROGS))
        self.assertEqual(32, query_block(8 * PROGS, PROGS))        # 37 tokens at 64 heads
        self.assertEqual(32, query_block(32 * PROGS - 1, PROGS))
        self.assertEqual(64, query_block(32 * PROGS, PROGS))       # a prompt chunk
        self.assertEqual(64, query_block(16384 * 64, PROGS))
        # the A/B arm keeps 32-row tiles for small batches
        self.assertEqual(32, query_block(4 * 64, PROGS, env={"TND_V4_QUERY_BLOCK_MIN": "32"}))


if __name__ == "__main__":
    unittest.main()
