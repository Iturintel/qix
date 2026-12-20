"""The decode price behind a hybrid linear-attention MoE's row count (`tnd.serve`).

Qwen3.6-35B-A3B-FP8 on 1x H100 chose 295 rows from the H200 decode price
and held 17.89 GiB of linear state for them while it served 32. The H100 now scales the H200's
real price by its own measured dummy-row replay prices. The H200 keeps its 295 rows.

    PYTHONPATH=python python3 -m pytest tests/test_serve_hybrid_chunk.py -q
"""
from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import tnd.serve as serve  # noqa: E402

#: The decode replay prices with dummy rows of (1x H100, log line 304).
H100_PRICES = {1: 11.58, 2: 13.22, 4: 12.82, 8: 14.94, 12: 15.41, 16: 17.78, 24: 17.43, 32: 16.81,
               40: 19.02, 48: 19.58, 56: 20.56, 64: 21.73, 80: 26.17, 96: 27.28, 112: 28.67,
               128: 30.46, 148: 33.80, 169: 35.79, 190: 37.16, 211: 42.70, 232: 44.55,
               253: 46.26, 274: 52.42, 295: 54.09}
STATE_PER_ROW = 64_880_760     # 61.9 MiB, Qwen3.6-35B-A3B


class HybridDecodePrice(unittest.TestCase):

    def test_h100_derives_its_price_and_h200_is_unchanged(self):
        a, c, src = serve.hybrid_decode_price("h200")
        self.assertEqual((a, c), (15.20, 0.4633))
        self.assertEqual(serve.hybrid_decode_saturation_rows(a, c), 295)
        self.assertIn("measured on 1x H200", src)
        a, c, src = serve.hybrid_decode_price("h100")
        self.assertAlmostEqual(a, 17.12, delta=0.01)
        self.assertAlmostEqual(c, 0.8276, delta=0.0005)
        self.assertEqual(serve.hybrid_decode_saturation_rows(a, c), 186)
        self.assertIn("UNMEASURED on h100: the 1x H200 decode price scaled by", src)
        # a family with no measurement falls back to the H200 price, and says so
        a, c, src = serve.hybrid_decode_price("b200")
        self.assertEqual((a, c), (15.20, 0.4633))
        self.assertIn("UNMEASURED on b200: the 1x H200 decode price", src)
        self.assertNotIn("scaled", src)

    def test_node_fit_matches_the_table_and_reports_the_held_state(self):
        f, p = serve._dummy_replay_fit(H100_PRICES)
        self.assertAlmostEqual(f, 13.339, delta=0.001)
        self.assertAlmostEqual(p, 0.1363, delta=0.0001)
        self.assertIsNone(serve._dummy_replay_fit({32: 16.8}))
        line = serve.hybrid_decode_node_check(H100_PRICES, "h100", 295, STATE_PER_ROW)
        self.assertIn("decode saturation 186 rows", line)
        self.assertIn("109 rows above", line)          # 295 - 186, 6.59 GiB of state
        self.assertIn("6.59 GiB", line)
        self.assertNotIn("rows above", serve.hybrid_decode_node_check(
            H100_PRICES, "h100", 186, STATE_PER_ROW))
        self.assertIsNone(serve.hybrid_decode_node_check({}, "h100", 186))


if __name__ == "__main__":
    unittest.main()
