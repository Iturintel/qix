"""The decode cluster top-k's host rules (row G3).

A selecting decode step at 4 rows x 204,800 tokens picks 512 of 51,200 entries in each of
the 21 CSA layers. Before this op that took three launches a layer (FlashInfer's radix
``top_k``, a ``.long()`` copy, `_order_flat_kernel`: 21.8 + 3.0 + 4.8 us on 1x B200);
`tnd_paged::v4_decode_topk` does it in one, with one thread-block cluster per row.

`decode_topk_route` says when the op takes a lane, `decode_topk_cluster` how many CTAs share
a row. CPU only: both are host logic; the kernel's ids are checked against FlashInfer's chain
in tests/test_v4_decode_topk_gpu.py.
"""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import torch  # noqa: E402

from tnd.kernels.v4_index_score import (decode_topk_cluster, decode_topk_mode,  # noqa: E402
                                        decode_topk_route)

B200 = (10, 0)
WIDE = 65536          # the selecting graph's lane at ~200k tokens


class DecodeTopkRouteTest(unittest.TestCase):
    def test_the_wide_decode_lane_takes_the_cluster_op(self):
        for dt in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dt):
                self.assertEqual("cluster", decode_topk_route(dt, 512, WIDE, B200, True, 16, env={}))
                # Hopper holds clusters too
                self.assertEqual("cluster", decode_topk_route(dt, 512, WIDE, (9, 0), True, 8, env={}))
        # the switch keeps FlashInfer's chain; a typo raises instead of serving the other arm
        self.assertEqual("flashinfer", decode_topk_route(torch.float32, 512, WIDE, B200, True, 16,
                                                         env={"TND_V4_DECODE_TOPK": "flashinfer"}))
        self.assertEqual("cluster", decode_topk_mode({}))
        with self.assertRaises(ValueError):
            decode_topk_mode({"TND_V4_DECODE_TOPK": "clusters"})

    def test_what_the_op_cannot_take_keeps_flashinfer(self):
        f32 = torch.float32
        cases = {
            "Ada (no clusters)": dict(capability=(8, 9)),
            "no CUDA device": dict(capability=None),
            "a build without the op": dict(op_present=False),
            "no cluster fits": dict(max_cluster=0),
            "k past 2,048": dict(k=2049),
            "k past the row": dict(k=513, Kc=512),
            "a row of 2^24 entries": dict(Kc=1 << 24),
            "fp16 scores": dict(dtype=torch.float16),
        }
        base = dict(dtype=f32, k=512, Kc=WIDE, capability=B200, op_present=True, max_cluster=16)
        for name, change in cases.items():
            with self.subTest(case=name):
                a = {**base, **change}
                self.assertEqual("flashinfer", decode_topk_route(
                    a["dtype"], a["k"], a["Kc"], a["capability"], a["op_present"], a["max_cluster"],
                    env={}))
        # the boundaries themselves are taken: k = 2,048 and k = Kc
        self.assertEqual("cluster", decode_topk_route(f32, 2048, WIDE, B200, True, 16, env={}))
        self.assertEqual("cluster", decode_topk_route(f32, 512, 512, B200, True, 16, env={}))

    def test_cluster_size_follows_the_lane_and_the_clusters_the_gpu_holds(self):
        # clusters of each size a B200 runs at once (one GPC holds a cluster; illustrative)
        b200 = {1: 148, 2: 72, 4: 36, 8: 16, 16: 8}
        # about one CTA per 12,288 entries, at most 8: 65,536 -> 4, 131,072 -> 8, 32,768 -> 2
        self.assertEqual(4, decode_topk_cluster(4, 65536, b200, env={}))
        self.assertEqual(8, decode_topk_cluster(4, 131072, b200, env={}))
        self.assertEqual(2, decode_topk_cluster(4, 32768, b200, env={}))
        self.assertEqual(1, decode_topk_cluster(4, 16385, b200, env={}))
        # more rows than clusters of that size: halve until one wave holds them
        self.assertEqual(4, decode_topk_cluster(36, 65536, b200, env={}))
        self.assertEqual(2, decode_topk_cluster(37, 65536, b200, env={}))
        self.assertEqual(4, decode_topk_cluster(17, 131072, b200, env={}))
        self.assertEqual(1, decode_topk_cluster(512, 65536, b200, env={}))
        # a GPU without non-portable clusters, or without clusters at all
        self.assertEqual(4, decode_topk_cluster(4, 1 << 20, {1: 84, 2: 40, 4: 20}, env={}))
        self.assertEqual(1, decode_topk_cluster(4, 65536, {}, env={}))
        # the override, lowered to a size the device holds; not a power of two raises
        self.assertEqual(16, decode_topk_cluster(4, 65536, b200, env={"TND_V4_DECODE_TOPK_CLUSTER": "16"}))
        self.assertEqual(16, decode_topk_cluster(4, 65536, b200, env={"TND_V4_DECODE_TOPK_CLUSTER": "32"}))
        self.assertEqual(4, decode_topk_cluster(4, 65536, {1: 84, 2: 40, 4: 20},
                                                env={"TND_V4_DECODE_TOPK_CLUSTER": "16"}))
        with self.assertRaises(ValueError):
            decode_topk_cluster(4, 65536, b200, env={"TND_V4_DECODE_TOPK_CLUSTER": "3"})


if __name__ == "__main__":
    unittest.main()
