"""`tnd.dsa_index.decode_score_route`: which score kernel and which top-k the selecting
decode step takes, by lane width (row G1).

Past 16,384 entries (65,536 tokens at ratio 4) the lane takes FlashInfer's wide top-k.
Its score came from the Triton gather kernel only, 0.61 ms of a 10.1 ms step at 4 rows x
204,800 tokens on 1x B200. ``TND_V4_WIDE_SCORE_TC=1`` gives those lanes the tcgen05
score the narrower lanes already use. CPU only: the route is host logic.
"""
from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from tnd.dsa_index import decode_score_route, wide_score_tc_on  # noqa: E402
from tnd.kernels.v4_index_score import TOPK_FLAT_MAX_KC  # noqa: E402

WIDE = 65536          # the selecting graph's lane at ~200k tokens


class DecodeScoreRouteTest(unittest.TestCase):
    def test_wide_lane_scores_on_tcgen05_when_switched_on(self):
        on = dict(wide_ok=True, has_n_vis=True, tc_ok=True)
        self.assertEqual(("tc", "wide"), decode_score_route(WIDE, wide_tc=True, **on))
        self.assertEqual(("gather", "wide"), decode_score_route(WIDE, wide_tc=False, **on))
        with mock.patch.dict(os.environ, {"TND_V4_WIDE_SCORE_TC": "1"}):
            self.assertTrue(wide_score_tc_on())
            self.assertEqual(("tc", "wide"), decode_score_route(WIDE, **on))
        with mock.patch.dict(os.environ, {"TND_V4_WIDE_SCORE_TC": "0"}):
            self.assertEqual(("gather", "wide"), decode_score_route(WIDE, **on))
        # unset: on (the default since 2026-11-22)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TND_V4_WIDE_SCORE_TC", None)
            self.assertTrue(wide_score_tc_on())
            self.assertEqual(("tc", "wide"), decode_score_route(WIDE, **on))

    def test_the_last_narrow_width_keeps_the_key_route(self):
        on = dict(wide_ok=True, has_n_vis=True, tc_ok=True, wide_tc=False)
        # 16,384 entries: one program holds the row, the int64-key top-k; tcgen05 as before
        self.assertEqual(("tc", "key"), decode_score_route(TOPK_FLAT_MAX_KC, **on))
        self.assertEqual(("gather", "wide"), decode_score_route(TOPK_FLAT_MAX_KC + 1, **on))
        # no FlashInfer top-k here: a wide lane keeps the key route (torch topk + sort)
        self.assertEqual(("tc", "key"), decode_score_route(WIDE, wide_ok=False, has_n_vis=True,
                                                          tc_ok=True, wide_tc=True))

    def test_no_tcgen05_without_n_vis_or_on_an_older_gpu(self):
        # the tcgen05 kernel masks by n_vis; without it (a caller passing only `valid`), or
        # below sm_100 / without Gluon, every width keeps the Triton gather kernel
        for Kc in (4096, WIDE):
            with self.subTest(Kc=Kc):
                self.assertEqual("gather", decode_score_route(Kc, wide_ok=True, has_n_vis=False,
                                                              tc_ok=True, wide_tc=True)[0])
                self.assertEqual("gather", decode_score_route(Kc, wide_ok=True, has_n_vis=True,
                                                              tc_ok=False, wide_tc=True)[0])


if __name__ == "__main__":
    unittest.main()
