"""A world of 1 is no layout: `tnd.serve` drops `TND_EP_WORLD_SIZE=1` (and its rank 0, and the TP
twins) before anything reads them.

Until 2026-11-10 a world of 1 wired the EP dispatcher, attached the C++ convoy and made `tnd-serve`
skip the model's profile. One B200 served 279.4 out tok/s at c64 with it against 290.7 without
(auto-config optimality review, 2026-11-10, D4). The C++ halves of the fix
are tested in tests/test_serve_auto.cpp (AWorldOfOneIsNoLayout) and
tests/convoy/test_convoy_coordinator.cpp (AWorldOfOneAttachesOnlyOnRequest).

    PYTHONPATH=python python3 -m pytest tests/test_serve_world_of_one.py -v
"""
from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

from tnd.serve import drop_trivial_layout_env  # noqa: E402


class WorldOfOne(unittest.TestCase):

    def test_a_world_of_one_and_its_rank_are_dropped(self):
        env = {"TND_EP_WORLD_SIZE": "1", "TND_EP_RANK": "0", "OTHER": "x"}
        self.assertEqual(drop_trivial_layout_env(env), ["TND_EP_WORLD_SIZE", "TND_EP_RANK"])
        self.assertEqual(env, {"OTHER": "x"})

    def test_the_tp_twins_too(self):
        env = {"TND_TP_WORLD_SIZE": "1", "TND_TP_RANK": "0"}
        self.assertEqual(drop_trivial_layout_env(env), ["TND_TP_WORLD_SIZE", "TND_TP_RANK"])
        self.assertEqual(env, {})

    def test_a_real_world_and_its_rank_zero_stay(self):
        env = {"TND_EP_WORLD_SIZE": "2", "TND_EP_RANK": "0"}
        self.assertEqual(drop_trivial_layout_env(env), [])
        self.assertEqual(env, {"TND_EP_WORLD_SIZE": "2", "TND_EP_RANK": "0"})

    def test_a_nonzero_rank_stays(self):
        env = {"TND_EP_RANK": "1"}
        self.assertEqual(drop_trivial_layout_env(env), [])

    def test_the_rig_keeps_its_world_of_one(self):
        env = {"TND_EP_WORLD_SIZE": "1", "TND_EP_RANK": "0", "TND_EP_WORLD1": "1"}
        self.assertEqual(drop_trivial_layout_env(env), [])
        self.assertEqual(env["TND_EP_WORLD_SIZE"], "1")


if __name__ == "__main__":
    unittest.main()
