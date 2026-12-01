"""`V4PagedCompressor.note_select_faults`: the device-side fault counters of a captured
selecting step (row H1).

On CUDA the count is one Triton launch (`count_select_faults`, atomic adds) instead of
torch's ``(valid & ~keyed[blocks]).sum()``, whose multi-block reduce put a memset node in
the 4-row selecting graph and made its launch 0.36 ms of host time on 1x B200. Both forms
count the same thing; this CPU test pins that contract on the torch form the kernel is
checked against (tests/test_v4_select_faults_gpu.py).
"""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import torch  # noqa: E402

from tnd.models.deepseek_v4_paged_compressor import V4PagedCompressor  # noqa: E402


def _lane(nblocks: int) -> V4PagedCompressor:
    lane = object.__new__(V4PagedCompressor)
    lane._indexer_keyed = torch.zeros(nblocks, dtype=torch.bool)
    lane.select_faults = torch.zeros(2, dtype=torch.int64)
    return lane


class SelectFaultsCountTest(unittest.TestCase):
    def test_unkeyed_scored_entries_and_overflowed_rows_add_up(self):
        lane = _lane(8)
        lane._indexer_keyed[[0, 1, 2, 5]] = True
        valid = torch.tensor([[True, True, True, False], [True, True, False, False]])
        blocks = torch.tensor([[0, 3, 4, 3], [5, 6, 0, 0]])
        # row 0: blocks 3 and 4 unkeyed (the masked 3 does not count); row 1: block 6
        lane.note_select_faults({"ent_valid": valid, "ent_blocks": blocks,
                                 "overflow": torch.tensor([False, True])})
        self.assertEqual([3, 1], lane.select_faults.tolist())
        # counters accumulate across steps; no overflow entry counts nothing there
        lane.note_select_faults({"ent_valid": valid, "ent_blocks": blocks})
        self.assertEqual([6, 1], lane.select_faults.tolist())

    def test_an_empty_or_fully_keyed_plan_adds_nothing(self):
        lane = _lane(4)
        lane.note_select_faults({"ent_valid": torch.zeros(3, 0, dtype=torch.bool),
                                 "ent_blocks": torch.zeros(3, 0, dtype=torch.long)})
        lane._indexer_keyed.fill_(True)
        lane.note_select_faults({"ent_valid": torch.ones(2, 5, dtype=torch.bool),
                                 "ent_blocks": torch.randint(0, 4, (2, 5)),
                                 "overflow": torch.zeros(2, dtype=torch.bool)})
        self.assertEqual([0, 0], lane.select_faults.tolist())


if __name__ == "__main__":
    unittest.main()
