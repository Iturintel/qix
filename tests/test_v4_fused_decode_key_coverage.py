"""The fused decode compressor step records indexer key coverage.

`compressor_step` (tnd/kernels/v4_decode_fused.py) replaces `feed_planned` +
`write_planned`. `write_planned` also marks the blocks it stored entries into
(`_indexer_keyed`), and decode refuses to select past index_topk when a closed
block is unmarked. The fused step used to store entries without marking, so a
block first written during decode read as unkeyed. V4-Flash on 8xH200
(2026-09-24) died on exactly that: "1 of 27702 closed blocks have no persisted
indexer keys".

CPU: the Triton launch is replaced by a no-op, because what is under test is
the bookkeeping around it. The GPU parity test in test_v4_decode_fused.py
checks the same bits against the torch path with the real kernel.
"""
import unittest
from unittest import mock

import torch

from tnd.kernels import v4_decode_fused
from tnd.models.deepseek_v4_paged_compressor import V4PagedCompressor


class _NoLaunch:
    def __getitem__(self, grid):
        return lambda *args, **kwargs: None


RATIO, BLOCK, WIDTH = 4, 16, 8


def _comp(trash_block):
    # 4 rows x 3 blocks each, plus one trash block at the end.
    comp = V4PagedCompressor(n_layers=1, num_blocks=13, block_size=BLOCK,
                             ratio=RATIO, width=WIDTH, device="cpu", kmax_comp=4)
    comp.trash_block = trash_block
    return comp


def _step(comp, positions):
    bt = torch.arange(12).view(4, 3)
    plan = comp.plan(bt, positions, graph_safe=True)
    B = positions.numel()
    kv = torch.zeros(B, comp.coff * WIDTH)
    with mock.patch.object(v4_decode_fused, "_compressor_step_kernel",
                           _NoLaunch(), create=True):
        v4_decode_fused.compressor_step(
            comp, 0, plan, kv, kv.clone(), torch.zeros(RATIO, comp.coff * WIDTH),
            torch.ones(WIDTH), 1e-6, torch.ones(64, 4, dtype=torch.complex64),
            rd=8, rotate=False)
    return bt, plan


class FusedStepMarksClosedBlocksTest(unittest.TestCase):
    # Row 0 closes entry 4, the first entry of its SECOND block (position 19,
    # (19 + 1) % 4 == 0, entry 19 // 4 = 4 -> block index 4*4 // 16 = 1).
    # Row 1 closes an entry in its first block. Rows 2 and 3 do not close.
    POSITIONS = torch.tensor([19, 3, 17, 30])

    def _expect(self, bt):
        want = torch.zeros(13, dtype=torch.bool)
        want[bt[0, 1]] = True
        want[bt[1, 0]] = True
        return want

    def test_closed_rows_mark_their_block_via_the_trash_route(self):
        comp = _comp(trash_block=12)
        bt, _ = _step(comp, self.POSITIONS)
        got = comp._indexer_keyed.clone()
        got[12] = False                      # the trash block absorbs the open rows
        self.assertEqual(got.tolist(), self._expect(bt).tolist())

    def test_without_a_trash_block_it_marks_the_same_blocks(self):
        comp = _comp(trash_block=None)
        bt, _ = _step(comp, self.POSITIONS)
        self.assertEqual(comp._indexer_keyed.tolist(), self._expect(bt).tolist())

    def test_open_rows_never_mark_a_live_block(self):
        comp = _comp(trash_block=12)
        _step(comp, torch.tensor([1, 2, 17, 30]))    # nothing closes
        self.assertEqual(int(comp._indexer_keyed[:12].sum()), 0)

    def test_the_decode_read_guard_passes_after_a_fused_close(self):
        # What the refusal in deepseek_v4_attention.py computes, on the block
        # row 0 just opened: valid, and now keyed.
        comp = _comp(trash_block=12)
        bt, _ = _step(comp, self.POSITIONS)
        self.assertTrue(bool(comp.keyed(bt[0, 1:2])[0]))


if __name__ == "__main__":
    unittest.main()
