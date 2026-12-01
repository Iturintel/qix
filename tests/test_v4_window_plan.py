"""The decode step's window plan in one launch (`tnd.kernels.v4_window_plan`,
row 1), CPU only.

`plan_window_mirror` is the kernel's statements in torch, line for line. These tests check that
it gives the same three tensors as the torch chain the stack ran before
(`V4PagedWindow.plan_window(graph_safe=True)` + the int32 index list), for a window store with
and without planes. The kernel itself against both: tests/test_v4_kernels_interpreter.py
(``TRITON_INTERPRET=1``) and the GPU check in the plan.

    python -m pytest tests/test_v4_window_plan.py -q
"""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))

import torch  # noqa: E402

from tnd.kernels import v4_window_plan as wp  # noqa: E402
from tnd.models.deepseek_v4_paged_window import V4PagedWindow  # noqa: E402


class _Store:
    """The attributes and methods of `V4PagedWindow` the window plan reads."""
    plan_window = V4PagedWindow.plan_window
    slots_for_positions_batched = V4PagedWindow.slots_for_positions_batched
    store_slots = V4PagedWindow.store_slots

    def __init__(self, block_size, planes=0, b2p=None, trash=0):
        self.block_size, self.planes, self.b2p, self.trash = block_size, planes, b2p, trash
        self._slot_memo = None


def _same(test, store, bt, pos, W):
    want = wp.plan_window_reference(store, bt, pos, W)
    got = wp.plan_window_mirror(store, bt, pos, W)
    for name, a, b in zip(("ws", "wv", "ws32"), got, want):
        test.assertEqual(a.dtype, b.dtype, name)
        test.assertTrue(torch.equal(a, b), f"{name}: {a} != {b}")
    return got


class WindowPlanTest(unittest.TestCase):
    def test_planes_map_slots_and_padding_is_minus_one(self):
        # 16-token blocks, a 24-token window, block -> plane map with holes (-> trash row)
        bs, W, nb = 16, 24, 12
        b2p = torch.full((nb + 1,), -1, dtype=torch.long)
        b2p[[2, 3, 5, 7, 9]] = torch.tensor([0, 1, 2, 3, 4])
        store = _Store(bs, planes=5, b2p=b2p, trash=5 * bs)
        bt = torch.tensor([[2, 3, 5, 7, 9, 0],
                           [5, 7, 9, 2, 3, 0],
                           [9, 4, 2, 3, 0, 0]], dtype=torch.long)
        # row 0 at its first token (23 padding lanes), row 1 on a block edge, row 2 across
        # a block with no plane (block 4 -> the trash row)
        pos = torch.tensor([0, 31, 40], dtype=torch.long)
        ws, wv, ws32 = _same(self, store, bt, pos, W)
        self.assertEqual(int(wv[0].sum()), 1)
        self.assertTrue(bool((ws[0, 1:] == -1).all()))
        self.assertTrue(bool((ws[2] == store.trash).any()))

    def test_clamped_column_negative_id_and_no_planes(self):
        # graph-safe clamp: a position past the table's last column reads that column;
        # a -1 block id under planes is -1, without planes it stays the raw product
        bs, W = 4, 8
        bt = torch.tensor([[1, 2, -1], [3, 4, 5]], dtype=torch.int32)
        pos = torch.tensor([13, 30], dtype=torch.long)
        _same(self, _Store(bs), bt, pos, W)
        b2p = torch.tensor([-1, 0, 1, 2, -1, 3, -1], dtype=torch.long)
        _same(self, _Store(bs, planes=4, b2p=b2p, trash=4 * bs), bt, pos, W)

    def test_cpu_tensors_never_take_the_kernel(self):
        # the stack asks `fused_ok` before every launch: a CPU step keeps the torch chain
        bt = torch.zeros(2, 4, dtype=torch.long)
        self.assertFalse(wp.fused_ok(_Store(16), bt, torch.zeros(2, dtype=torch.long)))


if __name__ == "__main__":
    unittest.main()
