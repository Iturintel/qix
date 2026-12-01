"""The compressor shadow sized by request slots, as the MTP server builds it.
CPU only (the GPU twin is `CompressorStepTest.test_slot_shadow_*` in
test_v4_decode_fused.py).

WHY THIS EXISTS (M0 step 8). Since
`2657492e` the shadow has one row per request slot, ``[layers, slots + 1, coff,
W]``, while the arena has one per block, ``[layers, blocks, coff, W]``. The fused
step (`compressor_step`) took the shadow's layer offset from the arena, so it
refused any shadow not shaped like the arena: the first MTP verify step on a
GPU raised "the shadow must have the arena's shape and strides". Its tests
built the shadow with ``alloc_shadow()`` (the block count) and keyed it by
first block id, so the shape the server builds was never run.

The torch path (`feed_planned` / `carry_planned`) indexes the shadow by slot
and is the reference. Here it runs once with a block-shaped shadow keyed by
first block id and once with a slot-shaped shadow keyed by slot; the arenas
must come out identical, and each request's shadow row must hold the same
state in both.
"""
from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

torch.set_grad_enabled(False)


WIDTH, B, N_SLOTS, STEPS, SEED = 64, 5, 9, 10, 3   # 9 slot rows vs 15 blocks


def _pair(ratio):
    """Two compressors with the same random arena: ``blk`` with a block-shaped
    shadow, ``slt`` with ``N_SLOTS`` rows. Shadow rows hold the same random
    state under the map first block -> slot."""
    from tnd.models.deepseek_v4_paged_compressor import V4PagedCompressor
    width, n_slots, seed = WIDTH, N_SLOTS, SEED
    torch.manual_seed(seed)
    nb = 3 * B
    make = lambda: V4PagedCompressor(n_layers=2, num_blocks=nb, block_size=128,  # noqa: E731
                                     ratio=ratio, width=width, device="cpu", kmax_comp=4)
    blk, slt = make(), make()
    for c in (blk, slt):
        torch.manual_seed(seed)
        c.m.copy_(torch.randn_like(c.m).abs() * -1)
        c.l.copy_(torch.rand_like(c.l) + 0.1)
        c.acc.copy_(torch.randn_like(c.acc))
    blk.alloc_shadow()
    slt.alloc_shadow(n_slots)
    bt = torch.arange(nb).view(B, 3)[:, torch.randperm(3)].contiguous()
    slots = torch.randperm(n_slots - 1)[:B]          # never the trash row
    for name in ("shadow_m", "shadow_l", "shadow_acc"):
        state = torch.randn(2, B, blk.coff, width)
        if name == "shadow_m":
            state = -state.abs()
        elif name == "shadow_l":
            state = state.abs() + 0.1
        getattr(blk, name)[:, bt[:, 0]] = state
        getattr(slt, name)[:, slots] = state
    return blk, slt, bt, slots


class SlotShapedShadowTorchPathTest(unittest.TestCase):

    def _run(self, ratio):
        width, n_slots = WIDTH, N_SLOTS
        blk, slt, bt, slots = _pair(ratio)
        trash_before = [getattr(slt, n)[:, n_slots - 1].clone()
                        for n in ("shadow_m", "shadow_l", "shadow_acc")]
        ape = torch.randn(ratio, blk.coff * width)
        pos0 = torch.tensor([0, 3, 127, 128, 255, 129])[:B]
        row = 1                                       # layer 1: the layer offset matters
        saw = set()
        for step in range(STEPS):
            plan = blk.plan(bt, pos0 + step, graph_safe=True)
            kv = torch.randn(B, blk.coff * width)
            sc = torch.randn(B, blk.coff * width)
            rej = (torch.rand(B) < 0.5).to(torch.uint8)
            saw |= set(rej.tolist())
            e_blk = blk.feed_planned(row, plan, kv, sc, ape, shadow=(bt[:, 0], rej))
            e_slt = slt.feed_planned(row, plan, kv, sc, ape, shadow=(slots, rej))
            self.assertTrue(torch.equal(e_blk, e_slt), f"step {step}: closed entries differ")
        self.assertEqual({0, 1}, saw, "both restoring and plain rows ran")
        for name in ("m", "l", "acc"):
            self.assertTrue(torch.equal(getattr(blk, name), getattr(slt, name)), name)
        for i, name in enumerate(("shadow_m", "shadow_l", "shadow_acc")):
            a = getattr(blk, name)[:, bt[:, 0]]
            b = getattr(slt, name)[:, slots]
            self.assertTrue(torch.equal(a, b), name)
            self.assertTrue(torch.equal(getattr(slt, name)[:, n_slots - 1], trash_before[i]),
                            name + ": the trash row is untouched")

    def test_ratio4(self):
        self._run(4)

    def test_ratio128(self):
        self._run(128)


class ShadowArgsTest(unittest.TestCase):
    """What the fused step checks before launch (`_shadow_args`)."""

    def _comp(self, nb=12):
        from tnd.models.deepseek_v4_paged_compressor import V4PagedCompressor
        return V4PagedCompressor(n_layers=3, num_blocks=nb, block_size=128, ratio=4,
                                 width=64, device="cpu", kmax_comp=4)

    def test_a_slot_shaped_shadow_takes_its_own_layer_offset(self):
        from tnd.kernels.v4_decode_fused import _shadow_args
        c = self._comp()
        c.alloc_shadow(5)                     # 4 slots + trash, the arena has 12 blocks
        plan = {"slot": torch.zeros(2, dtype=torch.int32)}
        shm, _, _, sslot, rej, base = _shadow_args(
            c, 2, plan, (torch.tensor([3, 0]), torch.tensor([1, 0])))
        self.assertIs(shm, c.shadow_m)
        self.assertEqual(2 * 5 * c.coff * 64, base, "layer 2 of a 5-row shadow")
        self.assertNotEqual(2 * c.m.stride(0), base, "not the arena's layer offset")
        self.assertEqual((torch.int32, torch.uint8), (sslot.dtype, rej.dtype))

    def test_a_block_shaped_shadow_still_works(self):
        from tnd.kernels.v4_decode_fused import _shadow_args
        c = self._comp()
        c.alloc_shadow()
        *_, base = _shadow_args(c, 1, {"slot": torch.zeros(1, dtype=torch.int32)},
                                (torch.tensor([0]), torch.tensor([0])))
        self.assertEqual(c.m.stride(0), base)

    def test_a_shadow_of_another_width_is_refused(self):
        from tnd.kernels.v4_decode_fused import _shadow_args
        c = self._comp()
        c.alloc_shadow(5)
        c.shadow_m = torch.zeros(3, 5, c.coff, 32)
        with self.assertRaisesRegex(ValueError, "must match the arena"):
            _shadow_args(c, 0, {"slot": torch.zeros(1, dtype=torch.int32)},
                         (torch.tensor([0]), torch.tensor([0])))

    def test_no_shadow_uses_the_arena_as_unread_pointers(self):
        from tnd.kernels.v4_decode_fused import _shadow_args
        c = self._comp()
        plan = {"slot": torch.zeros(1, dtype=torch.int32)}
        shm, shl, shacc, sslot, rej, base = _shadow_args(c, 1, plan, None)
        self.assertIs(shm, c.m)
        self.assertIs(sslot, plan["slot"])
        self.assertEqual(0, base)


if __name__ == "__main__":
    unittest.main()
