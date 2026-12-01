"""The fp8 window arena: what it stores, what it costs, and that reading it back
gives the same attention as bf16.

WHY THIS EXISTS. The window is 81% of V4's KV bytes (5,632 KiB of the 6.76 MiB a
block costs on V4-Flash), so it is the only arena whose dtype materially changes
how many sequences fit. `TND_V4_KV_FP8` does NOT do this: it round-trips the
COMPRESSOR entries through fp8 and stores the result back in bf16
(`fp8_round_trip` returns `y.to(x.dtype)`), costing accuracy and speed and saving
nothing. `TND_V4_WINDOW_FP8` changes what the arena IS.
"""
from __future__ import annotations

import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from tnd.models.deepseek_v4_paged_window import (  # noqa: E402
    FP8_WINDOW_BLOCK, V4PagedWindow, window_fp8_enabled)

# V4-Flash's real proportions: 512 wide, 64 rotated -> 448 = 7 blocks of 64.
W, RD, L, NB, BS = 512, 64, 2, 4, 8


def _win(fp8: bool, width: int = W, rope: int = RD) -> V4PagedWindow:
    return V4PagedWindow(L, NB, BS, width, device="cpu", dtype=torch.bfloat16,
                         fp8=fp8, rope_dim=rope)


class LayoutTest(unittest.TestCase):
    """What the arena is made of."""

    def test_the_fp8_arena_is_three_tensors_of_the_right_dtypes(self):
        w = _win(True)
        pay, sc, rope = w.arenas()
        self.assertEqual(pay.dtype, torch.float8_e4m3fn)
        self.assertEqual(sc.dtype, torch.uint8)
        self.assertEqual(rope.dtype, torch.bfloat16)
        n_slots = NB * BS + 1
        self.assertEqual(tuple(pay.shape), (L, n_slots, W - RD))
        self.assertEqual(tuple(sc.shape), (L, n_slots, (W - RD) // FP8_WINDOW_BLOCK))
        self.assertEqual(tuple(rope.shape), (L, n_slots, RD))

    def test_the_saving_is_the_one_the_sizer_promises(self):
        """583 bytes a slot against 1,024 -- 1.76x. If this moves, the auto
        sizer hands out the wrong number of blocks."""
        bf, f8 = _win(False), _win(True)
        self.assertEqual(bf.nbytes() / (L * (NB * BS + 1)), 2 * W)
        self.assertEqual(f8.nbytes() / (L * (NB * BS + 1)),
                         (W - RD) + (W - RD) // FP8_WINDOW_BLOCK + 2 * RD)
        self.assertAlmostEqual(bf.nbytes() / f8.nbytes(), 1024 / 583, places=2)

    def test_the_flag_is_off_by_default_and_leaves_one_bf16_arena(self):
        saved = os.environ.pop("TND_V4_WINDOW_FP8", None)
        try:
            self.assertFalse(window_fp8_enabled())
        finally:
            if saved is not None:
                os.environ["TND_V4_WINDOW_FP8"] = saved
        w = _win(False)
        self.assertFalse(w.fp8)
        self.assertEqual(len(w.arenas()), 1)
        self.assertEqual(w.pool.dtype, torch.bfloat16)

    def test_a_width_that_does_not_divide_is_refused_not_rounded(self):
        """A ragged last block would need a ragged scale row, and both kernels
        index the scale as `d // block`."""
        with self.assertRaises(ValueError) as cm:
            V4PagedWindow(L, NB, BS, 128, device="cpu", fp8=True, rope_dim=16)
        self.assertIn("does not divide", str(cm.exception))

    def test_a_toy_width_narrower_than_one_block_becomes_one_block(self):
        w = V4PagedWindow(L, NB, BS, 48, device="cpu", fp8=True, rope_dim=16)
        self.assertEqual(w.scale_block, 32)
        self.assertEqual(tuple(w.scale.shape)[-1], 1)


class RoundTripTest(unittest.TestCase):
    """Write bf16, read bf16, with fp8 in between."""

    def setUp(self):
        torch.manual_seed(7)
        self.kv = (torch.randn(6, W) * 3).to(torch.bfloat16)
        self.slots = torch.tensor([0, 3, 7, -1, 11, 2])
        self.bf, self.f8 = _win(False), _win(True)
        self.bf.write(1, self.slots, self.kv)
        self.f8.write(1, self.slots, self.kv)
        self.read = self.slots.clamp(min=0).view(1, 6)
        self.valid = torch.ones(1, 6, dtype=torch.bool)

    def _pair(self):
        return (self.bf.read_planned(1, self.read, self.valid).float(),
                self.f8.read_planned(1, self.read, self.valid).float())

    def test_read_planned_returns_bf16_whatever_the_arena_stores(self):
        self.assertEqual(self.f8.read_planned(1, self.read, self.valid).dtype,
                         torch.bfloat16)

    def test_the_rotated_tail_is_bit_exact(self):
        """The reference quantises `kv[..., :-rd]` only: rotated dims carry
        position, so they stay bf16."""
        a, b = self._pair()
        self.assertTrue(torch.equal(a[..., W - RD:], b[..., W - RD:]))

    def test_the_payload_is_quantised_but_close(self):
        a, b = self._pair()
        pa, pb = a[..., :W - RD], b[..., :W - RD]
        self.assertFalse(torch.equal(pa, pb))
        rel = (pa - pb).abs() / pa.abs().clamp(min=1e-3)
        self.assertLess(float(rel.mean()), 0.05)   # e4m3 with a per-64 scale

    def test_an_invalid_slot_goes_to_the_trash_and_disturbs_no_row(self):
        """Row 3's slot is -1. Every other row must read back what it wrote."""
        a, b = self._pair()
        for r in (0, 1, 2, 4, 5):
            rel = ((a[0, r] - b[0, r]).abs() / a[0, r].abs().clamp(min=1e-3))
            self.assertLess(float(rel.mean()), 0.05, f"row {r} was disturbed")

    def test_valid_false_masks_to_zero(self):
        z = torch.zeros(1, 6, dtype=torch.bool)
        out = self.f8.read_planned(1, self.read, z)
        self.assertEqual(float(out.abs().max()), 0.0)

    def test_the_quantiser_agrees_with_the_arena(self):
        """`quant` is what the torch write uses and what the Triton store must
        reproduce; pin it against a direct dequantisation."""
        q, sc, rope = self.f8.quant(self.kv)
        back = self.f8.dequant(q, sc, rope)
        direct = self.f8.read_planned(1, self.read, self.valid)
        # row order: slots [0,3,7,trash,11,2] -- compare the rows that landed
        for r in (0, 1, 2, 4, 5):
            self.assertTrue(torch.equal(back[r], direct[0, r]),
                            f"row {r}: quant/dequant disagrees with the arena")


class AttentionReadTest(unittest.TestCase):
    """The attention twin must accept the arena in its stored form."""

    def test_the_cpu_twin_dequantises_table_one(self):
        from tnd.kernels.v4_sparse_attn_split import sparse_attn_2src
        torch.manual_seed(11)
        T, H = 2, 4
        w = _win(True)
        kv = (torch.randn(8, W) * 2).to(torch.bfloat16)
        w.write(0, torch.arange(8), kv)
        q = (torch.randn(T, H, W) * 0.5).to(torch.bfloat16)
        idx1 = torch.arange(8).view(1, 8).expand(T, 8).contiguous()
        sink = torch.zeros(H)
        fp8_out = sparse_attn_2src(
            q, w.pool[0], idx1, None, None, sink,
            t1_scale=w.scale[0], t1_rope=w.rope[0],
            t1_rope_dim=RD, t1_scale_block=w.scale_block).float()
        deq = w.dequant(w.pool[0], w.scale[0], w.rope[0])
        ref = sparse_attn_2src(q, deq, idx1, None, None, sink).float()
        self.assertTrue(torch.allclose(fp8_out, ref, atol=1e-3),
                        f"max diff {float((fp8_out - ref).abs().max())}")

    def test_fp8_attention_tracks_bf16_attention(self):
        """The whole point: the same answer, within fp8's own rounding."""
        from tnd.kernels.v4_sparse_attn_split import sparse_attn_2src
        torch.manual_seed(13)
        T, H = 2, 4
        bf, f8 = _win(False), _win(True)
        kv = (torch.randn(8, W) * 2).to(torch.bfloat16)
        bf.write(0, torch.arange(8), kv)
        f8.write(0, torch.arange(8), kv)
        q = (torch.randn(T, H, W) * 0.5).to(torch.bfloat16)
        idx1 = torch.arange(8).view(1, 8).expand(T, 8).contiguous()
        sink = torch.zeros(H)
        a = sparse_attn_2src(q, bf.pool[0], idx1, None, None, sink).float()
        b = sparse_attn_2src(
            q, f8.pool[0], idx1, None, None, sink,
            t1_scale=f8.scale[0], t1_rope=f8.rope[0],
            t1_rope_dim=RD, t1_scale_block=f8.scale_block).float()
        rel = (a - b).abs().mean() / a.abs().mean().clamp(min=1e-6)
        self.assertLess(float(rel), 0.05, f"fp8 attention drifted {float(rel):.4f}")


class RefusalTest(unittest.TestCase):
    """The combinations the engine will not serve."""

    def test_the_fp8_window_stands_down_under_mtp(self):
        """Spec-vs-serial losslessness (`tests/test_v4_mtp_spec.py`) holds in
        bf16 and fails under the quantised arena, and nobody has explained why
        yet. Until someone does, a model with an MTP block keeps a bf16 window
        and the runner says so -- and the byte accounting must agree, or the
        sizer hands out blocks for an arena that was never allocated."""
        import inspect

        from tnd.models.deepseek_v4_runner import V4ForCausalLM
        win = inspect.getsource(V4ForCausalLM._window)
        self.assertIn("window_fp8_enabled", win)
        self.assertIn("n_mtp_layers", win)
        self.assertIn("win_fp8 = False", win)
        rows = inspect.getsource(V4ForCausalLM._window_row_bytes)
        self.assertIn("n_mtp_layers", rows,
                      "the accounting must take the same fallback as the allocator")


class AccountingTest(unittest.TestCase):
    """The sizer and the allocator must agree, or the card is over- or
    under-committed."""

    def test_the_config_twin_matches_the_allocated_bytes(self):
        from tnd.config import _v4_window_row_bytes
        n_slots = L * (NB * BS + 1)
        for fp8 in (False, True):
            os.environ["TND_V4_WINDOW_FP8"] = "1" if fp8 else "0"
            try:
                w = _win(fp8)
                self.assertEqual(_v4_window_row_bytes(W, RD if fp8 else 0, 2),
                                 w.nbytes() // n_slots,
                                 f"sizer disagrees with the arena (fp8={fp8})")
            finally:
                os.environ.pop("TND_V4_WINDOW_FP8", None)


if __name__ == "__main__":
    unittest.main()
