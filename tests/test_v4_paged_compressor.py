"""The paged compressor must equal the torch reference, not approximate it.

`V4PagedCompressor` replaces `CompressorState` -- a per-sequence Python tensor
that `tnd_serve` wiped every time it interleaved a warmup call at position 0 --
with a running softmax addressed by block id. The arithmetic is reorganised, so
it needs proving against what it replaces.

TWO ORACLES, both already in the tree and both authoritative:

    compress_prefill      pools a whole sequence in one shot
    compress_decode_step  pools incrementally, one token at a time

The paged form must agree with both, at ratio 4 (overlapping, coff 2) and ratio
128 (plain, coff 1), across a window boundary and across a BLOCK boundary. The
block boundary is the interesting one: with overlap, feeding window j opens
entry j+1, and when window j ends a block that entry lives in the next block --
which the server has not allocated yet.

WHY THE `-inf` FILL DOES NOT APPEAR HERE. `overlap_transform` fills window 0's
absent predecessor slots with `-inf` so softmax gives them zero weight. In the
running form an absent slot never contributes at all. Entry 0 is where those two
descriptions have to produce the same number, so it is tested by name.

No GPU: every tensor here is CPU fp32.
"""
from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch                                                            # noqa: E402

from tnd.kernels.v4_compress import (CompressorState, coff_for_ratio,   # noqa: E402
                                     compress_decode_step, compress_prefill)
from tnd.models.deepseek_v4_paged_compressor import V4PagedCompressor   # noqa: E402

WIDTH = 8          # entry width; small so failures are readable
BLOCK_SIZE = 128   # V4 requires block_size % max_ratio == 0


def _inputs(ratio: int, s: int, seed: int = 0):
    """`wkv_c(x)` and `wgate(x)` for `s` tokens, plus the learned `ape`."""
    torch.manual_seed(seed)
    w = coff_for_ratio(ratio) * WIDTH
    kv = torch.randn(s, w, dtype=torch.float32)
    score = torch.randn(s, w, dtype=torch.float32)
    ape = torch.randn(ratio, w, dtype=torch.float32)
    return kv, score, ape


def _row(n_blocks: int) -> torch.Tensor:
    """A block table row with deliberately non-contiguous, non-zero ids, so an
    off-by-one in the addressing lands somewhere visible."""
    return torch.tensor([7, 3, 11, 5, 2, 9][:n_blocks], dtype=torch.int32)


def _paged(ratio: int, n_blocks: int = 6):
    return V4PagedCompressor(n_layers=2, num_blocks=16, block_size=BLOCK_SIZE,
                             ratio=ratio, width=WIDTH, device="cpu",
                             dtype=torch.float32)


class PrefillParityTest(unittest.TestCase):
    """Against `compress_prefill`, which pools the whole sequence at once."""

    def _check(self, ratio: int, s: int, seed: int = 0):
        kv, score, ape = _inputs(ratio, s, seed)
        pooled, _, _, _ = compress_prefill(kv.unsqueeze(0), score.unsqueeze(0),
                                           ape, ratio, WIDTH)
        pc = _paged(ratio)
        got = pc.feed_prefill(1, _row(6), kv, score, ape)
        self.assertEqual(s // ratio, len(got),
                         f"expected {s // ratio} complete entries, got {len(got)}")
        for j, entry in got:
            torch.testing.assert_close(entry, pooled[0, j], rtol=1e-5, atol=1e-6,
                                       msg=lambda m, j=j: f"entry {j}: {m}")

    def test_ratio_4_one_window(self):
        self._check(4, 4)

    def test_ratio_4_entry_zero_has_no_predecessor_window(self):
        """The `-inf` fill and "never contributed" must give the same number."""
        kv, score, ape = _inputs(4, 8)
        pooled, _, _, _ = compress_prefill(kv.unsqueeze(0), score.unsqueeze(0),
                                           ape, 4, WIDTH)
        pc = _paged(4)
        got = dict(pc.feed_prefill(0, _row(6), kv, score, ape))
        torch.testing.assert_close(got[0], pooled[0, 0], rtol=1e-5, atol=1e-6)

    def test_ratio_4_many_windows(self):
        self._check(4, 64)

    def test_ratio_4_across_a_block_boundary(self):
        """Entry j+1 lands in the next block exactly when window j ends one."""
        self._check(4, BLOCK_SIZE + 16)

    def test_ratio_4_across_two_block_boundaries(self):
        self._check(4, 2 * BLOCK_SIZE + 4)

    def test_ratio_128_one_window(self):
        self._check(128, 128)

    def test_ratio_128_is_a_whole_block(self):
        """`entries_per_block` is 1 at ratio 128, so every entry is a boundary."""
        self._check(128, 2 * BLOCK_SIZE)

    def test_a_partial_trailing_window_emits_nothing(self):
        """`compress_prefill` returns the leftovers as `tail_*` rather than an
        entry. Emitting one early would pool a window that is not full."""
        kv, score, ape = _inputs(4, 10)          # 2 full windows + 2 tokens
        pc = _paged(4)
        got = pc.feed_prefill(0, _row(6), kv, score, ape)
        self.assertEqual([0, 1], [j for j, _ in got])

    def test_different_layers_do_not_share_accumulators(self):
        """One arena holds every layer at this ratio; a missing layer stride
        would make them overwrite each other."""
        kv, score, ape = _inputs(4, 16)
        kv2 = kv * -1.0
        pc = _paged(4)
        a = dict(pc.feed_prefill(0, _row(6), kv, score, ape))
        b = dict(pc.feed_prefill(1, _row(6), kv2, score, ape))
        for j in a:
            torch.testing.assert_close(a[j], -b[j], rtol=1e-5, atol=1e-6)


class DecodeParityTest(unittest.TestCase):
    """Against `compress_decode_step`, the stateful incremental reference."""

    def _check(self, ratio: int, s: int):
        kv, score, ape = _inputs(ratio, s, seed=3)
        st = CompressorState(1, ratio, WIDTH, dtype=torch.float32)
        ref = {}
        for i in range(s):
            out = compress_decode_step(st, kv[i].view(1, 1, -1),
                                       score[i].view(1, 1, -1), ape, i)
            if out is not None:
                ref[i // ratio] = out[0, 0]
        pc = _paged(ratio)
        got = dict(pc.feed_prefill(0, _row(6), kv, score, ape))
        self.assertEqual(sorted(ref), sorted(got))
        for j in ref:
            torch.testing.assert_close(got[j], ref[j], rtol=1e-5, atol=1e-6,
                                       msg=lambda m, j=j: f"entry {j}: {m}")

    def test_ratio_4(self):
        self._check(4, 32)

    def test_ratio_4_across_a_block_boundary(self):
        self._check(4, BLOCK_SIZE + 8)

    def test_ratio_128(self):
        self._check(128, 256)


class StatelessnessTest(unittest.TestCase):
    """The property the whole rewrite exists for."""

    def test_a_position_zero_call_on_other_blocks_does_not_disturb_a_sequence(self):
        """What the server actually did: interleave a warmup call at position 0
        while a sequence was decoding. The old code reset on `positions[0] == 0`
        and wiped the live window."""
        kv, score, ape = _inputs(4, 32)
        row = _row(6)
        other = torch.tensor([1, 4], dtype=torch.int32)   # disjoint block ids

        clean = _paged(4)
        want = dict(clean.feed_prefill(0, row, kv, score, ape))

        pc = _paged(4)
        got = {}
        for i in range(32):
            r = pc.feed(0, row, i, kv[i], score[i], ape)
            if r is not None:
                got[r[0]] = r[1]
            # a warmup token at position 0 on someone else's blocks
            pc.feed(0, other, 0, torch.randn(2 * WIDTH), torch.randn(2 * WIDTH), ape)
        self.assertEqual(sorted(want), sorted(got))
        for j in want:
            torch.testing.assert_close(got[j], want[j], rtol=1e-5, atol=1e-6)

    def test_the_compressor_holds_no_sequence_identity(self):
        """A single accumulator arena serves every sequence, keyed only by the
        block ids its caller passes."""
        pc = _paged(4)
        for attr in vars(pc):
            self.assertNotIn("seq", attr.lower(),
                             f"{attr} looks like per-sequence state")


class AddressingTest(unittest.TestCase):

    def test_a_block_size_that_does_not_divide_by_the_ratio_is_refused(self):
        """A window straddling two blocks leaves the entry with no block to live
        in -- the same rule `V4PagedKVCache` enforces for the entry pools."""
        with self.assertRaises(ValueError) as cm:
            V4PagedCompressor(1, 4, 16, 128, WIDTH, device="cpu")
        self.assertIn("straddle", str(cm.exception))

    def test_an_entry_past_the_block_table_is_refused_not_clamped(self):
        pc = _paged(4)
        with self.assertRaises(IndexError):
            pc.entry_block(torch.tensor([7], dtype=torch.int32),
                           BLOCK_SIZE // 4 + 1)

    def test_entry_offset_and_block_agree_with_the_pool_layout(self):
        pc = _paged(4)
        row = _row(6)
        self.assertEqual(BLOCK_SIZE // 4, pc.entries_per_block)
        # the last entry of block 0, then the first of block 1
        last = BLOCK_SIZE // 4 - 1
        self.assertEqual(int(row[0]), pc.entry_block(row, last))
        self.assertEqual(last, pc.entry_offset(last))
        self.assertEqual(int(row[1]), pc.entry_block(row, last + 1))
        self.assertEqual(0, pc.entry_offset(last + 1))

    def test_the_accumulator_cost_is_three_vectors_per_open_entry(self):
        """The reason this design was chosen over buffering the tokens."""
        pc = _paged(4)
        self.assertEqual(3 * 2 * 16 * 2 * WIDTH * 4, pc.nbytes())


class ClosedRingIsEmptyTest(unittest.TestCase):
    """A sequence's accumulator arena is a function of its tokens alone,
    whichever path fed them.

    The seed paths (`seed_prefill`, its batched twin, the fused prefill
    kernel) write only the still-OPEN entries; a slot no entry has opened is
    the empty softmax (m = -inf, l = 0, acc = 0). The sequential feeders used
    to leave a CLOSED entry's final state in its ring slot -- harmless for
    attention (the slot is reset when the next entry opens there) but visible
    to a prefix-cache sharer, which carries the whole block ring. Since
    2026-09-16 every feeder clears the slot on close, so full prefill ==
    prefix + suffix byte for byte (`test_v4_prefix_cache`). Checked here at
    the compressor level, block by block, for all four feeders."""

    LENGTHS = (32, BLOCK_SIZE + 8, 2 * BLOCK_SIZE)

    def _seeded(self, ratio, s, kv, score, ape):
        pc = _paged(ratio)
        pc.seed_prefill(0, _row(6), kv, score, ape, s)
        return pc

    def _assert_same_arena(self, got, want, what):
        for name in ("m", "l", "acc"):
            a, b = getattr(got, name), getattr(want, name)
            self.assertTrue(torch.equal(torch.isfinite(a), torch.isfinite(b)),
                            f"{what}: {name} -inf pattern differs from the seed")
            fin = torch.isfinite(a)
            torch.testing.assert_close(a[fin], b[fin], rtol=1e-5, atol=1e-5,
                                       msg=lambda m, n=name: f"{what}: {n}: {m}")

    def test_token_by_token_feed_equals_the_seed(self):
        for ratio in (4, 128):
            for s in self.LENGTHS:
                kv, score, ape = _inputs(ratio, s)
                pc = _paged(ratio)
                for i in range(s):
                    pc.feed(0, _row(6), i, kv[i], score[i], ape)
                self._assert_same_arena(pc, self._seeded(ratio, s, kv, score, ape),
                                        f"feed, ratio {ratio}, {s} tokens")

    def test_planned_feed_equals_the_seed(self):
        """`plan` + `feed_planned`: the torch twin of the decode kernel."""
        for ratio in (4, 128):
            for s in self.LENGTHS:
                kv, score, ape = _inputs(ratio, s)
                pc = _paged(ratio)
                bt = _row(6).view(1, -1)
                for i in range(s):
                    plan = pc.plan(bt, torch.tensor([i]))
                    pc.feed_planned(0, plan, kv[i:i + 1], score[i:i + 1], ape)
                self._assert_same_arena(pc, self._seeded(ratio, s, kv, score, ape),
                                        f"feed_planned, ratio {ratio}, {s} tokens")

    def test_batched_feed_equals_the_seed(self):
        for ratio in (4, 128):
            for s in self.LENGTHS:
                kv, score, ape = _inputs(ratio, s)
                pc = _paged(ratio)
                bt = _row(6).view(1, -1)
                for i in range(s):
                    pc.feed_batched(0, bt, torch.tensor([i]), kv[i:i + 1],
                                    score[i:i + 1], ape)
                self._assert_same_arena(pc, self._seeded(ratio, s, kv, score, ape),
                                        f"feed_batched, ratio {ratio}, {s} tokens")

    def test_seed_then_chunk_equals_the_seed(self):
        """A prefix seed followed by `feed_chunk` for the rest -- the chunked
        prefill's compressor half -- must land where one seed of the whole
        prompt lands."""
        for ratio in (4, 128):
            for s, cut in ((BLOCK_SIZE + 8, 40), (2 * BLOCK_SIZE, BLOCK_SIZE),
                           (2 * BLOCK_SIZE, BLOCK_SIZE + 4)):
                kv, score, ape = _inputs(ratio, s)
                pc = _paged(ratio)
                pc.seed_prefill(0, _row(6), kv[:cut], score[:cut], ape, cut)
                pc.feed_chunk(0, _row(6), cut, kv[cut:], score[cut:], ape)
                self._assert_same_arena(pc, self._seeded(ratio, s, kv, score, ape),
                                        f"seed({cut}) + feed_chunk, ratio {ratio}, {s} tokens")


if __name__ == "__main__":
    unittest.main(verbosity=2)


class BatchedPrefillWritesTest(unittest.TestCase):
    """`write_entries_prefill_batched` / `seed_prefill_batched` leave the arenas
    exactly where the per-sequence `write_entries_prefill` / `seed_prefill` loop does."""

    def _run(self, ratio, width=32, B=5, S=300, seed=0):
        import copy
        from tnd.models.deepseek_v4_paged_compressor import V4PagedCompressor
        torch.manual_seed(seed)
        block = 128
        nb = 4 * B + 1
        comp = V4PagedCompressor(n_layers=2, num_blocks=nb, block_size=block, ratio=ratio,
                                 width=width, device="cpu", dtype=torch.float32,
                                 entry_dtype=torch.float32)
        comp.m.copy_(torch.randn_like(comp.m)); comp.l.copy_(torch.rand_like(comp.l))
        comp.acc.copy_(torch.randn_like(comp.acc)); comp.entries.copy_(torch.randn_like(comp.entries))
        ref = copy.deepcopy(comp)
        comp.trash_block = nb - 1
        bt = torch.arange(4 * B).view(B, 4)
        lengths = torch.tensor([300, 1, 129, 256, 77][:B])
        coff = comp.coff
        kv = torch.randn(B, S, coff * width); sc = torch.randn(B, S, coff * width)
        ape = torch.randn(ratio, coff * width)
        K = S // ratio
        pooled = torch.randn(B, K, width)
        # reference: the loop
        for b in range(B):
            lb = int(lengths[b])
            if lb // ratio:
                ref.write_entries_prefill(1, bt[b], pooled[b, :lb // ratio])
            ref.seed_prefill(1, bt[b], kv[b, :lb], sc[b, :lb], ape, lb)
        comp.write_entries_prefill_batched(1, bt, pooled, lengths // ratio)
        comp.seed_prefill_batched(1, bt, kv, sc, ape, lengths)
        # live blocks equal (the trash block may hold anything)
        live = slice(0, nb - 1)
        self.assertTrue(torch.equal(comp.entries[:, live], ref.entries[:, live]), "entries")
        for name in ("m", "l", "acc"):
            a, b_ = getattr(comp, name)[:, live], getattr(ref, name)[:, live]
            fin = torch.isfinite(b_)
            self.assertTrue(torch.equal(fin, torch.isfinite(a)), name + " finiteness")
            torch.testing.assert_close(a[fin], b_[fin], rtol=1e-5, atol=1e-5, msg=name)
        self.assertTrue(torch.equal(comp.entries[0], ref.entries[0]), "other layer row untouched")

    def test_overlap_ratio_4(self):
        self._run(4)

    def test_ratio_128(self):
        self._run(128)

    def test_needs_trash_block(self):
        from tnd.models.deepseek_v4_paged_compressor import V4PagedCompressor
        comp = V4PagedCompressor(1, 4, 128, 4, 16, device="cpu")
        with self.assertRaises(RuntimeError):
            comp.write_entries_prefill_batched(0, torch.arange(4).view(1, 4), torch.zeros(1, 2, 16), torch.tensor([2]))
