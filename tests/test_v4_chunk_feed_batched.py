"""`V4PagedCompressor.feed_chunk`: the batched form equals the serial reference.

The serial form (`_feed_chunk_serial`) is the arithmetic the model was proven
against (`tests/test_v4_prefill_paged.py`). This file pins the batched form to
it directly, on random data, for the shapes the batched form takes:

- the entries it returns (indices and vectors), and
- the ring state (m, l, acc) of EVERY block the chunk touches afterwards --
  a wrong ring is invisible until the next token pools a window with a piece
  missing, so it is checked here, not inferred from logits.

Covered: overlap (ratio 4, coff 2) and non-overlap (ratio 8, coff 1) lanes;
chunk starts aligned to a block, mid-block, and right after a block boundary;
chunks that end on a window boundary, mid-window, on a block boundary, and
inside a new block; a 2,048-token chunk like the server's; and the carried
head entry whose first half lives in the ring before the chunk.

Unaligned starts (2026-10-11): a chunk that starts mid-window -- the common
case once prompts share the scheduler's prefill budget -- is batched too; its
partial first window ("head") is pinned to the serial form like the rest.

Also: the shapes the batched form must refuse (start_pos 0, a chunk shorter
than one window) fall back to the serial form, and the environment switch
selects the serial form.

CPU only, seconds.
"""
from __future__ import annotations

import os
import sys
import time
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from tnd.models.deepseek_v4_paged_compressor import V4PagedCompressor  # noqa: E402

NL, BS, D = 2, 64, 16        # layers, block size, entry width
TOL = dict(rtol=1e-5, atol=1e-5)


def _lane(ratio, n_blocks=40, seed=0):
    torch.manual_seed(seed)
    c = V4PagedCompressor(NL, n_blocks, BS, ratio, D, device="cpu", dtype=torch.float32)
    return c


def _prefix(c, row, layer_row, p, ape):
    """Run positions 0..p-1 through the serial token feed so the ring holds a
    real carried state at p (as the arenas would after an earlier prefill)."""
    r, coff = c.ratio, c.coff
    kv = torch.randn(p, coff * D)
    sc = torch.randn(p, coff * D)
    c.feed_prefill(layer_row, row, kv, sc, ape, start_pos=0)


def _snapshot(c, layer_row, blocks):
    return [(c.m[layer_row, b].clone(), c.l[layer_row, b].clone(), c.acc[layer_row, b].clone())
            for b in blocks]


def _run_both(ratio, p, s, seed=1):
    """Return (serial_result, batched_result) where each is (js, vecs, ring snapshot)."""
    torch.manual_seed(seed)
    coff = 2 if ratio == 4 else 1
    ape = torch.randn(ratio, coff * D) * 0.1
    kv = torch.randn(s, coff * D)
    sc = torch.randn(s, coff * D)
    out = []
    n_blocks = (p + s) // BS + 2
    for batched in (False, True):
        c = _lane(ratio, n_blocks=n_blocks, seed=seed)
        row = torch.arange(c.num_blocks)                   # block i holds positions [i*BS, (i+1)*BS)
        _prefix(c, row, 0, p, ape)
        touched = sorted({int(row[q // BS]) for q in range(p, p + s)} | {int(row[(p - 1) // BS])})
        os.environ["TND_V4_CHUNK_FEED_BATCHED"] = "1" if batched else "0"
        try:
            js, vecs = c.feed_chunk(0, row, p, kv.clone(), sc.clone(), ape)
        finally:
            os.environ.pop("TND_V4_CHUNK_FEED_BATCHED", None)
        out.append((js, vecs, _snapshot(c, 0, touched), touched))
    return out


class BatchedEqualsSerial(unittest.TestCase):
    def _same(self, ratio, p, s):
        (js_a, v_a, ring_a, blocks), (js_b, v_b, ring_b, _) = _run_both(ratio, p, s)
        self.assertTrue(torch.equal(js_a, js_b), f"ratio {ratio} p {p} s {s}: entry indices differ: {js_a} vs {js_b}")
        torch.testing.assert_close(v_b, v_a, **TOL, msg=lambda m: f"ratio {ratio} p {p} s {s}: entries: {m}")
        for b, (ma, la, aa), (mb, lb, ab) in zip(blocks, ring_a, ring_b):
            self.assertTrue(torch.equal(torch.isfinite(ma), torch.isfinite(mb)),
                            f"ratio {ratio} p {p} s {s}: block {b} m finiteness differs")
            fin = torch.isfinite(ma)
            torch.testing.assert_close(mb[fin], ma[fin], **TOL, msg=lambda m: f"block {b} m: {m}")
            torch.testing.assert_close(lb, la, **TOL, msg=lambda m: f"block {b} l: {m}")
            torch.testing.assert_close(ab, aa, **TOL, msg=lambda m: f"block {b} acc: {m}")

    # ---- overlap lane (ratio 4, coff 2): the CSA layers and the indexer lane
    def test_overlap_block_aligned_start_ends_on_window(self):
        self._same(4, 64, 64)

    def test_overlap_mid_block_start(self):
        self._same(4, 24, 100)

    def test_overlap_start_right_after_boundary_tail_mid_window(self):
        self._same(4, 68, 77)

    def test_overlap_ends_on_block_boundary(self):
        self._same(4, 32, 96)

    def test_overlap_tail_opens_new_block(self):
        self._same(4, 32, 97)

    def test_overlap_one_window(self):
        self._same(4, 128, 4)

    def test_overlap_one_window_plus_tail(self):
        self._same(4, 128, 6)

    def test_overlap_server_chunk(self):
        self._same(4, 2048, 2048)

    def test_overlap_server_chunk_odd_start(self):
        self._same(4, 2048 + 64 * 3, 2048)

    # ---- overlap lane, chunk starts mid-window (the head case)
    def test_overlap_unaligned_mid_block(self):
        self._same(4, 66, 64)

    def test_overlap_unaligned_one_token_head(self):
        self._same(4, 63, 70)

    def test_overlap_unaligned_head_ends_on_block_boundary(self):
        self._same(4, 61, 200)

    def test_overlap_unaligned_head_then_tail_only(self):
        self._same(4, 66, 5)

    def test_overlap_unaligned_head_exactly(self):
        self._same(4, 66, 2)                      # falls back: shorter than a window

    def test_overlap_unaligned_server_chunk(self):
        self._same(4, 65, 2048)

    def test_overlap_unaligned_server_chunk_odd_start(self):
        self._same(4, 2048 + 64 * 3 + 1, 2048)

    def test_overlap_unaligned_ends_on_block_boundary(self):
        self._same(4, 67, 128 - 67 + 64)

    # ---- overlap lane, a head and a tail only, ACROSS a block boundary.
    # 2026-10-12, DeepSeek-V4-Flash served under the prefill-admission cap
    # (one benchmark run): ``s >= r`` passes the batched form's
    # precondition, the head (``r - off`` rows) completes window w0, and the
    # ``s - h < r`` rows left form no full window -- ``m_w`` is empty. With no
    # block boundary inside the chunk nothing reads it (the
    # ``head_then_tail_only`` shapes above); with one, the inner block's ring
    # update gathered ``m_w[kk, 0]`` from the empty tensor:
    #   IndexError: index is out of bounds for dimension with size 0
    # Every (off, s) with ``r <= s < 2r - off`` that crosses the boundary:
    def test_overlap_head_and_tail_only_across_a_block_boundary(self):
        for p in (61, 62, 63):                     # off = 1, 2, 3 before the 64 boundary
            for s in range(4, 8 - p % 4):
                with self.subTest(p=p, s=s):
                    self._same(4, p, s)

    def test_overlap_head_and_tail_only_across_a_block_boundary_late(self):
        self._same(4, 2048 + 64 * 3 + 62, 5)      # the same shape deep in a prompt (2302 .. 2306 crosses 2304)

    def test_plain_head_and_tail_only_across_a_block_boundary(self):
        # coff 1 never reads m_w for the inner blocks; pinned so it stays so
        for p, s in ((61, 8), (58, 12), (57, 13)):
            with self.subTest(p=p, s=s):
                self._same(8, p, s)

    # ---- non-overlap lane (ratio 8, coff 1)
    def test_plain_block_aligned(self):
        self._same(8, 64, 128)

    def test_plain_mid_block_with_tail(self):
        self._same(8, 16, 93)

    def test_plain_ends_on_block_boundary(self):
        self._same(8, 8, 120)

    def test_plain_one_window(self):
        self._same(8, 64, 8)

    def test_plain_long(self):
        self._same(8, 128, 1024)

    # ---- non-overlap lane, chunk starts mid-window
    def test_plain_unaligned_mid_block(self):
        self._same(8, 67, 128)

    def test_plain_unaligned_small_start(self):
        self._same(8, 9, 93)

    def test_plain_unaligned_head_then_tail_only(self):
        self._same(8, 62, 8)

    def test_plain_unaligned_head_ends_on_block_boundary(self):
        self._same(8, 57, 100)

    def test_plain_unaligned_long(self):
        self._same(8, 133, 1024)

    # ---- preconditions and the switch
    def test_refuses_start_pos_zero(self):
        c = _lane(4)
        self.assertFalse(c._chunk_batched_ok(0, 64))

    def test_accepts_unaligned_start(self):
        c = _lane(4)
        self.assertTrue(c._chunk_batched_ok(66, 64))

    def test_refuses_chunk_shorter_than_a_window(self):
        c = _lane(4)
        self.assertFalse(c._chunk_batched_ok(64, 3))

    def test_env_switch_selects_serial(self):
        c = _lane(4)
        os.environ["TND_V4_CHUNK_FEED_BATCHED"] = "0"
        try:
            self.assertFalse(c._chunk_batched_ok(64, 64))
        finally:
            os.environ.pop("TND_V4_CHUNK_FEED_BATCHED", None)
        self.assertTrue(c._chunk_batched_ok(64, 64))


class BatchedIsFewerOps(unittest.TestCase):
    """Not a speed claim about a GPU; a check that the batched form does not
    scale its op count with the number of entries. CPU time of both forms on a
    2,048-token chunk is printed for the record."""

    def test_op_count_does_not_grow_with_entries(self):
        ratio, p = 4, 2048
        ape = torch.randn(ratio, 2 * D) * 0.1
        times = {}
        for batched in (False, True):
            c = _lane(ratio, n_blocks=80)
            row = torch.arange(c.num_blocks)
            _prefix(c, row, 0, p, ape)
            kv = torch.randn(2048, 2 * D); sc = torch.randn(2048, 2 * D)
            os.environ["TND_V4_CHUNK_FEED_BATCHED"] = "1" if batched else "0"
            try:
                t0 = time.perf_counter()
                c.feed_chunk(0, row, p, kv, sc, ape)
                times["batched" if batched else "serial"] = time.perf_counter() - t0
            finally:
                os.environ.pop("TND_V4_CHUNK_FEED_BATCHED", None)
        print(f"\n[feed_chunk 2048 tokens, ratio 4, CPU] serial {times['serial']*1000:.1f} ms, "
              f"batched {times['batched']*1000:.1f} ms, "
              f"ratio {times['serial']/max(times['batched'],1e-9):.0f}x", flush=True)
        self.assertLess(times["batched"] * 5, times["serial"])


if __name__ == "__main__":
    unittest.main()
