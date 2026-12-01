"""The fused indexer top-k on a GPU: `topk_flat_from_keys` (one Triton launch)
against the two launches it replaces, ``key.topk(k)`` + `select_flat_from_keys`.

`topk_flat_from_keys` takes the int64 keys the decode score kernel writes
(`tnd.dsa_index.low_index_key`: score bits in the high word, ``2^32 - 1 - entry``
in the low word) and writes the int32 attention-arena flat ids of the top ``k``,
``-1`` = none. It writes them in ENTRY order; ``topk`` gives SCORE order. So the
check is per row: the same multiset of ids (the ``-1`` count included). Every
block table here gives each row distinct blocks, so a flat id names one entry
and an equal id set is an equal entry set.

Pinned:
  * Kc in {16, 511, 512, 2048, 3250, 4096, 8192}, k = 512 (Kc < k included),
    B in {1, 16, 64, 128}; and 16,384 / 16,385, the two sides of
    `TOPK_FLAT_MAX_KC` (past it the call takes ``topk`` + select);
  * rows of exact ties (four distinct values, and all-zero rows), so the k-th
    score is tied and the lower-entry rule decides who gets in;
  * ``valid = False`` (-inf) entries with the valid count above and below k,
    as a prefix and scattered; an all-invalid row;
  * +inf (taken first, written as -1), -0.0 beside +0.0 (folded, and not);
  * block tables narrower than the entries (``n_cols``): those entries are -1;
  * padding a row wider with invalid entries gives the same ids in the same
    places -- the property `topk_low_index` exists for (MTP spec vs serial),
    also when the padding crosses `TOPK_FLAT_MAX_KC` (16,000 + 385);
  * -NaN rows short of k entries at or above -inf: every slot written (the
    output starts as a sentinel);
  * a CUDA-graph capture replays equal to the eager call.

Timing (CUDA events, median), fused vs ``topk`` + `select_flat_from_keys`:

    python3 tests/test_v4_topk_flat_gpu.py --bench
"""
from __future__ import annotations

import contextlib
import os
import sys
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

CUDA = torch.cuda.is_available()
RATIO, BS, EPB, K = 4, 128, 32, 512                  # V4 ratio-4 lane, block 128
KCS = (16, 511, 512, 2048, 3250, 4096, 8192, 16384, 16385)   # 16,385: past the cap
BATCHES = (1, 16, 64, 128)


def _keys(score, valid, fold=True):
    from tnd.dsa_index import low_index_key
    s = score.masked_fill(~valid, float("-inf"))
    if fold:                                         # the score kernel's -0.0 fold
        s = torch.where(s == 0, torch.zeros_like(s), s)
    return low_index_key(s)


def _table(B, Kc, g, narrow=False):
    cols = -(-Kc * RATIO // BS)
    if narrow:
        cols = max(1, cols // 3)
    return torch.stack([torch.randperm(4 * cols + 8, generator=g)[:cols]
                        for _ in range(B)]).to(torch.int32)


def _rows(B, Kc, g):
    """One row kind per ``b % 6``: distinct, tied, all zero (+-0.0), few valid,
    tied with scattered holes, +-inf and negatives. Row 0 all valid, row 1 none."""
    score = torch.randn(B, Kc, generator=g)
    n = torch.randint(0, Kc + 1, (B,), generator=g)
    valid = torch.arange(Kc).view(1, -1) < n.view(-1, 1)
    vals = torch.tensor([-1.0, 0.0, 0.25, 0.5])
    for b in range(B):
        kind = b % 6
        if kind in (1, 4):
            score[b] = vals[torch.randint(0, 4, (Kc,), generator=g)]
        if kind == 2:
            score[b] = 0.0
        if kind in (1, 2):                           # mixed-sign zeros
            z = (score[b] == 0) & (torch.rand(Kc, generator=g) < 0.5)
            score[b][z] = -0.0
        if kind == 3:
            valid[b] = torch.arange(Kc) < int(torch.randint(0, min(K, Kc) + 1, (1,), generator=g))
        if kind == 4:
            valid[b] = torch.rand(Kc, generator=g) < 0.7
        if kind == 5:
            score[b] = -score[b].abs()
            hot = torch.randint(0, Kc, (3,), generator=g)
            score[b, hot[0]] = float("inf")
            score[b, hot[1]] = float("-inf")
    valid[0] = True
    if B > 1:
        valid[1] = False
    return score, valid


@contextlib.contextmanager
def _sentinel_outputs():
    """``torch.empty`` that starts full of -777, so a slot the kernel never
    writes shows in its output."""
    empty = torch.empty
    with mock.patch.object(torch, "empty", lambda *a, **kw: empty(*a, **kw).fill_(-777)):
        yield


def _neg_nan_rows(Kc, g):
    """Rows of the two -NaN patterns (bits 0xFFC00000, 0xFFFFFFFF), which key
    below -inf: rows 0-2 and 4-5 hold fewer than k entries at or above -inf,
    row 3 more than k finite entries (`test_v4_topk_entries_gpu`'s rows)."""
    a, b = 0xFFC00000 - (1 << 32), -1                  # the -NaNs as int32
    score = torch.randn(6, Kc, generator=g)
    bits = score.view(torch.int32)
    bits[0, 100:] = a
    bits[1, 100:] = b
    score[2, 100:150] = float("-inf")
    bits[2, 150::2] = a
    bits[2, 151::2] = b
    bits[3, ::7] = b
    bits[3, 3::11] = a
    bits[4] = b
    score[5, :300] = float("-inf")
    bits[5, 300:] = a
    return score


def _ref(key, bt):
    from tnd.kernels.v4_index_score import select_flat_from_keys
    top, _ = key.topk(min(K, key.shape[1]), dim=-1)
    return select_flat_from_keys(top, bt, RATIO, BS, EPB)


def _fused(key, bt, k=K):
    from tnd.kernels.v4_index_score import topk_flat_from_keys
    return topk_flat_from_keys(key, k, bt, RATIO, BS, EPB)


@unittest.skipUnless(CUDA, "needs CUDA + Triton")
class TopkFlatTest(unittest.TestCase):

    def _check(self, got, want, what):
        self.assertEqual(want.shape, got.shape, what)
        self.assertEqual(torch.int32, got.dtype, what)
        bad = (got.sort(-1).values != want.sort(-1).values).any(-1)
        if bad.any():
            b = int(bad.nonzero()[0])
            g, w = set(got[b].tolist()), set(want[b].tolist())
            self.fail(f"{what}: {int(bad.sum())} rows differ; row {b}: "
                      f"{sorted(g - w)[:8]} not wanted, {sorted(w - g)[:8]} missing")

    def test_same_ids_as_topk_then_select(self):
        for Kc in KCS:
            for B in BATCHES:
                g = torch.Generator().manual_seed(Kc * 1000 + B)
                score, valid = _rows(B, Kc, g)
                key = _keys(score, valid).cuda()
                for narrow in (False, True):
                    bt = _table(B, Kc, g, narrow).cuda()
                    self._check(_fused(key, bt), _ref(key, bt),
                                f"Kc={Kc} B={B} narrow={narrow}")

    def test_unfolded_negative_zero_orders_below_positive_zero(self):
        # the kernel orders keys as integers: an unfolded -0.0 sits below +0.0, as in topk
        for Kc in (2048, 4096):
            g = torch.Generator().manual_seed(Kc)
            score = torch.where(torch.rand(16, Kc, generator=g) < 0.5, 0.0, -0.0)
            score[:, :100] = 1.0
            key = _keys(score, torch.ones_like(score, dtype=torch.bool), fold=False).cuda()
            bt = _table(16, Kc, g).cuda()
            self._check(_fused(key, bt), _ref(key, bt), f"unfolded Kc={Kc}")

    def test_the_tie_at_the_threshold_goes_to_the_lowest_entries(self):
        # 100 entries above, then 2,000 equal scores: exactly entries 0..411 of the tie get in
        Kc = 4096
        score = torch.zeros(1, Kc)
        above = torch.arange(3000, 3100)
        score[0, above] = 1.0
        key = _keys(score, torch.ones_like(score, dtype=torch.bool)).cuda()
        bt = torch.arange(Kc * RATIO // BS, dtype=torch.int32).view(1, -1).cuda()
        got = _fused(key, bt)[0].long()
        want = torch.cat([torch.arange(K - 100), above]).cuda()           # identity table
        self.assertTrue(torch.equal(got, want.sort().values), "entry order, lowest ties first")

    def test_negative_nan_rows_fill_every_slot(self):
        # A -NaN keys below -inf. With fewer than k keys at or above -inf's the
        # row's last slots go to -NaN entries, as ``topk`` on the keys gives;
        # the -inf shortcut once left them unwritten.
        for Kc in (600, 3300):
            g = torch.Generator().manual_seed(Kc)
            score = _neg_nan_rows(Kc, g)
            bt = _table(6, Kc, g).cuda()
            for valid in (torch.ones_like(score, dtype=torch.bool),
                          torch.rand(score.shape, generator=g) < 0.9):
                key = _keys(score, valid).cuda()
                with _sentinel_outputs():
                    got = _fused(key, bt)
                what = f"-NaN Kc={Kc} mask={not bool(valid.all())}"
                self.assertFalse((got == -777).any(), f"{what}: unwritten slots")
                self._check(got, _ref(key, bt), what)

    def test_padding_wider_changes_nothing(self):
        # MTP: the verify step and the serial step see one row at two lane widths
        for Kc, pad in ((300, 212), (300, 3800), (2048, 2048), (3250, 846), (16000, 385)):
            g = torch.Generator().manual_seed(Kc + pad)
            score, valid = _rows(16, Kc, g)
            wide_s = torch.cat([score, torch.randn(16, pad, generator=g)], 1)
            wide_v = torch.cat([valid, torch.zeros(16, pad, dtype=torch.bool)], 1)
            bt = _table(16, Kc + pad, g).cuda()
            a = _fused(_keys(score, valid).cuda(), bt)
            b = _fused(_keys(wide_s, wide_v).cuda(), bt)
            w = a.shape[1]
            self.assertTrue(torch.equal(b[:, :w], a), f"Kc={Kc} pad={pad}")
            self.assertTrue((b[:, w:] == -1).all(), f"Kc={Kc} pad={pad}")

    def test_k_above_kc_and_empty(self):
        g = torch.Generator().manual_seed(1)
        score, valid = _rows(4, 16, g)
        key = _keys(score, valid).cuda()
        bt = _table(4, 16, g).cuda()
        self.assertEqual((4, 16), tuple(_fused(key, bt, k=10_000).shape))
        self.assertEqual((0, 16), tuple(_fused(key[:0], bt[:0]).shape))

    def test_a_captured_launch_replays_equal(self):
        B, Kc = 64, 4096
        g = torch.Generator().manual_seed(7)
        score, valid = _rows(B, Kc, g)
        key = _keys(score, valid).cuda()
        bt = _table(B, Kc, g).cuda()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            _fused(key, bt)
        torch.cuda.current_stream().wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = _fused(key, bt)
        for seed in (8, 9):
            score, valid = _rows(B, Kc, torch.Generator().manual_seed(seed))
            key.copy_(_keys(score, valid))
            graph.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(out, _fused(key, bt)))
            self._check(out, _ref(key, bt), f"replay seed={seed}")


def _bench(reps=50, samples=21):
    """Median us per call, fused vs topk + select, on rows of randn scores with
    the last 20 % of the lane invalid (a bucket-padded decode lane). "eager"
    times back-to-back Python calls (CPU launch cost included); "graph" times
    ``reps`` calls captured in one CUDA graph (GPU time, as the captured
    decode step runs them)."""
    def median_us(fn, graph):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(s)
        run = lambda: [fn() for _ in range(reps)]          # noqa: E731
        if graph:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                run()
            run = g.replay
        times = []
        for _ in range(samples):
            a, z = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            run()
            z.record()
            torch.cuda.synchronize()
            times.append(a.elapsed_time(z) * 1e3 / reps)
        return sorted(times)[len(times) // 2]
    print(f"{torch.cuda.get_device_name(0)}, k={K}, median us per call")
    print(f"{'Kc':>5} {'B':>4} | {'eager: topk+sel':>15} {'fused':>6} | {'graph: topk+sel':>15} {'fused':>6}")
    for Kc in (2048, 4096, 8192):
        for B in (64, 128):
            g = torch.Generator().manual_seed(Kc + B)
            score = torch.randn(B, Kc, generator=g)
            valid = torch.arange(Kc).view(1, -1) < int(Kc * 0.8)
            key = _keys(score, valid).cuda()
            bt = _table(B, Kc, g).cuda()
            t = [median_us(f, gr) for gr in (False, True)
                 for f in (lambda: _ref(key, bt), lambda: _fused(key, bt))]
            print(f"{Kc:>5} {B:>4} | {t[0]:>15.1f} {t[1]:>6.1f} | {t[2]:>15.1f} {t[3]:>6.1f}")


if __name__ == "__main__":
    if "--bench" in sys.argv:
        _bench()
    else:
        unittest.main()
