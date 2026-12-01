"""The prefill top-k on a GPU: `topk_entries` (one Triton launch) against the
torch chain it replaces, ``masked_fill`` + `tnd.dsa_index.topk_low_index` + the
isinf sentinel (`select_blocks_decode`, road A's ``where``).

`topk_entries` reads the fp32 score row, builds the `low_index_key` order in
registers and writes the selected entry numbers (plus an offset) in ENTRY
order; the torch chain gives SCORE order. So each row is checked twice:
  * the same multiset of ids as `select_blocks_decode` (the ``-1`` count
    included), the independent reference;
  * the exact tensor of the entry-order form: the winners of `topk_low_index`
    sorted by entry, ``-1`` where the winning score is +-inf. That pins where
    every ``-1`` lands.

Pinned:
  * widths 16 / 512 / 513 / 3,300 / 4,096 / 16,384 / 16,385 (past
    `TOPK_FLAT_MAX_KC`: ``topk_low_index`` + sort), rows 1 / 64 / 8,192, k = 512;
    with ``valid`` and with the mask already in the scores (road A's form);
  * rows of heavy ties (exact 0.0 beside -0.0, four distinct values), the
    k-th score tied; all-masked rows; fewer visible entries than k; scattered
    masks; +-inf scores (written as -1); rows far from normal (the search's
    starting bracket misses); -NaN rows short of k entries at or above -inf
    (every slot written, outputs started as a sentinel);
  * ``offset`` and the ``flat`` arena rows (`entry_rows`);
  * padding a row wider with masked entries changes nothing (MTP), also
    across `TOPK_FLAT_MAX_KC`; a CUDA-graph capture replays equal to eager;
  * the roads: `index_select_prefill` and `select_blocks_shared_keys` return
    the sets and the ``-1`` places they returned before.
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
K = 512
WIDTHS = (16, 512, 513, 3300, 4096, 16384, 16385, 36864, 49153)
ROWS = (1, 64, 8192)
INF = float("inf")


def _rows(B, Kc, seed):
    """One row kind per ``b % 6``: distinct, tied (all valid), all +-0.0, fewer
    visible than k, scattered mask, +-inf among negatives. Row 0 all valid,
    row 1 none."""
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(seed)
    kind = (torch.arange(B, device=dev) % 6).view(-1, 1)
    score = torch.randn(B, Kc, device=dev, generator=g)
    tied = torch.tensor([-1.0, 0.0, 0.25, 0.5], device=dev)[
        torch.randint(0, 4, (B, Kc), device=dev, generator=g)]
    score = torch.where(kind == 1, tied, score)
    score = torch.where(kind == 2, torch.zeros_like(score), score)
    flip = (score == 0) & (torch.rand(B, Kc, device=dev, generator=g) < 0.5)
    score = torch.where(flip, -torch.zeros_like(score), score)            # -0.0
    hot = torch.randint(0, Kc, (B, 2), device=dev, generator=g)
    infs = (-score.abs()).scatter(1, hot[:, :1], INF).scatter(1, hot[:, 1:], -INF)
    score = torch.where(kind == 5, infs, score)
    js = torch.arange(Kc, device=dev).view(1, -1)
    n = torch.randint(0, Kc + 1, (B, 1), device=dev, generator=g)
    n_few = torch.randint(0, min(K, Kc) + 1, (B, 1), device=dev, generator=g)
    valid = js < torch.where(kind == 3, n_few, n)
    valid = torch.where(kind == 4, torch.rand(B, Kc, device=dev, generator=g) < 0.7, valid)
    valid = valid | (kind == 1) | (kind == 5)
    valid[0] = True
    if B > 1:
        valid[1] = False
    return score, valid


@contextlib.contextmanager
def _sentinel_outputs():
    """``torch.empty`` / ``empty_like`` that start full of -777, so a slot the
    kernel never writes shows in its output."""
    empty, like = torch.empty, torch.empty_like
    with mock.patch.object(torch, "empty", lambda *a, **kw: empty(*a, **kw).fill_(-777)), \
            mock.patch.object(torch, "empty_like", lambda *a, **kw: like(*a, **kw).fill_(-777)):
        yield


def _neg_nan_rows(Kc, g):
    """CPU rows of the two -NaN patterns (bits 0xFFC00000, 0xFFFFFFFF), which
    key below -inf: rows 0-2 and 4-5 hold fewer than k entries at or above
    -inf, row 3 more than k finite entries."""
    a, b = 0xFFC00000 - (1 << 32), -1                  # the -NaNs as int32
    score = torch.randn(6, Kc, generator=g)
    bits = score.view(torch.int32)
    bits[0, 100:] = a
    bits[1, 100:] = b
    score[2, 100:150] = -INF
    bits[2, 150::2] = a
    bits[2, 151::2] = b
    bits[3, ::7] = b
    bits[3, 3::11] = a
    bits[4] = b
    score[5, :300] = -INF
    bits[5, 300:] = a
    return score


def _old(score, valid, k, offset=0):
    """The torch chain: `select_blocks_decode`, plus the offset road A adds."""
    from tnd.dsa_index import select_blocks_decode
    sel = select_blocks_decode(score, valid, k)
    return torch.where(sel >= 0, sel + offset, sel)


def _entry_order_ref(score, valid, k, offset=0):
    """`topk_low_index`'s winners sorted by entry, -1 where the score is +-inf."""
    from tnd.dsa_index import topk_low_index
    vals, idx = topk_low_index(score.masked_fill(~valid, -INF), min(k, score.shape[1]))
    idx, order = idx.sort(dim=-1)
    inf = torch.isinf(vals.gather(-1, order))
    return torch.where(inf, torch.full_like(idx, -1), idx + offset)


def _new(score, valid, k=K, offset=0, flat=None, n_vis=None):
    from tnd.kernels.v4_index_score import topk_entries
    return topk_entries(score, k, valid=valid, offset=offset, flat=flat, n_vis=n_vis)


@unittest.skipUnless(CUDA, "needs CUDA + Triton")
class TopkEntriesTest(unittest.TestCase):

    def _check(self, got, score, valid, what, k=K, offset=0):
        want = _old(score, valid, k, offset)
        self.assertEqual(want.shape, got.shape, what)
        self.assertEqual(torch.int64, got.dtype, what)
        bad = (got.sort(-1).values != want.sort(-1).values).any(-1)
        if bad.any():
            b = int(bad.nonzero()[0])
            g, w = set(got[b].tolist()), set(want[b].tolist())
            self.fail(f"{what}: {int(bad.sum())} rows select another set; row {b}: "
                      f"{sorted(g - w)[:8]} not wanted, {sorted(w - g)[:8]} missing")
        self.assertTrue(torch.equal(got, _entry_order_ref(score, valid, k, offset)),
                        f"{what}: not the entry-order form (a -1 or an id out of place)")

    def test_same_ids_as_the_torch_chain(self):
        for Kc in WIDTHS:
            for B in ROWS:
                score, valid = _rows(B, Kc, Kc * 10 + B)
                sel, ent = _new(score, valid)
                self.assertIsNone(ent)
                self._check(sel, score, valid, f"Kc={Kc} B={B}")
                # road A's form: the mask already in the scores as -inf
                sel, _ = _new(score.masked_fill(~valid, -INF), None, offset=300)
                self._check(sel, score, valid, f"Kc={Kc} B={B} premasked", offset=300)
                del score, valid, sel
                torch.cuda.empty_cache()

    def test_flat_rows(self):
        from tnd.dsa_index import entry_rows
        for Kc in (16, 3300, 16385):
            score, valid = _rows(64, Kc, Kc)
            flat = torch.randperm(3 * Kc, device="cuda")[:Kc]
            for fl in (flat, flat.to(torch.int32)):
                sel, ent = _new(score, valid, flat=fl)
                self._check(sel, score, valid, f"flat Kc={Kc} {fl.dtype}")
                self.assertTrue(torch.equal(ent, entry_rows(sel, flat)), f"ent Kc={Kc}")
        with self.assertRaises(ValueError):
            _new(score, valid, flat=flat[:-1])

    def test_the_tie_at_the_threshold_goes_to_the_lowest_entries(self):
        # 100 entries above, then 3,996 equal zeros of both signs: 0..411 get in
        Kc = 4096
        score = torch.zeros(1, Kc, device="cuda")
        score[0, 1::2] = -0.0
        above = torch.arange(3000, 3100, device="cuda")
        score[0, above] = 1.0
        sel, _ = _new(score, torch.ones_like(score, dtype=torch.bool))
        want = torch.cat([torch.arange(K - 100, device="cuda"), above])
        self.assertTrue(torch.equal(sel[0], want), "entry order, lowest ties first")

    def test_wide_two_pass_kernel_at_small_parts(self):
        """`topk_entries_wide`'s two launches with parts of 4,096 entries, so a few
        thousand entries already take several parts: a last part narrower than k
        (4,146 = 4,096 + 50), the arena rows, the mask, +-inf rows and an offset all
        give the chain's ids in the chain's places."""
        from tnd.dsa_index import entry_rows
        from tnd.kernels.v4_index_score import topk_entries_wide
        for Kc in (4146, 9000, 16000):
            for B in (1, 64, 2048):
                score, valid = _rows(B, Kc, Kc + B)
                flat = torch.randperm(2 * Kc, device="cuda")[:Kc]
                sel, ent = topk_entries_wide(score, K, valid, 300, flat, part=4096)
                self._check(sel, score, valid, f"two-pass Kc={Kc} B={B}", offset=300)
                self.assertTrue(torch.equal(ent, entry_rows(sel - torch.where(sel >= 0, 300, 0), flat)),
                                f"two-pass ent Kc={Kc} B={B}")

    def test_bf16_scores_and_visible_counts(self):
        """DeepGEMM's prompt logits are bf16 and unwritten past a row's visible count:
        the kernel reads bf16 in place and masks by ``n_vis``, narrow and wide, with
        the chain's ids on the same values."""
        from tnd.kernels.v4_index_score import _topk_entries_chain, _with_n_vis
        for Kc in (3300, 16384, 36864):
            for B in (1, 64, 2048):
                score, _ = _rows(B, Kc, Kc + 7 * B)
                score = score.to(torch.bfloat16)
                g = torch.Generator(device="cuda").manual_seed(B)
                nv = torch.randint(0, Kc + 1, (B,), device="cuda", generator=g).to(torch.int32)
                junk = torch.arange(Kc, device="cuda")[None, :] >= nv[:, None].long()
                dirty = score.masked_fill(junk, float("inf"))
                sel, _ = _new(dirty, None, offset=5, n_vis=nv)
                want, _ = _topk_entries_chain(score.float(), K, _with_n_vis(None, nv, score), 5)
                self.assertTrue(torch.equal(sel, want), f"bf16 n_vis Kc={Kc} B={B}")

    def test_masked_rows_and_k_above_the_visible_count(self):
        Kc = 3300
        score = torch.randn(3, Kc, device="cuda")
        valid = torch.zeros(3, Kc, dtype=torch.bool, device="cuda")
        valid[1, :7] = True                              # 7 visible, k = 512
        valid[2, ::900] = True                           # 4 scattered
        sel, _ = _new(score, valid, offset=11)
        self.assertTrue((sel[0] == -1).all(), "all-masked row")
        self.assertEqual(sel[1].tolist(), list(range(11, 18)) + [-1] * (K - 7))
        # the 4 visible entries, then the -inf ties: the lowest masked entries
        row = sel[2].tolist()
        self.assertEqual(sorted(x for x in row if x >= 0), [11, 911, 1811, 2711])
        self.assertEqual(row.count(-1), K - 4)
        self._check(sel, score, valid, "masked", offset=11)

    def test_rows_far_from_normal(self):
        # The search starts from a bracket built on the row's mean and spread.
        # Lognormal tails and a few huge spikes put the k-th score outside it:
        # the search then runs all 32 bits, and the ids must not change.
        g = torch.Generator(device="cuda").manual_seed(5)
        B, Kc = 256, 3300
        heavy = torch.randn(B, Kc, device="cuda", generator=g).mul(4).exp()
        spikes = torch.randn(B, Kc, device="cuda", generator=g)
        spikes[:, ::97] = 3e37
        valid = torch.rand(B, Kc, device="cuda", generator=g) < 0.9
        for name, score in (("lognormal", heavy), ("negated", -heavy), ("spikes", spikes)):
            sel, _ = _new(score, valid)
            self._check(sel, score, valid, name)

    def test_negative_nan_rows_fill_every_slot(self):
        # A -NaN keys below -inf. With fewer than k entries at or above -inf the
        # row's last slots go to -NaN entries, lowest first, as in
        # `topk_low_index`; the -inf shortcut once left them unwritten. The
        # reference runs on the CPU: there `topk_low_index`'s ``+ 0.0`` keeps a
        # -NaN, a CUDA add makes it +NaN.
        g = torch.Generator().manual_seed(11)
        for Kc in (600, 3300):
            score = _neg_nan_rows(Kc, g)
            for valid in (None, torch.rand(score.shape, generator=g) < 0.9):
                with _sentinel_outputs():
                    sel, _ = _new(score.cuda(), None if valid is None else valid.cuda(),
                                  offset=3)
                sel = sel.cpu()
                what = f"-NaN Kc={Kc} mask={valid is not None}"
                self.assertFalse((sel == -777).any(), f"{what}: unwritten slots")
                self._check(sel, score, torch.ones_like(score, dtype=torch.bool)
                            if valid is None else valid, what, offset=3)
                if valid is None:                        # 100 finite, then -NaN entries
                    self.assertEqual(sel[0].tolist(), list(range(3, K + 3)), what)

    def test_k_above_kc_and_empty(self):
        score, valid = _rows(4, 16, 1)
        self.assertEqual((4, 16), tuple(_new(score, valid, k=10_000)[0].shape))
        self._check(_new(score, valid, k=10_000)[0], score, valid, "k > Kc", k=10_000)
        self.assertEqual((0, 16), tuple(_new(score[:0], valid[:0])[0].shape))
        self.assertEqual((4, 0), tuple(_new(score, valid, k=0)[0].shape))

    def test_padding_wider_changes_nothing(self):
        # MTP: one row at two lane widths, the second past TOPK_FLAT_MAX_KC
        for Kc, pad in ((300, 212), (300, 3800), (3250, 846), (16000, 385)):
            score, valid = _rows(64, Kc, Kc + pad)
            wide_s = torch.cat([score, torch.randn(64, pad, device="cuda")], 1)
            wide_v = torch.cat([valid, torch.zeros(64, pad, dtype=torch.bool, device="cuda")], 1)
            a, _ = _new(score, valid)
            b, _ = _new(wide_s, wide_v)
            w = a.shape[1]
            self.assertTrue(torch.equal(b[:, :w], a), f"Kc={Kc} pad={pad}")
            self.assertTrue((b[:, w:] == -1).all(), f"Kc={Kc} pad={pad}")

    def test_a_captured_launch_replays_equal(self):
        B, Kc = 2048, 3300
        score, valid = _rows(B, Kc, 7)
        flat = torch.randperm(2 * Kc, device="cuda")[:Kc]
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            _new(score, valid, flat=flat)
        torch.cuda.current_stream().wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = _new(score, valid, offset=5, flat=flat)
        for seed in (8, 9):
            s2, v2 = _rows(B, Kc, seed)
            score.copy_(s2)
            valid.copy_(v2)
            graph.replay()
            torch.cuda.synchronize()
            want = _new(score, valid, offset=5, flat=flat)
            self.assertTrue(torch.equal(out[0], want[0]))
            self.assertTrue(torch.equal(out[1], want[1]))
            self._check(out[0], score, valid, f"replay seed={seed}", offset=5)


@unittest.skipUnless(CUDA, "needs CUDA + Triton")
class RoadsSelectAsBeforeTest(unittest.TestCase):
    """Old = ``TND_V4_INDEX_KERNEL=0`` for the top-k of road A (its score kernel
    runs either way), and the score kernel + `select_blocks_decode` for the
    shared-key road: the same scores, so the sets must be equal outright. On
    these causal masks the ``-1``s trail in both orders, so they sit in the
    same places too."""

    def _same(self, got, want, what):
        self.assertEqual(want.shape, got.shape, what)
        self.assertTrue(torch.equal(got < 0, want < 0), f"{what}: -1 places differ")
        self.assertTrue(torch.equal(got.sort(-1).values, want.sort(-1).values),
                        f"{what}: the sets differ")

    def test_index_select_prefill(self):
        from tnd.kernels.v4_index_prefill import index_select_prefill
        torch.manual_seed(0)
        H, HD = 64, 128
        for b, S, lengths in ((1, 13200, None), (2, 4096, [4096, 2501]), (3, 300, [300, 133, 7])):
            nk = S // 4
            q4 = torch.randn(b, S, H, HD, device="cuda").to(torch.bfloat16)
            idx_kv = torch.randn(b, nk, HD, device="cuda").to(torch.bfloat16)
            idx_kv[:, 1::5] = idx_kv[:, 0::5][:, : idx_kv[:, 1::5].shape[1]]  # equal scores
            hw = torch.randn(b, S, H, device="cuda") * 0.1
            L = torch.tensor(lengths, device="cuda") if lengths else None
            with mock.patch.dict(os.environ, {"TND_V4_INDEX_KERNEL": "0"}):
                want = index_select_prefill(q4, idx_kv, hw, K, 4, 300, L)
            got = index_select_prefill(q4, idx_kv, hw, K, 4, 300, L)
            self._same(got, want, f"b={b} S={S}")
            if lengths:                                  # padding queries see nothing
                self.assertTrue((got[1, lengths[1]:] == -1).all())

    def test_select_blocks_shared_keys(self):
        from tnd.dsa_index import entry_rows, select_blocks_decode, select_blocks_shared_keys
        from tnd.kernels.v4_index_score import index_score_prompt
        g = torch.Generator(device="cuda").manual_seed(3)
        for s, n_ent in ((1, 600), (2048, 3300), (8192, 4096), (300, 16400)):
            q = (torch.randn(s, 1, 64, 128, device="cuda", generator=g) * 0.5).to(torch.bfloat16)
            keys = (torch.randn(n_ent, 128, device="cuda", generator=g) * 0.5).to(torch.bfloat16)
            keys[1::7] = keys[0::7][: keys[1::7].shape[0]]
            q[2::11] = 0                                 # every score 0: ties by entry
            hw = torch.rand(s, 1, 64, device="cuda", generator=g) - 0.3
            p = 4 * n_ent - s                            # the chunk road's causal mask
            width = ((torch.arange(s, device="cuda") + p + 1) // 4).clamp(min=0)
            vis = torch.arange(n_ent, device="cuda").view(1, -1) < width.view(-1, 1)
            flat = torch.randperm(3 * n_ent, device="cuda", generator=g)[:n_ent]
            want = select_blocks_decode(index_score_prompt(q, keys, hw), vis, K)
            for kw in ({}, {"n_vis": width}):            # the chunk road passes the counts
                with mock.patch.dict(os.environ, {"TND_V4_SELECT_FUSED": "0"}):
                    sel, ent = select_blocks_shared_keys(q, keys, hw, vis, K, flat=flat, **kw)
                self._same(sel, want, f"s={s} n_ent={n_ent} {sorted(kw)}")
                self.assertTrue(torch.equal(ent, entry_rows(sel, flat)),
                                f"ent s={s} n_ent={n_ent}")
            del q, keys, hw, vis, want, sel, ent
            torch.cuda.empty_cache()



def _prompt_op():
    from tnd.kernels.v4_index_score import prompt_topk_op
    return prompt_topk_op() if CUDA else None


@unittest.skipUnless(CUDA, "needs CUDA + Triton")
class TritonBf16StopsAtBit16Test(unittest.TestCase):
    """`_topk_slots` with ``LOW`` = 16 (bf16 scores): the search stops at bit 16 and sets
    the k-th key's low bits from its sign. Before 2026-11-21 a bf16 row ran all 32 bits,
    since many scores equal the k-th and no candidate counts exactly k."""

    def test_bf16_kth_score_tied_and_negative_or_positive(self):
        """The k-th score tied many times over, below zero (low bits all 1) and above it
        (all 0), narrow and wide, on the Triton route: the chain's ids in its places."""
        from tnd.kernels.v4_index_score import _topk_entries_chain, _with_n_vis, topk_entries
        g = torch.Generator(device="cuda").manual_seed(21)
        for Kc in (3300, 36864):
            for sign in (-1.0, 1.0):
                B = 64
                s = sign * (2.0 + torch.randint(0, 6, (B, Kc), device="cuda", generator=g).float() / 64)
                s[:, ::3] = sign * 3.0                           # a third tie at the top or bottom
                s = s.to(torch.bfloat16)
                nv = torch.randint(K + 1, Kc + 1, (B,), device="cuda", generator=g).to(torch.int32)
                with mock.patch.dict(os.environ, {"TND_V4_PROMPT_TOPK": "triton"}):
                    got, _ = topk_entries(s, K, n_vis=nv, offset=3)
                want, _ = _topk_entries_chain(s.float(), K, _with_n_vis(None, nv, s), 3)
                self.assertTrue(torch.equal(got, want), f"Kc={Kc} sign={sign}")


@unittest.skipUnless(CUDA and _prompt_op() is not None, "needs CUDA and a build with tnd_paged::v4_prompt_topk")
class PromptTopkCudaTest(unittest.TestCase):
    """``tnd_paged::v4_prompt_topk`` (csrc/models/v4_prompt_topk.cu, SGLang's streaming
    top-k adapted to TND's order key): the chain's ids in the chain's places, every path."""

    def _run(self, score, nv, k=K, offset=0, flat=None):
        from tnd.kernels.v4_index_score import _topk_entries_cuda
        with _sentinel_outputs():
            return _topk_entries_cuda(score, min(k, score.shape[1]), offset, flat, nv)

    def _want(self, score, nv, k=K, offset=0, flat=None):
        from tnd.kernels.v4_index_score import _topk_entries_chain, _with_n_vis
        return _topk_entries_chain(score.float(), k, _with_n_vis(None, nv.long(), score), offset, flat)

    def _rows(self, B, Kc, seed, dtype):
        """`_rows`' kinds, plus a few hundred distinct values (radix ties, 129-2,048 in the
        threshold bin) and a narrow spread far from zero (one coarse bin overflows: the
        refine reads)."""
        score, _ = _rows(B, Kc, seed)
        g = torch.Generator(device="cuda").manual_seed(seed + 1)
        kind = (torch.arange(B, device="cuda") % 8).view(-1, 1)
        score = torch.where(kind == 6, torch.randint(0, 300, (B, Kc), device="cuda", generator=g).float() * 0.01,
                            score)
        score = torch.where(kind == 7, 50.0 + torch.randn(B, Kc, device="cuda", generator=g) * 0.01, score)
        nv = torch.randint(0, Kc + 1, (B,), device="cuda", generator=g)
        nv = torch.where(kind.view(-1) == 3, torch.randint(0, K + 1, (B,), device="cuda", generator=g), nv)
        nv = torch.where(kind.view(-1) >= 5, torch.full_like(nv, Kc), nv)
        nv[0] = Kc
        return score.to(dtype), nv.to(torch.int32)

    def test_the_chain_ids_on_every_path(self):
        """The case the change makes true: fp32 and bf16, rows of ties, both zeros, +-inf,
        fewer visible than k, the radix and refine tie paths; garbage (+inf) past each
        row's visible count is never read; offset and int32 arena rows."""
        for dtype in (torch.float32, torch.bfloat16):
            for Kc in (2048, 3300, 16385, 36864):
                for B in (1, 64, 700):
                    score, nv = self._rows(B, Kc, Kc + B, dtype)
                    junk = torch.arange(Kc, device="cuda")[None, :] >= nv[:, None].long()
                    flat = torch.randperm(2 * Kc, device="cuda")[:Kc].to(torch.int32)
                    sel, ent = self._run(score.masked_fill(junk, float("inf")), nv, offset=300, flat=flat)
                    want, went = self._want(score, nv, offset=300, flat=flat)
                    self.assertTrue(torch.equal(sel, want), f"{dtype} Kc={Kc} B={B}")
                    self.assertTrue(torch.equal(ent, went), f"ent {dtype} Kc={Kc} B={B}")

    def test_one_key_over_2048_times_and_rows_past_the_bitmap(self):
        """Boundaries: 36,864 equal scores (one key, more ties than the tie buffer: the
        lowest entries in entry order), k = 2,048, and rows wider than the finish's
        bitmap (140,000 entries: the bitonic sort)."""
        Kc = 36864
        score = torch.zeros(4, Kc, device="cuda")
        score[1, ::2] = -0.0
        score[2, 5000:] = 1.0                                # 31,864 tied winners
        score[3] = torch.randn(Kc, device="cuda").to(torch.bfloat16).float()
        nv = torch.tensor([Kc, Kc, Kc, 30000], dtype=torch.int32, device="cuda")
        for k in (K, 2048):
            sel, _ = self._run(score, nv, k=k)
            self.assertTrue(torch.equal(sel, self._want(score, nv, k=k)[0]), f"one key k={k}")
        wide, nvw = self._rows(64, 140000, 9, torch.float32)
        sel, _ = self._run(wide, nvw)
        self.assertTrue(torch.equal(sel, self._want(wide, nvw)[0]), "140,000 entries")

    def test_more_than_2048_ties_in_the_zero_bin_with_tiny_negatives(self):
        """The regression: a threshold in the zero bin with more than 2,048 candidates, some of
        them fp16 subnormal negatives (-1..-15 units, one coarse bin below +0 that the fast
        pass merges into it). The refine reads must count the same candidates as the collect
        pass; they did not, slots of the pick buffer stayed unwritten and a stale one indexed
        shared memory out of range on the B200 (server warm-up, cudaErrorInvalidAddressSpace).
        Every row: 500 winners above zero, then zeros, -0.0 and tiny negatives."""
        g = torch.Generator(device="cuda").manual_seed(4)
        for Kc in (3300, 36864):
            B = 64
            s = torch.zeros(B, Kc, device="cuda")
            tiny = -torch.randint(1, 16, (B, Kc), device="cuda", generator=g).float() * 2.0 ** -24
            pick = torch.rand(B, Kc, device="cuda", generator=g)
            s = torch.where(pick < 0.3, tiny, s)
            s = torch.where((pick >= 0.3) & (pick < 0.4), -torch.zeros_like(s), s)
            s[:, :500] = torch.rand(B, 500, device="cuda", generator=g) + 1.0
            s[1::2, :500] = 0.0                                  # half the rows: all of it in the zero bin
            nv = torch.full((B,), Kc, dtype=torch.int32, device="cuda")
            nv[::3] = Kc - 7
            for dtype in (torch.float32, torch.bfloat16):
                x = s.to(dtype)
                sel, _ = self._run(x, nv)
                self.assertTrue(torch.equal(sel, self._want(x, nv)[0]), f"zero-bin ties Kc={Kc} {dtype}")

    def test_negative_nan_rows(self):
        """A -NaN keys below -inf (the conversion to fp16 makes every NaN +NaN; the kernel
        puts a -NaN in the lowest bin). Reference on the CPU, as `_neg_nan_rows` says."""
        g = torch.Generator().manual_seed(11)
        score = _neg_nan_rows(3300, g)
        nv = torch.full((score.shape[0],), 3300, dtype=torch.int32)
        sel, _ = self._run(score.cuda(), nv.cuda(), offset=3)
        self.assertTrue(torch.equal(sel.cpu(), self._want(score, nv, offset=3)[0]))

    def test_padded_stride_unaligned_rows_and_a_graph_replay(self):
        """DeepGEMM's logits rows are padded; a row may start off a 16-byte boundary; one
        captured launch replays equal to eager on new scores."""
        score, nv = self._rows(64, 36864, 5, torch.bfloat16)
        big = torch.zeros(64, 36864 + 512, dtype=torch.bfloat16, device="cuda")
        big[:, :36864] = score
        self.assertTrue(torch.equal(self._run(big[:, :36864], nv)[0], self._want(score, nv)[0]))
        s32, nv32 = self._rows(64, 9001, 6, torch.float32)
        buf = torch.zeros(64 * 9001 + 3, device="cuda")
        rows = buf[3:].view(64, 9001)
        rows.copy_(s32)
        self.assertTrue(torch.equal(self._run(rows, nv32)[0], self._want(s32, nv32)[0]))
        from tnd.kernels.v4_index_score import topk_entries
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            topk_entries(s32, K, n_vis=nv32)
        torch.cuda.current_stream().wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out, _ = topk_entries(s32, K, n_vis=nv32)
        s32.copy_(torch.randn_like(s32))
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out, self._want(s32, nv32)[0]), "graph replay")

    def test_routes_agree(self):
        """`topk_entries` on the op and on the Triton route (``TND_V4_PROMPT_TOPK=triton``):
        the same tensors, narrow and wide, with and without ``n_vis``."""
        from tnd.kernels.v4_index_score import topk_entries
        for Kc in (3300, 36864):
            score, nv = self._rows(256, Kc, Kc, torch.float32)
            flat = torch.randperm(2 * Kc, device="cuda")[:Kc]
            for kw in ({"n_vis": nv}, {}):
                a = topk_entries(score, K, offset=7, flat=flat, **kw)
                with mock.patch.dict(os.environ, {"TND_V4_PROMPT_TOPK": "triton"}):
                    b = topk_entries(score, K, offset=7, flat=flat, **kw)
                self.assertTrue(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]), f"Kc={Kc} {sorted(kw)}")


if __name__ == "__main__":
    unittest.main()
