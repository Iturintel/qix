"""`index_score_prompt`, the prompt steps' indexer score, against the torch reference.

Every prompt road scores with it: road A (`index_select_prefill`, the causal rule
in the kernel) and roads B/C (`select_blocks_shared_keys`, one key table, a
per-row count of visible entries). What is pinned:

  * the scores equal the torch reference (`index_scores` + `causal_block_mask`
    for road A, `_shared_scores` + the prefix mask for B/C) to fp32 rounding, and
    the ``-inf`` cells (what a row may not see) are exactly the reference's: rows
    not a multiple of the 2-row block, lengths, ``q_offset``, fewer entries than
    one tile, a short chunk whose entries are split across programs;
  * on integer-valued inputs every sum is exact in any order, so the scores are
    the reference's bit for bit and the selected ids are equal outright, ties
    included (to the lower entry);
  * roads B/C with ``n_vis`` select what the ``valid`` route selects;
  * a captured replay at new visible counts equals eager.

GPU only (Triton); skipped elsewhere.
"""
from __future__ import annotations

import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from tnd.dsa_index import (_shared_scores, build_dsa_index, causal_block_mask,  # noqa: E402
                           entry_rows, index_scores, select_blocks_decode,
                           select_blocks_shared_keys)

H, D, K = 64, 128, 512


def _gpu_ok() -> bool:
    if not torch.cuda.is_available():
        return False
    from tnd.kernels.v4_index_score import _HAS_TRITON
    return _HAS_TRITON


def _data(g, shape_q, shape_k, shape_w, exact):
    dev = "cuda"
    if exact:                    # small integers: every partial sum exact in fp32
        q = torch.randint(-3, 4, shape_q, device=dev, generator=g).to(torch.bfloat16)
        k = torch.randint(-3, 4, shape_k, device=dev, generator=g).to(torch.bfloat16)
        w = torch.randint(-2, 3, shape_w, device=dev, generator=g).float()
    else:
        q = (torch.randn(shape_q, device=dev, generator=g) * 0.5).to(torch.bfloat16)
        k = (torch.randn(shape_k, device=dev, generator=g) * 0.5).to(torch.bfloat16)
        w = torch.rand(shape_w, device=dev, generator=g) - 0.3
    return q, k, w


def _close(test, got, want, what):
    test.assertTrue(torch.equal(torch.isinf(got), torch.isinf(want)), f"{what}: -inf cells differ")
    fin = torch.isfinite(want)
    if fin.any():
        scale = want[fin].abs().max().item()
        torch.testing.assert_close(got[fin], want[fin], rtol=1e-5, atol=1e-5 * scale, msg=what)


def _sets(sel):
    return sel.sort(dim=-1).values


@unittest.skipUnless(_gpu_ok(), "needs CUDA + Triton")
class RoadAScoreTest(unittest.TestCase):
    """The causal rule in the kernel against `index_scores` + `causal_block_mask`."""

    def _ref(self, q4, kv, w, ratio, q_offset, lengths):
        b, s = q4.shape[:2]
        sc = index_scores(q4.float(), kv.float(), w)
        mask = causal_block_mask(s, kv.shape[1], ratio, device="cuda", q_offset=q_offset,
                                 lengths=lengths)
        return sc.masked_fill(mask, float("-inf")).reshape(b * s, -1)

    def test_scores(self):
        from tnd.kernels.v4_index_score import index_score_prompt
        g = torch.Generator(device="cuda").manual_seed(0)
        for b, s, nk, lengths, q_offset, ratio in (
                (1, 2048, 512, None, 0, 4),
                (3, 301, 75, [301, 133, 7], 0, 4),
                (2, 515, 140, [515, 260], 37, 4),
                (1, 33, 5, None, 0, 4),              # fewer entries than one tile
                (1, 1000, 8, None, 0, 128),
                (1, 4099, 1100, None, 300, 4)):
            q4, kv, w = _data(g, (b, s, H, D), (b, nk, D), (b, s, H), exact=False)
            L = torch.tensor(lengths, device="cuda") if lengths else None
            got = index_score_prompt(q4, kv, w, ratio=ratio, q_offset=q_offset, lengths=L)
            _close(self, got, self._ref(q4, kv, w, ratio, q_offset, L),
                   f"b={b} s={s} nk={nk} q_offset={q_offset} ratio={ratio}")

    def test_exact_scores_select_the_reference_ids(self):
        from tnd.kernels.v4_index_prefill import index_select_prefill
        from tnd.kernels.v4_index_score import index_score_prompt
        g = torch.Generator(device="cuda").manual_seed(1)
        for b, s, nk, lengths in ((1, 4096, 1024, None), (3, 301, 75, [301, 133, 7]),
                                  (2, 2600, 650, [2600, 2049])):
            q4, kv, w = _data(g, (b, s, H, D), (b, nk, D), (b, s, H), exact=True)
            L = torch.tensor(lengths, device="cuda") if lengths else None
            got = index_score_prompt(q4, kv, w, ratio=4, lengths=L)
            want = self._ref(q4, kv, w, 4, 0, L)
            self.assertTrue(torch.equal(got, want), f"scores b={b} s={s}")
            sel = index_select_prefill(q4, kv, w, K, 4, 300, L)
            ref = build_dsa_index(q4.float(), kv.float(), w, K, 4, offset=300, prefill=True,
                                  lengths=L)
            self.assertTrue(torch.equal(_sets(sel), _sets(ref)), f"ids b={b} s={s}")


@unittest.skipUnless(_gpu_ok(), "needs CUDA + Triton")
class SharedKeyScoreTest(unittest.TestCase):
    """Roads B/C: one key table, ``n_vis`` leading entries per row."""

    def _case(self, s, n_ent, exact, seed=0):
        g = torch.Generator(device="cuda").manual_seed(seed)
        q, keys, hw = _data(g, (s, 1, H, D), (n_ent, D), (s, 1, H), exact)
        p = 4 * n_ent - s                            # the chunk at the end of its context
        nv = ((torch.arange(s, device="cuda") + p + 1) // 4).clamp(min=0)
        vis = torch.arange(n_ent, device="cuda").view(1, -1) < nv.view(-1, 1)
        return q, keys, hw, nv, vis

    def test_scores(self):
        from tnd.kernels.v4_index_score import index_score_prompt
        for s, n_ent in ((1, 600), (3, 4096), (7, 100), (301, 3300), (2049, 4096), (300, 16400)):
            q, keys, hw, nv, vis = self._case(s, n_ent, exact=False)
            ref = _shared_scores(q, keys.float().t(), hw)
            _close(self, index_score_prompt(q, keys, hw), ref, f"all s={s} n_ent={n_ent}")
            _close(self, index_score_prompt(q, keys, hw, n_vis=nv),
                   ref.masked_fill(~vis, float("-inf")), f"n_vis s={s} n_ent={n_ent}")

    def test_exact_scores_select_the_reference_ids(self):
        g = torch.Generator(device="cuda").manual_seed(5)
        for s, n_ent in ((1, 600), (301, 3300), (2048, 4096), (4101, 2000)):
            q, keys, hw, nv, vis = self._case(s, n_ent, exact=True, seed=s)
            flat = torch.randperm(3 * n_ent, device="cuda", generator=g)[:n_ent]
            want = select_blocks_decode(_shared_scores(q, keys.float().t(), hw), vis, K)
            for kw in ({}, {"n_vis": nv}):
                sel, ent = select_blocks_shared_keys(q, keys, hw, vis, K, flat=flat, **kw)
                what = f"s={s} n_ent={n_ent} {sorted(kw)}"
                self.assertTrue(torch.equal(_sets(sel), _sets(want)), what)
                self.assertTrue(torch.equal(ent, entry_rows(sel, flat)), what)
            del q, keys, hw, nv, vis, want, sel, ent
            torch.cuda.empty_cache()

    def test_n_vis_selects_what_valid_selects(self):
        q, keys, hw, nv, vis = self._case(2048, 3300, exact=False, seed=9)
        flat = torch.arange(3300, device="cuda") * 3
        a = select_blocks_shared_keys(q, keys, hw, vis, K, flat=flat)
        b = select_blocks_shared_keys(q, keys, hw, vis, K, flat=flat, n_vis=nv)
        self.assertTrue(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]))

    def test_graph_replay_at_new_counts(self):
        from tnd.kernels.v4_index_score import index_score_prompt
        q, keys, hw, nv, _ = self._case(2048, 3300, exact=False, seed=2)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                index_score_prompt(q, keys, hw, n_vis=nv)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = index_score_prompt(q, keys, hw, n_vis=nv)
        for shift in (0, -1000, 500):                # a captured chunk at another start
            nv.copy_((nv + shift).clamp(min=0))
            graph.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(out, index_score_prompt(q, keys, hw, n_vis=nv)),
                            f"shift={shift}")


if __name__ == "__main__":
    unittest.main()
