"""`tnd.kernels.v4_index_dg`: the selecting decode step's score on DeepGEMM's
`fp8_fp4_paged_mqa_logits` over MXFP4 copies of the indexer keys, against the route
it replaces (`index_score_decode_tc` + `topk_flat_from_keys`, fp32 sums).

V4-Flash's shapes: 64 index heads x 128 dims, ratio 4, 128-token blocks (32 entries a
block), index_topk 512, contexts 1k to 200k tokens. Keys and queries are e2m1 values
times a power of two per 32, as V4 stores them.

What is pinned:
  * the MXFP4 pages hold the bf16 keys exactly (dequantised bytes == bf16 values),
    whether the decode feed (`compressor_step`, ``MX4``) or the pack pass
    (`pack_tokens`) wrote them, and the two write the same bytes;
  * DeepGEMM's logits match the fp32 reference to bf16 accuracy;
  * the top-512 ids: equal to the current route's wherever the fp32 scores are
    farther from the 512th score than DeepGEMM's bf16 error. DeepGEMM 5081f851 sums
    the heads in bf16, so near-ties at the cut can swap; the swaps are counted and
    printed, and every swapped entry must lie within twice the row's measured logit
    error of the cut. Rows with at most 512 entries select every entry on both routes;
  * a CUDA graph of the step (schedule + logits + top-k) replays bit for bit and
    follows new context lengths.
Skipped unless the route is on for this GPU (`route_reason`: sm_100 family + DeepGEMM).
The route has no flag since plan-2026-11-17 S2; these tests build the MXFP4 pages
beside bf16 keys themselves (``index_mx4=True``).

    python -m pytest tests/test_v4_index_dg_gpu.py -q -s
"""
from __future__ import annotations

import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

H, D, RATIO, BS, TOPK = 64, 128, 4, 128, 512
EPB = BS // RATIO


def _route_ok() -> bool:
    if not torch.cuda.is_available():
        return False
    from tnd.kernels.v4_index_dg import route_reason
    return route_reason(torch.cuda.current_device(), H, D, EPB) == ""


def _dequant(pages: torch.Tensor) -> torch.Tensor:
    from tnd.kernels.v4_index_dg import dequant_pages
    return dequant_pages(pages, EPB, D)


def _case(ctx_tokens, seed=0):
    """Rows at ``ctx_tokens`` tokens (``n_comp = t // 4`` closed entries), each with its
    own shuffled blocks, one layer of lane + its MXFP4 pages, queries and weights."""
    from tnd.kernels.v4_index_dg import _fp4_grid, entry_bytes, pack_tokens
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(seed)
    B = len(ctx_tokens)
    cols = max(-(-t // BS) for t in ctx_tokens) + 1
    nb = B * cols + 1                                     # + a trash block, the last
    perm = torch.randperm(nb - 1, device=dev, generator=g)
    bt = perm[:B * cols].view(B, cols).to(torch.int32)
    for b, t in enumerate(ctx_tokens):
        bt[b, -(-t // BS):] = nb - 1                      # past the row's blocks: the trash block
    keys = _fp4_grid((1, nb, EPB, D), g, dev)
    mx = torch.zeros(1, nb, EPB * entry_bytes(D), dtype=torch.uint8, device=dev)
    n = nb * EPB
    pack_tokens(keys, mx, torch.arange(nb, device=dev).view(1, nb), torch.zeros(n, dtype=torch.long, device=dev),
                torch.arange(n, device=dev) * RATIO + RATIO - 1, RATIO)
    q = _fp4_grid((B, H, D), g, dev)
    hw = (torch.randn(B, H, device=dev, generator=g) * 0.05).to(torch.bfloat16)
    nv = torch.tensor([t // RATIO for t in ctx_tokens], device=dev)
    Kc = int(nv.max())
    return keys, mx, q, hw, bt, nv, Kc


def _flat_of_entries(bt, Kc):
    """``[B, Kc]`` int64: entry ``j``'s flat id in the arena, ``bt[b, j // EPB] * EPB + j % EPB``."""
    j = torch.arange(Kc, device=bt.device)
    return bt.long()[:, (j // EPB).clamp(max=bt.shape[1] - 1)] * EPB + j % EPB


def _dg_route(keys, mx, q, hw, bt, nv, Kc, logits_out=None):
    from tnd.kernels.v4_index_dg import mx4_page_view, pack_rows, paged_logits, step_meta
    from tnd.kernels.v4_index_score import topk_flat_from_scores
    B = q.shape[0]
    qc, qs = pack_rows(q)
    meta = step_meta(nv, bt, Kc, EPB)
    lg = paged_logits(qc.view(B, 1, H, D // 2), qs.view(torch.int32).view(B, 1, H),
                      mx4_page_view(mx[0], EPB, D), hw, meta)
    if logits_out is not None:
        logits_out.append(lg)
    return topk_flat_from_scores(lg, meta["ctx"].view(-1), TOPK, bt, RATIO, BS, EPB)


def _current_route(keys, q, hw, bt, nv, Kc):
    from tnd.kernels.v4_index_score import topk_flat_from_keys
    from tnd.kernels.v4_index_score_tc import index_score_decode_tc
    ids = _flat_of_entries(bt, Kc)
    key = index_score_decode_tc(q, keys[0].reshape(-1, D), ids, nv, hw.float())
    return topk_flat_from_keys(key, TOPK, bt, RATIO, BS, EPB)


@unittest.skipUnless(_route_ok(), "needs the DeepGEMM decode route (sm_100 family + DeepGEMM)")
class DeepGemmIndexTest(unittest.TestCase):
    def test_pages_hold_the_bf16_keys(self):
        keys, mx, *_ = _case([4096, 300])
        self.assertTrue(torch.equal(_dequant(mx[0]), keys[0].float()), "a page does not hold its key")
        # each scale is the smallest power of two that keeps the block on the e2m1
        # grid (`_mx4_codes`): the block's largest code is 4 or 6, or the block is zero
        top = (_dequant(mx[0]).abs().reshape(-1, D // 32, 32).amax(-1)
               / torch.exp2(mx[0][:, EPB * D // 2:].reshape(-1, D // 32).float() - 127))
        self.assertTrue(torch.isin(top, torch.tensor([0.0, 4.0, 6.0], device="cuda")).all())

    def test_decode_feed_writes_the_pages(self):
        """`compressor_step` (the decode feed, rotate=True) stores each closed key's
        MXFP4 copy in the same launch: the bytes `pack_tokens` makes from the bf16 key."""
        from tnd.kernels.v4_decode_fused import compressor_step
        from tnd.kernels.v4_index_dg import entry_bytes, pack_tokens
        from tnd.models.deepseek_v4_paged_compressor import V4PagedCompressor
        dev = torch.device("cuda")
        g = torch.Generator(device=dev).manual_seed(1)
        pos = torch.tensor([3, 7, 130, 131, 255, 1000, 1003, 4095], device=dev)
        B, cols = pos.numel(), 33
        nb = B * cols + 1
        lane = V4PagedCompressor(1, nb, BS, RATIO, D, device=dev, dtype=torch.float32,
                                 entry_dtype=torch.bfloat16)
        lane.mx4 = torch.zeros(1, nb, EPB * entry_bytes(D), dtype=torch.uint8, device=dev)
        bt = torch.arange(B * cols, device=dev, dtype=torch.int32).view(B, cols)
        plan = lane.plan(bt, pos)
        kv = torch.randn(B, 2 * D, device=dev, generator=g).to(torch.bfloat16)
        sc = torch.randn(B, 2 * D, device=dev, generator=g).to(torch.bfloat16)
        ape = torch.randn(RATIO, 2 * D, device=dev, generator=g)
        ang = torch.rand(8192, 32, device=dev, generator=g) * 6.28
        freqs = torch.polar(torch.ones_like(ang), ang)
        compressor_step(lane, 0, plan, kv, sc, ape, torch.ones(D, device=dev), 1e-6, freqs, 64,
                        rotate=True)
        fresh = torch.zeros_like(lane.mx4)
        pack_tokens(lane.entries, fresh, bt, torch.arange(B, device=dev), pos, RATIO)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(fresh, lane.mx4), "the feed's pages differ from pack_tokens'")
        closed = ((pos + 1) % RATIO == 0).nonzero().view(-1).tolist()
        self.assertTrue(closed and (lane.mx4.view(torch.int32) != 0).any().item())
        deq = _dequant(lane.mx4[0])
        for b in closed:
            j = int(pos[b]) // RATIO
            blk, off = int(bt[b, j * RATIO // BS]), j % EPB
            self.assertTrue(torch.equal(deq[blk, off], lane.entries[0, blk, off].float()))

    def _check(self, ctx_tokens, seed=0):
        from tnd.kernels.v4_index_dg import logits_ref
        keys, mx, q, hw, bt, nv, Kc = _case(ctx_tokens, seed)
        lg = []
        a = _dg_route(keys, mx, q, hw, bt, nv, Kc, lg)
        c = _current_route(keys, q, hw, bt, nv, Kc)
        ref = logits_ref(q, keys[0], hw, bt, nv, Kc)                         # fp32, -inf past n_vis
        got = lg[0][:, :Kc].float()
        vis = torch.isfinite(ref)
        err = torch.where(vis, (got - ref).abs(), torch.zeros_like(ref)).amax(-1)   # per row
        # the bf16 epilogue's worst case: ~20 roundings of 2^-9 of sum_h |term|
        j = torch.arange(Kc, device=bt.device)
        kk = keys[0][bt.long()[:, (j // EPB).clamp(max=bt.shape[1] - 1)], (j % EPB)[None, :]].float()
        terms = (torch.einsum("bhd,bkd->bhk", q.float(), kk).relu() * hw.float()[:, :, None]).abs().sum(1)
        terms = torch.where(vis, terms, torch.zeros_like(terms)).amax(-1)
        self.assertTrue((err <= 2.0 ** -4 * terms + 1e-6).all(),
                        f"logit error {err.tolist()} past the bf16 bound")
        flat = _flat_of_entries(bt, Kc)
        swapped = []
        for b, t in enumerate(ctx_tokens):
            n = int(nv[b])
            sa = torch.isin(flat[b, :n], a[b][a[b] >= 0].long())
            scur = torch.isin(flat[b, :n], c[b][c[b] >= 0].long())
            self.assertEqual(int(sa.sum()), min(n, TOPK))
            self.assertEqual(int(scur.sum()), min(n, TOPK))
            diff = sa ^ scur
            swapped.append(int(diff.sum()) // 2)
            if n <= TOPK:
                self.assertFalse(diff.any(), f"row {b}: {n} entries, every one is selected")
                continue
            kth = ref[b, :n].topk(TOPK).values[-1]
            gap = (ref[b, :n][diff] - kth).abs()
            if gap.numel() == 0:                          # no id swapped on this row
                continue
            # 2 x the logit error bounds a swap (each score and the cut move by at most
            # it); the fp32 route's own summation order adds ~1e-6 relative
            self.assertTrue((gap <= 2 * err[b] + 1e-6 * kth.abs() + 1e-6).all(),
                            f"row {b} ({t} tokens): an id swapped {gap.max().item():.3e} from the "
                            f"cut, past 2 x its logit error {err[b].item():.3e}")
        print(f"\n  contexts {ctx_tokens}: swapped ids of {TOPK} per row {swapped}; "
              f"max logit error {[f'{v:.2e}' for v in err.tolist()]}")

    def test_short_contexts_select_every_entry(self):
        self._check([1000, 1024, 2048, 1500])

    def test_contexts_1k_to_64k(self):
        # Kc = 16,384: the one-launch top-k (`_topk_flat_score_kernel`)
        self._check([1000, 2100, 4109, 13400, 40000, 65536])

    def test_contexts_to_200k(self):
        # past TOPK_FLAT_MAX_KC, `topk_flat_from_scores` takes `topk_flat_wide`
        # (FlashInfer's radix top_k) only with TND_V4_WIDE_TOPK on (the default) and where it loads,
        # else the torch key route, as the bf16 route does: all three
        from unittest import mock
        from tnd.kernels import v4_index_score as ks
        for env, wide in (("1", None), ("1", False), ("0", None)):   # None: as this node decides
            with self.subTest(env=env, wide=wide), \
                    mock.patch.dict(os.environ, {"TND_V4_WIDE_TOPK": env}), \
                    mock.patch.object(ks, "_WIDE_TOPK", wide):
                self._check([200000, 150000, 100001, 2000], seed=3)

    def test_wide_lanes_follow_the_wide_topk_switch(self):
        """Past TOPK_FLAT_MAX_KC the DeepGEMM route takes the wide top-k (FlashInfer's
        top_k through `topk_flat_wide`, or the cluster op `topk_flat_cluster` straight from
        the unmasked score where it runs) only when TND_V4_WIDE_TOPK=1 (the bf16 route's
        rule, `select_blocks_decode_gathered`)."""
        from unittest import mock
        from tnd.kernels import v4_index_score as ks
        keys, mx, q, hw, bt, nv, Kc = _case([200000, 70000], seed=4)
        self.assertGreater(Kc, ks.TOPK_FLAT_MAX_KC)
        # off: not called even where FlashInfer could run (``_WIDE_TOPK`` pinned True)
        with mock.patch.dict(os.environ, {"TND_V4_WIDE_TOPK": "0"}), \
                mock.patch.object(ks, "_WIDE_TOPK", True), \
                mock.patch.object(ks, "topk_flat_wide", wraps=ks.topk_flat_wide) as w, \
                mock.patch.object(ks, "topk_flat_cluster", wraps=ks.topk_flat_cluster) as c:
            off = _dg_route(keys, mx, q, hw, bt, nv, Kc)
            torch.cuda.synchronize()
        w.assert_not_called()
        c.assert_not_called()
        if not ks.wide_topk_available():
            self.skipTest("neither FlashInfer top_k nor the cluster op can run on this box")
        with mock.patch.dict(os.environ, {"TND_V4_WIDE_TOPK": "1"}), \
                mock.patch.object(ks, "topk_flat_wide", wraps=ks.topk_flat_wide) as w, \
                mock.patch.object(ks, "topk_flat_cluster", wraps=ks.topk_flat_cluster) as c:
            on = _dg_route(keys, mx, q, hw, bt, nv, Kc)
            torch.cuda.synchronize()
        # one wide top-k a layer: topk_flat_wide (which may itself call the cluster op) or the op
        self.assertEqual(1, max(w.call_count, c.call_count))
        # the same set per row: both pick the top 512 of one score with ties to the lower entry
        self.assertTrue(torch.equal(on.sort(-1).values, off.sort(-1).values))

    def test_rows_with_no_entries_select_nothing(self):
        """Pad rows of a captured selecting graph (position 0) and rows under 4 tokens
        reach DeepGEMM with context 0: they select nothing, between real rows."""
        keys, mx, q, hw, bt, nv, Kc = _case([13400, 0, 4000, 2], seed=9)
        out = _dg_route(keys, mx, q, hw, bt, nv, Kc)
        torch.cuda.synchronize()
        self.assertEqual(int(nv[1]), 0)
        self.assertEqual(int(nv[3]), 0)
        for b in (1, 3):
            self.assertTrue((out[b] == -1).all(), f"row {b} has no entries but selected ids")
        for b in (0, 2):
            self.assertEqual(int((out[b] >= 0).sum()), min(int(nv[b]), TOPK))

    def test_sixteen_rows_at_13k(self):
        gen = torch.Generator().manual_seed(16)
        self._check(torch.randint(12000, 14800, (16,), generator=gen).tolist(), seed=5)

    def test_replays_from_a_cuda_graph(self):
        keys, mx, q, hw, bt, nv, Kc = _case([13400] * 16, seed=7)
        ref = _dg_route(keys, mx, q, hw, bt, nv, Kc)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            _dg_route(keys, mx, q, hw, bt, nv, Kc)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = _dg_route(keys, mx, q, hw, bt, nv, Kc)
        nv0 = nv.clone()
        nv.copy_(torch.full_like(nv, 250))                 # 250 entries a row: every one selected
        g.replay()
        torch.cuda.synchronize()
        want = _dg_route(keys, mx, q, hw, bt, nv, Kc)
        self.assertTrue(torch.equal(out, want), "the replay did not follow the new context lengths")
        self.assertTrue((out[:, 250:] == -1).all())
        nv.copy_(nv0)
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out, ref), "the replay differs from the eager step")


class RouteTableTest(unittest.TestCase):
    """`dg_wins` reads the measured cell at or below (rows, context); host only."""

    def test_lookup_floors_rows_and_context(self):
        from tnd.kernels.v4_index_dg import CAL_CTX, CAL_ROWS, dg_wins
        t = {(b, c): (b >= 16 and c >= 65536) for b in CAL_ROWS for c in CAL_CTX}
        self.assertFalse(dg_wins({}, 256, 1 << 20))                 # no table: never
        self.assertFalse(dg_wins(t, 15, 1 << 20))                   # 15 rows -> the 4-row cell
        self.assertTrue(dg_wins(t, 16, 65536 // 4))
        self.assertFalse(dg_wins(t, 16, 65536 // 4 - 1))            # just below -> the 16k cell
        self.assertTrue(dg_wins(t, 4096, 1 << 22))                  # past the grid -> the last cell
        self.assertFalse(dg_wins(t, 256, 1000 // 4))                # below 4k tokens: never


@unittest.skipUnless(_route_ok(), "needs the DeepGEMM decode route (sm_100 family + DeepGEMM)")
class ModelKeepsThePagesTest(unittest.TestCase):
    """The toy V4 of tests/test_v4_decode_indexer.py with V4-Flash's indexer (64 heads
    x 128, top 512) on a real `V4PagedKVCache`: a 2,300-token prompt, then decode
    steps past the selection limit (2,051 tokens). The selecting steps take the
    DeepGEMM route, and afterwards every block's MXFP4 page holds its bf16 keys --
    the prompt's pack pass (`V4LayerStack._pack_lane_prompt`) and the decode feed
    (`compressor_step`, ``MX4``) left no key unpacked."""

    def test_prompt_and_decode_keep_the_pages(self):
        # the toy model's experts are random, not loaded: the default MoE kernels
        # (trtllm / fi) need the load-time weight relayout, the pair GEMV does not
        from unittest import mock
        with mock.patch.dict(os.environ, {"TND_V4_MOE_KERNEL": "gemv"}):
            self._run_model()

    def _run_model(self):
        import types
        from unittest import mock
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from test_v4_decode_indexer import CFG
        import tnd.kernels.v4_index_dg as dgm
        from tnd.kv_cache import build_v4_kv_cache
        from tnd.models.deepseek_v4_runner import V4ForCausalLM
        cfg = types.SimpleNamespace(**dict(CFG, index_n_heads=H, index_head_dim=D, index_topk=TOPK))
        dev = torch.device("cuda")
        torch.manual_seed(0)
        m = V4ForCausalLM(cfg, max_seq_len=4096, dtype=torch.bfloat16).to(dev)
        # the route table is a timing result (`calibrate`); this test pins the packing
        with mock.patch.object(dgm, "calibrate", lambda *a, **k: {(1, 4096): True}):
            self.assertTrue(m.index_mx4_on(BS))
        cache = build_v4_kv_cache(cfg, num_layers=cfg.num_hidden_layers, num_gpu_blocks=40,
                                  block_size=BS, head_dim=cfg.head_dim, max_batch_size=4,
                                  dtype=torch.bfloat16, device="cuda", index_mx4=True)
        n, extra = 2300, 8
        blocks = list(range(3, 3 + -(-(n + extra) // BS)))
        toks = torch.randint(0, cfg.vocab_size, (n + extra,), device=dev)
        bt = torch.tensor([blocks], device=dev)
        pos = torch.arange(n, device=dev)
        m(toks[:n], pos, kv_cache=cache, slot_mapping=bt[0, pos // BS] * BS + pos % BS,
          block_table=bt, query_start_loc=torch.tensor([0, n], device=dev), num_prefills=1)
        calls = []
        real = dgm.select_decode

        def counted(*a, **k):
            calls.append(1)
            return real(*a, **k)
        # one row at 2.3k tokens is a cell DeepGEMM loses (`calibrate`), so the
        # measured table would keep today's route: force the route under test
        with mock.patch.object(dgm, "select_decode", counted), \
                mock.patch.object(dgm, "dg_wins", lambda *a, **k: True):
            for p in range(n, n + extra):
                pp = torch.tensor([p], device=dev)
                m(toks[p:p + 1], pp, kv_cache=cache, slot_mapping=bt[0, pp // BS] * BS + pp % BS,
                  block_table=bt, query_start_loc=torch.arange(2, device=dev), num_decodes=1,
                  num_prefills=0, max_seq_len=p + 1)
        torch.cuda.synchronize()
        self.assertTrue(calls, "no selecting decode step took the DeepGEMM route")
        mx, ent = cache.index_mx4_pool, cache.index_pool
        self.assertIs(m._comps["index"].mx4, mx)
        for r in range(ent.shape[0]):
            for b in blocks:
                self.assertTrue(torch.equal(_dequant(mx[r, b:b + 1])[0], ent[r, b].float()),
                                f"CSA layer row {r}, block {b}: the page does not hold its keys")


if __name__ == "__main__":
    unittest.main()
