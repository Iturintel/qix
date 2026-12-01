"""The V4 pure-decode step is CUDA-graph safe: no device->host read, no
unpinned copy, static shapes, and a dummy warmup that touches no live state.

WHY THESE TESTS EXIST. #759 set `supports_cuda_graph = True` on the strength of
a shape-stability test, and on the real model every capture failed: an
unpinned `torch.tensor(list, device=cuda)` inside the captured region, and
`int(x.max())` host reads behind it (v80: 558 failed captures, batch-1 step
507 vs 187 ms). Static shapes are necessary for replay, not sufficient. These
tests hold the two other conditions on the CPU, where a host read is detected
by refusing every route a tensor has to a Python number, and the GPU test
captures and replays a real graph.
"""
from __future__ import annotations

import contextlib
import os
import sys
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))
sys.path.insert(0, _HERE)

import torch  # noqa: E402

from test_v4_decode_indexer import CFG, BS, prefill_logits, model  # noqa: E402
from tnd.models.deepseek_v4_runner import V4ForCausalLM  # noqa: E402


class _Cache:
    num_blocks, block_size = 8, BS


def _model_with_moe(flag, device):
    # `build_v4_stack` reads TND_V4_STACKED_EXPERTS; "1" (the default since
    # v83) is the grouped path, "0" the per-expert loop.
    os.environ["TND_V4_STACKED_EXPERTS"] = flag
    try:
        torch.manual_seed(0)
        m = V4ForCausalLM(types.SimpleNamespace(**CFG), max_seq_len=512,
                          dtype=torch.float32 if device == "cpu" else torch.bfloat16)
    finally:
        os.environ.pop("TND_V4_STACKED_EXPERTS", None)
    return m.to(device)


def stacked_model(device="cpu"):
    return _model_with_moe("1", device)


def per_expert_model(device="cpu"):
    return _model_with_moe("0", device)


@contextlib.contextmanager
def forbid_host_reads():
    """Every route from a tensor to a Python scalar raises."""
    names = ["item", "tolist", "__int__", "__bool__", "__float__", "__index__", "numpy"]
    saved = {n: getattr(torch.Tensor, n) for n in names}

    def boom(name):
        def f(self, *a, **k):
            raise RuntimeError(f"device->host read via Tensor.{name}() inside a graph-safe step")
        return f
    for n in names:
        setattr(torch.Tensor, n, boom(n))
    # The grouped MXFP4 GEMM's CPU FALLBACK loops over experts with host reads;
    # on CUDA it is one Triton launch with none. Exempt the fallback here so
    # the CPU test judges the path a capture would actually run.
    import tnd.kernels.v4_grouped_moe as gm
    real = gm.grouped_mxfp4_gemm

    def exempt(*a, **k):
        for n, fn in saved.items():
            setattr(torch.Tensor, n, fn)
        try:
            return real(*a, **k)
        finally:
            for n in names:
                setattr(torch.Tensor, n, boom(n))
    gm.grouped_mxfp4_gemm = exempt
    try:
        yield
    finally:
        gm.grouped_mxfp4_gemm = real
        for n, fn in saved.items():
            setattr(torch.Tensor, n, fn)


@contextlib.contextmanager
def forbid_host_scalar_writes():
    """``x[idx] = <python scalar>`` with a tensor index is an index-put whose
    value is wrapped as an UNPINNED CPU tensor and copied in; a CUDA-graph
    capture refuses it ("Cannot copy between CPU and CUDA tensors during CUDA
    graph capture unless the CPU tensor is pinned"). On the CPU the copy is
    silent, so refuse it here. From 2026-09-25 (#798) to 2026-09-27 one such
    line in `_mark_indexer_keyed_planned` failed the first decode capture of
    every V4 server and poisoned the pool for the rest. Slices and integer
    indices stay allowed (`x[:n] = 0` lowers to a fill); `index_fill_`,
    `fill_`, `masked_fill_` and `zero_` are the graph-safe spellings.
    """
    real = torch.Tensor.__setitem__

    def indexed_by_tensor(idx):
        if torch.is_tensor(idx):
            return True
        return isinstance(idx, tuple) and any(torch.is_tensor(i) for i in idx)

    def guarded(self, idx, value):
        if not torch.is_tensor(value) and indexed_by_tensor(idx):
            raise RuntimeError(
                f"index-put of a Python scalar ({value!r}) inside a graph-safe step: an unpinned "
                f"host copy a CUDA-graph capture refuses. Use index_fill_/masked_fill_.")
        return real(self, idx, value)
    torch.Tensor.__setitem__ = guarded
    try:
        yield
    finally:
        torch.Tensor.__setitem__ = real


def decode(m, toks, positions, block_ids, max_seq_len, slot_override=None):
    pos = torch.tensor(positions)
    slots = torch.tensor([b * BS + p for b, p in zip(block_ids, positions)]) if slot_override is None else slot_override
    return m(torch.tensor(toks), pos, kv_cache=_Cache(), slot_mapping=slots,
             block_table=torch.tensor([[b] for b in block_ids]),
             query_start_loc=torch.arange(len(toks) + 1), num_decodes=len(toks),
             num_prefills=0, max_seq_len=max_seq_len)


class GraphSafetyTest(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(1)
        self.toks = torch.randint(0, 64, (80,)).tolist()

    def test_supports_cuda_graph_follows_the_moe_path(self):
        self.assertFalse(per_expert_model().supports_cuda_graph,
                         "per-expert MoE reads bincount().tolist()")
        self.assertTrue(stacked_model().supports_cuda_graph)
        self.assertTrue(model().supports_cuda_graph, "the default build is stacked (v83)")

    def test_the_context_limit_is_window_plus_topk_entries(self):
        m = stacked_model()
        # (top-k + 1) entries first exist at context (top-k + 1) * ratio
        lim = (CFG["index_topk"] + 1) * 4 - 1
        self.assertEqual(lim, m.graph_ctx_limit)
        self.assertTrue(m.cuda_graph_ok(lim))
        self.assertFalse(m.cuda_graph_ok(lim + 1))

    def test_pure_decode_under_the_limit_makes_no_host_read(self):
        # the test model's limit is (top-2 + 1) x ratio 4 - 1 = 11 tokens
        m = stacked_model()
        prefill_logits(m, self.toks[:10], block_id=1)
        prefill_logits(m, self.toks[:6], block_id=2)
        with forbid_host_reads():
            out = decode(m, [self.toks[10], self.toks[6]], [10, 6], [1, 2], max_seq_len=11)
        self.assertEqual((2, 64), tuple(out.shape))
        self.assertTrue(torch.isfinite(out).all())

    def test_the_planned_indexer_mark_writes_no_host_scalar(self):
        """The 2026-09-25 regression (#798): `_mark_indexer_keyed_planned` did
        ``self._indexer_keyed[idx] = True`` -- an index-put of a Python scalar,
        an unpinned host copy -- on every fused decode step, and the first
        decode capture of every V4 server failed. The fused path is CUDA-only,
        so the CPU pins the function itself, with the trash block the served
        arenas carry."""
        from tnd.models.deepseek_v4_paged_compressor import V4PagedCompressor
        comp = V4PagedCompressor(2, 9, BS, 4, 32, device="cpu", dtype=torch.float32,
                                 entry_dtype=torch.float32)
        comp.trash_block = 8
        plan = {"w_blocks": torch.tensor([1, 3, 5]), "closed": torch.tensor([True, False, True])}
        with forbid_host_reads(), forbid_host_scalar_writes():
            comp._mark_indexer_keyed_planned(plan)
        self.assertEqual(comp._indexer_keyed[[1, 3, 5, 8]].tolist(), [True, False, True, True],
                         "closed rows keyed; the open row's mark went to the trash block")

    def test_the_guard_catches_the_pattern(self):
        t = torch.zeros(4, dtype=torch.bool)
        with forbid_host_scalar_writes():
            t.index_fill_(0, torch.tensor([1]), True)         # the graph-safe spelling
            t[:2] = False                                     # a slice lowers to a fill
            with self.assertRaisesRegex(RuntimeError, "index-put of a Python scalar"):
                t[torch.tensor([1])] = True                   # the bug

    def test_the_graph_safe_step_equals_the_eager_step(self):
        """Same logits whether the step runs with clamps and a static window
        (graph_safe) or with the bounds-checked, host-read path."""
        a = stacked_model(); b = stacked_model()
        for mm in (a, b):
            prefill_logits(mm, self.toks[:10], block_id=1)
        safe = decode(a, [self.toks[10]], [10], [1], max_seq_len=11)      # graph_safe path
        eager = decode(b, [self.toks[10]], [10], [1], max_seq_len=0)      # select=None path
        self.assertTrue(torch.allclose(safe, eager, atol=1e-4, rtol=1e-4),
                        f"max |diff| {(safe - eager).abs().max():.3e}")

    def test_past_the_limit_the_step_selects_and_matches_prefill(self):
        m = stacked_model()
        L = 44                                        # 11 entries > index_topk 8
        prefill_logits(m, self.toks[:L], block_id=1)
        got = decode(m, [self.toks[L]], [L], [1], max_seq_len=L + 1)[0]
        want = prefill_logits(stacked_model(), self.toks[:L + 1], block_id=1)[-1]
        self.assertTrue(torch.allclose(got, want, atol=2e-3, rtol=2e-3),
                        f"max |diff| {(got - want).abs().max():.3e}")

    def test_the_limit_is_exact(self):
        """At the limit no CSA layer has more than index_topk entries; one token
        past it, one does -- so a graph-safe step there would attend the wrong
        set. The formula must not be off by one in either direction."""
        m = stacked_model()
        lim = m.graph_ctx_limit
        r, k = 4, CFG["index_topk"]
        self.assertEqual(k, (lim - 1 + 1) // r, "at the limit: exactly index_topk entries")
        self.assertEqual(k + 1, (lim + 1) // r, "one past the limit: index_topk + 1 entries")
        # graph_safe (select=False) at the limit equals the selecting path
        a = stacked_model(); b = stacked_model()
        for mm in (a, b):
            prefill_logits(mm, self.toks[:lim - 1], block_id=1)
        safe = decode(a, [self.toks[lim - 1]], [lim - 1], [1], max_seq_len=lim)
        eager = decode(b, [self.toks[lim - 1]], [lim - 1], [1], max_seq_len=0)
        self.assertTrue(torch.allclose(safe, eager, atol=1e-4, rtol=1e-4))

    def test_dummy_rows_touch_no_live_state(self):
        """The graph runner warms up with block_table 0 and slot_mapping -1.
        Block 0 may belong to a live sequence; it must come out untouched."""
        m = stacked_model()
        prefill_logits(m, self.toks[:20], block_id=0)          # block 0 is LIVE
        comps = m._comps
        before = {k: (c.m.clone(), c.l.clone(), c.acc.clone(), c.entries.clone())
                  for k, c in comps.items()}
        pool_before = m._win.pool.clone()
        decode(m, [1, 1, 1], [0, 0, 0], [0, 0, 0], max_seq_len=0,
               slot_override=torch.tensor([-1, -1, -1]))
        for k, c in comps.items():
            for name, x, y in zip(("m", "l", "acc", "entries"), before[k], (c.m, c.l, c.acc, c.entries)):
                self.assertTrue(torch.equal(x[:, :-1], y[:, :-1]),
                                f"arena {k}.{name} changed outside the trash block")
        n_live = m._trash_block * BS
        self.assertTrue(torch.equal(pool_before[:, :n_live], m._win.pool[:, :n_live]),
                        "the window arena changed outside the trash block")

    def test_no_prefill_and_matching_counts_take_the_decode_path(self):
        m = stacked_model()
        prefill_logits(m, self.toks[:10], block_id=1)
        calls = []
        orig = m._decode_paged
        m._decode_paged = lambda *a, **k: (calls.append(1), orig(*a, **k))[1]
        decode(m, [self.toks[10]], [10], [1], max_seq_len=11)
        self.assertEqual(1, len(calls))


class ArenaBudgetTest(unittest.TestCase):
    """`kv_bytes_per_block` is what the runner budgets one block at; it must be
    exactly what `_window` / `_compressors` allocate per block."""

    def test_kv_bytes_per_block_matches_the_arenas(self):
        m = stacked_model()
        cache = _Cache()
        m._window(cache, "cpu", torch.bfloat16)
        nb = cache.num_blocks + 1                        # the arenas carry one trash block
        # EVERY window arena: an fp8 window is payload + E8M0 scale + the bf16
        # rotated tail, and counting only the payload would under-budget it.
        window_bytes = sum(
            (t.numel() - t.shape[0] * t.shape[2]) * t.element_size()
            for t in (m._win.arenas() if hasattr(m._win, "arenas") else [m._win.pool]))
        arena_bytes = window_bytes + sum(
            t.numel() * t.element_size()
            for c in m._comps.values() for t in (c.m, c.l, c.acc, c.entries))
        self.assertEqual(0, arena_bytes % nb)
        self.assertEqual(arena_bytes // nb, m.kv_bytes_per_block(BS))
        self.assertGreater(m.kv_bytes_per_block(BS), 0)


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TailRowsTest(unittest.TestCase):
    """`CUDAGraphBuffers::populate` copies num_reqs rows; the rows of the bucket
    beyond that kept the previous, larger step's slot_mapping. V4 decides
    liveness from slot_mapping >= 0, so a stale slot there wrote a dummy token's
    KV into a live sequence's window slot. Every populate must leave the tail
    dead for both liveness tests: seq_lens 0 and slot_mapping -1."""

    def test_the_tail_is_dead_after_a_smaller_step(self):
        import tnd.sampler  # noqa: F401  -- loads libtnd_paged_cuda.so, which registers the torch class
        from tnd._cuda_ops import make_graph_buffers
        B, MB = 8, 4
        buf = make_graph_buffers(B, MB, 16, 0)
        stream = torch.cuda.current_stream()

        def populate(n):
            i32 = lambda vals: torch.tensor(vals, dtype=torch.int32).contiguous()
            tok, pos = i32([11] * n), i32([7] * n)
            slots = i32([100 + i for i in range(n)])
            bt = i32([[3] * MB for _ in range(n)])
            sl = i32([9] * n); qsl = i32(list(range(n + 1))); si = i32(list(range(n)))
            buf.populate(tok, pos, slots, bt, sl, qsl, si, torch.zeros(0, dtype=torch.int32), n, -1)
            torch.cuda.synchronize()

        populate(B)
        self.assertTrue(bool((buf.slot_mapping() >= 100).all()))
        populate(3)
        slots, seq, tok, pos = (buf.slot_mapping(), buf.seq_lens(), buf.token_ids(), buf.positions())
        self.assertEqual([100, 101, 102], slots[:3].tolist())
        self.assertTrue(bool((slots[3:] == -1).all()), slots.tolist())
        self.assertTrue(bool((seq[3:] == 0).all()), seq.tolist())
        self.assertTrue(bool((tok[3:] == 0).all()) and bool((pos[3:] == 0).all()))
        self.assertEqual([9, 9, 9], seq[:3].tolist())


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class GraphReplayTest(unittest.TestCase):
    """Capture the pure-decode step as a real CUDA graph, replay it with fresh
    inputs, and compare with eager -- the runner's own protocol in miniature:
    warm up on dummy rows (block 0, slot -1), capture, populate, replay."""

    def test_capture_and_replay_match_eager(self):
        from tnd.kernels.v4_sparse_attn_split import HAVE_TRITON
        if not HAVE_TRITON:
            self.skipTest("needs Triton")
        dev = torch.device("cuda")
        torch.manual_seed(1)
        toks = torch.randint(0, 64, (80,)).tolist()
        m = stacked_model("cuda")
        cache = _Cache()

        def pre(tokens, blk):
            n = len(tokens); pos = torch.arange(n, device=dev)
            return m(torch.tensor(tokens, device=dev), pos, kv_cache=cache,
                     slot_mapping=blk * BS + pos, block_table=torch.tensor([[blk]], device=dev),
                     query_start_loc=torch.tensor([0, n], device=dev), num_prefills=1)
        pre(toks[:9], 1); pre(toks[:6], 2); pre(toks[:8], 3)        # all under the 11-token limit
        B = 3
        # static buffers, as the graph runner owns them
        s_tok = torch.zeros(B, dtype=torch.long, device=dev)
        s_pos = torch.zeros(B, dtype=torch.long, device=dev)
        s_slot = torch.full((B,), -1, dtype=torch.long, device=dev)
        s_bt = torch.zeros(B, 1, dtype=torch.long, device=dev)
        s_qsl = torch.arange(B + 1, device=dev)

        def step():
            return m(s_tok, s_pos, kv_cache=cache, slot_mapping=s_slot, block_table=s_bt,
                     query_start_loc=s_qsl, num_decodes=B, num_prefills=0, max_seq_len=0)
        # warmup on a side stream with dummy rows, then capture
        st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(2):
                step()
        torch.cuda.current_stream().wait_stream(st); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = step()
        # populate real rows and replay
        real_tok = [toks[9], toks[6], toks[8]]; real_pos = [9, 6, 8]; blks = [1, 2, 3]
        s_tok.copy_(torch.tensor(real_tok, device=dev)); s_pos.copy_(torch.tensor(real_pos, device=dev))
        s_slot.copy_(torch.tensor([b * BS + p for b, p in zip(blks, real_pos)], device=dev))
        s_bt.copy_(torch.tensor([[b] for b in blks], device=dev))
        g.replay(); torch.cuda.synchronize()
        replayed = out.clone()
        # eager reference on an identical model state
        m2 = stacked_model("cuda")
        m2._window(cache, dev, torch.bfloat16)
        for tokens, blk in ((toks[:9], 1), (toks[:6], 2), (toks[:8], 3)):
            n = len(tokens); pos = torch.arange(n, device=dev)
            m2(torch.tensor(tokens, device=dev), pos, kv_cache=cache, slot_mapping=blk * BS + pos,
               block_table=torch.tensor([[blk]], device=dev), query_start_loc=torch.tensor([0, n], device=dev),
               num_prefills=1)
        eager = m2(torch.tensor(real_tok, device=dev), torch.tensor(real_pos, device=dev), kv_cache=cache,
                   slot_mapping=torch.tensor([b * BS + p for b, p in zip(blks, real_pos)], device=dev),
                   block_table=torch.tensor([[b] for b in blks], device=dev),
                   query_start_loc=torch.arange(B + 1, device=dev), num_decodes=B, num_prefills=0,
                   max_seq_len=10)
        self.assertTrue(torch.allclose(replayed.float(), eager.float(), atol=5e-2, rtol=5e-2),
                        f"replay vs eager max |diff| {(replayed.float() - eager.float()).abs().max():.3e}")
        # a second replay at the next position must also match eager
        s_pos.add_(1); s_slot.add_(1)
        g.replay(); torch.cuda.synchronize()
        eager2 = m2(torch.tensor(real_tok, device=dev), torch.tensor([p + 1 for p in real_pos], device=dev),
                    kv_cache=cache, slot_mapping=torch.tensor([b * BS + p + 1 for b, p in zip(blks, real_pos)], device=dev),
                    block_table=torch.tensor([[b] for b in blks], device=dev),
                    query_start_loc=torch.arange(B + 1, device=dev), num_decodes=B, num_prefills=0, max_seq_len=11)
        self.assertTrue(torch.allclose(out.float(), eager2.float(), atol=5e-2, rtol=5e-2))


if __name__ == "__main__":
    unittest.main()
