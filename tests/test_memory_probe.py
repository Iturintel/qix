"""The KV pool is sized from memory measured at startup, not from reserves.

Before 2026-10-18 DeepSeek-V4 held back 25 GiB for one prefill step (priced as
16,384 rows; the measured peak was 2.94-3.02 GiB at 8,192) and 8 + 8 GiB for its
graph pools (measured 3.38-3.90 and 0.33-0.65 GiB). `GenerationModelRunner.
_measure_memory` now runs dummy prefill steps and the graph captures on a probe
pool, releases them, and sizes the pool from what they took
. These tests pin the arithmetic on a fake GPU.
"""
from __future__ import annotations

import os
import sys
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))
sys.path.insert(0, _HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from tnd import memory_probe as mp  # noqa: E402
from tnd.config import compute_auto_num_gpu_blocks  # noqa: E402
from tnd.model_runner import GenerationModelRunner  # noqa: E402
from tnd.model_runner_base import BaseModelRunner  # noqa: E402

GIB = 1 << 30
MIB = 1 << 20


class ArithmeticTest(unittest.TestCase):

    def test_the_line_goes_through_linear_points(self):
        b0, b1, miss = mp.fit_line([(1024, 1 * GIB + 1024 * MIB), (4096, 1 * GIB + 4096 * MIB)])
        self.assertAlmostEqual(b0, GIB, delta=1)
        self.assertAlmostEqual(b1, MIB, delta=1e-6)
        self.assertAlmostEqual(miss, 0.0, delta=1)

    def test_a_bent_point_is_the_margin(self):
        pts = [(2048, 2 * GIB), (4096, 3 * GIB), (8192, 6 * GIB)]
        b0, b1, miss = mp.fit_line(pts)
        far = max(abs(y - (b0 + b1 * x)) for x, y in pts)
        self.assertAlmostEqual(miss, far, delta=1)
        self.assertGreater(miss, 0)
        r = mp.prefill_reserve(8192, pts)
        self.assertGreaterEqual(r, 6 * GIB + miss - 1, "no measured step above the reserve")

    def test_the_largest_other_peak_wins(self):
        pts = [(2048, 1 * GIB), (4096, 2 * GIB), (8192, 4 * GIB)]
        self.assertEqual(mp.prefill_reserve(8192, pts, other_peaks=[5 * GIB]), 5 * GIB)

    def test_the_cache_growth_is_not_reserved(self):
        # cached blocks a step cannot reuse are released and the allocation
        # retried before out-of-memory; the live peak is what must be free
        pts = [(2048, 1 * GIB), (4096, 2 * GIB), (8192, 4 * GIB)]
        self.assertEqual(mp.prefill_reserve(8192, pts), 4 * GIB)

    def test_the_walk_stops_when_the_peak_stops_rising(self):
        self.assertFalse(mp.walk_flat([1, 2]))
        self.assertFalse(mp.walk_flat([1, 2, 3]))
        self.assertTrue(mp.walk_flat([3, 3, 3]))
        self.assertTrue(mp.walk_flat([1, 5, 5, 4]))

    def test_a_measured_reserve_replaces_the_formula_headroom(self):
        per = 4 * MIB
        kw = dict(block_size=16, dtype=torch.float16, free_bytes=60 * GIB, total_bytes=100 * GIB,
                  used_bytes=40 * GIB, gpu_memory_utilization=0.9, per_block_bytes=per)
        n = compute_auto_num_gpu_blocks(types.SimpleNamespace(), reserve_bytes=3 * GIB, **kw)
        self.assertEqual(n, (90 * GIB - 40 * GIB - 3 * GIB) // per)


class PromptBatchTest(unittest.TestCase):

    def test_one_prompt_addresses_its_own_blocks(self):
        b = mp.prompt_batch(300, 256, 128, 8, 1000)
        self.assertEqual(b["num_tokens"], 300)
        self.assertEqual(b["max_seq_len"], 556)
        self.assertEqual(b["positions"][0], 256)
        k = -(-556 // 128)
        np.testing.assert_array_equal(b["block_table"][0, :k], np.arange(k))
        pos = b["positions"]
        np.testing.assert_array_equal(b["slot_mapping"], pos)   # blocks 0..k-1 in order
        self.assertEqual(b["sample_indices"].tolist(), [299])

    def test_two_prompts_use_disjoint_blocks_within_the_probe_pool(self):
        rows = 8192
        b = mp.prompt_batch(rows // 2, 0, 128, 64, 1000, prompts=2)
        self.assertEqual(b["query_start_loc"].tolist(), [0, 4096, 8192])
        s = b["slot_mapping"]
        self.assertEqual(len(set(s.tolist())), rows)
        fake = types.SimpleNamespace(max_blocks_per_seq=64, max_num_batched_tokens=16384,
                                     _kvb=types.SimpleNamespace(block_size=128),
                                     _max_prefill_tokens=rows)
        fake._probe_rows = lambda: BaseModelRunner._probe_rows(fake)
        pool = BaseModelRunner._probe_pool_blocks(fake)
        self.assertLess(int(s.max()) // 128, pool)

    def test_the_rows_are_the_prefill_budget_never_above_the_step(self):
        def rows(mnbt, budget=None, env=None, mbps=256):
            fake = types.SimpleNamespace(max_blocks_per_seq=mbps, max_num_batched_tokens=mnbt,
                                         _kvb=types.SimpleNamespace(block_size=128),
                                         _max_prefill_tokens=budget)
            with mock.patch.dict(os.environ, {"TND_MAX_PREFILL_TOKENS": env or ""}):
                return BaseModelRunner._probe_rows(fake)
        self.assertEqual(rows(16384, env="8192"), 8192)
        self.assertEqual(rows(16384, budget=4096, env="8192"), 4096)
        self.assertEqual(rows(4096, env="8192"), 4096)
        self.assertEqual(rows(16384), 16384)
        self.assertEqual(rows(0, mbps=4), 512, "no token budget: one full-length sequence")


class FakeGPU:
    """A caching allocator in miniature: what the runner's measurement reads."""

    def __init__(self, total, used, b0, b1, ctx, graphs, per_block, oom_blocks=(), dec_extra=0):
        self.total, self.base = total, used
        # bytes per token of context a decode row beside a prompt chunk adds (the mixed step)
        self.dec_extra = dec_extra
        self.b0, self.b1, self.ctx, self.graphs, self.per_block = b0, b1, ctx, graphs, per_block
        self.oom_blocks = set(oom_blocks)       # pool sizes that do not fit
        self.alloc = self.peak = self.reserved = 0
        self.segs = []                          # the cache's segments (memory_snapshot)
        self.kv = 0
        self.graph_on = False

    def _grab(self, n):
        self.alloc += n
        self.peak = max(self.peak, self.alloc)
        self.reserved = max(self.reserved, self.alloc)

    def forward(self, batch):
        rows = int(batch["num_tokens"])
        nd = int(batch.get("num_decodes", 0) or 0)
        # the prompt part's first position (decode rows come first in a mixed step)
        start = int(batch["positions"][nd])
        # a decode row costs dec_extra bytes per token of its context (V4: the FlashMLA
        # workspace gathers each row's every compressed entry, ~1 KB a ratio-4 entry)
        dctx = int(np.asarray(batch["positions"][:nd]).sum()) if nd else 0
        t = self.b0 + self.b1 * rows + self.ctx * start + self.dec_extra * dctx
        self.segs.append({"address": len(self.segs) + 1 + 1000 * id(batch) % 997, "total_size": t})
        self._grab(t)
        self.alloc -= t
        return {}

    def build(self, n):
        if n in self.oom_blocks:
            raise torch.OutOfMemoryError("fake")
        self.kv = n * self.per_block
        self._grab(self.kv)

    def release(self):          # `_release_kv` ends with empty_cache()
        self.alloc -= self.kv + (self.graphs if self.graph_on else 0)
        self.kv, self.graph_on = 0, False
        self.reserved = self.alloc

    def setup(self):
        self.graph_on = True
        self._grab(self.graphs)

    def patches(self):
        def reset(*a):
            self.peak = self.alloc

        def empty(*a):
            self.reserved = self.alloc
            self.segs = []
        return [
            mock.patch("torch.cuda.reset_peak_memory_stats", reset),
            mock.patch("torch.cuda.memory_allocated", lambda *a: self.alloc),
            mock.patch("torch.cuda.max_memory_allocated", lambda *a: self.peak),
            mock.patch("torch.cuda.memory_reserved", lambda *a: self.reserved),
            mock.patch("torch.cuda.synchronize", lambda *a: None),
            mock.patch("torch.cuda.memory_snapshot", lambda *a: list(self.segs)),
            mock.patch("torch.cuda.empty_cache", empty),
            mock.patch("torch.cuda.mem_get_info",
                       lambda *a: (self.total - self.base - self.reserved, self.total)),
            mock.patch("tnd.model_runner.log_gpu_memory", lambda *a, **k: None),
        ]


def _runner(gpu, rows=8192, mbps=256, bs=128):
    r = GenerationModelRunner.__new__(GenerationModelRunner)
    r.device = "cuda"
    r.max_batch_size, r.max_blocks_per_seq, r.max_num_batched_tokens = 128, mbps, 16384
    r.gpu_memory_utilization = 0.9
    r._max_prefill_tokens = rows
    r._engine_vocab_size = 1000
    r._graph_host = None            # set by __init__ before the probe runs
    r._prefill_graph_runner = None  # set by __init__ before the probe runs
    r.config = types.SimpleNamespace(vocab_size=1000)
    r.model = types.SimpleNamespace(handles_context_prefill=True)
    r._kvb = types.SimpleNamespace(block_size=bs, arena_bytes_per_block=gpu.per_block,
                                   sizing_config=types.SimpleNamespace(),
                                   size_dtype=torch.bfloat16, v4_ratios=[4])
    r._forward_impl = lambda batch, params: gpu.forward(batch)
    r._setup_graphs = lambda probe=False: gpu.setup()
    r._release_kv = gpu.release

    def build(n, space=None):
        r.kv_cache = object()
        r.built = (n, space)
        # a growable pool is shaped for its capacity but maps only its blocks
        gpu.build(space.blocks if space is not None else n)
    r._build_kv_cache = build
    n = r._probe_pool_blocks()
    r.num_gpu_blocks = n
    build(n)
    return r


class MeasureMemoryTest(unittest.TestCase):

    def run_probe(self, **kw):
        gpu = FakeGPU(total=268 * GIB, used=148 * GIB, b0=GIB // 2, b1=300 * 1024,
                      ctx=20 * 1024, graphs=4 * GIB, per_block=7 * MIB, **kw)
        r = _runner(gpu)
        ps = gpu.patches()
        for p in ps:
            p.start()
        try:
            r._measure_memory()
        finally:
            for p in ps:
                p.stop()
        return r, gpu

    def test_the_setup_bytes_are_the_graphs_and_nothing_else(self):
        r, gpu = self.run_probe()
        self.assertEqual(r.memory_probe.setup_bytes, 4 * GIB)

    def test_the_prefill_reserve_is_the_deepest_chunk(self):
        r, gpu = self.run_probe()
        walk = r.memory_probe.walk
        self.assertEqual([s for s, _ in walk], [0, 8192, 16384, 24576],
                         "a full-length sequence, chunk by chunk")
        deepest = GIB // 2 + 300 * 1024 * 8192 + 20 * 1024 * 24576
        self.assertGreaterEqual(max(p for _, p in walk), deepest)
        self.assertLess(max(p for _, p in walk), deepest + MIB)
        # the steps at depth ran (`_probe_mixed_step`: rungs 4,096 and 8,192, each prompt-only
        # and beside 127 decode rows), so the reserve is the largest measured step, with no
        # depth-cap headroom on top (§3), plus one largest allocation (§7)
        p = r.memory_probe
        self.assertEqual([(m[1], m[2]) for m in p.mixed], [(4096, 0), (4096, 127), (8192, 0), (8192, 127)])
        self.assertEqual(p.allowance, max(m[6] for m in p.mixed))
        self.assertEqual(p.prefill_bytes, max([q for _, q in walk] + [m[5] for m in p.mixed]) + p.allowance)

    def test_the_reserve_covers_decode_rows_beside_a_deep_chunk(self):
        """The case the change makes true (4x B300, 2026-11-23: 16,384 prompt rows + 13-29
        decode rows ran out of memory 11 times against a prompt-only reserve). Decode rows
        that add 20 MiB each beside the chunk: the probe runs the budget's chunk beside the
        most decode rows a step carries (127 = 128 rows - the prompt), at the deepest context
        the walk pool can still hold, and the reserve and the margin kept cover that step."""
        r, gpu = self.run_probe(dec_extra=1024)     # 1 KB per token of a decode row's context
        p = r.memory_probe
        self.assertEqual(len(p.mixed), 4)
        c, prompt, d, c_dec, live, foot, big = p.mixed[-1]
        self.assertEqual((prompt, d), (8192, 127))
        # 256 blocks of 128: the prefix, 127 decode blocks and the chunk's 64 must fit
        self.assertEqual(c, (256 - 127 - 64) * 128)
        # the decode rows read the pool's capacity shared out, at most the prompt's prefix
        self.assertEqual(c_dec, c)
        want = (GIB // 2 + 300 * 1024 * (8192 + 127) + 20 * 1024 * (c - 8192)
                + 1024 * 127 * c_dec)
        self.assertEqual(live, want)
        self.assertGreater(live, max(pk for _, pk in p.walk), "the walk alone missed it")
        self.assertGreaterEqual(p.prefill_bytes, live + p.allowance)
        self.assertEqual(p.allowance, live, "the fake step is one allocation")
        self.assertGreaterEqual(mp.step_margin(p.rows, p, p.rows + 128), live)
        self.assertIn("at depth 8192 prompt + 127 decode rows", p.line())
        # the floor rung is priced from the line through the measured rungs, not by halving
        # the top: it covers the 4,096-row steps measured at depth with their allocation
        half = [m for m in p.mixed if m[1] == 4096]
        self.assertGreaterEqual(mp.step_margin(4096, p, 4096 + 127), max(m[5] + m[6] for m in half))

    def test_no_mixed_step_without_room_keeps_the_headroom(self):
        """Boundary: a walk pool that cannot hold the chunk, the decode rows' blocks and a
        prefix as long as the chunk runs no mixed step, and the reserve keeps the depth
        caps' headroom over the walk (the stand-in for the unmeasured decode rows)."""
        gpu = FakeGPU(total=268 * GIB, used=148 * GIB, b0=GIB // 2, b1=300 * 1024,
                      ctx=20 * 1024, graphs=4 * GIB, per_block=7 * MIB)
        r = _runner(gpu, mbps=160)      # 160 blocks: 64 + 127 + 64 do not fit
        ps = gpu.patches()
        for q in ps:
            q.start()
        try:
            r._measure_memory()
        finally:
            for q in ps:
                q.stop()
        p = r.memory_probe
        self.assertEqual(p.mixed, [])
        self.assertEqual(p.prefill_bytes, int(max(pk for _, pk in p.walk) / mp.DEPTH_CAP_HEADROOM))

    def test_the_pool_takes_the_rest_of_the_budget(self):
        r, gpu = self.run_probe()
        p = r.memory_probe
        want = (int(268 * GIB * 0.9) - 148 * GIB - p.setup_bytes - p.prefill_bytes) // (7 * MIB)
        self.assertEqual(r.num_gpu_blocks, want)
        self.assertEqual(gpu.kv, want * 7 * MIB, "the sized pool is built")
        self.assertEqual(r._prefill_reserve_bytes, p.prefill_bytes)
        self.assertEqual(r.model._prefill_reserve, p.prefill_bytes)
        self.assertIn("KV blocks", p.line())

    def test_a_pool_that_does_not_fit_is_halved(self):
        r, gpu = self.run_probe(oom_blocks={256})
        self.assertEqual([s for s, _ in r.memory_probe.walk], [0, 8192],
                         "128 blocks (16,384 tokens) fit, 256 did not")

    def test_no_walk_when_one_chunk_is_the_whole_sequence(self):
        gpu = FakeGPU(total=268 * GIB, used=148 * GIB, b0=GIB // 2, b1=300 * 1024,
                      ctx=20 * 1024, graphs=4 * GIB, per_block=7 * MIB)
        r = _runner(gpu, mbps=64)
        ps = gpu.patches()
        for p in ps:
            p.start()
        try:
            r._measure_memory()
        finally:
            for p in ps:
                p.stop()
        self.assertEqual(r.memory_probe.walk, [])
        self.assertIn("context walk not run", r.memory_probe.line())

    def test_a_growable_pool_is_shaped_for_its_capacity_and_maps_the_measured_blocks(self):
        # the same count is measured; the arrays are
        # shaped for every block the GPU could hold, and the grower takes over
        from test_kv_growth import FakeLib
        with mock.patch("tnd.kv_growth.load_vmm_lib", lambda: FakeLib()), \
                mock.patch("tnd.kv_cache.rdma_enabled", lambda: False):
            r, gpu = self.run_probe()
        cap, space = r.built
        self.assertIsNotNone(space)
        self.assertEqual(space.blocks, r.num_gpu_blocks)
        self.assertEqual(space.capacity, cap)
        setup = r.memory_probe.setup_bytes
        self.assertGreater(cap, r.num_gpu_blocks)
        self.assertLessEqual(cap * gpu.per_block, gpu.total - gpu.base - setup)
        self.assertIs(r._kv_grower.space, space)


class V4UnbindTest(unittest.TestCase):
    """DeepSeek-V4 binds its arenas to the cache on the first forward; after
    `unbind_kv_cache` the next forward binds the next cache, and answers as a
    model that never saw the first one."""

    def test_the_next_forward_binds_the_next_pool(self):
        from test_v4_decode_indexer import BS, model
        m = model()
        self.assertFalse(hasattr(m, "graph_reserve_bytes"))
        self.assertFalse(hasattr(m, "prefill_reserve_bytes"))
        toks = torch.randint(0, 64, (24,))
        pos = torch.arange(24)

        def run(m, nb):
            cache = types.SimpleNamespace(num_blocks=nb, block_size=BS)
            return m(toks, pos, kv_cache=cache, slot_mapping=BS + pos,
                     block_table=torch.tensor([[1]]), query_start_loc=torch.tensor([0, 24]),
                     num_prefills=1)
        run(m, 8)
        self.assertEqual(m._trash_block, 8)
        m.unbind_kv_cache()
        self.assertIsNone(m._win)
        self.assertEqual(m._comps, {})
        out = run(m, 3)
        self.assertEqual(m._trash_block, 3)
        fresh = model()
        torch.testing.assert_close(out[-1], run(fresh, 3)[-1])


if __name__ == "__main__":
    unittest.main()
