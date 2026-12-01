"""The indexer's selection glue in kernels gives the torch glue's answer, bit for bit.

After the score, the shared-key selection (`select_blocks_shared_keys`) ran ~10
torch ops per CSA layer on ``[rows, entries]``: ``masked_fill`` of the invisible
entries, ``+ 0.0``, five int64 ops for the tie-break key, ``topk``, ``gather``,
``isinf`` + ``where`` for the ``-1`` sentinel; the chunk road then looked up
each entry's arena row with ``torch.where`` (the
2026-10-14 V4 chunk copy census, rows 2 and 5). Under
``TND_V4_SELECT_FUSED=1`` the score kernel stores the key (`index_key_fused`)
and one kernel after ``topk`` writes ``sel`` and the arena rows
(`select_finish`). Elsewhere the same steps run as torch twins
(`select_key_ref`, `select_finish_ref`).

What is pinned:

  * CPU: the twin key equals today's key construction (copied below from
    2f19888c) on ties, +-0.0, +-inf, NaN, denormals, all-invisible rows and rows
    with fewer visible entries than k; the twin finish equals
    `select_blocks_decode` + the arena-row lookup;
  * CPU: the fused route (twins) equals the unfused route for
    `select_blocks_shared_keys` (with and without ``flat``), and on the
    toy model's chunk road (logits, ``sel``, ``ent_flat``), with at most one
    host read per chunk;
  * CPU, the kernels mocked: the CUDA branch's kernels (`KernelRouteTest`) --
    `index_score_prompt` + `topk_entries` on one GPU, `index_score_fused` +
    the torch top-k under tensor parallelism;
  * GPU (skipped without CUDA + Triton): the kernels equal their twins; the
    fused route equals the old one at s in {1, 2048, 8192} x entries in {100,
    512, 4096, 15000}; a captured replay equals eager. Prints
    ``[index-select-glue] s=... n_ent=... old_ms=... new_ms=...``. On the GPU
    the unfused route is `topk_entries` (entry order) and the fused one keeps
    ``topk``'s score order, so there the two are compared row by row in entry
    order (`_entry_order`).
"""
from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from tnd import dsa_index  # noqa: E402
from tnd.dsa_index import (entry_rows, select_blocks_decode,  # noqa: E402
                           select_blocks_shared_keys, select_finish_ref, select_key_ref)

INF, NAN = float("inf"), float("nan")
FUSED = {"TND_V4_SELECT_FUSED": "1"}
UNFUSED = {"TND_V4_SELECT_FUSED": "0"}


def _old_key(score, valid):
    """The key as `select_blocks_decode` + `topk_low_index` built it at 2f19888c."""
    masked = score.masked_fill(~valid, float("-inf"))
    s = masked.float() + 0.0                      # -0.0 -> +0.0
    bits = s.view(torch.int32).to(torch.int64)
    bits = torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    idx = torch.arange(s.shape[-1], device=s.device, dtype=torch.int64)
    return bits * (1 << 32) + ((1 << 32) - 1 - idx)


def _crafted():
    """Rows that stress the key: ties, +-0.0, infinities, a NaN, denormals,
    extremes, an all-invisible row, a row with 2 visible entries."""
    score = torch.tensor([
        [0.0, -0.0, 0.0, -0.0, 1.5, 1.5, -2.0, -2.0],
        [INF, 1.0, -INF, 2.0, NAN, -0.0, 0.0, 3.0],
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        [5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
        [1e-45, -1e-45, 3.4e38, -3.4e38, 0.0, -0.0, 1e-38, -1e-38],
        [-1.0, -0.5, -0.25, -INF, -0.0, -1e-45, -3.4e38, -0.5],
    ], dtype=torch.float32)
    T, F = True, False
    valid = torch.tensor([
        [T] * 8,
        [T] * 8,
        [F] * 8,
        [T, T, F, F, F, F, F, F],
        [T] * 8,
        [T, F, T, T, T, F, T, T],
    ])
    return score, valid


def _random(seed=0, B=32, Kc=50):
    """Few distinct values (so many ties), zeros of both signs, prefix and
    random visibility, some rows with nothing visible."""
    g = torch.Generator().manual_seed(seed)
    score = torch.randint(-3, 4, (B, Kc), generator=g).float() * 0.5
    neg_zero = (score == 0) & (torch.rand(B, Kc, generator=g) < 0.5)
    score = torch.where(neg_zero, torch.full_like(score, -0.0), score)
    width = torch.randint(0, Kc + 1, (B,), generator=g)
    prefix = torch.arange(Kc).view(1, Kc) < width.view(B, 1)
    rnd = torch.rand(B, Kc, generator=g) < 0.6
    valid = torch.where(torch.arange(B).view(B, 1) % 2 == 0, prefix, rnd)
    valid[3] = False
    return score, valid


class KeyTwinTest(unittest.TestCase):

    def test_key_equals_the_old_construction(self):
        for score, valid in (_crafted(), _random(0), _random(1, B=7, Kc=1), _random(2, Kc=513)):
            self.assertTrue(torch.equal(select_key_ref(score, valid), _old_key(score, valid)))

    def test_minus_zero_and_plus_zero_are_one_score(self):
        score = torch.tensor([[-0.0, 0.0, -0.0]])
        key = select_key_ref(score, torch.ones(1, 3, dtype=torch.bool))
        self.assertEqual(len(set((key >> 32).tolist()[0])), 1)
        self.assertGreater(key[0, 0].item(), key[0, 1].item())   # ties: lower entry first
        self.assertGreater(key[0, 1].item(), key[0, 2].item())

    def test_finish_equals_select_blocks_decode_and_the_row_lookup(self):
        for score, valid in (_crafted(), _random(0), _random(2, Kc=513)):
            Kc = score.shape[1]
            flat = torch.randperm(4 * Kc, generator=torch.Generator().manual_seed(5))[:Kc]
            for k in sorted({1, 2, 3, min(17, Kc), Kc}):
                sel, ent = select_finish_ref(*select_key_ref(score, valid).topk(k, dim=-1), flat)
                want = select_blocks_decode(score, valid, k)
                self.assertTrue(torch.equal(sel, want), f"k={k}")
                self.assertTrue(torch.equal(ent, entry_rows(want, flat)), f"k={k}")

    def test_sentinels(self):
        score, valid = _crafted()
        sel, _ = select_finish_ref(*select_key_ref(score, valid).topk(8, dim=-1))
        self.assertEqual(sel[2].tolist(), [-1] * 8, "all-invisible row")
        self.assertEqual(sel[3].tolist(), [0, 1] + [-1] * 6, "2 visible entries, k = 8")
        # a NaN (0x7FC00000) keys above +inf and is kept; +inf and -inf are -1
        self.assertEqual(sel[1, 0].item(), 4)
        self.assertEqual(sel[1, 1].item(), -1)
        self.assertEqual(sel[1, 7].item(), -1)


def _shared_case(seed=0, B=13, H=4, d=32, Kc=23):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(B, 1, H, d, generator=g)
    q[2::5] = 0                                     # every score 0: ties by entry
    keys = torch.randn(Kc, d, generator=g)
    keys[1::4] = keys[0::4][: keys[1::4].shape[0]]  # duplicate keys: equal scores
    hw = torch.rand(B, 1, H, generator=g) - 0.4     # negative weights give -0.0 terms
    width = torch.randint(0, Kc + 1, (B,), generator=g)
    valid = torch.arange(Kc).view(1, Kc) < width.view(B, 1)
    flat = torch.randperm(3 * Kc, generator=g)[:Kc]
    return q, keys, hw, valid, flat


class FusedRouteCpuTest(unittest.TestCase):
    """The fused route on the CPU runs the twins; it must equal the old route."""

    def test_shared_keys_fused_equals_unfused(self):
        q, keys, hw, valid, _ = _shared_case()
        H, Kc = q.shape[2], keys.shape[0]
        for k in (1, 4, Kc, Kc + 9):
            for cap in (1 << 28, 3 * H * Kc):         # one row chunk, or several
                with mock.patch.dict(os.environ, UNFUSED):
                    want = select_blocks_shared_keys(q, keys, hw, valid, k, max_score_elems=cap)
                with mock.patch.dict(os.environ, FUSED):
                    got = select_blocks_shared_keys(q, keys, hw, valid, k, max_score_elems=cap)
                self.assertTrue(torch.equal(got, want), f"k={k} cap={cap}")

    def test_entries_fused_equals_unfused(self):
        q, keys, hw, valid, flat = _shared_case(1)
        for k in (0, 3, keys.shape[0]):
            with mock.patch.dict(os.environ, UNFUSED):
                want = select_blocks_shared_keys(q, keys, hw, valid, k, flat=flat)
            with mock.patch.dict(os.environ, FUSED):
                got = select_blocks_shared_keys(q, keys, hw, valid, k, flat=flat)
            self.assertTrue(torch.equal(got[0], want[0]), f"sel k={k}")
            self.assertTrue(torch.equal(got[1], want[1]), f"ent k={k}")

    def test_short_flat_is_refused(self):
        q, keys, hw, valid, flat = _shared_case(2)
        with mock.patch.dict(os.environ, FUSED), self.assertRaises(ValueError):
            select_blocks_shared_keys(q, keys, hw, valid, 3, flat=flat[:-1])


class _OnCuda(torch.Tensor):
    """A CPU tensor that says it is on CUDA: the glue takes its kernel branch,
    where mocks stand in for the kernels."""

    @property
    def is_cuda(self):
        return True


class KernelRouteTest(unittest.TestCase):
    """Which kernels `select_blocks_shared_keys` takes on CUDA. One GPU:
    `index_score_prompt` (``n_vis`` passed on) and `topk_entries`. Tensor
    parallelism (``reduce``, ``tp``, `select_rows_shared_keys`) keeps
    `index_score_fused` and the torch top-k: the prompt kernels have not run
    under it."""

    def _kernels(self, call):
        from tnd.kernels import v4_index_score as K
        q, keys, hw, valid, flat = _shared_case()
        score = torch.randn(valid.shape)
        ids = torch.zeros(valid.shape[0], 4, dtype=torch.long)
        with mock.patch.dict(os.environ, {**UNFUSED, "TND_V4_INDEX_KERNEL": "1"}), \
                mock.patch.object(K, "index_score_prompt", return_value=score) as prompt, \
                mock.patch.object(K, "topk_entries", return_value=(ids, ids)) as top, \
                mock.patch.object(K, "index_score_fused", return_value=score) as fused:
            call(q.as_subclass(_OnCuda), keys, hw, valid, flat)
        return prompt, top, fused

    def test_one_gpu_takes_the_prompt_kernels(self):
        nv = torch.arange(13)
        prompt, top, fused = self._kernels(lambda q, k, hw, v, f: select_blocks_shared_keys(
            q, k, hw, v, 4, flat=f, n_vis=nv))
        self.assertEqual((prompt.call_count, top.call_count, fused.call_count), (1, 1, 0))
        self.assertTrue(torch.equal(prompt.call_args.kwargs["n_vis"], nv))
        self.assertIsNone(top.call_args.kwargs["valid"])            # n_vis replaces the mask

    def test_tensor_parallel_keeps_the_fused_score(self):
        from types import SimpleNamespace
        from tnd.kernels.v4_index_prefill import select_rows_shared_keys
        rows = SimpleNamespace(world=1, rank=0, group=None, all_gather_rows=lambda g, t: t)
        nv = torch.arange(13)
        for name, call in (
                ("reduce", lambda q, k, hw, v, f: select_blocks_shared_keys(
                    q, k, hw, v, 4, flat=f, reduce=lambda s: s, n_vis=nv)),
                ("tp", lambda q, k, hw, v, f: select_blocks_shared_keys(
                    q, k, hw, v, 4, flat=f, tp=True, n_vis=nv)),
                ("rows", lambda q, k, hw, v, f: select_rows_shared_keys(rows, q, k, hw, v, 4,
                                                                         flat=f))):
            with self.subTest(name):
                prompt, top, fused = self._kernels(call)
                self.assertEqual((prompt.call_count, top.call_count, fused.call_count),
                                 (0, 0, 1))


class ChunkRoadWiringTest(unittest.TestCase):
    """The toy model's chunk 2 (160 rows at position 97, 64 entries at ratio 4,
    index_topk 2: selection is live) with the fused route equals the old one."""

    def _chunk_two(self, env):
        import test_v4_chunk_prefill_road as road
        from tnd.models.deepseek_v4_attention import V4Attention
        torch.manual_seed(1)
        tokens = torch.randint(0, road.VOCAB, (road.N_TOK,)).tolist()
        m = road._model()
        road._forward(m, tokens[:97], 0)
        lists = []
        real = V4Attention._chunk_lists

        def spy(self, *a, **k):
            from tnd.kernels.v4_flashmla_prefill import EntryPrefix
            out = real(self, *a, **k)
            sel, ent = out[4], out[5]
            if isinstance(sel, EntryPrefix):    # a layer that does not select: build it
                sel, ent = sel.lists()
            lists.append((self.compress_ratio, sel, ent))
            return out
        with mock.patch.dict(os.environ, env), \
                mock.patch.object(V4Attention, "_chunk_lists", spy), \
                mock.patch.object(dsa_index, "_select_shared_keys_fused",
                                  wraps=dsa_index._select_shared_keys_fused) as fused, \
                torch.no_grad():
            logits = m.stack.prefill_paged(*road._chunk_args(m, tokens[97:257], 97),
                                           comps=m._comps, start_pos=97)[0]
        return logits, lists, fused.call_count

    def test_fused_chunk_equals_unfused(self):
        want, want_lists, n_old = self._chunk_two(UNFUSED)
        got, got_lists, n_new = self._chunk_two(FUSED)
        self.assertEqual(n_old, 0)
        self.assertGreater(n_new, 0, "the chunk did not take the fused selection")
        self.assertEqual(len(got_lists), len(want_lists))
        for (r, s1, e1), (_, s2, e2) in zip(want_lists, got_lists):
            if s1 is None:
                self.assertIsNone(s2)
                continue
            self.assertTrue(torch.equal(s1, s2), f"sel, ratio {r}")
            self.assertTrue(torch.equal(e1, e2), f"ent_flat, ratio {r}")
        self.assertTrue(torch.equal(got, want))

    def test_fused_chunk_reads_the_host_at_most_once(self):
        import test_v4_chunk_prefill_road as road
        import test_v4_chunk_road_host_reads as host_reads
        torch.manual_seed(1)
        tokens = torch.randint(0, road.VOCAB, (road.N_TOK,)).tolist()
        m = road._model()
        road._forward(m, tokens[:97], 0)
        with mock.patch.dict(os.environ, FUSED), host_reads.count_reads_in_chunk_attend() as c:
            road._forward(m, tokens[97:257], 97)
        self.assertEqual(c["calls"], len(m.stack.blocks))
        self.assertLessEqual(c["reads"], 1)


def _gpu_ok() -> bool:
    if not torch.cuda.is_available():
        return False
    from tnd.kernels.v4_index_score import _HAS_TRITON
    return _HAS_TRITON


def _gpu_case(s, n_ent, H=64, D=128, seed=0, exact=False):
    """Chunk-road inputs: ``vis[t, j] = j < (t + p + 1) // 4`` with ``p = 4 *
    n_ent - s`` (rows before position 0 see nothing). Ties from duplicate keys
    and zero query rows; an infinite score (row 3) and a NaN score (row 4).

    ``exact``: small integers, so every score is exact in fp32 whatever the
    order of its sums. The fused route scores with `index_key_fused` and the
    unfused one with `index_score_prompt`; only on such inputs do two kernels'
    scores, and so their selections, agree bit for bit."""
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(seed)
    if exact:
        q = torch.randint(-3, 4, (s, 1, H, D), device=dev, generator=g).to(torch.bfloat16)
        keys = torch.randint(-3, 4, (n_ent, D), device=dev, generator=g).to(torch.bfloat16)
        hw = torch.randint(-2, 3, (s, 1, H), device=dev, generator=g).float()
    else:
        q = (torch.randn(s, 1, H, D, device=dev, generator=g) * 0.5).to(torch.bfloat16)
        keys = (torch.randn(n_ent, D, device=dev, generator=g) * 0.5).to(torch.bfloat16)
        hw = torch.rand(s, 1, H, device=dev, generator=g) - 0.3
    keys[1::7] = keys[0::7][: keys[1::7].shape[0]]
    q[2::11] = 0
    if s > 4 and n_ent > 5:
        keys[5, 0] = 1e20
        q[3, 0, :, 0] = 1e20
        hw[3] = hw[3].abs() + 0.1                       # +inf: every head positive
        q[4, 0, :, 0] = 1e20
        hw[4, 0, ::2] = -1.0                            # inf - inf: NaN
        hw[4, 0, 1::2] = 1.0
    p = 4 * n_ent - s
    width = ((torch.arange(s, device=dev) + p + 1) // 4).clamp(min=0)
    vis = torch.arange(n_ent, device=dev).view(1, -1) < width.view(-1, 1)
    flat = torch.randperm(3 * n_ent, device=dev, generator=g)[:n_ent]
    return q, keys, hw, vis, flat


def _entry_order(sel, ent=None):
    """Each row's ids sorted, ``ent`` carried along: the same selection in score
    order and in entry order give the same tensors."""
    sel, perm = sel.sort(dim=-1)
    return sel if ent is None else (sel, ent.gather(-1, perm))


def _ms(fn, iters=5):
    fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / iters


@unittest.skipUnless(_gpu_ok(), "needs CUDA and Triton")
class GpuSelectGlueTest(unittest.TestCase):

    def setUp(self):
        p = mock.patch.dict(os.environ, {"TND_V4_INDEX_KERNEL": "1"})
        p.start()
        self.addCleanup(p.stop)

    def test_key_kernel_equals_its_twin_on_the_kernel_score(self):
        from tnd.kernels.v4_index_score import index_key_fused, index_score_fused
        for s, n_ent in ((5, 100), (2048, 4096), (300, 15000)):
            q, keys, hw, vis, _ = _gpu_case(s, n_ent)
            q3, hw2 = q.reshape(s, 64, 128), hw.reshape(s, 64)
            want = select_key_ref(index_score_fused(q3, keys, hw2), vis)
            self.assertTrue(torch.equal(index_key_fused(q3, keys, hw2, vis), want),
                            f"s={s} n_ent={n_ent}")

    def test_finish_kernel_equals_its_twin(self):
        from tnd.kernels.v4_index_score import index_key_fused, select_finish
        q, keys, hw, vis, flat = _gpu_case(2048, 4096)
        key = index_key_fused(q.reshape(2048, 64, 128), keys, hw.reshape(2048, 64), vis)
        top = key.topk(512, dim=-1)
        got = select_finish(*top, flat)
        want = select_finish_ref(*top, flat)
        self.assertTrue(torch.equal(got[0], want[0]))
        self.assertTrue(torch.equal(got[1], want[1]))

    def test_new_equals_old_bit_for_bit(self):
        for s in (1, 2048, 8192):
            for n_ent in (100, 512, 4096, 15000):
                q, keys, hw, vis, flat = _gpu_case(s, n_ent, exact=True)

                def old():
                    # the Triton score, whose head sum runs in the fused kernel's order:
                    # rows 3 and 4 of the case carry 1e20 values, so those sums are NOT
                    # order-free (the sm_100+ tcgen05 score sums the heads in 4 chains
                    # and moved one row's top-512 by one entry at s=8192, n_ent=4096);
                    # what this test pins is the glue after the score
                    with mock.patch.dict(os.environ, UNFUSED), \
                            mock.patch("tnd.kernels.v4_index_score_tc.tc_supported", lambda index: False):
                        return select_blocks_shared_keys(q, keys, hw, vis, 512, flat=flat)

                def new():
                    with mock.patch.dict(os.environ, FUSED):
                        return select_blocks_shared_keys(q, keys, hw, vis, 512, flat=flat)
                (s_old, e_old), (s_new, e_new) = (_entry_order(*old()),
                                                  _entry_order(*new()))
                self.assertTrue(torch.equal(s_new, s_old), f"sel s={s} n_ent={n_ent}")
                self.assertTrue(torch.equal(e_new, e_old), f"ent s={s} n_ent={n_ent}")
                print(f"[index-select-glue] s={s} n_ent={n_ent} "
                      f"old_ms={_ms(old):.3f} new_ms={_ms(new):.3f}", flush=True)
                del q, keys, hw, vis, flat, s_old, e_old, s_new, e_new
                torch.cuda.empty_cache()

    def test_shared_keys_and_a_random_mask(self):
        """The decode and ragged callers use `select_blocks_shared_keys`, and
        their masks need not be prefixes."""
        q, keys, hw, _, _ = _gpu_case(2048, 4096, seed=3, exact=True)
        g = torch.Generator(device="cuda").manual_seed(4)
        vis = torch.rand(2048, 4096, device="cuda", generator=g) < 0.1
        with mock.patch.dict(os.environ, UNFUSED):
            want = select_blocks_shared_keys(q, keys, hw, vis, 512)
        with mock.patch.dict(os.environ, FUSED):
            got = select_blocks_shared_keys(q, keys, hw, vis, 512)
        self.assertTrue(torch.equal(_entry_order(got), _entry_order(want)))

    def test_graph_replay_equals_eager(self):
        q, keys, hw, vis, flat = _gpu_case(2048, 4096)
        with mock.patch.dict(os.environ, FUSED):
            def fn():
                return select_blocks_shared_keys(q, keys, hw, vis, 512, flat=flat)
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(2):
                    fn()
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = fn()
            for seed in (0, 7):                         # new data in the same buffers
                q2, keys2, hw2, _, _ = _gpu_case(2048, 4096, seed=seed)
                q.copy_(q2)
                keys.copy_(keys2)
                hw.copy_(hw2)
                vis.copy_(torch.roll(vis, seed, dims=0))
                graph.replay()
                torch.cuda.synchronize()
                want = fn()
                self.assertTrue(torch.equal(out[0], want[0]), f"sel seed={seed}")
                self.assertTrue(torch.equal(out[1], want[1]), f"ent seed={seed}")


if __name__ == "__main__":
    unittest.main()
