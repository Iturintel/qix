"""DeepSeek-V4.1's fused decode selection on a GPU: `V41Indexer.select_gathered`
(`index_score_gathered(valid=, round_bf16=True)` + `topk_flat_from_keys`, or the masked
score + `topk_flat_wide` past `TOPK_FLAT_MAX_KC`) against independent references, and
the runner's audit on the tiny model. Ported from perf/v41-select-fused (68c3e0ba,
9f13ed5c, 6d4e484b). Skips without CUDA + Triton.

At V4.1-Flash's indexer shapes (32 heads of 128, fp4-rounded bf16 queries and keys,
index_topk 512, attention blocks of 128):

1. Key rounding: the key form's int64 key equals `select_key_ref` of the score form's
   bf16 output, bit for bit, with holes in ``valid`` and -1 ids.
2. Equal to the chain on torch's multi-block top-k shapes (8 x 32,768; 128 x 8,192),
   where ``torch.topk`` also gives equal scores to the lower index; with and without a
   candidate mask.
3. Edge rows against the stable-sort reference: ``n_ent`` 0, 1, k - 1, k, k + 1, width;
   a candidate mask leaving exactly k finite entries; width 16,384 (the one-launch
   kernel) and 16,385 (`topk_flat_wide`). Rows wider than 16,384 take `topk_flat_wide`,
   never the key path, and give the key path's ids (its torch ``topk`` fallback) on
   every row, at 1-32 rows and widths up to 32,768. Its input is the masked bf16 score
   with ``-0.0`` folded, bit for bit; picks handed over in any order come out in entry
   order.
4. Constructed ties against the stable-sort reference: entries share 2-4 key vectors
   (one of them zero, so ``+-0.0``), all-equal rows, ties across the k-th place and
   across the candidate-mask border; single- and multi-block shapes.
5. A captured call replays equal to the eager call at widths 4k-32k.
6. The tiny model's `V41PagedRunner` selects with the kernel on a pure decode step, on
   the decode rows of a step that also reads a prompt, and inside a captured decode
   graph; at ``TND_V41_SELECT_FUSED=0`` it never does. Each eager fused selection is
   checked in place by the runner's audit against the chain; a pure decode step builds
   one address list per ratio.
7. Every form the gathered kernel had before this work (V4's score and key, V4.1's bf16
   score) compiles to the same PTX as at the base commit `c530a957` and writes the same
   output: one kernel serves V4 and V4.1, and the KEY/ROUND/MASK branches added since
   leave V4's forms untouched.

The references and the chain come from `test_deepseek_v41_select_audit`.

    python3 -m pytest tests/test_deepseek_v41_select_wide_gpu.py -v
"""
from __future__ import annotations

import contextlib
import difflib
import hashlib
import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(__file__))

import torch  # noqa: E402

from tnd.kernels.v4_index_score import _HAS_TRITON  # noqa: E402

GPU = torch.cuda.is_available() and _HAS_TRITON
H, D = 32, 128


def _fp4(x):
    from tnd.models.deepseek_v4_quant import fp4_act_quant
    return fp4_act_quant(x, 32)


def _inputs(B, W, seed, pool=None, negative_rows=0):
    """Queries ``[B, 1, H, D]``, head weights ``[B, 1, H]``, an arena of ``W`` keys and
    each row's ids into it (a permutation). With ``pool``, the arena's keys are copies
    of ``pool`` vectors (one of them zero), so entries tie exactly. The first
    ``negative_rows`` rows get negative head weights (their zero scores are -0.0)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = _fp4(torch.randn(B, H, D, device="cuda", generator=g).to(torch.bfloat16))
    w = torch.randn(B, H, device="cuda", generator=g) * 0.05
    w[:negative_rows] = -w[:negative_rows].abs()
    if pool is None:
        arena = _fp4(torch.randn(W, D, device="cuda", generator=g).to(torch.bfloat16))
    else:
        vec = _fp4(torch.randn(pool, D, device="cuda", generator=g).to(torch.bfloat16))
        vec[0] = 0
        arena = vec[torch.randint(pool, (W,), device="cuda", generator=g)]
    ids = torch.rand(B, W, device="cuda", generator=g).argsort(dim=-1)
    return q.view(B, 1, H, D), w.to(torch.bfloat16).view(B, 1, H), arena, ids


def _rows_ids(ids, n_ent):
    W = ids.shape[1]
    inside = torch.arange(W, device=ids.device) < n_ent.view(-1, 1)
    return torch.where(inside, ids, torch.full_like(ids, -1)), inside


def _score(q, w, arena, ids):
    from tnd.models.deepseek_v41_layers import V41Indexer
    return V41Indexer.score_gathered(q, w, arena, ids)[:, 0]          # bf16 [B, W]


def _select(q, w, arena, ids, valid, bt, ratio):
    from test_deepseek_v41_select_audit import BS, K
    from tnd.models.deepseek_v41_layers import V41Indexer
    return V41Indexer.select_gathered(q, w, arena, ids, valid, K, bt, ratio, BS)


@unittest.skipUnless(GPU, "needs CUDA + Triton")
class KeyRounding(unittest.TestCase):
    def test_key_is_the_key_of_the_bf16_score(self):
        from tnd.dsa_index import select_key_ref
        from tnd.kernels.v4_index_score import index_score_gathered
        for B in (1, 4, 32, 128):
            for W in (1024, 8192, 16384, 32768):
                q, w, arena, ids = _inputs(B, W, seed=B * W)
                g = torch.Generator(device="cuda").manual_seed(B + W)
                ids = torch.where(torch.rand(B, W, device="cuda", generator=g) < 0.02,
                                  torch.full_like(ids, -1), ids)
                valid = torch.rand(B, W, device="cuda", generator=g) < 0.9
                q3, w2 = q.view(B, H, D), w.view(B, H)
                score = index_score_gathered(q3, arena, ids, w2, round_bf16=True)
                key = index_score_gathered(q3, arena, ids, w2, valid=valid, round_bf16=True)
                self.assertTrue(torch.equal(key, select_key_ref(score.float(), valid)),
                                f"B={B} W={W}")


@unittest.skipUnless(GPU, "needs CUDA + Triton")
class EqualToTheChain(unittest.TestCase):
    def test_multi_block_shapes(self):
        from test_deepseek_v41_select_audit import K, block_table, candidates, chain_ids
        from tnd.models.deepseek_v41_paged import _torch_topk_multiblock
        g = torch.Generator().manual_seed(0)
        for B, W in ((8, 32768), (128, 8192)):
            self.assertTrue(_torch_topk_multiblock(B, W))
            for ratio in (1, 2):
                for with_cand in (False, True):
                    q, w, arena, ids = _inputs(B, W, seed=W + ratio)
                    n_ent = torch.randint(W // 2, W + 1, (B,), generator=g)
                    n_ent[0] = W
                    cand = candidates(n_ent, W, 2048, 8, g).cuda() if with_cand else None
                    n_ent = n_ent.cuda()
                    rid, inside = _rows_ids(ids, n_ent)
                    bt = block_table(B, W, ratio, g, "cuda")
                    want, _, _, _ = chain_ids(_score(q, w, arena, rid), n_ent, cand, K, bt, ratio)
                    valid = inside if cand is None else inside & cand
                    got = _select(q, w, arena, rid, valid, bt, ratio)
                    self.assertTrue(torch.equal(got, want),
                                    f"B={B} W={W} ratio={ratio} cand={with_cand}: "
                                    f"{int((got != want).any(-1).sum())} rows differ")


@unittest.skipUnless(GPU, "needs CUDA + Triton")
class EdgeRows(unittest.TestCase):
    def test_against_the_stable_sort(self):
        from test_deepseek_v41_select_audit import K, block_table, stable_ref
        g = torch.Generator().manual_seed(1)
        for W in (600, 16384, 16385):
            n_ent = torch.tensor([0, 1, K - 1, K, K + 1, W - 3, W, W]).cuda()
            B = n_ent.shape[0]
            q, w, arena, ids = _inputs(B, W, seed=W)
            rid, inside = _rows_ids(ids, n_ent)
            valid = inside.clone()
            # the last row: a candidate mask that leaves exactly k finite entries
            keep = torch.randperm(W, generator=g)[:K].cuda()
            valid[-1] = False
            valid[-1, keep] = True
            bt = block_table(B, W, 1, g, "cuda")
            s = _score(q, w, arena, rid)
            got = _select(q, w, arena, rid, valid, bt, 1)
            self.assertTrue(torch.equal(got, stable_ref(s, valid, K, bt, 1)), f"W={W}")
            self.assertEqual(int((got[-1] >= 0).sum()), K)


@unittest.skipUnless(GPU, "needs CUDA + Triton")
class WideRows(unittest.TestCase):
    def test_wide_rows_take_flashinfer_and_equal_the_key_path(self):
        from test_deepseek_v41_select_audit import K, block_table
        from tnd.kernels import v4_index_score as ks
        if not ks.wide_topk_available():
            self.skipTest("FlashInfer's top_k cannot run here (see the warning); wide rows keep the chain")
        g = torch.Generator().manual_seed(4)
        for B in (1, 8, 32):
            for W in (16385, 24576, 32768):
                for pool in (None, 2):
                    q, w, arena, ids = _inputs(B, W, seed=B + W, pool=pool, negative_rows=1)
                    n_ent = torch.randint(K // 2, W + 1, (B,), generator=g).cuda()
                    n_ent[0] = W
                    rid, inside = _rows_ids(ids, n_ent)
                    valid = inside & (torch.rand(B, W, generator=g) < 0.6).cuda()
                    bt = block_table(B, W, 1, g, "cuda")
                    with mock.patch.object(ks, "topk_flat_wide", wraps=ks.topk_flat_wide) as wide, \
                            mock.patch.object(ks, "topk_flat_from_keys", wraps=ks.topk_flat_from_keys) as keys:
                        got = _select(q, w, arena, rid, valid, bt, 1)
                    self.assertEqual((wide.call_count, keys.call_count), (1, 0))
                    key = ks.index_score_gathered(q.view(B, H, D), arena, rid, w.view(B, H), valid=valid,
                                                  round_bf16=True)
                    want = ks.topk_flat_from_keys(key, K, bt, 1, 128, 128)
                    self.assertTrue(torch.equal(got, want),
                                    f"B={B} W={W} pool={pool}: {int((got != want).any(-1).sum())} rows differ")

    def test_the_masked_score_is_the_bf16_score_with_the_mask_and_no_negative_zero(self):
        from tnd.kernels.v4_index_score import index_score_gathered
        B, W = 8, 32768
        q, w, arena, ids = _inputs(B, W, seed=5, pool=2, negative_rows=4)
        g = torch.Generator(device="cuda").manual_seed(5)
        valid = torch.rand(B, W, device="cuda", generator=g) < 0.7
        q3, w2 = q.view(B, H, D), w.view(B, H)
        score = index_score_gathered(q3, arena, ids, w2, round_bf16=True)
        self.assertTrue(bool((score.view(torch.int16) == -32768).any()), "no -0.0 was constructed")
        want = score.masked_fill(~valid, float("-inf"))
        want = torch.where(want == 0, torch.zeros_like(want), want)
        got = index_score_gathered(q3, arena, ids, w2, valid=valid, round_bf16=True, as_key=False)
        self.assertTrue(torch.equal(got.view(torch.int16), want.view(torch.int16)))

    def test_picks_in_any_order_come_out_in_entry_order(self):
        """FlashInfer's order of the picks is unspecified: the same picks shuffled must
        give the same ids."""
        import flashinfer
        from test_deepseek_v41_select_audit import K, block_table
        from tnd.kernels import v4_index_score as ks
        if not ks.wide_topk_available():
            self.skipTest("FlashInfer's top_k cannot run here (see the warning); wide rows keep the chain")
        from tnd.kernels.v4_index_score import topk_flat_wide
        g = torch.Generator().manual_seed(6)
        B, W = 8, 32768
        score = torch.randn(B, W, generator=g).to(torch.bfloat16).cuda()
        score[1, 300:] = float("-inf")                  # a row with fewer finite entries than k
        bt = block_table(B, W, 1, g, "cuda")
        want = topk_flat_wide(score, K, bt, 1, 128, 128)
        top_k = flashinfer.top_k

        def shuffled(*a, **kw):
            vals, idx = top_k(*a, **kw)
            perm = torch.rand(idx.shape, device=idx.device).argsort(dim=-1)
            return vals.gather(-1, perm), idx.gather(-1, perm)
        with mock.patch.object(flashinfer, "top_k", shuffled):
            got = topk_flat_wide(score, K, bt, 1, 128, 128)
        self.assertTrue(torch.equal(got, want))
        self.assertEqual(int((want[1] >= 0).sum()), 300)
        self.assertTrue(bool((want[1, 300:] == -1).all()))


@unittest.skipUnless(GPU, "needs CUDA + Triton")
class ConstructedTies(unittest.TestCase):
    def test_against_the_stable_sort(self):
        from test_deepseek_v41_select_audit import K, block_table, stable_ref
        g = torch.Generator().manual_seed(2)
        for B, W in ((8, 16384), (8, 32768), (128, 8192)):
            for pool in (1, 2, 4):
                q, w, arena, ids = _inputs(B, W, seed=B + W + pool, pool=pool, negative_rows=2)
                n_ent = torch.randint(K // 2, W + 1, (B,), generator=g).cuda()
                rid, inside = _rows_ids(ids, n_ent)
                # a mask that cuts through every tied group
                valid = inside & (torch.rand(B, W, generator=g) < 0.7).cuda()
                bt = block_table(B, W, 1, g, "cuda")
                s = _score(q, w, arena, rid)
                ties = (s.float() == s.float().max(dim=-1, keepdim=True).values).sum(-1)
                self.assertGreater(int(ties.min()), 1, "no tie was constructed")
                got = _select(q, w, arena, rid, valid, bt, 1)
                self.assertTrue(torch.equal(got, stable_ref(s, valid, K, bt, 1)),
                                f"B={B} W={W} pool={pool}")


@unittest.skipUnless(GPU, "needs CUDA + Triton")
class GraphReplay(unittest.TestCase):
    def test_replay_equals_eager(self):
        from test_deepseek_v41_select_audit import block_table
        g = torch.Generator().manual_seed(3)
        for W in (4096, 8192, 16384, 32768):
            B = 16
            q, w, arena, ids = _inputs(B, W, seed=W)
            n_ent = torch.randint(1, W + 1, (B,), generator=g).cuda()
            rid, inside = _rows_ids(ids, n_ent)
            bt = block_table(B, W, 2, g, "cuda")

            def run():
                return _select(q, w, arena, rid, inside, bt, 2)

            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                run()
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = run()
            graph.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(out, run()), f"W={W}")


# The tiny model and rig of `test_deepseek_v41_decode_graphs`. Its default candidate
# pool (2 blocks of 2 positions for top-4) is below `select_fusable`'s bound, so the
# runner would keep the chain on every layer; 3 blocks reach it.
DEV = "cuda"
TINY_BS = 16
TINY_LENS = (40, 23, 33)
TINY_TABLES = ([5, 9, 2, 7, 11, 13], [1, 3, 14, 4, 6, 8], [10, 12, 15, 16, 17, 18])


def _dense_moe(self, x, input_ids=None):
    """V4MoE without host reads: every routed expert runs on every token, weighted by
    its gate weight (0 where not routed)."""
    shape = x.shape
    xf = x.reshape(-1, self.dim)
    weights, indices = self.gate(xf, input_ids.reshape(-1) if input_ids is not None else None)
    y = torch.zeros_like(xf, dtype=torch.float32)
    for i, expert in enumerate(self.experts):
        y += expert(xf, (weights * (indices == i)).sum(-1, keepdim=True))
    return (y + self.shared_experts(xf)).type_as(x).reshape(shape)


@unittest.skipUnless(GPU, "needs CUDA + Triton")
class RunnerRoads(unittest.TestCase):
    """`select_gathered` calls are counted on each road. Outside a capture every
    selection runs in ``audit`` mode, so the runner's `_audit_select` compares the
    fused ids with the chain's (equal, or different only inside the entries tied at
    the k-th score), and the step goes on with the fused ids."""

    def setUp(self):
        from test_deepseek_v41_model import _pair
        from tnd.models.deepseek_v41_layers import V41Indexer
        _, args, _, eager = _pair(candidate_topk_blocks=3)
        eager = eager.to(DEV)
        eager.rebuild_derived_buffers(DEV)
        eager.reset_caches(DEV)
        for name, val in list(vars(eager.hasher).items()):
            if isinstance(val, torch.Tensor):
                setattr(eager.hasher, name, val.to(DEV))
        self.eager = eager
        g = torch.Generator().manual_seed(11)
        self.prompts = [torch.randint(0, args.vocab_size, (n,), generator=g).to(DEV) for n in TINY_LENS]
        self.bt = torch.tensor(TINY_TABLES, dtype=torch.int32, device=DEV)
        self.calls = 0
        orig = V41Indexer.select_gathered

        def counted(*a, **kw):
            self.calls += 1
            return orig(*a, **kw)

        for p in (mock.patch.object(V41Indexer, "select_gathered", staticmethod(counted)),
                  mock.patch.dict(os.environ, {"TND_V41_DECODE_ROAD": "fast"})):
            p.start()
            self.addCleanup(p.stop)

    def _fused_in_place(self):
        """`_select_decode` in ``audit`` mode returning the fused ids; inside a capture
        (no host reads allowed) the fused path alone."""
        from tnd.models import deepseek_v41_paged as P
        orig_decode, orig_fused = P.V41PagedRunner._select_decode, P.V41PagedRunner._select_fused
        last = []

        def fused(runner, *a, **kw):
            last.append(orig_fused(runner, *a, **kw))
            return last[-1]

        def decode(runner, blk, x, *a, **kw):
            if x.is_cuda and torch.cuda.is_current_stream_capturing():
                with mock.patch.dict(os.environ, {"TND_V41_SELECT_FUSED": "1"}):
                    return orig_decode(runner, blk, x, *a, **kw)
            last.clear()
            with mock.patch.dict(os.environ, {"TND_V41_SELECT_FUSED": "audit"}):
                chain = orig_decode(runner, blk, x, *a, **kw)
            return last.pop() if last else chain           # the candidate source keeps the chain

        return mock.patch.multiple(P.V41PagedRunner, _select_decode=decode, _select_fused=fused)

    def _runner(self):
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        return V41PagedRunner(self.eager, num_blocks=24, block_size=TINY_BS)

    def _slots(self, i, positions):
        return torch.tensor([int(self.bt[i][p // TINY_BS]) * TINY_BS + p % TINY_BS for p in positions],
                            device=DEV)

    def _prefill(self, r, rows):
        for i in rows:
            n = self.prompts[i].numel()
            r(self.prompts[i], torch.arange(n, device=DEV), slot_mapping=self._slots(i, range(n)),
              block_table=self.bt[i:i + 1], query_start_loc=torch.tensor([0, n], device=DEV))

    def _decode_inputs(self, pos):
        toks = torch.tensor([3, 7, 11], device=DEV)
        sm = torch.cat([self._slots(i, [int(pos[i])]) for i in range(3)])
        return toks, sm

    def _decode(self, r, pos):
        toks, sm = self._decode_inputs(pos)
        return r(toks, pos, slot_mapping=sm, block_table=self.bt, num_decodes=3, num_prefills=0,
                 max_seq_len=int(pos.max()) + 1)

    def _mixed(self, r):
        """Rows 0 and 1 decode one token each in the step that reads row 2's prompt."""
        p = self.prompts[2]
        n = p.numel()
        toks = torch.cat([torch.tensor([3, 7], device=DEV), p])
        pos = torch.cat([torch.tensor(TINY_LENS[:2], device=DEV), torch.arange(n, device=DEV)])
        sm = torch.cat([self._slots(0, [TINY_LENS[0]]), self._slots(1, [TINY_LENS[1]]),
                        self._slots(2, range(n))])
        r(toks, pos, slot_mapping=sm, block_table=self.bt,
          query_start_loc=torch.tensor([0, 1, 2, 2 + n], device=DEV), num_decodes=2,
          num_prefills=1, max_seq_len=max(TINY_LENS[0] + 1, n))

    def _assert_audit(self, *runners):
        tot = [0] * 5
        for r in runners:
            for v in r._select_audit.values():
                tot = [a + b for a, b in zip(tot, v)]
        calls, rows, differ, off_tie, bad = tot
        print(f"[select-fused] runner audit: {calls} calls, {rows} rows, {differ} rows differ "
              f"from the chain, {off_tie} outside the k-th tie, {bad} malformed", flush=True)
        self.assertGreater(calls, 0)
        self.assertEqual((off_tie, bad), (0, 0))

    def test_eager_steps_select_with_the_kernel(self):
        with self._fused_in_place(), torch.inference_mode():
            r = self._runner()
            self._prefill(r, (0, 1))
            self._mixed(r)
            mixed = self.calls
            pos = torch.tensor([TINY_LENS[0] + 1, TINY_LENS[1] + 1, TINY_LENS[2]], device=DEV)
            for _ in range(2):
                self._decode(r, pos)
                pos = pos + 1
        print(f"[select-fused] runner: {mixed} fused calls in the mixed step, "
              f"{self.calls - mixed} in 2 pure decode steps", flush=True)
        self.assertGreater(mixed, 0, "mixed step")
        self.assertGreater(self.calls - mixed, 0, "pure decode")
        self.assertEqual(r.graph_replays, 0)
        self._assert_audit(r)

    def test_a_captured_decode_step_selects_with_the_kernel(self):
        """A replay runs no Python, so the kernel's calls are counted at capture and
        the replay is held to the eager fused step at the same context bucket. The tiny
        model's torch MoE reads expert counts on the host, which a capture refuses; both
        runners use the dense MoE above instead (the real model's experts are stacked)."""
        from tnd.models.deepseek_v4_moe import V4MoE
        from tnd.models.deepseek_v41_graphs import V41DecodeGraphs
        pos = torch.tensor(TINY_LENS, device=DEV)
        toks, sm = self._decode_inputs(pos)
        with self._fused_in_place(), torch.inference_mode(), \
                mock.patch.object(V4MoE, "forward", _dense_moe):
            ref = self._runner()
            self._prefill(ref, (0, 1, 2))
            want = ref._decode_at(toks, pos, sm.long(), self.bt, 64)
            r = self._runner()
            self._prefill(r, (0, 1, 2))
            bank = V41DecodeGraphs(r, (1, 2, 4), (64, 128))
            before = self.calls
            bank.capture_all(bank.keys(self.bt.shape[1], TINY_BS), self.bt[:1])
            captured = self.calls - before
            r.graphs = bank
            before = self.calls
            got = self._decode(r, pos)                      # context 41: the (4, 64) graph
            replayed = self.calls - before
        print(f"[select-fused] graphs: {captured} fused calls while capturing, "
              f"{r.graph_replays} replay", flush=True)
        self.assertGreater(captured, 0)
        self.assertEqual(r.graph_replays, 1)
        self.assertEqual(replayed, 0)
        self.assertTrue(torch.equal(got, want), (got - want).abs().max())
        self._assert_audit(ref, r)

    def test_a_decode_pass_builds_one_address_list_per_ratio(self):
        """On both switch settings a pure decode step builds `_index_flat_ids` once per
        compression ratio, and its logits equal those of a runner that builds the list
        on every selecting layer."""
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        orig = V41PagedRunner._index_flat_ids
        builds = []

        def counted(runner, *a):
            builds.append(a[3])                                 # the ratio
            return orig(runner, *a)

        def per_layer(runner, ctx, *a):
            return runner._index_flat_ids(*a)

        pos = torch.tensor([TINY_LENS[0], TINY_LENS[1], TINY_LENS[2]], device=DEV)
        for switch in ("1", "0"):
            out = {}
            for mode in ("reuse", "per-layer"):
                patches = [mock.patch.dict(os.environ, {"TND_V41_SELECT_FUSED": switch}),
                           mock.patch.object(V41PagedRunner, "_index_flat_ids", counted)]
                if mode == "per-layer":
                    patches.append(mock.patch.object(V41PagedRunner, "_decode_flat_ids", per_layer))
                with contextlib.ExitStack() as st, torch.inference_mode():
                    for p in patches:
                        st.enter_context(p)
                    r = self._runner()
                    self._prefill(r, (0, 1, 2))
                    builds.clear()
                    out[mode] = self._decode(r, pos)
                    layers = [x.ratio for x in r.model.roles if x.ratio and x.index_source]
                    self.assertGreater(len(layers), len(set(layers)), "a ratio with 2+ selecting layers")
                    want = len(set(layers)) if mode == "reuse" else len(layers)
                    self.assertEqual(sorted(set(builds)), sorted(set(layers)), f"{switch} {mode}")
                    self.assertEqual(len(builds), want, f"switch {switch} {mode}: builds {builds}")
            print(f"[select-fused] switch {switch}: {len(set(layers))} address lists per pass "
                  f"for {len(layers)} selecting layers", flush=True)
            self.assertTrue(torch.equal(out["reuse"], out["per-layer"]), f"switch {switch}")
            self.assertEqual(self.calls > 0, switch == "1")
            self.calls = 0

    def test_switch_off_never_calls_the_kernel(self):
        with mock.patch.dict(os.environ, {"TND_V41_SELECT_FUSED": "0"}), torch.inference_mode():
            r = self._runner()
            self._prefill(r, (0, 1))
            self._mixed(r)
            self._decode(r, torch.tensor([TINY_LENS[0] + 1, TINY_LENS[1] + 1, TINY_LENS[2]],
                                         device=DEV))
        self.assertEqual(self.calls, 0)
        self.assertEqual(r._select_audit, {})


# `v4_index_score.py` before the `KEY and ROUND` branch (the fusion rows' tip, from which
# both perf/v41-next's D2c and perf/v41-select-fused started). A node without a checkout
# takes the file from ``TND_V4_INDEX_SCORE_BASE``; its sha256 is pinned.
BASE_SHA = "c530a957da1f63d08f02ae30f5af45f377738a4a"
BASE_SOURCE_SHA256 = "45d23ec5888fcff013483bf791809d38364d9d095d5636280676e3db5575380a"
KERNEL_FILE = "python/tnd/kernels/v4_index_score.py"


def _base_source() -> str:
    path = os.environ.get("TND_V4_INDEX_SCORE_BASE")
    if path:
        with open(path, encoding="utf-8") as f:
            return f.read()
    repo = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    return subprocess.run(["git", "-C", repo, "show", f"{BASE_SHA}:{KERNEL_FILE}"],
                          check=True, capture_output=True, text=True).stdout


def _load(name, path):
    """A fresh copy of the kernel module: new JIT functions, so nothing compiled
    earlier in this process (with line info) is reused."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _gathered(mod, *args, **kw):
    """`index_score_gathered` from ``mod``: its output and the kernel it launched."""
    jit, launched = mod._index_score_gather_kernel, []

    class Grab:
        def __getitem__(self, grid):
            def launch(*a, **k):
                launched.append(jit[grid](*a, **k))
                return launched[-1]
            return launch

    with mock.patch.object(mod, "_index_score_gather_kernel", Grab()):
        out = mod.index_score_gathered(*args, **kw)
    return out, launched[0]


def _ptx(kernel):
    return [ln for ln in kernel.asm["ptx"].splitlines() if not ln.lstrip().startswith("//")]


@unittest.skipUnless(GPU, "needs CUDA + Triton")
class V4KernelUnchanged(unittest.TestCase):
    """V4's score and key and V4.1's bf16 score, at V4's indexer shape (64 heads of
    128), against the base commit's file. Line info is off and the Triton cache is
    fresh, so source line numbers cannot make the PTX differ. The PTX is the identity:
    on B200 (Triton 3.6) ptxas gave one PTX two cubins that differ only in uniform
    register numbers, depending on what the process compiled before."""

    def test_every_earlier_form_compiles_to_the_same_ptx(self):
        import triton
        from tnd.kernels import v4_index_score as now_file
        src = _base_source()
        self.assertEqual(hashlib.sha256(src.encode()).hexdigest(), BASE_SOURCE_SHA256,
                         "not the base commit's v4_index_score.py")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base_path = os.path.join(tmp.name, "v4_index_score_base.py")
        with open(base_path, "w", encoding="utf-8") as f:
            f.write(src)
        env = {"TRITON_DISABLE_LINE_INFO": "1", "TRITON_CACHE_DIR": os.path.join(tmp.name, "cache")}
        g = torch.Generator(device=DEV).manual_seed(5)
        B, H4, D4, N, W = 4, 64, 128, 8192, 4096
        q = torch.randn(B, H4, D4, device=DEV, generator=g).to(torch.bfloat16)
        arena = torch.randn(N, D4, device=DEV, generator=g).to(torch.bfloat16)
        ids = torch.randint(0, N, (B, W), device=DEV, generator=g)
        ids[:, -100:] = -1
        hw = torch.randn(B, H4, device=DEV, generator=g) * 0.05
        valid = torch.rand(B, W, device=DEV, generator=g) < 0.9
        forms = {"V4 score": {}, "V4.1 bf16 score": {"round_bf16": True},
                 "V4 key (KEY=True, ROUND=False)": {"valid": valid}}
        # The env var alone is read too early (at import) to switch line info off here.
        with mock.patch.dict(os.environ, env), \
                mock.patch.object(triton.knobs.compilation, "disable_line_info", True):
            base = _load("v4_index_score_base", base_path)
            now = _load("v4_index_score_now", now_file.__file__)
            for name, kw in forms.items():
                with self.subTest(form=name):
                    want, k0 = _gathered(base, q, arena, ids, hw, **kw)
                    got, k1 = _gathered(now, q, arena, ids, hw, **kw)
                    h0, h1 = (hashlib.sha256("\n".join(_ptx(k)).encode()).hexdigest() for k in (k0, k1))
                    c0, c1 = (hashlib.sha256(k.asm["cubin"]).hexdigest()[:16] for k in (k0, k1))
                    print(f"[select-fused] {name}: ptx base {h0[:16]} now {h1[:16]} | "
                          f"cubin base {c0} now {c1}", flush=True)
                    self.assertFalse(any(".loc" in ln for ln in _ptx(k1)), "line info is on")
                    self.assertEqual(h0, h1, "\n".join(list(difflib.unified_diff(
                        _ptx(k0), _ptx(k1), "base", "now", lineterm=""))[:40]))
                    self.assertTrue(torch.equal(got, want), name)


if __name__ == "__main__":
    unittest.main()
