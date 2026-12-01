"""DeepSeek-V4.1's index score on V4's fused kernels, on a GPU (plan-2026-10-26-
v41-fused-kernels row 3). Skips without CUDA + Triton.

At V4.1-Flash's indexer shapes (32 heads of 128, bf16 fp4-rounded queries and
keys): `index_score_fused(round_bf16=True)` (a chunk: one row's entries against
all its queries) and `index_score_gathered(round_bf16=True)` (decode: each row's
entries by flat id) against the reference `V41Indexer._score_slice`. The kernels
round where the reference rounds, so the only difference left is the dot's fp32
summation order on the tensor cores; the test prints the fraction of score lanes
that differ and the top-k set agreement per query and holds the latter at V4's
99.5 % bar. Padding is -inf; the gathered form equals gather-then-fused; capture /
replay; the tiny model's roads with every fused score checked in place.
"""
from __future__ import annotations

import os
import sys
import unittest
import unittest.mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(__file__))

import torch  # noqa: E402

from tnd.kernels.v4_index_score import _HAS_TRITON  # noqa: E402

GPU = torch.cuda.is_available() and _HAS_TRITON
H, D, K = 32, 128, 512


def _fp4(x):
    from tnd.models.deepseek_v4_quant import fp4_act_quant
    return fp4_act_quant(x, 32)


def _data(S, T, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = _fp4(torch.randn(S, H, D, device="cuda", generator=g).to(torch.bfloat16))
    k = _fp4(torch.randn(T, D, device="cuda", generator=g).to(torch.bfloat16))
    w = (torch.randn(S, H, device="cuda", generator=g) * 0.05).to(torch.bfloat16)
    return q, k, w


def _topk_agree(a, b, k):
    """Mean over queries of |top-k(a) ∩ top-k(b)| / k."""
    k = min(k, a.shape[-1])
    ia = a.float().topk(k, dim=-1).indices
    ib = b.float().topk(k, dim=-1).indices
    agree = []
    for x, y in zip(ia, ib):
        agree.append(len(set(x.tolist()) & set(y.tolist())) / k)
    return sum(agree) / len(agree)


@unittest.skipUnless(GPU, "needs CUDA + Triton")
class FusedScoreAgainstReference(unittest.TestCase):
    def test_chunk_form(self):
        from tnd.kernels.v4_index_score import index_score_fused
        from tnd.models.deepseek_v41_layers import V41Indexer
        for S, T in ((1, 300), (64, 4096), (2048, 8192)):
            with self.subTest(S=S, T=T):
                q, k, w = _data(S, T, S + T)
                want = V41Indexer._score_slice(q.view(1, S, H, D), w.view(1, S, H), k.view(1, T, D))[0]
                got = index_score_fused(q, k, w, round_bf16=True)
                self.assertEqual(got.dtype, torch.bfloat16)
                diff = (got != want).float().mean().item()
                agree = _topk_agree(got, want, K)
                print(f"[index-fused] chunk S={S} T={T}: lanes differing {diff:.2e}, "
                      f"top-{min(K, T)} agreement {agree:.4%}", flush=True)
                self.assertLess(diff, 1e-2)
                self.assertGreaterEqual(agree, 0.995)

    def test_decode_form(self):
        from tnd.kernels.v4_index_score import index_score_fused, index_score_gathered
        from tnd.models.deepseek_v41_layers import V41Indexer
        g = torch.Generator(device="cuda").manual_seed(7)
        N = 20000                                                     # arena rows
        arena = _fp4(torch.randn(N, D, device="cuda", generator=g).to(torch.bfloat16))
        for B, width in ((1, 4096), (4, 4096), (128, 8192), (16, 16384)):
            with self.subTest(B=B, width=width):
                q, _, w = _data(B, 1, B + width)
                n_ent = torch.randint(1, width + 1, (B,), device="cuda", generator=g)
                n_ent[0] = width
                e = torch.arange(width, device="cuda").expand(B, width)
                flat = torch.randint(0, N, (B, width), device="cuda", generator=g)
                flat = torch.where(e < n_ent.view(B, 1), flat, torch.full_like(flat, -1))
                got = index_score_gathered(q, arena, flat, w, round_bf16=True)
                self.assertEqual(got.dtype, torch.bfloat16)
                # padding is -inf
                self.assertTrue(torch.isinf(got[flat < 0]).all())
                # the reference on the gathered rows (zero past the end, then masked)
                rows = arena[flat.clamp(min=0)] * (flat >= 0).unsqueeze(-1).to(arena.dtype)
                want = torch.cat([V41Indexer._score_slice(q[b:b + 1].view(1, 1, H, D), w[b:b + 1].view(1, 1, H),
                                                          rows[b:b + 1]) for b in range(B)], 0)[:, 0]
                want = want.masked_fill(flat < 0, float("-inf"))
                diff = (got != want).float().mean().item()
                agree = _topk_agree(got, want, K)
                print(f"[index-fused] decode B={B} width={width}: lanes differing {diff:.2e}, "
                      f"top-{K} agreement {agree:.4%}", flush=True)
                self.assertLess(diff, 1e-2)
                self.assertGreaterEqual(agree, 0.995)
                # the gathered form equals gather-then-fused, lane for lane
                alt = torch.stack([index_score_fused(q[b:b + 1], rows[b], w[b:b + 1], round_bf16=True)[0]
                                   for b in range(B)]).masked_fill(flat < 0, float("-inf"))
                self.assertTrue(torch.equal(got, alt), "gathered vs gather-then-fused")

    def test_capture_replay(self):
        from tnd.kernels.v4_index_score import index_score_fused, index_score_gathered
        q, k, w = _data(4, 4096, 11)
        flat = torch.arange(4096, device="cuda").expand(4, 4096).contiguous()

        def run():
            return index_score_fused(q, k, w, round_bf16=True), index_score_gathered(q, k, flat, w, round_bf16=True)
        run()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            run()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = run()
        g.replay()
        torch.cuda.synchronize()
        want = run()
        for a, b, name in zip(out, want, ("fused", "gathered")):
            self.assertTrue(torch.equal(a, b), f"{name}: replay differs from eager")


@unittest.skipUnless(GPU, "needs CUDA + Triton")
class RunnerRoadsOnGpu(unittest.TestCase):
    def test_every_fused_score_matches_the_chain(self):
        from test_deepseek_v41_model import _pair
        from tnd.models import deepseek_v41_paged as P
        from tnd.models.deepseek_v41_layers import V41Indexer
        test = self
        calls = {"n": 0, "lanes": 0, "diff": 0}
        orig = P.V41PagedRunner._index_scores

        def scores(self, ix, x, qr, f_tok, arena, bt, n_ent, width, ratio, rp=None, ctx=None, valid=None):
            out = orig(self, ix, x, qr, f_tok, arena, bt, n_ent, width, ratio, rp, ctx, valid)
            # the KEY route (D2c) returns keys; the scores it keys are the score form's
            got = out if valid is None else orig(self, ix, x, qr, f_tok, arena, bt, n_ent, width, ratio, rp, ctx)
            with unittest.mock.patch.dict(os.environ, {"TND_V41_INDEX_FUSED": "0"}):
                want = orig(self, ix, x, qr, f_tok, arena, bt, n_ent, width, ratio, rp, ctx)
            test.assertEqual(got.shape, want.shape)
            # the chain scores padding 0 and masks it later; the gathered kernel writes -inf
            inside = torch.arange(width, device=x.device) < n_ent.view(-1, 1, 1)
            g, wt = got.masked_fill(~inside, 0).float(), want.masked_fill(~inside, 0).float()
            calls["n"] += 1
            calls["lanes"] += g.numel()
            calls["diff"] += int((g != wt).sum())
            test.assertLess(((g != wt).float().mean().item()), 1e-2)
            return out

        with unittest.mock.patch.object(P.V41PagedRunner, "_index_scores", scores), \
                unittest.mock.patch.dict(os.environ, {"TND_V41_DECODE_ROAD": "fast"}):
            _, args, _, eager = _pair()
            eager = eager.cuda()
            eager.rebuild_derived_buffers("cuda")
            eager.reset_caches("cuda")
            for name, val in list(vars(eager.hasher).items()):
                if isinstance(val, torch.Tensor):
                    setattr(eager.hasher, name, val.cuda())
            BS = 16
            r = P.V41PagedRunner(eager, num_blocks=24, block_size=BS)
            bt = torch.tensor([[5, 9, 2, 7], [1, 3, 14, 4], [10, 12, 15, 16]], dtype=torch.int32, device="cuda")
            lens = [40, 23, 33]
            gen = torch.Generator().manual_seed(1)
            with torch.inference_mode():
                last = []
                for i, n in enumerate(lens):
                    x = torch.randint(0, args.vocab_size, (n,), generator=gen).cuda()
                    sm = torch.tensor([int(bt[i][p // BS]) * BS + p % BS for p in range(n)], device="cuda")
                    lg = r(x, torch.arange(n, device="cuda"), slot_mapping=sm, block_table=bt[i:i + 1],
                           query_start_loc=torch.tensor([0, n], device="cuda"))
                    last.append(lg[-1])
                pos = torch.tensor(lens, device="cuda")
                for _ in range(2):
                    toks = torch.stack(last).argmax(-1)
                    sm = torch.tensor([int(bt[i][int(pos[i]) // BS]) * BS + int(pos[i]) % BS
                                       for i in range(3)], device="cuda")
                    lg = r(toks, pos, slot_mapping=sm, block_table=bt, num_decodes=3,
                           num_prefills=0, max_seq_len=int(pos.max()) + 1)
                    last = list(lg)
                    pos = pos + 1
        print(f"[index-fused] runner roads: {calls['n']} fused score calls, "
              f"{calls['diff']} of {calls['lanes']} lanes differ from the chain", flush=True)
        self.assertGreater(calls["n"], 0)


if __name__ == "__main__":
    unittest.main()
