"""DeepSeek-V4.1's Engram gate kernel on a GPU
row 4). Skips without CUDA + Triton.

`engram_gate` against its twin `engram_gate_torch` (the chain after `wkv`) at
V4.1-Flash's width (hc 4, dim 5,120) for 1 / 4 / 128 / 2,048 tokens, with and
without a token mask. fp32 throughout on both sides; the three reductions over
5,120 lanes sum in another order, so a bf16 lane may flip by one ulp rarely: the
fraction is printed and held at V4's one-ulp bar. Capture / replay, and the tiny
model's runner with every Engram call checked in place against the chain.
"""
from __future__ import annotations

import os
import sys
import unittest
import unittest.mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(__file__))

import torch  # noqa: E402

from tnd.kernels.v41_engram_triton import HAVE_TRITON  # noqa: E402

GPU = torch.cuda.is_available() and HAVE_TRITON
HC, D, EPS = 4, 5120, 1e-6


def _ulp_frac(a, b):
    a, b = a.float(), b.float()
    ulp = torch.maximum(b.abs(), torch.full_like(b, 1e-3)) * 2 ** -7
    return ((a - b).abs() > ulp).float().mean().item()


def _data(T, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(T, HC, D, device="cuda", generator=g).to(torch.bfloat16)
    kv = torch.randn(T, D * (HC + 1), device="cuda", generator=g).to(torch.bfloat16)
    w = (torch.rand(HC, D, device="cuda", generator=g) + 0.5) * (torch.rand(HC, D, device="cuda", generator=g) + 0.5)
    mask = torch.rand(T, device="cuda", generator=g) > 0.3
    return x, kv, w, mask


@unittest.skipUnless(GPU, "needs CUDA + Triton")
class KernelAgainstTwin(unittest.TestCase):
    def test_sizes_and_mask(self):
        from tnd.kernels.v41_engram_triton import engram_gate, engram_gate_torch
        for T in (1, 4, 128, 2048):
            x, kv, w, mask = _data(T, T)
            for m in (None, mask):
                with self.subTest(T=T, mask=m is not None):
                    got = engram_gate(x, kv, w, EPS, m)
                    want = engram_gate_torch(x, kv, w, EPS, m)
                    frac = _ulp_frac(got, want)
                    mism = (got != want).float().mean().item()
                    print(f"[engram-fused] T={T} mask={m is not None}: >1ulp {frac:.2e} lanes differing {mism:.2e}",
                          flush=True)
                    self.assertLess(frac, 2e-3)
                    if m is not None:
                        # a masked token passes through: the gate is 0, out == x exactly
                        self.assertTrue(torch.equal(got[~m], x[~m]))

    def test_capture_replay(self):
        from tnd.kernels.v41_engram_triton import engram_gate
        x, kv, w, _ = _data(4, 9)
        f = lambda: engram_gate(x, kv, w, EPS)                           # noqa: E731
        f()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            f()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = f()
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out, f()))


@unittest.skipUnless(GPU, "needs CUDA + Triton")
class RunnerOnGpu(unittest.TestCase):
    def test_every_engram_call_matches_the_chain(self):
        from test_deepseek_v41_model import _pair
        from tnd.models import deepseek_v41_layers as L
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        test = self
        calls = {"n": 0}
        orig = L.V41Engram.forward

        def forward(self, x, hash_ids, token_mask=None, reduce=None, lookup=None):
            got = orig(self, x, hash_ids, token_mask, reduce, lookup)
            with unittest.mock.patch.dict(os.environ, {"TND_V41_ENGRAM_FUSED": "0"}):
                want = orig(self, x, hash_ids, token_mask, reduce, lookup)
            test.assertLess(_ulp_frac(got, want), 2e-3)
            calls["n"] += 1
            return got

        with unittest.mock.patch.object(L.V41Engram, "forward", forward), \
                unittest.mock.patch.dict(os.environ, {"TND_V41_DECODE_ROAD": "fast"}):
            _, args, _, eager = _pair()
            eager = eager.cuda()
            eager.rebuild_derived_buffers("cuda")
            eager.reset_caches("cuda")
            for name, val in list(vars(eager.hasher).items()):
                if isinstance(val, torch.Tensor):
                    setattr(eager.hasher, name, val.cuda())
            BS = 16
            r = V41PagedRunner(eager, num_blocks=24, block_size=BS)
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
        print(f"[engram-fused] runner: {calls['n']} Engram calls checked", flush=True)
        self.assertGreater(calls["n"], 0)


if __name__ == "__main__":
    unittest.main()
