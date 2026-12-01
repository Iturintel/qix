"""DeepSeek-V4.1's compressed entries and index keys on V4's index-query kernel, on a
GPU ( row 5). Skips without CUDA + Triton.

At V4.1-Flash's shapes (entries of 512 with a 64-lane RoPE tail and FP4 with an E4M3
scale per 16; keys of 128 after a weighted RMSNorm, FP4 with a power-of-two scale per
32) at 1 / 4 / 128 / 2,048 rows: `index_query_rows(e4m3_scale=True)` against
`cache_entries`' chain, `rms_weighted` + `index_query_rows` against `keys`' chain, the
scatter into an arena against the runner's `index_put` (trash rows included), capture
and replay, the compressor's norm, and the tiny model's roads with every fused entry
and key write checked in place against the chain.
"""
from __future__ import annotations

import os
import sys
import unittest
import unittest.mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(__file__))

import torch  # noqa: E402

from tnd.kernels.v4_decode_fused import HAVE_TRITON  # noqa: E402

GPU = torch.cuda.is_available() and HAVE_TRITON
D, IHD, RD, EPS = 512, 128, 64, 1e-6
P = 4096


def _table(seed):
    from tnd.models.deepseek_v4_attention import precompute_freqs_cis
    torch.manual_seed(seed)
    return precompute_freqs_cis(RD, P, 65536, 160000.0, 1.0, 32.0, 1.0).cuda()


def _ulp_frac(a, b):
    a, b = a.float(), b.float()
    ulp = torch.maximum(b.abs(), torch.full_like(b, 1e-3)) * 2 ** -7
    return ((a - b).abs() > ulp).float().mean().item()


@unittest.skipUnless(GPU, "needs CUDA + Triton")
class KernelsAgainstChains(unittest.TestCase):
    def setUp(self):
        self.table = _table(1)
        self.g = torch.Generator(device="cuda").manual_seed(2)

    def _pos(self, T):
        return torch.randint(0, P, (T,), device="cuda", generator=self.g)

    def test_entries(self):
        from tnd.kernels.v4_index_prefill import index_query_rows
        from tnd.models.deepseek_v4_quant import fp4_act_quant_e4m3
        from tnd.models.deepseek_v41_model import _rope_tail
        for T in (1, 4, 128, 2048):
            with self.subTest(T=T):
                lat = (torch.randn(T, D, device="cuda", generator=self.g) * 3).to(torch.bfloat16)
                pos = self._pos(T)
                got = index_query_rows(lat, self.table, pos, 1, D, RD, 16, hadamard=False, e4m3_scale=True)[:, 0]
                want = fp4_act_quant_e4m3(_rope_tail(lat.view(1, T, D), RD, self.table[pos].view(1, T, -1)), 16)[0]
                mism = (got != want).float().mean().item()
                print(f"[compress-fused] entries T={T}: lanes differing {mism:.2e}", flush=True)
                self.assertEqual(mism, 0.0, "entries: correctly rounded divisions make the kernel bit-equal")

    def test_keys(self):
        from tnd.kernels.v4_decode_fused import rms_weighted
        from tnd.kernels.v4_index_prefill import index_query_rows
        from tnd.models.deepseek_v4_quant import fp4_act_quant
        from tnd.models.deepseek_v41_layers import V41RMSNorm
        from tnd.models.deepseek_v41_model import _rope_tail
        norm = V41RMSNorm(IHD, EPS, device="cuda")
        with torch.no_grad():
            norm.weight.copy_(torch.rand(IHD, device="cuda", generator=self.g) + 0.5)
        for T in (1, 4, 128, 2048):
            with self.subTest(T=T):
                k = torch.randn(T, IHD, device="cuda", generator=self.g).to(torch.bfloat16)
                pos = self._pos(T)
                got = index_query_rows(rms_weighted(k, norm.weight, EPS), self.table, pos, 1, IHD, RD, 32,
                                       hadamard=False)[:, 0]
                want = fp4_act_quant(_rope_tail(norm(k).view(1, T, IHD), RD, self.table[pos].view(1, T, -1)), 32)[0]
                mism = (got != want).float().mean().item()
                frac = _ulp_frac(got, want)
                print(f"[compress-fused] keys T={T}: lanes differing {mism:.2e} (>1ulp {frac:.2e})", flush=True)
                self.assertLess(frac, 2e-3)

    def test_scatter_equals_index_put(self):
        from tnd.kernels.v4_index_prefill import index_query_rows
        T, NB, PER = 37, 12, 8
        lat = torch.randn(T, D, device="cuda", generator=self.g).to(torch.bfloat16)
        pos = self._pos(T)
        eb = torch.randint(0, NB, (T,), device="cuda", generator=self.g)
        eo = torch.randint(0, PER, (T,), device="cuda", generator=self.g)
        eb[:5] = NB - 1                                              # the trash block takes 5 rows
        rows = index_query_rows(lat, self.table, pos, 1, D, RD, 16, hadamard=False, e4m3_scale=True)[:, 0]
        a = torch.zeros(NB, PER, D, device="cuda", dtype=torch.bfloat16)
        b = a.clone()
        # duplicates: the last writer wins on both sides only if there are none; make them unique
        flat = eb * PER + eo
        uniq = torch.unique(flat)
        keep = torch.zeros(T, dtype=torch.bool, device="cuda")
        first = {}
        for i, f in enumerate(flat.tolist()):
            if f not in first:
                first[f] = i
                keep[i] = True
        lat, pos, eb, eo, flat, rows = lat[keep], pos[keep], eb[keep], eo[keep], flat[keep], rows[keep]
        a[eb, eo] = rows
        r = index_query_rows(lat, self.table, pos, 1, D, RD, 16, hadamard=False, e4m3_scale=True,
                             dst=flat, out=b.view(-1, D))
        self.assertIsNone(r)
        self.assertTrue(torch.equal(a, b))

    def test_capture_replay(self):
        from tnd.kernels.v4_index_prefill import index_query_rows
        T = 4
        lat = torch.randn(T, D, device="cuda", generator=self.g).to(torch.bfloat16)
        pos = self._pos(T)
        arena = torch.zeros(3, 8, D, device="cuda", dtype=torch.bfloat16)
        dst = torch.tensor([1, 5, 9, 23], device="cuda")
        f = lambda: index_query_rows(lat, self.table, pos, 1, D, RD, 16, hadamard=False, e4m3_scale=True,  # noqa: E731
                                     dst=dst, out=arena.view(-1, D))
        f()
        want = arena.clone()
        arena.zero_()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            f()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            f()
        arena.zero_()
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(arena, want))


@unittest.skipUnless(GPU, "needs CUDA + Triton")
class RunnerRoadsOnGpu(unittest.TestCase):
    def test_every_fused_write_matches_the_chain(self):
        from test_deepseek_v41_model import _pair
        from tnd.models import deepseek_v41_layers as L
        from tnd.models import deepseek_v41_model as M
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        test = self
        counts = {"entries": 0, "keys": 0, "pool": 0}
        oce, okeys, opool = M.V41Attention.cache_entries, L.V41Indexer.keys, L.V41Compressor.pool

        def _own(dst):
            """Rows whose destination no other row shares: a slot several rows write
            (the trash block takes every dropped row) keeps the last writer on both
            sides, so only unshared rows compare."""
            u, inv, cnt = torch.unique(dst, return_inverse=True, return_counts=True)
            return cnt[inv] == 1

        def cache_entries(self, latent, freqs, positions=None, table=None, dst=None, out=None):
            got = oce(self, latent, freqs, positions, table, dst, out)
            if positions is not None:
                want = oce(self, latent, freqs).reshape(-1, self.head_dim)
                if got is None:
                    own = _own(dst)
                    rows, want = out[dst][own], want[own]
                else:
                    rows = got.reshape(-1, self.head_dim)
                if rows.numel():
                    test.assertLess((rows != want).float().mean().item(), 2e-3, "entries")
                counts["entries"] += 1
            return got

        def keys(self, latent, freqs, positions=None, table=None, dst=None, out=None):
            got = okeys(self, latent, freqs, positions, table, dst, out)
            if positions is not None:
                want = okeys(self, latent, freqs).reshape(-1, self.index_head_dim)
                if got is None:
                    own = _own(dst)
                    rows, want = out[dst][own], want[own]
                else:
                    rows = got.reshape(-1, self.index_head_dim)
                if rows.numel():
                    test.assertLess(_ulp_frac(rows, want), 2e-3, "keys")
                counts["keys"] += 1
            return got

        def pool(self, kv, score, out_dtype):
            got = opool(self, kv, score, out_dtype)
            with unittest.mock.patch.dict(os.environ, {"TND_V41_COMPRESS_FUSED": "0"}):
                want = opool(self, kv, score, out_dtype)
            test.assertLess(_ulp_frac(got, want), 2e-3, "pool norm")
            counts["pool"] += 1
            return got

        with unittest.mock.patch.object(M.V41Attention, "cache_entries", cache_entries), \
                unittest.mock.patch.object(L.V41Indexer, "keys", keys), \
                unittest.mock.patch.object(L.V41Compressor, "pool", pool), \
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
                for _ in range(4):
                    toks = torch.stack(last).argmax(-1)
                    sm = torch.tensor([int(bt[i][int(pos[i]) // BS]) * BS + int(pos[i]) % BS
                                       for i in range(3)], device="cuda")
                    lg = r(toks, pos, slot_mapping=sm, block_table=bt, num_decodes=3,
                           num_prefills=0, max_seq_len=int(pos.max()) + 1)
                    last = list(lg)
                    pos = pos + 1
        print(f"[compress-fused] runner roads: fused calls checked {counts}", flush=True)
        self.assertGreater(min(counts.values()), 0, counts)


if __name__ == "__main__":
    unittest.main()
