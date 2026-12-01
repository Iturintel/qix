"""DeepSeek-V4.1's projection chains on V4's fused kernels, on a GPU (plan-2026-10-26-
v41-fused-kernels row 2). Skips without CUDA + Triton.

At V4.1-Flash's shapes (q_lora_rank 1,280; 64 heads of 512 with a 64-lane RoPE tail;
window rows of 512 quantised per 32; 32 index heads of 128), each kernel against the
torch chain it replaces, at 1 / 4 / 64 / 2,048 rows:

* `rms_weighted` at 1,280 lanes against `V41RMSNorm`: the sum of squares is the only
  reduction, so the rows agree to one bf16 ulp (the bar) and almost all bit for bit.
* `heads_rope` (q, and inverse for o) against `_rope_tail`: the same fp32 products
  and casts; FMA contraction may move a last bit before the bf16 round.
* `norm_rope_write_v41` against `kv_norm` -> `_rope_tail` -> `fp8_round_trip` ->
  `V41WindowStore.write`: the kv rows, the arena's fp8 bytes and scale bytes. The
  norm's reduction order can move a lane by one bf16 ulp before quantisation, so a
  lane may land one e4m3 step away; the test counts those and holds them under
  0.2 %, and prints the count so a drift would show.
* `index_query_rows(hadamard=False)` against `_rope_tail` -> `fp4_act_quant(32)`.
* the trash slot (-1), the capture / replay of all four, and the tiny model's three
  runner roads on the GPU with every fused call checked in place against the chain.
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
DIM, QR, H, HD, RD = 5120, 1280, 64, 512, 64
IH, IHD = 32, 128
EPS = 1e-6
ROWS = (1, 4, 64, 2048)
P = 4096                                     # rotary table rows


def _table(seed):
    from tnd.models.deepseek_v4_attention import precompute_freqs_cis
    torch.manual_seed(seed)
    return precompute_freqs_cis(RD, P, 0, 10000.0).cuda()


def _ulp_frac(a, b):
    a, b = a.float(), b.float()
    ulp = torch.maximum(b.abs(), torch.full_like(b, 1e-3)) * 2 ** -7
    return ((a - b).abs() > ulp).float().mean().item()


@unittest.skipUnless(GPU, "needs CUDA + Triton")
class KernelsAgainstChains(unittest.TestCase):
    def setUp(self):
        self.table = _table(1)
        self.g = torch.Generator(device="cuda").manual_seed(2)

    def _rows(self, T, *shape, scale=1.0):
        return (torch.randn(T, *shape, device="cuda", generator=self.g) * scale).to(torch.bfloat16)

    def _pos(self, T):
        return torch.randint(0, P, (T,), device="cuda", generator=self.g)

    def test_rms_weighted_1280(self):
        from tnd.kernels.v4_decode_fused import rms_weighted
        from tnd.models.deepseek_v41_layers import V41RMSNorm
        norm = V41RMSNorm(QR, EPS, device="cuda")
        with torch.no_grad():
            norm.weight.copy_(torch.rand(QR, device="cuda", generator=self.g) + 0.5)
        for T in ROWS:
            with self.subTest(T=T):
                x = self._rows(T, QR, scale=2.0)
                got = rms_weighted(x, norm.weight, EPS)
                want = norm(x)
                frac = _ulp_frac(got, want)
                exact = torch.equal(got, want)
                print(f"[rope-fused] rms_weighted T={T}: >1ulp {frac:.2e} exact={exact}", flush=True)
                self.assertLess(frac, 1e-3)

    def test_heads_rope_q_and_o(self):
        from tnd.kernels.v4_decode_fused import heads_rope
        from tnd.models.deepseek_v41_model import _rope_tail
        for T in ROWS:
            for inverse in (False, True):
                with self.subTest(T=T, inverse=inverse):
                    x = self._rows(T, H, HD)
                    pos = self._pos(T)
                    got = heads_rope(x, self.table, pos, RD, inverse=inverse)
                    want = _rope_tail(x.view(1, T, H, HD), RD, self.table[pos].view(1, T, -1),
                                      inverse=inverse)[0]
                    self.assertTrue(torch.equal(got[..., :-RD], want[..., :-RD]), "untouched lanes")
                    frac = _ulp_frac(got, want)
                    mism = (got != want).float().mean().item()
                    print(f"[rope-fused] heads_rope T={T} inverse={inverse}: >1ulp {frac:.2e} "
                          f"lanes differing {mism:.2e}", flush=True)
                    self.assertLess(frac, 1e-3)

    def _window(self, n_slots):
        from tnd.models.deepseek_v41_window import V41WindowStore
        return V41WindowStore(2, n_slots, 1, HD, device="cuda")

    def test_norm_rope_write(self):
        from tnd.kernels.v4_decode_fused import norm_rope_write_v41
        from tnd.kernels.v4_fp8_linear import fp8_round_trip
        from tnd.models.deepseek_v41_layers import V41RMSNorm
        from tnd.models.deepseek_v41_model import _rope_tail
        from tnd.models.deepseek_v41_window import dequant_window
        norm = V41RMSNorm(HD, EPS, device="cuda")
        with torch.no_grad():
            norm.weight.copy_(torch.rand(HD, device="cuda", generator=self.g) + 0.5)
        for T in ROWS:
            with self.subTest(T=T):
                x = self._rows(T, HD, scale=3.0)
                pos = self._pos(T)
                slots = torch.randperm(T + 8, device="cuda", generator=self.g)[:T]
                slots[0] = -1                                            # the trash slot
                wa, wb = self._window(T + 8), self._window(T + 8)
                got = norm_rope_write_v41(x, norm.weight, EPS, self.table, pos, wa, 1, slots, RD)
                want = fp8_round_trip(_rope_tail(norm(x).view(1, T, HD), RD,
                                                 self.table[pos].view(1, T, -1))[0], 32)
                wb.write(1, slots, want)
                frac = _ulp_frac(got, want)
                self.assertLess(frac, 2e-3, f"kv rows: {frac:.2e} off by > 1 ulp")
                va, sa = wa.vals[1].view(torch.uint8), wa.scales[1]
                vb, sb = wb.vals[1].view(torch.uint8), wb.scales[1]
                byte_mism = (va != vb).float().mean().item()
                scale_mism = (sa != sb).float().mean().item()
                print(f"[rope-fused] norm_rope_write T={T}: kv >1ulp {frac:.2e} "
                      f"arena bytes differing {byte_mism:.2e} scale bytes {scale_mism:.2e}", flush=True)
                self.assertLess(byte_mism, 2e-3)
                self.assertLess(scale_mism, 2e-3)
                # the trash slot took row 0; layer 0's arena is untouched
                self.assertTrue(torch.equal(wa.vals[0].view(torch.uint8), wb.vals[0].view(torch.uint8)))
                keep = slots >= 0                                        # row 0 went to the trash
                if int(keep.sum()):
                    da = dequant_window(wa.vals[1][slots[keep]], wa.scales[1][slots[keep]])
                    self.assertLess(_ulp_frac(da, got[keep]), 2e-3, "the arena dequantises to the kv")

    def test_index_query(self):
        from tnd.kernels.v4_index_prefill import index_query_rows
        from tnd.models.deepseek_v4_quant import fp4_act_quant
        from tnd.models.deepseek_v41_model import _rope_tail
        for T in ROWS:
            with self.subTest(T=T):
                q = self._rows(T, IH * IHD)
                pos = self._pos(T)
                got = index_query_rows(q, self.table, pos, IH, IHD, RD, 32, hadamard=False)
                want = fp4_act_quant(_rope_tail(q.view(1, T, IH, IHD), RD,
                                                self.table[pos].view(1, T, -1)), 32)[0]
                mism = (got != want).float().mean().item()
                print(f"[rope-fused] index_query T={T}: lanes differing {mism:.2e}", flush=True)
                self.assertLess(mism, 2e-3)

    def test_capture_replay(self):
        from tnd.kernels.v4_decode_fused import heads_rope, norm_rope_write_v41, rms_weighted
        from tnd.kernels.v4_index_prefill import index_query_rows
        T = 4
        w1 = torch.rand(QR, device="cuda", generator=self.g) + 0.5
        w2 = torch.rand(HD, device="cuda", generator=self.g) + 0.5
        xq, xh, xk, xi = self._rows(T, QR), self._rows(T, H, HD), self._rows(T, HD), self._rows(T, IH * IHD)
        pos = self._pos(T)
        slots = torch.arange(T, device="cuda")
        win = self._window(T + 1)

        def run():
            return (rms_weighted(xq, w1, EPS), heads_rope(xh, self.table, pos, RD),
                    norm_rope_write_v41(xk, w2, EPS, self.table, pos, win, 0, slots, RD),
                    index_query_rows(xi, self.table, pos, IH, IHD, RD, 32, hadamard=False))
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
        arena = (win.vals[0].clone(), win.scales[0].clone())
        want = run()
        for a, b, name in zip(out, want, ("rms", "rope", "kv", "iq")):
            self.assertTrue(torch.equal(a, b), f"{name}: replay differs from eager")
        self.assertTrue(torch.equal(arena[0].view(torch.uint8), win.vals[0].view(torch.uint8)))
        self.assertTrue(torch.equal(arena[1], win.scales[0]))


@unittest.skipUnless(GPU, "needs CUDA + Triton")
class RunnerRoadsOnGpu(unittest.TestCase):
    """The tiny model's three roads (reference prefill, decode, chunk) with the fused
    calls checked in place against the chain on the same inputs."""

    def test_every_fused_call_matches_the_chain(self):
        from test_deepseek_v41_model import _pair
        from tnd.models import deepseek_v41_model as M
        from tnd.models import deepseek_v41_layers as L
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        test = self
        counts = {"queries": 0, "kv": 0, "project": 0, "iq": 0}
        oq, okv, op, oiq = M.V41Attention.queries, M.V41Attention.window_kv_write, \
            M.V41Attention.project, L.V41Indexer.queries

        def queries(self, x, freqs, positions=None, table=None):
            got = oq(self, x, freqs, positions, table)
            if positions is not None:
                want = oq(self, x, freqs)
                test.assertLess(_ulp_frac(got[0], want[0]), 2e-3, "q")
                test.assertLess(_ulp_frac(got[1], want[1]), 2e-3, "qr")
                counts["queries"] += 1
            return got

        def window_kv_write(self, x, freqs, window, layer, slots, positions=None, table=None):
            if positions is not None:
                want = self.window_kv(x, freqs)
                got = okv(self, x, freqs, window, layer, slots, positions, table)
                test.assertLess(_ulp_frac(got, want), 2e-3, "kv")
                counts["kv"] += 1
                return got
            return okv(self, x, freqs, window, layer, slots)

        def project(self, o, freqs, positions=None, table=None):
            got = op(self, o, freqs, positions, table)
            if positions is not None:
                test.assertLess(_ulp_frac(got, op(self, o, freqs)), 2e-3, "project")
                counts["project"] += 1
            return got

        def iqueries(self, x, qr, freqs_q, positions=None, table=None):
            got = oiq(self, x, qr, freqs_q, positions, table)
            if positions is not None:
                want = oiq(self, x, qr, freqs_q)
                test.assertLess((got[0] != want[0]).float().mean().item(), 2e-3, "index q")
                test.assertTrue(torch.equal(got[1], want[1]))
                counts["iq"] += 1
            return got

        with unittest.mock.patch.object(M.V41Attention, "queries", queries), \
                unittest.mock.patch.object(M.V41Attention, "window_kv_write", window_kv_write), \
                unittest.mock.patch.object(M.V41Attention, "project", project), \
                unittest.mock.patch.object(L.V41Indexer, "queries", iqueries), \
                unittest.mock.patch.dict(os.environ, {"TND_V41_DECODE_ROAD": "fast"}):
            _, args, _, eager = _pair()
            eager = eager.cuda()
            eager.rebuild_derived_buffers("cuda")
            eager.reset_caches("cuda")
            # the hasher is not a module: its tables move by hand
            for name, val in list(vars(eager.hasher).items()):
                if isinstance(val, torch.Tensor):
                    setattr(eager.hasher, name, val.cuda())
            BS = 16
            r = V41PagedRunner(eager, num_blocks=24, block_size=BS)
            bt = torch.tensor([[5, 9, 2, 7], [1, 3, 14, 4], [10, 12, 15, 16]], dtype=torch.int32, device="cuda")
            lens = [40, 23, 33]
            g = torch.Generator().manual_seed(1)
            with torch.inference_mode():
                last = []
                for i, n in enumerate(lens):
                    x = torch.randint(0, args.vocab_size, (n,), generator=g).cuda()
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
        print(f"[rope-fused] runner roads: fused calls checked {counts}", flush=True)
        self.assertGreater(min(counts.values()), 0, counts)


if __name__ == "__main__":
    unittest.main()
