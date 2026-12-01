"""`tnd.kernels.v4_index_score_tc`: the sm_100+ prompt score (bf16 and MXFP4).

What is pinned:
  * `mx4_pack` and the query kernel's MXFP4 output (`index_query_prefill(mx4=True)`)
    encode exactly the bf16 values they came from (fp4_act_quant outputs);
  * `index_score_prompt` on packed MXFP4 queries gives the bf16 path's scores to
    fp32 summation order and the same ``-inf`` cells, for road A (causal rule,
    lengths, q_offset, two sequences) and roads B/C (``n_vis``, one key table);
  * the FP4 path replays under a CUDA graph.

The bf16 tensor-core path is what `test_v4_index_score_prompt_gpu.py` checks
against the torch reference on an sm_100+ GPU. Skipped below sm_100.
"""
from __future__ import annotations

import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

H, D = 64, 128
_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _tc_ok() -> bool:
    if not torch.cuda.is_available():
        return False
    from tnd.kernels.v4_index_score_tc import tc_supported
    return tc_supported(torch.cuda.current_device())


def _decode(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """codes ``[R, D/2]``, scales ``[R, D/32]`` uint8 -> fp32 ``[R, D]``."""
    table = torch.tensor(_E2M1, device=codes.device)
    c = torch.stack([codes & 15, codes >> 4], dim=-1).reshape(codes.shape[0], -1).long()
    v = table[c & 7] * torch.where(c >= 8, -1.0, 1.0)
    s = torch.exp2(scales.float() - 127).repeat_interleave(32, dim=1)
    return v * s


def _fp4(shape, g, scale=0.5):
    from tnd.kernels.v4_rotate import rotate_activation
    from tnd.models.deepseek_v4_quant import fp4_act_quant
    x = (torch.randn(shape, device="cuda", generator=g) * scale).to(torch.bfloat16)
    return fp4_act_quant(rotate_activation(x), 32)


@unittest.skipUnless(_tc_ok(), "needs an sm_100+ GPU and Gluon")
class TcScoreTest(unittest.TestCase):
    def test_pack_is_exact(self):
        from tnd.kernels.v4_index_score_tc import mx4_pack
        g = torch.Generator(device="cuda").manual_seed(0)
        x = _fp4((4096, D), g)
        x[7] = 0                                   # an all-zero row
        x[9, :32] = 0                              # an all-zero block
        x[11] = _fp4((1, D), g, scale=1e-30)[0]    # tiny values
        x[13] = _fp4((1, D), g, scale=1e30)[0]     # huge values
        codes, scales = mx4_pack(x)
        self.assertTrue(torch.equal(_decode(codes, scales), x.float()))

    def test_query_mx4_same_values(self):
        from tnd.kernels.v4_index_prefill import index_query_prefill
        from tnd.kernels.v4_index_score_tc import MX4_ROW
        from tnd.models.deepseek_v4_attention import precompute_freqs_cis
        g = torch.Generator(device="cuda").manual_seed(1)
        freqs = precompute_freqs_cis(64, 4096, 65536, 160000.0, 16.0, 32.0, 1.0).cuda()
        q_raw = torch.randn(2, 777, H * D, device="cuda", generator=g).to(torch.bfloat16)
        ref = index_query_prefill(q_raw, freqs, 0, H, D, 64)
        got = index_query_prefill(q_raw, freqs, 0, H, D, 64, mx4=True)
        self.assertEqual(tuple(got.shape), (2, 777, H, MX4_ROW))
        flat = got.reshape(-1, MX4_ROW)
        self.assertTrue(torch.equal(_decode(flat[:, :D // 2], flat[:, D // 2:D // 2 + 4]),
                                    ref.reshape(-1, D).float()))

    def _check(self, got, want, what):
        self.assertTrue(torch.equal(torch.isinf(got), torch.isinf(want)), f"{what}: -inf cells differ")
        fin = torch.isfinite(want)
        d = (got[fin] - want[fin]).abs()
        tol = 1e-5 * want[fin].abs().max().clamp_min(1e-30)
        self.assertLessEqual(float(d.max()), float(tol), f"{what}: max |d| {float(d.max())}")

    def _packed(self, q):
        from tnd.kernels.v4_index_score_tc import MX4_ROW, mx4_pack
        codes, scales = mx4_pack(q)
        p = torch.zeros((codes.shape[0], MX4_ROW), device=q.device, dtype=torch.uint8)
        p[:, :D // 2] = codes
        p[:, D // 2:D // 2 + 4] = scales
        return p.view(*q.shape[:-1], MX4_ROW)

    def test_road_a(self):
        from tnd.kernels.v4_index_score import index_score_prompt
        g = torch.Generator(device="cuda").manual_seed(2)
        for b, s, K, q_off, lens in [(1, 2048, 512, 0, None), (2, 1001, 260, 40, [1001, 777]),
                                     (1, 7, 2, 0, None)]:
            q = _fp4((b, s, H, D), g)
            kv = _fp4((b, K, D), g)
            w = torch.rand(b, s, H, device="cuda", generator=g) - 0.3
            L = None if lens is None else torch.tensor(lens, device="cuda")
            want = index_score_prompt(q, kv, w, ratio=4, q_offset=q_off, lengths=L)
            got = index_score_prompt(self._packed(q), kv, w, ratio=4, q_offset=q_off, lengths=L)
            self._check(got, want, f"road A b={b} s={s} K={K}")

    def test_roads_bc(self):
        from tnd.kernels.v4_index_score import index_score_prompt
        g = torch.Generator(device="cuda").manual_seed(3)
        for rows, K in [(2048, 4096), (64, 4096), (9, 130)]:
            q = _fp4((rows, 1, H, D), g)
            keys = _fp4((K, D), g)
            w = torch.rand(rows, 1, H, device="cuda", generator=g) - 0.3
            nv = (torch.arange(rows, device="cuda") + 4 * K - rows + 1) // 4
            for n_vis in (nv, None):
                want = index_score_prompt(q, keys, w, n_vis=n_vis)
                got = index_score_prompt(self._packed(q), keys, w, n_vis=n_vis)
                self._check(got, want, f"roads B/C {rows}x{K} n_vis={n_vis is not None}")

    def test_graph_replay(self):
        from tnd.kernels.v4_index_score import index_score_prompt
        g = torch.Generator(device="cuda").manual_seed(4)
        q = self._packed(_fp4((1, 1024, H, D), g))
        kv = _fp4((1, 256, D), g)
        w = torch.rand(1, 1024, H, device="cuda", generator=g)
        eager = index_score_prompt(q, kv, w, ratio=4)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            index_score_prompt(q, kv, w, ratio=4)
        torch.cuda.current_stream().wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = index_score_prompt(q, kv, w, ratio=4)
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out, eager))


if __name__ == "__main__":
    unittest.main()
