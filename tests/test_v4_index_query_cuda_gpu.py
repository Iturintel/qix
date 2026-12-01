"""The CUDA indexer query (csrc/models/v4_index_query.cu) against the torch chain and the Triton kernel.

`v4_index_query` must give the reference chain's bits -- `fp4_act_quant(rotate_activation(cat(q[..., :-64],
apply_rotary_emb(q[..., -64:], f))), 32)` -- at every row count, with int32 and int64 positions, a
row-strided input and inside a CUDA graph, and the head weights `(w_raw * scale).float()` from the same
launch. Against `_index_query_kernel` (the Hadamard on the tensor core) the differing values are counted:
that kernel sums in another order. V4-Flash shapes: 64 heads x
128, RoPE on the last 64, FP4 blocks of 32. Skips without CUDA, Triton or the op.
"""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import torch  # noqa: E402

from tnd.kernels.v4_decode_fused import HAVE_TRITON  # noqa: E402

GPU = torch.cuda.is_available() and HAVE_TRITON
H, D, RD = 64, 128, 64
P = 65536
ROWS = (1, 3, 4, 16, 32, 64, 128, 256, 1024, 4096)


def _op():
    from tnd.kernels.v4_index_prefill import index_query_cuda_op
    return index_query_cuda_op() if GPU else None


def _freqs():
    from tnd.models.deepseek_v4_attention import precompute_freqs_cis
    return precompute_freqs_cis(RD, P, 0, 10000.0).cuda()


def _ref(q, freqs, pos):
    from tnd.models.deepseek_v4_attention import apply_rotary_emb
    from tnd.models.deepseek_v4_quant import fp4_act_quant
    from tnd.kernels.v4_rotate import rotate_activation
    T = q.shape[0]
    q = q.reshape(T, 1, H, D)
    q = torch.cat([q[..., :-RD], apply_rotary_emb(q[..., -RD:], freqs[pos].unsqueeze(1))], dim=-1)
    return fp4_act_quant(rotate_activation(q), 32).reshape(T, H, D)


def _cuda(q, freqs, pos, hw_raw=None, scale=1.0):
    """The op itself, whatever the route table would pick at this size."""
    from tnd.kernels.v4_decode_fused import _real_freqs
    T = q.shape[0]
    out = torch.empty(T, H, D, device="cuda", dtype=torch.bfloat16)
    hw = torch.empty(T, H, device="cuda") if hw_raw is not None else None
    _op()(q, out, _real_freqs(freqs), pos, hw_raw, hw, float(scale), False)
    return out, hw


def _data(T, seed, pos_dtype=torch.int64):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = (torch.randn(T, H * D, device="cuda", generator=g) * 3).to(torch.bfloat16)
    pos = torch.randint(0, P, (T,), device="cuda", generator=g).to(pos_dtype)
    return q, pos


def _diff(a, b):
    return int((a.contiguous().view(torch.int16) != b.contiguous().view(torch.int16)).sum())


@unittest.skipUnless(GPU and _op() is not None, "needs CUDA, Triton and v4_index_query")
class IndexQueryCudaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.freqs = _freqs()

    def test_equals_the_torch_chain(self):
        for T in ROWS:
            with self.subTest(T=T):
                q, pos = _data(T, seed=T)
                got, _ = _cuda(q, self.freqs, pos)
                ref = _ref(q, self.freqs, pos)
                # values, then bits (an exact zero may carry either sign through the butterfly)
                self.assertTrue(torch.equal(got, ref), f"T={T}: values differ")
                nz = ref != 0
                self.assertEqual(_diff(got[nz], ref[nz]), 0, f"T={T}: nonzero bits differ")

    def test_against_the_triton_kernel(self):
        from tnd.kernels.v4_index_prefill import _launch_query, _real_freqs
        q, pos = _data(4096, seed=77)
        got, _ = _cuda(q, self.freqs, pos)
        tri = torch.empty_like(q)
        _launch_query(q, tri, _real_freqs(self.freqs), pos, 0, 1, H, D, RD, 32, True)
        n = _diff(got.reshape(4096, -1), tri)
        print(f"\nCUDA vs _index_query_kernel: {n} of {got.numel()} values differ")
        self.assertLessEqual(n, got.numel() // 10**5, "more than the summation order explains")

    def test_int32_positions_strided_rows_and_head_weights(self):
        q, pos = _data(64, seed=5, pos_dtype=torch.int32)
        wide = torch.randn(64, H * D + 512, device="cuda").to(torch.bfloat16)
        wide[:, :H * D] = q
        g = torch.Generator(device="cuda").manual_seed(6)
        hw_wide = torch.randn(64, 3 * H, device="cuda", generator=g).to(torch.bfloat16)
        hw_raw = hw_wide[:, H:2 * H]                                    # a row-strided view
        scale = 128 ** -0.5 * 64 ** -0.5
        got, hw = _cuda(wide[:, :H * D], self.freqs, pos, hw_raw=hw_raw, scale=scale)
        self.assertTrue(torch.equal(got, _ref(q, self.freqs, pos.long())))
        self.assertEqual(_diff(hw.view(torch.int32).view(torch.int16),
                               (hw_raw * scale).float().view(torch.int32).view(torch.int16)), 0)

    def test_index_query_rows_takes_the_route_and_keeps_the_values(self):
        from tnd.kernels.v4_index_prefill import index_query_cuda, index_query_rows
        q, pos = _data(32, seed=9)
        self.assertIsNotNone(index_query_cuda(q, self.freqs, pos, H, D, RD, 32))   # 32 rows: CUDA
        got = index_query_rows(q, self.freqs, pos, H, D, RD, 32)
        self.assertTrue(torch.equal(got, _ref(q, self.freqs, pos)))

    def test_calibration_installs_both_tables(self):
        from tnd.kernels import route_table as rt
        from tnd.kernels import v4_index_prefill as ip
        try:
            ip.calibrate_index_query(H, D, RD, 32, "cuda", rows=(4, 1024), hw_scale=0.011)
            for op in (ip.INDEX_QUERY_OP, ip.INDEX_QUERY_OP_HW):
                self.assertEqual({r for r, _ in rt.table(op)}, {4, 1024}, op)
                print(f"\n{op}: {rt.describe(op)}")
        finally:
            rt.clear()

    def test_inside_a_cuda_graph(self):
        from tnd.kernels.v4_decode_fused import _real_freqs
        q, pos = _data(128, seed=11)
        out = torch.empty(128, H, D, device="cuda", dtype=torch.bfloat16)
        hw_raw = torch.randn(128, H, device="cuda").to(torch.bfloat16)
        hw = torch.empty(128, H, device="cuda")
        fr = _real_freqs(self.freqs)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            _op()(q, out, fr, pos, hw_raw, hw, 0.5, True)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _op()(q, out, fr, pos, hw_raw, hw, 0.5, True)
        q2, pos2 = _data(128, seed=12)
        q.copy_(q2)
        pos.copy_(pos2)
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out, _ref(q2, self.freqs, pos2)))
        self.assertTrue(torch.equal(hw, (hw_raw * 0.5).float()))


if __name__ == "__main__":
    unittest.main()
