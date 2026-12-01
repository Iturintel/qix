"""The MXFP8 dense linears (``TND_V4_FP8_GEMM=mx``) on an NVIDIA Blackwell GPU.

Part of the V4 MXFP8 linears. Every case skips
without CUDA; the MX cases also skip without Triton, without `torch._scaled_mm`
taking float8_e8m0fnu scales, or below sm_100 (cuBLASLt's MX block scaling).

1. `act_quant_mxfp8` writes the twin's bytes: the same e4m3 values, and scale
   bytes equal to `blocked_scales` of the twin's rows, pad bytes included.
2. `mxfp8_block_linear` against `fp8_block_linear_torch` on the 7 V4-Flash
   shapes the MX route serves, at M = 1, 64 and 2,048 rows.
3. `Fp8BlockLinear(gemm="mx")` runs that path and agrees with the Triton route.
4. The split joint projection (`V4Attention._in_proj_mm`): fp8 `wq_a | wkv` and
   the bf16 compressor GEMM equal the separate modules.
5. A captured CUDA graph of the MX linear and of the split joint projection
   replays to the eager result, bit for bit.
6. `gate_scores_bf16`: bf16-in / fp32-out router scores equal the fp32 GEMM to
   summation order.

    python3 -m pytest tests/test_v4_fp8_linear_gpu.py -v
"""
from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from tnd.kernels.v4_fp8_linear import (  # noqa: E402
    HAVE_SCALED_MM_MX, HAVE_TRITON, act_quant_mxfp8, act_quant_mxfp8_torch, fp8_block_linear_torch,
    mx_weight_scales, mxfp8_block_linear, quantise_fp8_block,
)
from tnd.models.deepseek_v4_fp8_linear import Fp8BlockLinear  # noqa: E402
from test_v4_fp8_linear import _env, blocky  # noqa: E402

CUDA = torch.cuda.is_available()
MX = (CUDA and HAVE_TRITON and HAVE_SCALED_MM_MX
      and torch.cuda.get_device_capability(0)[0] >= 10)
MX_SKIP = "needs CUDA, Triton, torch._scaled_mm with E8M0 scales and an sm_100-family GPU"

# (N, K) of every projection the MX route serves on V4-Flash (dim 4096,
# q_lora_rank 1024, head_dim 512 x 64 heads, o_groups 8 x o_lora_rank 1024,
# indexer 64 heads x 128, shared expert 2048).
SHAPES = {
    "wq_a|wkv": (1536, 4096),
    "wq_b": (32768, 1024),
    "wo_b": (4096, 8192),
    "indexer.wq_b": (8192, 1024),
    "shared.w1 / w3": (2048, 4096),
    "shared.w1|w3, mtp.e_proj / h_proj": (4096, 4096),
    "shared.w2": (4096, 2048),
}
ROWS = (1, 64, 2048)


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-30))


@unittest.skipUnless(MX, MX_SKIP)
class ActQuantMxKernelTest(unittest.TestCase):

    def test_kernel_writes_the_twins_bytes_swizzled(self):
        from tnd.kernels.v4_moe_mx4 import blocked_scales
        g = torch.Generator(device="cuda").manual_seed(0)
        for M in (1, 64, 130, 2048):
            for K in (64, 1024, 4096, 8192):
                # a different power of two per (row, 128 columns): a scale byte in
                # the wrong place cannot match by accident
                x = blocky(M, K, g, device="cuda", rows=1).to(torch.bfloat16)
                q, s = act_quant_mxfp8(x)
                q_ref, s_rows = act_quant_mxfp8_torch(x)
                self.assertTrue(torch.equal(q.float(), q_ref.float()), f"M={M} K={K}")
                self.assertTrue(torch.equal(s, blocked_scales(s_rows)), f"M={M} K={K}")


@unittest.skipUnless(MX, MX_SKIP)
class MxLinearTest(unittest.TestCase):

    def test_the_seven_shapes(self):
        g = torch.Generator(device="cuda").manual_seed(1)
        for name, (N, K) in SHAPES.items():
            # every 128x128 weight block and every (row, 128) activation block on
            # its own power of two, so a misplaced scale shows in the product
            w = blocky(N, K, g, device="cuda") * 0.05
            wq, ws = quantise_fp8_block(w, 128)
            smx = mx_weight_scales(ws, N, K)
            for M in ROWS:
                x = blocky(M, K, g, device="cuda", rows=1).to(torch.bfloat16)
                got = mxfp8_block_linear(x, wq, smx)
                self.assertEqual((torch.bfloat16, (M, N)), (got.dtype, tuple(got.shape)))
                want = fp8_block_linear_torch(x, wq, ws, 128, out_dtype=torch.float32)
                # the same products in fp32; only the summation order and the
                # final bf16 rounding differ
                self.assertLess(rel(got, want.to(torch.bfloat16)), 1e-3, f"{name} M={M}")
                self.assertLess(rel(got, want), 5e-3, f"{name} M={M}")
            del w, wq, ws, smx
            torch.cuda.empty_cache()

    def test_leading_dims_and_empty_rows(self):
        wq, ws = quantise_fp8_block(torch.randn(1536, 4096, device="cuda") * 0.05, 128)
        smx = mx_weight_scales(ws, 1536, 4096)
        x = torch.randn(2, 3, 4096, device="cuda").to(torch.bfloat16)
        y = mxfp8_block_linear(x, wq, smx)
        self.assertEqual((2, 3, 1536), tuple(y.shape))
        self.assertTrue(torch.equal(y.reshape(6, -1), mxfp8_block_linear(x.reshape(6, -1), wq, smx)))
        self.assertEqual((0, 1536), tuple(mxfp8_block_linear(x[0, :0], wq, smx).shape))

    def test_the_module_runs_mx_and_agrees_with_triton(self):
        torch.manual_seed(2)
        w = torch.randn(4096, 8192) * 0.05
        mx = Fp8BlockLinear(8192, 4096, gemm="mx").cuda()
        tr = Fp8BlockLinear(8192, 4096, gemm="triton").cuda()
        mx.load_dense(w.cuda()); tr.load_dense(w.cuda())
        x = torch.randn(64, 8192, device="cuda").to(torch.bfloat16)
        got = mx(x)
        self.assertTrue(torch.equal(got, mxfp8_block_linear(x, mx.weight_fp8, mx.mx_scale())))
        self.assertLess(rel(got, tr(x)), 5e-3)


def _attn_cuda():
    """A V4Attention with V4-Flash's joint input shapes (dim 4096, wq_a 1024 +
    wkv 512, a ratio-4 compressor and an indexer), two heads, under the MX route."""
    from tnd.models.deepseek_v4_attention import V4Attention
    with _env(TND_V4_FP8_GEMM="mx"):
        torch.manual_seed(3)
        a = V4Attention(layer_id=0, dim=4096, n_heads=2, head_dim=512, rope_head_dim=64,
                        q_lora_rank=1024, o_lora_rank=1024, o_groups=2, window_size=128,
                        compress_ratio=4, max_seq_len=4096, index_n_heads=2, index_head_dim=128,
                        index_topk=8, dtype=torch.bfloat16).cuda()
    g = torch.Generator(device="cuda").manual_seed(4)
    for m in a.modules():
        if isinstance(m, Fp8BlockLinear):
            m.load_dense(blocky(m.out_features, m.in_features, g, device="cuda") * 0.02)
        elif isinstance(m, torch.nn.Linear):
            with torch.no_grad():
                m.weight.copy_(torch.randn(m.weight.shape, device="cuda", generator=g) * 0.02)
    return a


@unittest.skipUnless(MX, MX_SKIP)
class SplitJointGemmTest(unittest.TestCase):

    def test_split_joint_equals_the_separate_modules(self):
        a = _attn_cuda()
        ic = a.indexer.compressor
        mods = {"wq_a": a.wq_a, "wkv": a.wkv, "c_wkv": a.compressor.wkv,
                "c_wgate": a.compressor.wgate, "i_wkv": ic.wkv, "i_wgate": ic.wgate}
        g = torch.Generator(device="cuda").manual_seed(5)
        xs = [torch.randn(M, 4096, device="cuda", generator=g).to(torch.bfloat16) for M in ROWS]
        with torch.no_grad():
            refs = [{n: m(x) for n, m in mods.items()} for x in xs]
            fp8, tail = a._in_proj()
            self.assertEqual(1536, fp8.out_features)
            for x, ref in zip(xs, refs):
                proj = a._in_proj_mm(x)
                for n, want in ref.items():
                    lo, hi = a._in_proj_cols[n]
                    got = proj[:, lo:hi]
                    self.assertEqual(tuple(want.shape), tuple(got.shape), n)
                    self.assertLess(rel(got, want), 1e-2, f"{n} M={x.shape[0]}")


def _capture(fn, x_static):
    """Two eager warm-ups on a side stream, then one capture of ``fn(x_static)``."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn(x_static)
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn(x_static)
    return graph, out


@unittest.skipUnless(MX, MX_SKIP)
class CaptureTest(unittest.TestCase):

    def test_mx_linear_replays_to_the_eager_result(self):
        lin = Fp8BlockLinear(4096, 1536, gemm="mx").cuda()
        lin.load_dense(torch.randn(1536, 4096, device="cuda") * 0.05)
        g = torch.Generator(device="cuda").manual_seed(6)
        for M in ROWS:
            x_static = torch.randn(M, 4096, device="cuda", generator=g).to(torch.bfloat16)
            graph, out = _capture(lin, x_static)
            x_new = torch.randn(M, 4096, device="cuda", generator=g).to(torch.bfloat16)
            x_static.copy_(x_new)
            graph.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(out, lin(x_new)), f"M={M}")

    def test_split_joint_replays_to_the_eager_result(self):
        a = _attn_cuda()
        g = torch.Generator(device="cuda").manual_seed(7)
        with torch.no_grad():
            for M in ROWS:
                x_static = torch.randn(M, 4096, device="cuda", generator=g).to(torch.bfloat16)
                graph, out = _capture(a._in_proj_mm, x_static)
                x_new = torch.randn(M, 4096, device="cuda", generator=g).to(torch.bfloat16)
                x_static.copy_(x_new)
                graph.replay()
                torch.cuda.synchronize()
                eager = a._in_proj_mm(x_new)
                self.assertTrue(torch.equal(out.head, eager.head), f"M={M}")
                self.assertTrue(torch.equal(out.tail, eager.tail), f"M={M}")


@unittest.skipUnless(CUDA, "needs CUDA")
class GateBf16GpuTest(unittest.TestCase):

    def test_bf16_gemm_equals_the_fp32_gemm_to_summation_order(self):
        from tnd.models.deepseek_v4_moe import HAVE_MM_OUT_DTYPE, gate_scores_bf16
        if not HAVE_MM_OUT_DTYPE:
            self.skipTest(f"torch {torch.__version__} has no torch.mm(..., out_dtype=)")
        g = torch.Generator(device="cuda").manual_seed(8)
        w = torch.randn(256, 4096, device="cuda", generator=g).to(torch.bfloat16) * 0.02
        for M in ROWS:
            x = torch.randn(M, 4096, device="cuda", generator=g).to(torch.bfloat16)
            got = gate_scores_bf16(x, w)
            self.assertEqual(torch.float32, got.dtype)
            want = torch.nn.functional.linear(x.float(), w.float())
            self.assertLess(rel(got, want), 1e-5, f"M={M}")


if __name__ == "__main__":
    unittest.main()
