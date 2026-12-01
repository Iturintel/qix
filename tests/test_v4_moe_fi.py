"""The FlashInfer fused MXFP8 x MXFP4 MoE route (`TND_V4_MOE_KERNEL=fi`) and the
interleave64 w13 layout it needs, against the tile route on the checkpoint layout.
GPU only (FlashInfer CuTe DSL, SM100/SM103)."""
from __future__ import annotations

import os
import sys
import unittest
import unittest.mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import torch  # noqa: E402


def _have_fi():
    try:
        from flashinfer.fused_moe import cute_dsl_fused_moe_mxfp8_mxfp4  # noqa: F401
        from flashinfer import mxfp8_quantize  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


def _rel(a, b):
    return ((a.float() - b.float()).norm() / (b.float().norm() + 1e-9)).item()


def _layers(E=8, D=256, I=256, seed=0):
    """Two layers with the SAME expert bytes: A in the checkpoint (halves) layout, B interleaved."""
    from tnd.models.deepseek_v4_stacked_experts import V4StackedExperts
    torch.manual_seed(seed)
    A = V4StackedExperts(E, D, I, swiglu_limit=10.0, layout="halves").cuda()
    B = V4StackedExperts(E, D, I, swiglu_limit=10.0, layout="interleave64").cuda()
    for e in range(E):
        for wname, rows, k in (("w1", I, D), ("w3", I, D), ("w2", D, I)):
            pk = torch.randint(0, 256, (rows, k // 2), dtype=torch.uint8, device="cuda")
            sc = torch.randint(122, 130, (rows, k // 32), dtype=torch.uint8, device="cuda")
            A.assign(e, wname, pk, sc); B.assign(e, wname, pk, sc)
    return A, B


@unittest.skipUnless(_have_fi(), "needs CUDA + FlashInfer with the CuTe DSL fused MoE")
class InterleavedLayoutTest(unittest.TestCase):
    def test_rows_land_interleaved(self):
        A, B = _layers()
        I = A.inter
        # up (w3) block j -> rows [128j, 128j+64); gate (w1) block j -> [128j+64, 128j+128)
        a13 = A.w13_packed[0]; b13 = B.w13_packed[0]
        for j in range(I // 64):
            self.assertTrue(torch.equal(b13[128 * j:128 * j + 64], a13[I + 64 * j:I + 64 * j + 64]), f"up block {j}")
            self.assertTrue(torch.equal(b13[128 * j + 64:128 * j + 128], a13[64 * j:64 * j + 64]), f"gate block {j}")

    def test_tile_route_equal_on_both_layouts(self):
        A, B = _layers()
        x = torch.randn(9, 256, device="cuda").to(torch.bfloat16)
        ids = torch.randint(0, 8, (9, 2), device="cuda"); wts = torch.rand(9, 2, device="cuda")
        with unittest.mock.patch.dict(os.environ, {"TND_V4_MOE_KERNEL": "tiled"}):
            ya, yb = A(x, ids, wts), B(x, ids, wts)
        self.assertLess(_rel(yb, ya), 1e-5, "the torch epilogue mis-reads the interleaved columns")

    def test_mx4_route_equal_on_both_layouts(self):
        A, B = _layers()
        x = torch.randn(40, 256, device="cuda").to(torch.bfloat16)
        ids = torch.randint(0, 8, (40, 2), device="cuda"); wts = torch.rand(40, 2, device="cuda")
        with unittest.mock.patch.dict(os.environ, {"TND_V4_MOE_KERNEL": "mx4", "TND_V4_MOE_MX4_TERMS": "2"}):
            A(x, ids, wts); B(x, ids, wts)                       # eager: build the blocked scales
            with unittest.mock.patch("torch.cuda.is_current_stream_capturing", return_value=True):
                ya, yb = A(x, ids, wts), B(x, ids, wts)
        self.assertLess(_rel(yb, ya), 1e-5, "mx4_gather_swiglu mis-reads the interleaved columns")


@unittest.skipUnless(_have_fi(), "needs CUDA + FlashInfer with the CuTe DSL fused MoE")
class FusedMoeRouteTest(unittest.TestCase):
    def test_fi_matches_the_tile_route(self):
        A, B = _layers()
        x = (torch.randn(37, 256, device="cuda") * 0.5).to(torch.bfloat16)
        ids = torch.stack([torch.randperm(8, device="cuda")[:2] for _ in range(37)]); wts = torch.rand(37, 2, device="cuda")
        with unittest.mock.patch.dict(os.environ, {"TND_V4_MOE_KERNEL": "tiled"}):
            ref = A(x, ids, wts)
        with unittest.mock.patch.dict(os.environ, {"TND_V4_MOE_KERNEL": "fi", "TND_V4_MOE_FORCE_FI": "1"}):
            got = B(x, ids, wts)
        # fp8 activations + fp8 intermediate inside the kernel vs bf16 activations in the tile
        self.assertLess(_rel(got, ref), 0.08, f"fi route rel-L2 {_rel(got, ref):.4g}")
        self.assertEqual(got.dtype, torch.float32)

    def test_fi_refuses_the_halves_layout(self):
        A, _ = _layers()
        x = torch.randn(4, 256, device="cuda").to(torch.bfloat16)
        ids = torch.randint(0, 8, (4, 2), device="cuda"); wts = torch.rand(4, 2, device="cuda")
        with unittest.mock.patch.dict(os.environ, {"TND_V4_MOE_KERNEL": "fi", "TND_V4_MOE_FORCE_FI": "1"}):
            with self.assertRaises(RuntimeError):
                A(x, ids, wts)

    def test_fi_hash_ids_int64_and_batch_one(self):
        A, B = _layers()
        x = torch.randn(1, 256, device="cuda").to(torch.bfloat16)
        ids = torch.tensor([[3, 5]], device="cuda", dtype=torch.int64); wts = torch.tensor([[0.7, 0.3]], device="cuda")
        with unittest.mock.patch.dict(os.environ, {"TND_V4_MOE_KERNEL": "tiled"}):
            ref = A(x, ids, wts)
        with unittest.mock.patch.dict(os.environ, {"TND_V4_MOE_KERNEL": "fi", "TND_V4_MOE_FORCE_FI": "1"}):
            got = B(x, ids, wts)
        self.assertLess(_rel(got, ref), 0.08)

    def test_fi_captures_and_replays(self):
        _, B = _layers()
        x = (torch.randn(16, 256, device="cuda") * 0.5).to(torch.bfloat16)
        ids = torch.randint(0, 8, (16, 2), device="cuda"); wts = torch.rand(16, 2, device="cuda")
        with unittest.mock.patch.dict(os.environ, {"TND_V4_MOE_KERNEL": "fi", "TND_V4_MOE_FORCE_FI": "1"}):
            eager = B(x, ids, wts).clone()
            s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    B(x, ids, wts)
            torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out = B(x, ids, wts)
            torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
        self.assertLess(_rel(out, eager), 1e-3, "graph replay differs from eager")


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(_have_fi(), "needs CUDA + FlashInfer with the CuTe DSL fused MoE")
class FiRoutingTest(unittest.TestCase):
    def test_narrow_eager_calls_take_mx4_and_captured_or_wide_take_fi(self):
        from tnd.models import deepseek_v4_stacked_experts as se
        with unittest.mock.patch.dict(os.environ, {"TND_V4_MOE_KERNEL": "fi"}):
            self.assertEqual("mx4", se._moe_gemm(768), "a 128-token eager prefill keeps mx4")
            with se.decode_step_route():
                self.assertEqual("fi", se._moe_gemm(768), "an eager decode step takes fi, like the captured one")
                self.assertEqual("fi", se._moe_gemm(6))
            self.assertEqual("mx4", se._moe_gemm(3000), "a mid-size eager prefill keeps mx4")
            self.assertEqual("fi", se._moe_gemm(se._FI_EAGER_MIN_PAIRS), "wide eager prefill: fi")
            with unittest.mock.patch("torch.cuda.is_current_stream_capturing", return_value=True):
                self.assertEqual("fi", se._moe_gemm(192), "the captured decode step: fi")
                self.assertEqual("fi", se._moe_gemm(6), "even batch 1 inside the graph")
            self.assertIsNot("fi", se._moe_gemm(192, cuda=False), "CPU twins never route to fi")


@unittest.skipUnless(_have_fi(), "needs CUDA + FlashInfer with the CuTe DSL fused MoE")
class WarmShapeTest(unittest.TestCase):
    def test_warm_then_capture_matches_eager(self):
        _, B = _layers()
        with unittest.mock.patch.dict(os.environ, {"TND_V4_MOE_KERNEL": "fi"}):
            B.warm_fi_shape(16, 2)
            x = (torch.randn(16, 256, device="cuda") * 0.5).to(torch.bfloat16)
            ids = torch.randint(0, 8, (16, 2), device="cuda"); wts = torch.rand(16, 2, device="cuda")
            with unittest.mock.patch.dict(os.environ, {"TND_V4_MOE_FORCE_FI": "1"}):
                eager = B(x, ids, wts).clone()
            g = torch.cuda.CUDAGraph()
            s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                B(x, ids, wts)
            torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
            with torch.cuda.graph(g):
                out = B(x, ids, wts)                # capturing -> fi
            torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
        self.assertLess(_rel(out, eager), 1e-3)
