"""The block-scaled grouped MoE path (`kernels/v4_moe_mx4`): the activation
quantiser round-trips, the blocked scale layout is the known swizzle, the CPU
twin and the GPU op agree, two terms beat one, and the stacked experts route."""
from __future__ import annotations

import os
import sys
import unittest
import unittest.mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from tnd.kernels.v4_moe_mx4 import (  # noqa: E402
    HAVE_SCALED_GROUPED_MM, blocked_scales, blocked_scales_stack, grouped_mx4,
    grouped_mx4_torch, quant_mxfp4, unpack_mxfp4_rows,
)
from tnd.kernels.v4_grouped_moe import grouped_mxfp4_gemm_torch  # noqa: E402

GPU = torch.cuda.is_available() and HAVE_SCALED_GROUPED_MM


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-30))


def _case(T, S, E, N, K, device="cpu", seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(T, K, generator=g).to(torch.bfloat16).to(device)
    w = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, generator=g).to(device)
    s = torch.randint(118, 132, (E, N, K // 32), dtype=torch.uint8, generator=g).to(device)
    ids = torch.randint(0, E, (T, S), generator=g).to(device)
    return x, w, s, ids


class QuantTest(unittest.TestCase):

    def test_round_trip_and_packing(self):
        x = torch.randn(4, 256) * 3
        pk, sc, deq = quant_mxfp4(x)
        self.assertEqual((4, 128), tuple(pk.shape)); self.assertEqual((4, 8), tuple(sc.shape))
        self.assertTrue(torch.equal(unpack_mxfp4_rows(pk, sc), deq), "the packed bytes decode to the dequantised value")
        self.assertLess(rel(deq, x), 0.2)                       # e2m1: coarse
        # a second residual term brings it to fp8 class
        _, _, deq2 = quant_mxfp4(x - deq)
        self.assertLess(rel(deq + deq2, x), 0.05)

    def test_blocked_layout_is_the_known_swizzle(self):
        m = torch.arange(128 * 4, dtype=torch.int32).reshape(128, 4).to(torch.uint8)
        b = blocked_scales(m)
        # element (r, c) of a single 128x4 block lands at r%32*16 + (r//32)*4 + c
        for r, c in ((0, 0), (1, 0), (31, 3), (32, 0), (127, 3), (64, 2)):
            self.assertEqual(int(m[r, c]), int(b[(r % 32) * 16 + (r // 32) * 4 + c]))
        self.assertEqual(3 * 128 * 4, blocked_scales(torch.zeros(300, 3, dtype=torch.uint8)).numel())


class TwinTest(unittest.TestCase):

    def test_two_terms_are_close_to_the_exact_oracle_and_one_is_not(self):
        x, w, s, ids = _case(3, 4, 8, 64, 128)
        exact = grouped_mxfp4_gemm_torch(x, w, s, ids)
        blk = blocked_scales_stack(s)
        one = grouped_mx4_torch(x, w, blk, ids, terms=1, out_dtype=torch.float32, scale_rows=s)
        two = grouped_mx4_torch(x, w, blk, ids, terms=2, out_dtype=torch.float32, scale_rows=s)
        self.assertLess(rel(two, exact), 0.03)
        self.assertGreater(rel(one, exact), rel(two, exact) * 2)

    def test_cpu_fallback_refuses_plainly(self):
        """Off the GPU the production call has only the blocked scales, which the
        twin does not invert; it must say so rather than guess."""
        x, w, s, ids = _case(2, 3, 4, 32, 64)
        with unittest.mock.patch("tnd.kernels.v4_moe_mx4.HAVE_SCALED_GROUPED_MM", False):
            with self.assertRaises(ValueError):
                grouped_mx4(x, w, blocked_scales_stack(s), ids, terms=2)


@unittest.skipUnless(GPU, "needs CUDA and torch._scaled_grouped_mm_v2")
class OpTest(unittest.TestCase):

    def _check(self, T, S, E, N, K, terms, tol):
        x, w, s, ids = _case(T, S, E, N, K, device="cuda")
        ids[0, 0] = E + 2
        want = grouped_mx4_torch(x, w, None, ids, terms=terms, out_dtype=torch.float32, scale_rows=s)
        got = grouped_mx4(x, w, blocked_scales_stack(s), ids, terms=terms, out_dtype=torch.float32)
        self.assertLess(rel(got, want), tol, f"T={T} E={E} N={N} K={K} terms={terms}")
        self.assertTrue(bool((got[0, 0] == 0).all()))
        return got, x, w, s, ids

    def test_decode_shapes_both_terms(self):
        for terms in (1, 2):
            self._check(1, 6, 16, 256, 4096, terms, 3e-3)
            self._check(32, 6, 16, 256, 4096, terms, 3e-3)
            self._check(32, 6, 256, 512, 2048, terms, 3e-3)       # all 256 experts, most groups empty

    def test_two_terms_approach_the_exact_product(self):
        got, x, w, s, ids = self._check(8, 6, 32, 256, 2048, 2, 3e-3)
        exact = grouped_mxfp4_gemm_torch(x, w, s, ids).cuda()
        self.assertLess(rel(got, exact), 0.03)

    def test_stacked_experts_route(self):
        from tnd.models.deepseek_v4_stacked_experts import V4StackedExperts
        torch.manual_seed(0)
        m = V4StackedExperts(8, 256, 256, swiglu_limit=10.0).cuda()
        for e in range(8):
            for wname, rows, k in (("w1", 256, 256), ("w3", 256, 256), ("w2", 256, 256)):
                m.assign(e, wname, torch.randint(0, 256, (rows, k // 2), dtype=torch.uint8, device="cuda"),
                         torch.randint(120, 130, (rows, k // 32), dtype=torch.uint8, device="cuda"))
        x = torch.randn(5, 256, device="cuda").to(torch.bfloat16)
        ids = torch.randint(0, 8, (5, 2), device="cuda"); wts = torch.rand(5, 2, device="cuda")
        with unittest.mock.patch.dict(os.environ, {"TND_V4_MOE_KERNEL": "tiled"}):
            ref = m(x, ids, wts)
        with unittest.mock.patch.dict(os.environ, {"TND_V4_MOE_KERNEL": "mx4", "TND_V4_MOE_MX4_TERMS": "2"}):
            eager = m(x, ids, wts)           # the eager warmup: routes to the tile, builds the blocked scales
            with unittest.mock.patch("torch.cuda.is_current_stream_capturing", return_value=True):
                got = m(x, ids, wts)         # "captured": mx4
        self.assertLess(rel(eager, ref), 1e-6, "eager mx4 routes to the tile")
        self.assertLess(rel(got, ref), 0.05)
        # building the blocked scales INSIDE a capture is refused
        fresh = V4StackedExperts(8, 256, 256, swiglu_limit=10.0).cuda()
        with unittest.mock.patch.dict(os.environ, {"TND_V4_MOE_KERNEL": "mx4"}), \
                unittest.mock.patch("torch.cuda.is_current_stream_capturing", return_value=True):
            with self.assertRaises(RuntimeError):
                fresh(x, ids, wts)

    def test_mx4_serves_the_captured_step_and_wide_eager_steps(self):
        """Captured decode: mx4 at any size up to the buffer cap. Eager: the tile
        below `_MX4_EAGER_MIN_PAIRS` (launches dominate), mx4 from there up (the
        tile's software dequant dominates: 57 % of a fused 512-token prefill, v93).
        Batch 1-5 pairs: the GEMV either way."""
        from tnd.models import deepseek_v4_stacked_experts as se
        from tnd.kernels.v4_grouped_moe_tiled import grouped_mxfp4_gemm_tiled
        from tnd.kernels.v4_grouped_moe import grouped_mxfp4_gemm
        with unittest.mock.patch.dict(os.environ, {"TND_V4_MOE_KERNEL": "mx4"}):
            self.assertIs(se._moe_gemm(192), grouped_mxfp4_gemm_tiled, "small eager step: the tile")
            self.assertIs(se._moe_gemm(6), grouped_mxfp4_gemm, "batch 1: the GEMV")
            self.assertEqual("mx4", se._moe_gemm(se._MX4_EAGER_MIN_PAIRS), "eager at the threshold: mx4")
            self.assertEqual("mx4", se._moe_gemm(3072), "eager 512-token prefill: mx4")
            self.assertEqual("mx4", se._moe_gemm(49152), "eager 8,192-token prefill: mx4")
            self.assertIs(se._moe_gemm(se._MX4_MAX_PAIRS + 1), grouped_mxfp4_gemm_tiled, "past the buffer cap: the tile")
            with unittest.mock.patch("torch.cuda.is_current_stream_capturing", return_value=True):
                self.assertEqual("mx4", se._moe_gemm(192))
                self.assertIs(se._moe_gemm(6), grouped_mxfp4_gemm)
                self.assertEqual("mx4", se._moe_gemm(8192))


class Mx4NeedsTheOpTest(unittest.TestCase):
    """The mx4 route calls `torch.nn.functional.scaled_grouped_mm` (torch 2.10+) and
    the deb ships against torch 2.8.0. Every non-Blackwell GPU defaults to mx4, so
    the router must not hand out a route whose op is missing: on 8x H100
    (2026-09-23) every captured bucket raised AttributeError, the failed captures
    kept ~26 GiB per rank, and the first request OOMed. Runs without a GPU."""

    def _route(self, have, pairs, kernel="mx4", capturing=True):
        from tnd.models import deepseek_v4_stacked_experts as se
        with unittest.mock.patch.dict(os.environ, {"TND_V4_MOE_KERNEL": kernel}), \
                unittest.mock.patch("tnd.kernels.v4_moe_mx4.HAVE_SCALED_GROUPED_MM", have), \
                unittest.mock.patch("torch.cuda.is_available", return_value=True), \
                unittest.mock.patch("torch.cuda.get_device_capability", return_value=(10, 0)), \
                unittest.mock.patch("torch.cuda.is_current_stream_capturing", return_value=capturing):
            # (10, 0) is a B200, a GPU scaled_grouped_mm runs on. Without it, a CPU torch raises
            # "Torch not compiled with CUDA enabled" in tnd.kernels.cuda_capability.
            return se._moe_gemm(pairs)

    def test_captured_step_takes_the_tile_without_the_op(self):
        from tnd.kernels.v4_grouped_moe_tiled import grouped_mxfp4_gemm_tiled
        self.assertIs(self._route(False, 192), grouped_mxfp4_gemm_tiled,
                      "captured decode step with no scaled_grouped_mm must take the tile")
        self.assertIs(self._route(False, 3072, capturing=False), grouped_mxfp4_gemm_tiled,
                      "wide eager prefill with no scaled_grouped_mm must take the tile")

    def test_op_present_keeps_mx4(self):
        self.assertEqual("mx4", self._route(True, 192), "with the op, the captured step stays mx4")

    def test_batch_one_still_takes_the_gemv(self):
        from tnd.kernels.v4_grouped_moe import grouped_mxfp4_gemm
        self.assertIs(self._route(False, 6), grouped_mxfp4_gemm)

    def test_grouped_mx4_y_refuses_plainly_without_the_op(self):
        from tnd.kernels import v4_moe_mx4
        with unittest.mock.patch.object(v4_moe_mx4, "HAVE_SCALED_GROUPED_MM", False):
            with self.assertRaisesRegex(RuntimeError, "scaled_grouped_mm"):
                v4_moe_mx4.grouped_mx4_y(torch.zeros(2, 64), torch.zeros(4, 16, 32, dtype=torch.uint8),
                                         torch.zeros(4, 8, dtype=torch.uint8), (0, None, 0, None, None, None), 1)


if __name__ == "__main__":
    unittest.main()
