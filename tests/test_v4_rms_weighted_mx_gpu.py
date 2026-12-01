"""`rms_weighted_mx` on a GPU (row M3): one launch gives
the bf16 RMS-normed row `rms_weighted` gives AND the FP8 operand
`act_quant_mxfp8(out, 128)` and `act_quant_fp8_dg(out)` give (e4m3 values, swizzled E8M0 scale bytes, the 128-row pad
bytes included), bit for bit; with `TND_PDL` on and off; and an MXFP8 GEMM fed the pair
equals the GEMM that quantises itself (where torch._scaled_mm has MX scales).
"""
from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

CUDA = torch.cuda.is_available()


@unittest.skipUnless(CUDA, "needs a GPU")
class RmsWeightedMxGpuTest(unittest.TestCase):
    def _case(self, M, N, seed, stride_pad=0):
        g = torch.Generator(device="cuda").manual_seed(seed)
        x = torch.randn(M, N + stride_pad, device="cuda", generator=g).to(torch.bfloat16)[:, :N]
        x[0, : N // 3] *= 50.0                       # one row far from the others' scale
        w = (torch.rand(N, device="cuda", generator=g) + 0.5).to(torch.bfloat16)
        return x, w

    def test_out_and_operand_equal_the_two_launches(self):
        from tnd.kernels import pdl
        from tnd.kernels.v4_decode_fused import rms_weighted, rms_weighted_mx
        from tnd.kernels.v4_fp8_linear import act_quant_mxfp8
        for flag in ("0", "1"):
            with mock.patch.dict(os.environ, {"TND_PDL": flag}):
                pdl.reset()
                for M, N, pad in ((1, 1024, 0), (4, 1024, 512), (64, 1024, 0), (130, 1024, 0), (4, 1280, 0)):
                    with self.subTest(pdl=flag, M=M, N=N, strided=bool(pad)):
                        x, w = self._case(M, N, seed=M * N, stride_pad=pad)
                        from tnd.kernels.deepgemm_ops import act_quant_fp8_dg
                        ref = rms_weighted(x, w, 1e-6)
                        rq, rs = act_quant_mxfp8(ref, 128)
                        dq, ds = act_quant_fp8_dg(ref)
                        for mx, dg in ((True, False), (False, True), (True, True)):
                            out, op = rms_weighted_mx(x, w, 1e-6, mx=mx, dg=dg)
                            self.assertTrue(torch.equal(out, ref))
                            self.assertTrue(torch.equal(op.q.view(torch.uint8), rq.view(torch.uint8)))
                            self.assertTrue(torch.equal(op.q.view(torch.uint8), dq.view(torch.uint8)))
                            if mx:
                                self.assertTrue(torch.equal(op.mx, rs),
                                                f"{int((op.mx != rs).sum())} MX scale bytes differ")
                            else:
                                self.assertIsNone(op.mx)
                            if dg:
                                self.assertTrue(torch.equal(op.dg, ds), "DeepGEMM scale words differ")
                                self.assertEqual(ds.stride(), op.dg.stride())
                            else:
                                self.assertIsNone(op.dg)
        pdl.reset()

    def test_a_gemm_fed_the_operand_equals_the_one_that_quantises(self):
        from tnd.kernels.v4_decode_fused import rms_weighted_mx
        from tnd.kernels.v4_fp8_linear import (HAVE_SCALED_MM_MX, mx_weight_scales, mxfp8_block_linear,
                                               quantise_fp8_block)
        if not HAVE_SCALED_MM_MX or torch.cuda.get_device_capability(0)[0] != 10:
            self.skipTest("torch._scaled_mm with MX scales runs on the sm_100 family")
        x, w = self._case(4, 1024, seed=5)
        out, xq = rms_weighted_mx(x, w, 1e-6, mx=True, dg=True)
        wt = torch.randn(8192, 1024, device="cuda") * 0.02
        wq, ws = quantise_fp8_block(wt, 128)
        smx = mx_weight_scales(ws, 8192, 1024, 128)
        self.assertTrue(torch.equal(mxfp8_block_linear(out, wq, smx, xq=xq), mxfp8_block_linear(out, wq, smx)))
        from tnd.kernels import deepgemm_ops as dgo
        if dgo.unavailable_reason(out.device):
            return
        sdg = dgo.fp8_weight_scales(ws, 8192, 1024)
        self.assertTrue(torch.equal(dgo.fp8_block_linear_dg(out, wq, sdg, xq=xq), dgo.fp8_block_linear_dg(out, wq, sdg)))


if __name__ == "__main__":
    unittest.main()
