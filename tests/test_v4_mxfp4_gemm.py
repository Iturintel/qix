"""Fused MXFP4 dequantise-and-GEMM.

WHY THIS KERNEL EXISTS, measured rather than assumed. A 43-layer V4 decode step
cost 531 ms on a B300, of which dequantisation was 215.6 ms (40.6%) -- against
12.6 ms of actual GEMM. At the op level the step was LAUNCH-bound, not
compute-bound (652 ms CPU vs 180 ms CUDA), with 9,027 `aten::copy_` and 2,368
`aten::index` calls: the torch dequant needs ~10 tensor ops per weight, including
two table GATHERS, and writes a 16 MB temporary that is immediately re-read.

The kernel reads the packed bytes once, unpacks in registers, scales, and
accumulates into the dot product. Nothing weight-sized reaches memory. Measured:
0.130 ms/call against 0.254, and the whole step 531 -> 325 ms.

TWO DESIGN POINTS WORTH KEEPING:

  e2m1 is decoded ARITHMETICALLY -- sign = c>>3, e = (c>>1)&3, m = c&1, value =
  m*0.5 if e==0 else (1+m*0.5) * 2**(e-1). A lookup table would be a gather, and
  gathers were 34 ms/step of the problem. Verified against all 16 codes.

  NO INTERLEAVE. Logical element 2j is byte j's LOW nibble and 2j+1 its HIGH
  nibble, so A is split instead: even elements multiply the low nibbles, odd
  elements the high nibbles, both accumulating into one tile. Both nibbles of a
  byte also share ONE scale, because the MX block is 32 -- an even number -- so
  2j and 2j+1 can never straddle a block boundary.

These tests run the CPU fallback, which is the same arithmetic; the GPU kernel is
validated on hardware (worst relative error 1.08e-02 across five shapes, exactly
0 at [1,64]x[64,64]).
"""
from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from tnd.kernels.v4_mxfp4_gemm import mxfp4_gemm, mxfp4_gemm_torch  # noqa: E402
from tnd.models.deepseek_v4_quant import E2M1_VALUES  # noqa: E402


class ArithmeticDecodeTest(unittest.TestCase):
    """The kernel computes e2m1 rather than looking it up; the formula must be
    exactly the table, or every weight is subtly wrong."""

    @staticmethod
    def decode(c: int) -> float:
        sign = -1.0 if (c >> 3) else 1.0
        e = (c >> 1) & 3
        m = c & 1
        return sign * ((m * 0.5) if e == 0 else (1.0 + m * 0.5) * (2.0 ** (e - 1)))

    def test_it_matches_the_table_for_all_sixteen_codes(self):
        for c in range(16):
            want = (-1.0 if c >> 3 else 1.0) * E2M1_VALUES[c & 7]
            self.assertEqual(want, self.decode(c), f"code {c}")

    def test_the_subnormal_branch_is_needed(self):
        """e==0 is not (1+m/2)*2**-1; without the branch, code 0 becomes 0.5."""
        self.assertEqual(0.0, self.decode(0))
        self.assertNotEqual(0.0, (1.0 + 0 * 0.5) * 2.0 ** -1)


class ShapeContractTest(unittest.TestCase):

    def test_packed_is_half_width_and_k_is_checked(self):
        a = torch.randn(2, 64)
        with self.assertRaises(ValueError) as cm:
            mxfp4_gemm(a, torch.zeros(32, 16, dtype=torch.uint8),
                       torch.full((32, 2), 127, dtype=torch.uint8), 32)
        self.assertIn("HALF width", str(cm.exception))

    def test_a_non_2d_activation_is_refused(self):
        with self.assertRaises(ValueError):
            mxfp4_gemm(torch.randn(2, 3, 64), torch.zeros(32, 32, dtype=torch.uint8),
                       torch.full((32, 2), 127, dtype=torch.uint8), 32)

    def test_output_shape(self):
        a = torch.randn(3, 64)
        out = mxfp4_gemm(a, torch.zeros(32, 32, dtype=torch.uint8),
                         torch.full((32, 2), 127, dtype=torch.uint8), 32)
        self.assertEqual((3, 32), tuple(out.shape))


class EquivalenceTest(unittest.TestCase):
    """The fallback and the reference are the same arithmetic; the GPU kernel is
    held to the same oracle on hardware."""

    def test_matches_the_reference_across_shapes(self):
        for (M, N, K) in ((1, 32, 64), (4, 64, 128), (16, 16, 32)):
            g = torch.Generator().manual_seed(M * N + K)
            a = torch.randn(M, K, generator=g)
            w = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, generator=g)
            s = torch.randint(120, 132, (N, K // 32), dtype=torch.uint8, generator=g)
            self.assertTrue(torch.allclose(mxfp4_gemm(a, w, s, 32),
                                           mxfp4_gemm_torch(a, w, s, 32), atol=1e-4),
                            f"M={M} N={N} K={K}")

    def test_a_zero_scale_zeroes_its_block(self):
        """E8M0 byte 0 means zero, not 2**-127."""
        a = torch.ones(1, 64)
        w = torch.full((8, 32), 0x22, dtype=torch.uint8)      # all code 2 = 1.0
        s = torch.full((8, 2), 127, dtype=torch.uint8)
        s[:, 0] = 0                                           # first 32 -> zero
        out = mxfp4_gemm(a, w, s, 32)
        self.assertAlmostEqual(32.0, float(out[0, 0]), places=3,
                               msg="only the second 32-block should contribute")

    def test_it_is_not_a_no_op(self):
        a = torch.randn(2, 64)
        w = torch.randint(0, 256, (16, 32), dtype=torch.uint8)
        s = torch.full((16, 2), 127, dtype=torch.uint8)
        self.assertGreater(mxfp4_gemm(a, w, s, 32).abs().max().item(), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
