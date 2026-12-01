"""Powers of two from float bits: python/tnd/fp_bits.py.

torch 2.8 compiles ``torch.exp2`` on CUDA at run time with NVRTC, and the NVRTC
torch 2.8.0+cu128 pins (12.8) cannot target sm_103 (B300). The V4 path now builds
its scales with ``pow2_from_exponent`` instead. These tests pin that the swap
changes no number: the result is bit-identical to ``2.0 ** e`` and to
``torch.exp2`` on CPU, including the E8M0 edge bytes 0 and 255.
"""
from __future__ import annotations

import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))

from tnd.fp_bits import e8m0_to_float32, pow2_from_exponent  # noqa: E402


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int32)


class Pow2FromExponentTest(unittest.TestCase):
    def test_bit_exact_against_python_for_every_normal_exponent(self):
        e = torch.arange(-126, 128, dtype=torch.int32)
        want = torch.tensor([2.0 ** int(x) for x in e], dtype=torch.float32)
        self.assertTrue(torch.equal(_bits(pow2_from_exponent(e)), _bits(want)))

    def test_same_bits_as_exp2_outside_the_normal_range(self):
        # Subnormals (-149..-127), underflow to zero, overflow to +inf.
        e = torch.arange(-200, 200, dtype=torch.int32)
        self.assertTrue(torch.equal(_bits(pow2_from_exponent(e)),
                                    _bits(torch.exp2(e.float()))))

    def test_float_exponents_including_non_finite(self):
        e = torch.tensor([-22.0, 0.0, 120.0, float("-inf"), float("inf"), 1e30, -1e30])
        got, want = pow2_from_exponent(e), torch.exp2(e)
        self.assertTrue(torch.equal(_bits(got), _bits(want)))
        nan = pow2_from_exponent(torch.tensor([float("nan")]))
        self.assertTrue(torch.isnan(nan).all())

    def test_wide_integer_exponents_saturate_instead_of_wrapping(self):
        e = torch.tensor([2**32, 2**40, -(2**32), -(2**40), 300, -300], dtype=torch.int64)
        got = pow2_from_exponent(e)
        want = torch.exp2(e.double()).float()
        self.assertTrue(torch.equal(got.view(torch.int32), want.view(torch.int32)))

    def test_shape_and_dtype(self):
        e = torch.randint(-20, 20, (3, 4, 5), dtype=torch.int64)
        out = pow2_from_exponent(e)
        self.assertEqual(out.shape, e.shape)
        self.assertEqual(out.dtype, torch.float32)


class E8M0Test(unittest.TestCase):
    def test_every_byte_matches_exp2(self):
        b = torch.arange(256, dtype=torch.int32).to(torch.uint8)
        self.assertTrue(torch.equal(_bits(e8m0_to_float32(b)),
                                    _bits(torch.exp2(b.float() - 127))))

    def test_edge_bytes_keep_exp2_values(self):
        out = e8m0_to_float32(torch.tensor([0, 127, 255], dtype=torch.uint8))
        self.assertEqual(out[0].item(), 2.0 ** -127)      # subnormal, not zero
        self.assertEqual(out[1].item(), 1.0)
        self.assertEqual(out[2].item(), float("inf"))     # exp2's inf, not the spec's NaN

    @unittest.skipUnless(hasattr(torch, "float8_e8m0fnu"), "torch has no float8_e8m0fnu")
    def test_e8m0_dtype_is_read_as_its_bytes(self):
        b = torch.tensor([1, 127, 130], dtype=torch.uint8)
        self.assertTrue(torch.equal(e8m0_to_float32(b.view(torch.float8_e8m0fnu)),
                                    e8m0_to_float32(b)))


if __name__ == "__main__":
    unittest.main()
