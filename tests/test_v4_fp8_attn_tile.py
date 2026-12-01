"""The fp8 window tile dequantises in bf16, exactly, with no fp32 tile.

The Triton loop (`kernels/v4_sparse_attn_split.py:_tiles`, FP8 branch) turns an
E8M0 exponent byte into its bf16 value by the bit pattern `e << 7` and multiplies
the e4m3 payload by it in bf16. These tests pin the two facts that make that
exact, on the CPU, against the fp32 twin the arena itself uses
(`V4PagedWindow.dequant`), so the kernel's arithmetic is checked without a GPU.
"""
from __future__ import annotations

import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from tnd.kernels import v4_sparse_attn_split as K  # noqa: E402
from tnd.models.deepseek_v4_paged_window import V4PagedWindow  # noqa: E402

W, RD = 512, 64


class ScaleBitsTest(unittest.TestCase):

    def test_every_e8m0_exponent_is_the_bf16_bit_pattern_of_two_to_the_e_minus_127(self):
        e = torch.arange(1, 255, dtype=torch.uint8)
        want = torch.exp2(e.float() - 127).to(torch.bfloat16)
        got = K.e8m0_to_bf16(e)
        self.assertTrue(torch.equal(got.view(torch.int16), want.view(torch.int16)))

    def test_the_default_exponent_127_is_one(self):
        self.assertEqual(float(K.e8m0_to_bf16(torch.tensor([127], dtype=torch.uint8))), 1.0)


class ExactDequantTest(unittest.TestCase):
    """bf16(payload) * bf16(scale) equals the fp32 dequant rounded to bf16,
    bit for bit, on every row the arena can hold."""

    def _arena(self):
        w = V4PagedWindow(1, 4, 8, W, device="cpu", fp8=True, rope_dim=RD)
        torch.manual_seed(5)
        rows = (torch.randn(24, W) * torch.logspace(-3, 3, 24).unsqueeze(1)).to(torch.bfloat16)
        w.write(0, torch.arange(24), rows)
        return w

    def test_bf16_product_matches_the_fp32_twin_bit_for_bit(self):
        w = self._arena()
        pay, sc, rope = w.pool[0][:24], w.scale[0][:24], w.rope[0][:24]
        twin = w.dequant(pay, sc, rope)                                   # fp32 path -> bf16
        B = w.scale_block
        sc_lanes = K.e8m0_to_bf16(sc).repeat_interleave(B, dim=-1)       # one bf16 scale per lane
        kernel_form = torch.cat([pay.to(torch.bfloat16) * sc_lanes, rope], dim=-1)
        self.assertEqual(kernel_form.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(kernel_form.view(torch.int16), twin.view(torch.int16)),
                        f"max |diff| {float((kernel_form.float() - twin.float()).abs().max())}")

    def test_the_disjoint_lane_sum_is_the_concatenation(self):
        """The kernel adds the payload tile (zeros on rope lanes) to the rope
        tile (zeros on payload lanes) instead of a `where`."""
        w = self._arena()
        pay, sc, rope = w.pool[0][:24], w.scale[0][:24], w.rope[0][:24]
        B = w.scale_block
        deq = pay.to(torch.bfloat16) * K.e8m0_to_bf16(sc).repeat_interleave(B, dim=-1)
        pay_lanes = torch.cat([deq, torch.zeros(24, RD, dtype=torch.bfloat16)], dim=-1)
        rope_lanes = torch.cat([torch.zeros(24, W - RD, dtype=torch.bfloat16), rope], dim=-1)
        summed = pay_lanes + rope_lanes
        twin = w.dequant(pay, sc, rope)
        self.assertTrue(torch.equal(summed.view(torch.int16), twin.view(torch.int16)))


class TileSizeKnobTest(unittest.TestCase):

    def test_default_is_the_measured_safe_tile(self):
        os.environ.pop("TND_V4_FP8_ATTN_BLOCK_K", None)
        self.assertEqual(K.fp8_block_k(), K.FP8_BLOCK_K_DEFAULT)
        self.assertEqual(K.FP8_BLOCK_K_DEFAULT, 32)

    def test_the_env_can_restore_the_full_tile(self):
        os.environ["TND_V4_FP8_ATTN_BLOCK_K"] = "64"
        try:
            self.assertEqual(K.fp8_block_k(), 64)
        finally:
            os.environ.pop("TND_V4_FP8_ATTN_BLOCK_K", None)

    def test_a_tile_that_is_not_a_power_of_two_is_refused(self):
        os.environ["TND_V4_FP8_ATTN_BLOCK_K"] = "48"
        try:
            with self.assertRaises(ValueError):
                K.fp8_block_k()
        finally:
            os.environ.pop("TND_V4_FP8_ATTN_BLOCK_K", None)

    def test_the_bf16_path_keeps_the_reference_tile(self):
        self.assertEqual(K.BLOCK_K, 64)


if __name__ == "__main__":
    unittest.main()
