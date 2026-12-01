"""MXFP4 / E8M0 dequantisation for DeepSeek-V4 checkpoints.

Read from the real safetensors headers of deepseek-ai/DeepSeek-V4-Flash:

    attention weights   F8_E4M3 [1024, 4096]   scale F8_E8M0 [8, 32]   block 128x128
    expert weights      I8      [2048, 2048]   scale F8_E8M0 [2048,128] block 32
                        ^ PACKED: two e2m1 values per byte, so the logical
                          width is 4096, twice the stored 2048.

TWO WAYS TO GET THIS WRONG THAT SHAPES DO NOT CATCH:

  1. Treating E8M0 as a magnitude. It is an EXPONENT: value = 2**(byte-127),
     no mantissa. TND's existing `_dequant_fp8_block` expects FP32 scales (the
     GLM/V3 convention); feeding it these bytes reads an exponent as a float and
     is wrong by many orders of magnitude, silently.
  2. Unpacking the nibbles high-first. That transposes every adjacent pair of
     weights -- a permutation with identical shapes and plausible statistics.
"""
from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from tnd.models.deepseek_v4_weights import classify  # noqa: E402
from tnd.models.deepseek_v4_quant import (  # noqa: E402
    fp4_act_quant,
    round_to_e2m1,
    E2M1_VALUES,
    dequant_fp8_block_e8m0,
    dequant_mxfp4,
    e8m0_to_scale,
    unpack_e2m1,
)


class E8M0Test(unittest.TestCase):

    def test_it_is_an_exponent_not_a_magnitude(self):
        b = torch.tensor([126, 127, 128, 130], dtype=torch.uint8)
        got = e8m0_to_scale(b)
        self.assertTrue(torch.allclose(got, torch.tensor([0.5, 1.0, 2.0, 8.0])))

    def test_zero_byte_is_zero_not_two_to_the_minus_127(self):
        """So an all-zero block stays zero instead of becoming a denormal."""
        self.assertEqual(0.0, float(e8m0_to_scale(torch.tensor([0], dtype=torch.uint8))[0]))

    def test_it_differs_from_reading_the_byte_as_a_number(self):
        """The failure mode: using the raw byte, or an fp32 helper, as a scale."""
        b = torch.tensor([130], dtype=torch.uint8)
        self.assertNotAlmostEqual(float(e8m0_to_scale(b)[0]), 130.0)
        self.assertAlmostEqual(8.0, float(e8m0_to_scale(b)[0]))


class E2M1Test(unittest.TestCase):

    def test_the_value_table(self):
        self.assertEqual((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0), E2M1_VALUES)

    def test_nibbles_unpack_low_first(self):
        """0x21 is value 1 (=0.5) then value 2 (=1.0). High-first would swap
        every adjacent pair and keep the shape."""
        got = unpack_e2m1(torch.tensor([[0x21]], dtype=torch.uint8), dim=1)
        self.assertEqual([[0.5, 1.0]], got.tolist())

    def test_the_top_bit_is_the_sign(self):
        got = unpack_e2m1(torch.tensor([[0x09]], dtype=torch.uint8), dim=1)
        self.assertEqual([[-0.5, 0.0]], got.tolist())

    def test_every_code_round_trips(self):
        codes = torch.arange(16, dtype=torch.uint8).reshape(1, 16)
        packed = (codes[:, 1::2] << 4 | codes[:, 0::2]).to(torch.uint8)
        got = unpack_e2m1(packed, dim=1)[0].tolist()
        want = list(E2M1_VALUES) + [-v for v in E2M1_VALUES]
        self.assertEqual(want, got)

    def test_unpacking_doubles_the_last_dimension(self):
        p = torch.zeros(7, 5, dtype=torch.uint8)
        self.assertEqual((7, 10), tuple(unpack_e2m1(p, dim=1).shape))


class MxFp4Test(unittest.TestCase):

    def test_a_worked_example(self):
        w = torch.tensor([[0x21, 0x43]], dtype=torch.uint8)   # codes 1,2,3,4
        s = torch.tensor([[128]], dtype=torch.uint8)          # 2**1
        got = dequant_mxfp4(w, s, block=4, out_dtype=torch.float32)
        self.assertEqual([[1.0, 2.0, 3.0, 4.0]], got.tolist())

    def test_the_scale_grid_must_match_the_block_size(self):
        """A grid of the wrong width means the block size is wrong, and the
        weights would be scaled by the wrong exponents rather than failing.

        The weight is [4, 8] packed = [4, 16] logical, so at block 32 the correct
        grid is [4, 1] (ceil(16/32)). A [4, 3] grid is what a block-size mistake
        actually looks like."""
        w = torch.zeros(4, 8, dtype=torch.uint8)              # logical [4, 16]
        with self.assertRaises(ValueError) as cm:
            dequant_mxfp4(w, torch.zeros(4, 3, dtype=torch.uint8), block=32)
        self.assertIn("block size is wrong", str(cm.exception))

    def test_a_correctly_sized_grid_is_accepted(self):
        """Guards the test above from passing for the wrong reason."""
        w = torch.zeros(4, 8, dtype=torch.uint8)              # logical [4, 16]
        got = dequant_mxfp4(w, torch.full((4, 1), 127, dtype=torch.uint8), block=32)
        self.assertEqual((4, 16), tuple(got.shape))

    def test_the_real_expert_geometry(self):
        """[2048, 2048] packed with a [2048, 128] grid at block 32 -> [2048, 4096]."""
        w = torch.zeros(2048, 2048, dtype=torch.uint8)
        s = torch.full((2048, 128), 127, dtype=torch.uint8)
        self.assertEqual((2048, 4096), tuple(dequant_mxfp4(w, s, block=32).shape))

    def test_each_block_gets_its_own_scale(self):
        w = torch.tensor([[0x22, 0x22]], dtype=torch.uint8)   # all code 2 = 1.0
        s = torch.tensor([[127, 128]], dtype=torch.uint8)     # 2**0, 2**1
        got = dequant_mxfp4(w, s, block=2, out_dtype=torch.float32)
        self.assertEqual([[1.0, 1.0, 2.0, 2.0]], got.tolist())

    def test_a_non_2d_weight_is_refused(self):
        with self.assertRaises(ValueError):
            dequant_mxfp4(torch.zeros(2, 2, 2, dtype=torch.uint8),
                          torch.zeros(2, 1, dtype=torch.uint8))


class Fp8BlockTest(unittest.TestCase):

    def test_the_real_attention_geometry(self):
        """[1024, 4096] with a [8, 32] grid at 128x128."""
        w = torch.zeros(1024, 4096)
        s = torch.full((8, 32), 127, dtype=torch.uint8)
        self.assertEqual((1024, 4096), tuple(dequant_fp8_block_e8m0(w, s).shape))

    def test_scales_apply_per_block(self):
        w = torch.ones(4, 4)
        s = torch.tensor([[128, 127], [127, 127]], dtype=torch.uint8)
        got = dequant_fp8_block_e8m0(w, s, block=(2, 2), out_dtype=torch.float32)
        self.assertEqual(2.0, got[0, 0].item(), "top-left block is 2**1")
        self.assertEqual(1.0, got[0, 2].item(), "top-right block is 2**0")
        self.assertEqual(1.0, got[2, 0].item())

    def test_a_wrong_grid_is_refused_rather_than_broadcast(self):
        with self.assertRaises(ValueError):
            dequant_fp8_block_e8m0(torch.zeros(1024, 4096),
                                   torch.zeros(4, 32, dtype=torch.uint8))


if __name__ == "__main__":
    unittest.main(verbosity=2)


class ClassifyTest(unittest.TestCase):
    """Storage format comes from the DTYPE, not the tensor's name.

    Name-matching got this wrong on real weights and the shape guard caught it:
    ROUTED experts are packed MXFP4 but SHARED experts are block-FP8 -- same
    `ffn.` prefix, same w1/w2/w3 leaves, different format. Measured from the
    checkpoint headers:

        experts.0.w1       I8       [2048, 2048] -> [2048, 4096]  scale [2048,128]
        shared_experts.w1  F8_E4M3  [2048, 4096]                  scale [16, 32]

    A classifier keyed on names has to be kept in sync with a convention the
    checkpoint is free to change; the dtype says which is which unambiguously.
    """

    def test_packed_int_is_mxfp4(self):
        for dt in (torch.int8, torch.uint8):
            self.assertEqual("mxfp4", classify(dt, True))

    def test_float8_is_block_fp8(self):
        self.assertEqual("fp8block", classify(torch.float8_e4m3fn, True))

    def test_no_scale_means_dense(self):
        for dt in (torch.bfloat16, torch.float32, torch.int64):
            self.assertEqual("dense", classify(dt, False))

    def test_the_two_expert_kinds_are_distinguished(self):
        """The exact confusion that failed on the node."""
        self.assertNotEqual(classify(torch.int8, True),
                            classify(torch.float8_e4m3fn, True))


class Fp4ActQuantTest(unittest.TestCase):
    """QAT simulation for the indexer: quantise activations to FP4 and back.

    The reference runs this on the indexer's queries and on its own compressed
    cache before scoring, so the scores it compares are the ones an FP4 kernel
    would produce. Skipping it leaves the scores slightly too precise, which can
    move the selected block set at the margin -- CSA attending different context,
    with nothing raised.
    """

    def test_rounding_lands_on_the_e2m1_grid(self):
        got = round_to_e2m1(torch.tensor([0.0, 0.4, 0.9, 1.4, 2.9, 5.9, -3.0]))
        self.assertEqual([0.0, 0.5, 1.0, 1.5, 3.0, 6.0, -3.0], got.tolist())

    def test_exact_ties_go_to_the_EVEN_code(self):
        """Ties away from zero would bias every quantised activation upward --
        small per value, systematic across a tensor."""
        mids = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
        self.assertEqual([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0],
                         round_to_e2m1(mids).tolist())

    def test_values_saturate_at_six(self):
        self.assertEqual([6.0, -6.0], round_to_e2m1(torch.tensor([99.0, -99.0])).tolist())

    def test_the_scale_is_a_power_of_two(self):
        """It has to be exactly E8M0-representable; a plain amax/6 scale is not
        and would not survive a round trip through the stored format."""
        x = torch.randn(4, 32) * 3.7
        y = fp4_act_quant(x, 32)
        amax = x.abs().amax(dim=-1, keepdim=True)
        scale = torch.exp2(torch.ceil(torch.log2(amax / 6.0)))
        self.assertTrue(torch.allclose(torch.log2(scale),
                                       torch.round(torch.log2(scale))))
        self.assertTrue(torch.allclose(y, round_to_e2m1((x / scale).clamp(-6, 6)) * scale,
                                       atol=1e-5))

    def test_a_zero_block_stays_zero(self):
        """amax is floored at 6*2**-126 so log2(0) never happens."""
        self.assertTrue(bool((fp4_act_quant(torch.zeros(2, 32)) == 0).all()))

    def test_a_partial_block_is_refused(self):
        with self.assertRaises(ValueError) as cm:
            fp4_act_quant(torch.randn(2, 33), 32)
        self.assertIn("no scale of its own", str(cm.exception))

    def test_it_actually_changes_the_values(self):
        """A no-op would pass every structural check above."""
        x = torch.randn(4, 32)
        self.assertGreater((fp4_act_quant(x, 32) - x).abs().max().item(), 1e-3)

    def test_shape_and_dtype_are_preserved(self):
        for dt in (torch.float32, torch.bfloat16):
            x = torch.randn(2, 3, 64).to(dt)
            y = fp4_act_quant(x, 32)
            self.assertEqual(tuple(x.shape), tuple(y.shape))
            self.assertEqual(dt, y.dtype)
