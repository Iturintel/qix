"""FP4 with an E4M3 scale per 16: DeepSeek-V4.1's compressed-KV format.

``tnd.models.deepseek_v4_quant.fp4_act_quant_e4m3`` follows the reference kernel
(``inference/kernel.py`` ``fp4_quant_kernel`` with ``scale_dtype == FP8``):

    amax  = max(|x| over 16 values, 6 * 2**-9)
    scale = float(e4m3(amax / 6))
    y     = e2m1(clamp(x / scale, -6, 6)) * scale

    python3 -m pytest tests/test_deepseek_v41_quant.py -v
"""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


@unittest.skipIf(torch is None, "torch not installed")
class Fp4E4m3(unittest.TestCase):
    def setUp(self):
        from tnd.models.deepseek_v4_quant import E2M1_VALUES, fp4_act_quant_e4m3
        self.q = fp4_act_quant_e4m3
        self.grid = torch.tensor(E2M1_VALUES)

    def _scale(self, x):
        g = x.float().reshape(*x.shape[:-1], -1, 16)
        amax = g.abs().amax(-1, keepdim=True).clamp(min=6 * 2 ** -9)
        return (amax / 6).to(torch.float8_e4m3fn).float()

    def test_values_are_grid_points_times_an_e4m3_scale(self):
        x = torch.randn(4, 64, generator=torch.Generator().manual_seed(0)) * 3
        y = self.q(x)
        s = self._scale(x)
        codes = (y.float().reshape(4, 4, 16) / s).abs()
        self.assertTrue(torch.isin(codes, self.grid).all())
        self.assertTrue(torch.equal(s, s.to(torch.float8_e4m3fn).float()))

    def test_the_largest_value_of_a_group_maps_near_six(self):
        x = torch.zeros(1, 16)
        x[0, 3] = 3.0
        y = self.q(x)
        self.assertAlmostEqual(float(y[0, 3]), 3.0, places=5)  # 3 / e4m3(0.5) = 6 exactly

    def test_an_all_zero_group_stays_zero_with_the_floor_scale(self):
        self.assertEqual(float(self.q(torch.zeros(2, 32)).abs().max()), 0.0)
        tiny = torch.full((1, 16), 1e-5)
        self.assertEqual(float(self.q(tiny).abs().max()), 0.0)  # 1e-5 / 2**-9 rounds to 0

    def test_dtype_and_shape_are_kept(self):
        x = torch.randn(3, 5, 32).to(torch.bfloat16)
        y = self.q(x)
        self.assertEqual(y.dtype, torch.bfloat16)
        self.assertEqual(y.shape, x.shape)

    def test_a_partial_group_is_refused(self):
        with self.assertRaises(ValueError):
            self.q(torch.randn(2, 24))


if __name__ == "__main__":
    unittest.main()
