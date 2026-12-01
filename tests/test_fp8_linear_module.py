"""`BlockFP8Linear` holds the checkpoint's e4m3 -- and nn.Module tried to cast it.

WHY THIS FILE EXISTS. The module keeps a block-FP8 payload so `tnd_serve` stops
dequantizing GLM-5.2 to bf16. It registers that payload as a BUFFER, and
`nn.Module.to(dtype)` walks every buffer and converts anything floating-point.
e4m3 is floating-point. So the one tensor whose entire purpose is remaining
8-bit was exactly what got widened.

Measured on 8xB300 (2026-08-25): install succeeded with an e4m3 payload, a later
`model.to(bfloat16)` widened it, and the first forward raised

    RuntimeError: blockfp8_linear: weight dtype=torch.bfloat16, not e4m3.

The load looked clean, every marker was fine, and the failure landed in the
forward -- one more instance of the day's pattern, where the thing that broke
was not the thing that reported.
"""
from __future__ import annotations

import os
import sys
import unittest

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
_PYTHON_DIR = os.path.join(_REPO, "python")
_BUILD_DIR = os.environ.get("TND_BUILD_DIR", os.path.join(_REPO, "build"))
if os.path.isdir(_BUILD_DIR):
    sys.path.insert(0, _BUILD_DIR)
sys.path.insert(0, _PYTHON_DIR)

from tnd.kernels.fp8_linear_module import (  # noqa: E402
    BlockFP8Linear, scale_rows_for, shard_scale_cols, shard_scale_rows,
)

_E4M3 = torch.float8_e4m3fn


def _mod(n=256, k=128, bias=False):
    return BlockFP8Linear(
        torch.zeros(n, k, dtype=_E4M3),
        torch.ones(scale_rows_for(n, 128), scale_rows_for(k, 128)),
        torch.zeros(n) if bias else None,
    )


class PayloadSurvivesCastsTest(unittest.TestCase):
    """THE REGRESSION. `.to(dtype)` must not widen the payload."""

    def test_to_bfloat16_leaves_the_payload_e4m3(self):
        m = _mod().to(torch.bfloat16)
        self.assertEqual(_E4M3, m.weight.dtype)

    def test_the_scale_stays_fp32(self):
        """The kernel requires an fp32 grid; bf16 scales would be refused too."""
        m = _mod().to(torch.bfloat16)
        self.assertEqual(torch.float32, m.weight_scale_inv.dtype)

    def test_repeated_casts_do_not_accumulate(self):
        m = _mod()
        for dt in (torch.bfloat16, torch.float16, torch.float32, torch.bfloat16):
            m = m.to(dt)
            self.assertEqual(_E4M3, m.weight.dtype, f"widened by .to({dt})")

    def test_a_device_move_still_works(self):
        """Restoring the dtype must not break `.cpu()`/`.cuda()` -- only the
        dtype is pinned, not the whole transform."""
        m = _mod().to("cpu")
        self.assertEqual(torch.device("cpu").type, m.weight.device.type)
        self.assertEqual(_E4M3, m.weight.dtype)

    def test_bias_is_still_cast(self):
        """Only the payload and its grid are pinned. A bias is an ordinary
        tensor and should follow the model dtype like any other."""
        m = _mod(bias=True).to(torch.bfloat16)
        self.assertEqual(torch.bfloat16, m.bias.dtype)


class ShapeAndReprTest(unittest.TestCase):

    def test_features_come_from_the_payload(self):
        m = _mod(n=2048, k=512)
        self.assertEqual(2048, m.out_features)
        self.assertEqual(512, m.in_features)

    def test_a_non_2d_weight_is_refused(self):
        with self.assertRaises(RuntimeError):
            BlockFP8Linear(torch.zeros(4, 4, 4, dtype=_E4M3), torch.ones(1, 1))

    def test_repr_names_the_format(self):
        self.assertIn("block_fp8=True", repr(_mod()))


class ScaleShardingTest(unittest.TestCase):
    """The grid must be sliced with the payload, and never across a tile."""

    def test_rows_slice_matches_the_payload_slice(self):
        # GLM-5.2 q_b_proj at TP=8: 16384 rows -> 2048, grid 128 -> 16
        grid = torch.zeros(scale_rows_for(16384, 128), 16)
        self.assertEqual((16, 16), tuple(shard_scale_rows(grid, 2048, 0, 128).shape))

    def test_each_rank_gets_a_distinct_slice(self):
        grid = torch.arange(128 * 16, dtype=torch.float32).reshape(128, 16)
        a = shard_scale_rows(grid, 2048, 0, 128)
        b = shard_scale_rows(grid, 2048, 3, 128)
        self.assertFalse(torch.equal(a, b))

    def test_cols_slice(self):
        grid = torch.zeros(48, 16)
        self.assertEqual((48, 2), tuple(shard_scale_cols(grid, 256, 0, 128).shape))

    def test_a_tile_splitting_extent_is_refused_not_floored(self):
        """A local extent that is not a whole number of blocks puts this rank's
        rows inside a tile the neighbour also needs. There is no correct slice;
        flooring yields a plausible tensor and wrong numbers."""
        grid = torch.zeros(128, 16)
        with self.assertRaises(RuntimeError):
            shard_scale_rows(grid, 2000, 0, 128)
        with self.assertRaises(RuntimeError):
            shard_scale_cols(grid, 100, 0, 128)


if __name__ == "__main__":
    unittest.main()
