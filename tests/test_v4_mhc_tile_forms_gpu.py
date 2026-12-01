"""F2 of, the GPU half: every tile a form's grid
offers (`v4_mhc_fused.TILE_GRIDS`) runs that form at row counts that are not
multiples of the tile and matches the row kernels. The 2026-10-27 finding this
pins: BLOCK_M = 64 faults (`misaligned address`) in the PRE-only form and 128
exhausts shared memory in every form, while POST+PRE runs 64 x 8 at 0.46x the
fixed tile's time. A faulting tile kills the process (a sticky CUDA error), so
this file is the proof that the grids hold only runnable tiles; run it on a GPU
before widening a grid. Needs CUDA + Triton; skipped elsewhere."""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))

import torch  # noqa: E402

try:
    import triton  # noqa: F401
    HAVE_TRITON = True
except Exception:  # noqa: BLE001
    HAVE_TRITON = False


@unittest.skipUnless(torch.cuda.is_available() and HAVE_TRITON, "needs CUDA + Triton")
class TileFormsTest(unittest.TestCase):
    D, HC, MIX = 4096, 4, 24
    ROWS = (17, 100, 2051, 8206)

    def setUp(self):
        from tnd.kernels import v4_mhc_fused as M
        self.M = M
        dev = "cuda"
        g = torch.Generator(device=dev).manual_seed(0)
        self.fn = (torch.randn(self.MIX, self.HC * self.D, device=dev, generator=g) * 0.02).to(torch.bfloat16)
        self.base = torch.randn(self.MIX, device=dev, generator=g) * 0.1
        self.scale = torch.ones(3, device=dev)
        self.normw = torch.ones(self.D, device=dev, dtype=torch.bfloat16)
        self.g = g

    def _data(self, rows):
        dev = "cuda"
        return (torch.randn(rows, self.D, device=dev, dtype=torch.bfloat16, generator=self.g),
                torch.randn(rows, self.HC, self.D, device=dev, dtype=torch.bfloat16, generator=self.g),
                torch.rand(rows, self.HC, device=dev, dtype=torch.float32, generator=self.g),
                torch.rand(rows, self.HC, self.HC, device=dev, dtype=torch.float32, generator=self.g) * 0.25)

    def _step(self, form, data, **kw):
        x, stream, post, comb = data
        xx = None if form == "pre_only" else x
        fn = None if form == "post_only" else self.fn
        return self.M.hc_step(xx, stream, post, comb, fn, self.scale, self.base, self.HC, 20,
                              1e-6, 1e-6, self.normw, **kw)

    def test_every_offered_tile_runs_its_form_and_matches_the_row_kernels(self):
        for form, grid in self.M.TILE_GRIDS.items():
            for rows in self.ROWS:
                data = self._data(rows)
                ref = self._step(form, data, tiled=False)
                for bm, w in grid:
                    out = self._step(form, data, tiled=True, block_m=bm, num_warps=w)
                    torch.cuda.synchronize()
                    for a, b in zip(ref, out):
                        if a is None or b is None:
                            continue
                        self.assertLess((a.float() - b.float()).abs().max().item(), 5e-2,
                                        f"{form} rows={rows} tile {bm}x{w}")

    def test_calibration_pins_a_tile_per_form(self):
        # the measured choices are process-wide: leave none behind for the other tests
        self.addCleanup(self.M._TILE_CHOICE.clear)
        self.addCleanup(self.M._REDUCE_CHOICE.clear)
        tiles = self.M.calibrate_tile(self.fn, self.scale, self.base, self.HC, 20, 1e-6, 1e-6,
                                      self.normw, rows=(2048,))
        for form in self.M.TILE_FORMS:
            self.assertIn((self.D, form), self.M._TILE_CHOICE, form)
            self.assertIn(self.M._TILE_CHOICE[(self.D, form)][:2], self.M.TILE_GRIDS[form])
            self.assertIn(self.M._TILE_CHOICE[(self.D, form)][2], self.M.BLOCK_K_CHOICES)
            self.assertTrue(tiles[form], form)


if __name__ == "__main__":
    unittest.main()
