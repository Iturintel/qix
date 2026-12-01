"""`mega_mhc` on a smaller grid at decode sizes (row M4).

DeepGEMM's `mega_mhc` runs on every SM, but at a few rows only 64 hidden-dim splits have work
(V4: 4,096 / 64). On 96 of a B200's 148 SMs the same splits run, the bits are the same and
the call is 0.4-0.9 us shorter (85 calls a decode step). These are the host rules: which
grid a size gets, that DeepGEMM's global SM count is restored, and that a grid small enough
to change the splits is never tried. CPU only.
"""
from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import torch  # noqa: E402

from tnd.kernels import v4_mhc_fused as M  # noqa: E402


class _FakeDG:
    def __init__(self, n):
        self.n, self.seen = n, []

    def get_num_sms(self):
        return self.n

    def set_num_sms(self, n):
        self.seen.append(n)
        self.n = n


class MhcDgSmsTest(unittest.TestCase):
    def setUp(self):
        self._saved = dict(M._DG_SMS)
        M._DG_SMS.clear()

    def tearDown(self):
        M._DG_SMS.clear()
        M._DG_SMS.update(self._saved)

    def test_a_calibrated_grid_serves_sizes_up_to_its_range(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TND_V4_MHC_DG_SMS", None)
            self.assertIsNone(M.dg_sms_for(4096, 4))             # not calibrated: DeepGEMM's own
            M._DG_SMS[4096] = (96, 16)
            self.assertEqual(96, M.dg_sms_for(4096, 1))
            self.assertEqual(96, M.dg_sms_for(4096, 16))
            self.assertIsNone(M.dg_sms_for(4096, 17))
            self.assertIsNone(M.dg_sms_for(5120, 4))             # another hidden size
        with mock.patch.dict(os.environ, {"TND_V4_MHC_DG_SMS": "0"}):
            self.assertIsNone(M.dg_sms_for(4096, 4))
        with mock.patch.dict(os.environ, {"TND_V4_MHC_DG_SMS": "112"}):
            self.assertEqual(112, M.dg_sms_for(4096, 32))
            self.assertIsNone(M.dg_sms_for(4096, M.DG_SMS_MAX_ROWS + 1))

    def test_the_global_count_comes_back_even_after_an_error(self):
        fake = _FakeDG(148)
        with mock.patch.object(M, "dg_mhc_module", return_value=fake):
            with M.dg_num_sms(96):
                self.assertEqual(96, fake.n)
            self.assertEqual(148, fake.n)
            with self.assertRaises(RuntimeError):
                with M.dg_num_sms(96):
                    raise RuntimeError("launch failed")
            self.assertEqual(148, fake.n)
            with M.dg_num_sms(None):                             # None leaves it alone
                pass
            self.assertEqual([96, 148, 96, 148], fake.seen)

    def test_the_range_follows_the_total_and_the_bits(self):
        # 1x B200 served start (graph-timed, ms): faster in total by ~3 %, one size a tie
        out = {1: (12.12e-3, 11.89e-3), 2: (12.41e-3, 12.18e-3), 4: (11.73e-3, 11.75e-3),
               8: (11.93e-3, 11.54e-3), 16: (12.01e-3, 11.73e-3), 32: (12.98e-3, 12.20e-3)}
        self.assertEqual(32, M.dg_sms_range(out, same=True))
        self.assertEqual(0, M.dg_sms_range(out, same=False))           # other bits: never
        slower = {B: (t[1], t[0]) for B, t in out.items()}
        self.assertEqual(0, M.dg_sms_range(slower, same=True))
        self.assertEqual(0, M.dg_sms_range({}, same=True))

    def test_a_grid_that_would_change_the_splits_is_never_tried(self):
        # 80 SMs: two thirds is 48, under the 64 splits; nothing is measured or kept
        fn = torch.zeros(24, 4 * 4096)
        with mock.patch.object(M, "dg_mhc_module", return_value=_FakeDG(80)):
            self.assertEqual({}, M.calibrate_dg_sms(fn, None, None, 4, 20, 1e-6, 1e-6, None))
        self.assertNotIn(4096, M._DG_SMS)


if __name__ == "__main__":
    unittest.main()
