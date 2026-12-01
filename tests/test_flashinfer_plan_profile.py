"""TND_PLAN_PROFILE — the prepare() phase splitter.

The counter exists because a wrong split sends a whole optimization phase at
the wrong cost: the 2026-08-11 review assumed FlashInfer's plan() was ~24 ms of
the prefill host enqueue, and it measures 0.31 ms. These tests pin the
arithmetic that produced that number — cumulative sums divided by n, in ms,
from nanosecond marks.

GPU-free: only the module-level accumulator is exercised.
"""

import io
import os
import sys
import unittest
from contextlib import redirect_stderr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import tnd.flashinfer_attention as fa  # noqa: E402


class PlanProfileCounterTest(unittest.TestCase):
    def setUp(self):
        self._saved = dict(fa._plan_stats)
        fa._plan_stats.update({"n": 0, "csr": 0.0, "buf": 0.0, "plan": 0.0})

    def tearDown(self):
        fa._plan_stats.update(self._saved)

    def test_ns_marks_become_ms_phases(self):
        # csr 1 ms, buf 2 ms, plan 20 ms.
        fa._plan_prof_record(0, 1_000_000, 3_000_000, 23_000_000)
        self.assertEqual(fa._plan_stats["n"], 1)
        self.assertAlmostEqual(fa._plan_stats["csr"], 1.0, places=6)
        self.assertAlmostEqual(fa._plan_stats["buf"], 2.0, places=6)
        self.assertAlmostEqual(fa._plan_stats["plan"], 20.0, places=6)

    def test_sums_accumulate_across_calls(self):
        for _ in range(4):
            fa._plan_prof_record(0, 1_000_000, 3_000_000, 23_000_000)
        self.assertEqual(fa._plan_stats["n"], 4)
        self.assertAlmostEqual(fa._plan_stats["plan"], 80.0, places=6)

    def test_prints_the_mean_on_the_interval_only(self):
        every = fa._PLAN_PROF_EVERY
        buf = io.StringIO()
        with redirect_stderr(buf):
            for _ in range(every - 1):
                fa._plan_prof_record(0, 1_000_000, 3_000_000, 23_000_000)
            self.assertEqual(buf.getvalue(), "", "printed before the interval")
            fa._plan_prof_record(0, 1_000_000, 3_000_000, 23_000_000)
        out = buf.getvalue()
        self.assertIn("[TND_PLAN_PROFILE]", out)
        # The line reports means, not sums: every call was identical, so the
        # mean equals one call's phases regardless of the interval.
        self.assertIn("csr=1.000ms", out)
        self.assertIn("plan=20.000ms", out)
        self.assertIn("total=23.000ms", out)
        self.assertIn(f"n={every}", out)


if __name__ == "__main__":
    unittest.main()
