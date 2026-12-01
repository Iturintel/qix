#!/usr/bin/env python3
"""Reconciliation contract for the two goodput-under-SLO implementations.

Two harnesses report "goodput-under-SLO" and had drifted into two undocumented
definitions (flagged as a consistency risk in the PR #396 follow-ups):

* ``benchmarks/bench_frontier.py`` delegates to ``vllm bench serve --goodput
  ttft:.. tpot:..`` (HTTP/OpenAI, any engine; can also gate ``e2el``) and
  reports the peak ``request_goodput`` across an arrival-rate sweep;
* ``benchmarks/bench_market_trace.py`` computes it IN-PROCESS for the native TND
  path (``goodput_under_slo()``, ttft+tpot).

Both implement the ONE DistServe definition: a completed request counts toward
goodput iff it meets ALL configured SLO thresholds (``<=``), and goodput is
those requests per second of wall time. These tests pin the in-process formula
(the one we control) to that definition and assert both files document it and
cross-reference each other so they cannot silently diverge again.
"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MARKET_TRACE_PATH = REPO_ROOT / "benchmarks" / "bench_market_trace.py"
FRONTIER_PATH = REPO_ROOT / "benchmarks" / "bench_frontier.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    # Register before exec: bench_market_trace defines dataclasses whose
    # resolution (py3.12+) looks the module up in sys.modules.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


bench_market_trace = _load("bench_market_trace", MARKET_TRACE_PATH)


class GoodputUnderSloFormulaTest(unittest.TestCase):
    """The in-process canonical formula: meeting(ttft<=slo AND tpot<=slo)/elapsed."""

    def test_counts_requests_meeting_both_slos(self) -> None:
        records = [(500, 40, "a"), (900, 49, "b"), (1200, 40, "c"), (500, 60, "d")]
        meeting, goodput = bench_market_trace.goodput_under_slo(
            records, ttft_slo_ms=1000, tpot_slo_ms=50, elapsed_s=10.0
        )
        self.assertEqual(meeting, 2)  # a, b meet; c fails ttft; d fails tpot
        self.assertAlmostEqual(goodput, 0.2)

    def test_slo_boundary_is_inclusive(self) -> None:
        """A request exactly at the SLO budget counts (``<=``, not ``<``)."""
        meeting, _ = bench_market_trace.goodput_under_slo(
            [(1000, 50, "x")], ttft_slo_ms=1000, tpot_slo_ms=50, elapsed_s=1.0
        )
        self.assertEqual(meeting, 1)

    def test_just_over_budget_excluded(self) -> None:
        m_ttft, _ = bench_market_trace.goodput_under_slo(
            [(1001, 50, "y")], ttft_slo_ms=1000, tpot_slo_ms=50, elapsed_s=1.0
        )
        m_tpot, _ = bench_market_trace.goodput_under_slo(
            [(1000, 51, "z")], ttft_slo_ms=1000, tpot_slo_ms=50, elapsed_s=1.0
        )
        self.assertEqual(m_ttft, 0)
        self.assertEqual(m_tpot, 0)

    def test_requires_all_slos_not_either(self) -> None:
        """A request that meets one SLO but not the other does NOT count."""
        meeting, _ = bench_market_trace.goodput_under_slo(
            [(200, 500, "a")], ttft_slo_ms=1000, tpot_slo_ms=50, elapsed_s=1.0
        )
        self.assertEqual(meeting, 0)

    def test_elapsed_zero_is_safe(self) -> None:
        meeting, goodput = bench_market_trace.goodput_under_slo(
            [(1, 1, "a")], ttft_slo_ms=1000, tpot_slo_ms=50, elapsed_s=0.0
        )
        self.assertEqual(meeting, 1)
        self.assertGreater(goodput, 0.0)  # divides by max(elapsed, 1e-9)


class GoodputDefinitionCrossReferenceTest(unittest.TestCase):
    """Both harnesses must document the shared DistServe definition and point
    at each other so the two implementations cannot silently drift."""

    def setUp(self) -> None:
        self.market = MARKET_TRACE_PATH.read_text(encoding="utf-8")
        self.frontier = FRONTIER_PATH.read_text(encoding="utf-8")

    def test_both_name_the_distserve_definition(self) -> None:
        self.assertIn("DistServe", self.market)
        self.assertIn("DistServe", self.frontier)

    def test_market_trace_cross_references_frontier(self) -> None:
        self.assertIn("bench_frontier.py", self.market)

    def test_frontier_cross_references_market_trace(self) -> None:
        self.assertIn("bench_market_trace.py", self.frontier)

    def test_market_trace_header_uses_inclusive_threshold(self) -> None:
        """The header must say ``<=`` (matching the code), not the old ``<``."""
        self.assertIn("TTFT <= ttft_slo_ms AND", self.market)
        self.assertNotIn("TTFT < ttft_slo_ms AND", self.market)


if __name__ == "__main__":
    unittest.main()
