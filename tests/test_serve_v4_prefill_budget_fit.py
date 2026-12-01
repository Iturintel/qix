"""`tnd.serve.v4_prefill_budget_for_memory`: a one-GPU DeepSeek-V4 server's prefill budget
follows the memory its startup reserve leaves the KV pool.

The reserve (`v4_startup_reserve_gib`) prices the prompt-step transient for every budget row and
graph pools only for the rows the graph families capture (2,048 on one GPU since 2026-11-22,
`deepseek_v4_env.graph_rows_for`). Fit to the startup measurement of tree `m4` of
`perf/v4-win-b200` on one B200 (V4-Flash, window planes, 128 rows, auto-config's utilisation, the
HCA entry lists a prefix, the margin the allocator's footprint):
the KV pool after growth at 16,384 and 8,192.
"""
from __future__ import annotations

import os
import sys
import types
import unittest

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

from tnd.serve import (_V4_GRAPH_MIB_PER_ROW, _V4_MODEL_RESERVES_GIB,  # noqa: E402
                       per_seq_cap_blocks, v4_prefill_budget_for_memory,
                       v4_startup_reserve_gib)

GIB = 1024 ** 3
B200 = int(191.5e9)            # torch total_memory, the auto-config's prof["vram_gb"] * 1e9
B300 = int(288.4e9)
WEIGHTS = int((145.30 + 0.03) * GIB)   # "weights 145.30 GiB/GPU" + "request rings 30.2 MiB"
STORE = int(5.38 * GIB)                # "window planes, store 5.38 GiB"
KV_PER_TOK = 9400                      # "kv=9400 B/token (window planes)"
NEED = 128 * 1225                      # 128 rows x the default expected_seq_len
SEQ_CAP = 7158 * 128                   # "per-seq token cap=916224" (#993: bounded by the priced pool)
DECLARED = 8192 * 128                  # the declared window, the floor before 2026-11-23
# The KV pool after growth, measured (tokens), 1x B200
POOL_16384 = 972032
POOL_8192 = 1413248


def predicted(budget: int, util: float = 1.0) -> int:
    return v4_prefill_budget_for_memory(B200, util, WEIGHTS + STORE, KV_PER_TOK, 0,
                                        budgets=(budget,))[1]


class StartupReserve(unittest.TestCase):

    def test_the_model_reproduces_the_two_measured_pools(self):
        """The case the change makes true: priced before load, the pool the server reaches
        after its captures and growth at both measured budgets, within 5 %."""
        for budget, pool in ((16384, POOL_16384), (8192, POOL_8192)):
            self.assertAlmostEqual(predicted(budget) / pool, 1.0, delta=0.05, msg=budget)

    def test_graph_pools_are_priced_only_for_captured_rows(self):
        """Boundary: past the 2,048-row cap a budget row pays the transient only; with the
        families following the budget (EP, TP, TND_V4_GRAPH_MAX_ROWS=0) every row pays both."""
        capped = v4_startup_reserve_gib(16384) - v4_startup_reserve_gib(8192)
        uncapped = (v4_startup_reserve_gib(16384, graph_rows=16384)
                    - v4_startup_reserve_gib(8192, graph_rows=8192))
        self.assertAlmostEqual(uncapped - capped, _V4_GRAPH_MIB_PER_ROW * 8192 / 1024, places=6)
        self.assertEqual(v4_startup_reserve_gib(2048), v4_startup_reserve_gib(2048, graph_rows=2048))


class PrefillBudgetForMemory(unittest.TestCase):

    def test_a_b200_takes_16384_and_holds_one_sequence_at_the_cap(self):
        """One B200 at auto-config's utilisation: 16,384 leaves 972,032 tokens (measured), more
        than one sequence at the 916,224-token cap the server builds, so the budget is 16,384."""
        budget, tokens, why = v4_prefill_budget_for_memory(
            B200, 1.0, WEIGHTS + STORE, KV_PER_TOK, NEED, fallback_tokens=NEED,
            floor_tokens=SEQ_CAP)
        self.assertEqual(budget, 16384, why)
        self.assertGreaterEqual(tokens, SEQ_CAP)
        self.assertIn("longest context", why)

    def test_the_declared_window_as_floor_would_keep_8192(self):
        """Boundary: priced against the declared 1,048,576-token window (the floor before
        2026-11-23), 16,384's pool falls short and 8,192 is kept."""
        budget, tokens, why = v4_prefill_budget_for_memory(
            B200, 1.0, WEIGHTS + STORE, KV_PER_TOK, NEED, fallback_tokens=NEED,
            floor_tokens=DECLARED)
        self.assertEqual(budget, 8192, why)
        self.assertGreaterEqual(tokens, DECLARED)

    def test_without_the_floor_the_rows_need_takes_16384(self):
        budget, tokens, why = v4_prefill_budget_for_memory(
            B200, 1.0, WEIGHTS + STORE, KV_PER_TOK, NEED, fallback_tokens=NEED)
        self.assertEqual(budget, 16384, why)

    def test_a_b300_keeps_16384(self):
        budget, _, why = v4_prefill_budget_for_memory(
            B300, 1.0, WEIGHTS + STORE, KV_PER_TOK, NEED, fallback_tokens=NEED,
            floor_tokens=SEQ_CAP)
        self.assertEqual(budget, 16384, why)

    def test_an_operator_share_prices_less_room(self):
        """An operator's --gpu-memory-utilization 0.90 is kept free: less room, so a smaller
        budget than at auto-config's utilisation, and never a larger one."""
        auto = v4_prefill_budget_for_memory(B200, 1.0, WEIGHTS + STORE, KV_PER_TOK, NEED,
                                            fallback_tokens=NEED, floor_tokens=SEQ_CAP)
        kept = v4_prefill_budget_for_memory(B200, 0.90, WEIGHTS + STORE, KV_PER_TOK, NEED,
                                            fallback_tokens=NEED, floor_tokens=SEQ_CAP)
        self.assertLessEqual(kept[0], auto[0])
        self.assertLess(kept[1], auto[1])

    def test_a_need_no_budget_holds_falls_back_in_order(self):
        """No budget holds 256 x 13,000 tokens: the rows at the default length decide, and the
        largest budget that holds them wins (2026-11-10 node B2: the smallest cost 24 %)."""
        budget, tokens, why = v4_prefill_budget_for_memory(
            B200, 1.0, WEIGHTS + STORE, KV_PER_TOK, 256 * 13000, fallback_tokens=NEED,
            floor_tokens=SEQ_CAP)
        self.assertEqual(budget, 16384, why)
        self.assertIn("default expected length", why)
        self.assertLess(tokens, 256 * 13000)

    def test_when_nothing_fits_the_smallest_stays(self):
        budget, _, why = v4_prefill_budget_for_memory(
            B200, 0.80, WEIGHTS + STORE, KV_PER_TOK, NEED, fallback_tokens=NEED,
            floor_tokens=SEQ_CAP)
        self.assertEqual(budget, 2048)
        self.assertIn("leaves the most", why)

    def test_model_reserves_constant_is_the_measured_gap(self):
        # "used 152.1-152.7 GiB" at startup against 145.30 + 5.38 + rings
        self.assertAlmostEqual(145.30 + 5.38 + _V4_MODEL_RESERVES_GIB, 152.5, delta=0.4)


class TheFloorIsTheCapTheServerBuilds(unittest.TestCase):
    """The budget fit's first tier keeps one sequence at the per-sequence cap. That cap is
    the one `_serve_tnd` builds (`per_seq_cap_blocks`): the declared window bounded by the
    pool auto-config priced, so on one B200 916,224 tokens, not 1,048,576."""

    HF = types.SimpleNamespace(max_position_embeddings=1048576)

    def test_the_priced_pool_bounds_the_cap(self):
        args = types.SimpleNamespace(max_blocks_per_seq=None, _auto_pool_tokens=916301)
        self.assertEqual(per_seq_cap_blocks(args, self.HF, 128), 7158)

    def test_an_explicit_cap_wins_and_no_pool_keeps_the_window(self):
        """Boundary: the operator's flag is taken as given; with no priced pool (a
        checkpoint not on disk yet) the declared window stays the cap."""
        self.assertEqual(per_seq_cap_blocks(
            types.SimpleNamespace(max_blocks_per_seq=2126, _auto_pool_tokens=916301),
            self.HF, 128), 2126)
        self.assertEqual(per_seq_cap_blocks(
            types.SimpleNamespace(max_blocks_per_seq=None), self.HF, 128), 8192)


if __name__ == "__main__":
    unittest.main()
