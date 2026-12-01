"""The (B, S) prefill graph family sizes itself from the prefill budget.

Gates of the V4 prefill graph follows the budget.
GPU-free: every function under test is host arithmetic over env values.
"""
import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "python"))

import tnd.models.deepseek_v4_runner as R  # noqa: E402


class _Env(unittest.TestCase):
    """Each test owns the env vars the family reads. The family's own rules are
    tested uncapped (``TND_V4_GRAPH_MAX_ROWS=0``, as under EP or TP); the one-GPU
    cap of 2026-11-22 has its own class, `OneGpuCapTest`."""

    KEYS = ("TND_MAX_PREFILL_TOKENS", "TND_V4_PREFILL_GRAPH_S_BUCKETS",
            "TND_V4_PREFILL_GRAPH_FOLLOW_BUDGET", "TND_V4_PREFILL_GRAPH_MAX_STEP_TOKENS",
            "TND_V4_PREFILL_GRAPH_RESERVE_GB", "TND_V4_GRAPH_MAX_ROWS",
            "TND_V4_CHUNK_GRAPH_ROWS", "TND_EP_WORLD_SIZE", "TND_TP_WORLD_SIZE", "WORLD_SIZE")
    CAP = "0"

    def setUp(self):
        self._saved = {k: os.environ.get(k) for k in self.KEYS}
        for k in self.KEYS:
            os.environ.pop(k, None)
        if self.CAP is not None:
            os.environ["TND_V4_GRAPH_MAX_ROWS"] = self.CAP

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def env(self, **kw):
        for k, v in kw.items():
            os.environ[k] = str(v)


class LadderFollowsTheBudgetTest(_Env):
    def test_the_ladder_stops_at_the_budget(self):
        self.env(TND_MAX_PREFILL_TOKENS=8192)
        self.assertEqual(R.prefill_graph_s_buckets(),
                         (128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192))

    def test_a_budget_inside_the_old_ladder_changes_nothing(self):
        self.env(TND_MAX_PREFILL_TOKENS=2048)
        self.assertEqual(R.prefill_graph_s_buckets(), R._PF_GRAPH_S_LADDER)

    def test_no_budget_set_is_the_old_ladder(self):
        self.assertEqual(R.prefill_graph_s_buckets(), R._PF_GRAPH_S_LADDER)

    def test_the_flag_off_restores_the_old_ladder(self):
        self.env(TND_MAX_PREFILL_TOKENS=8192, TND_V4_PREFILL_GRAPH_FOLLOW_BUDGET=0)
        self.assertEqual(R.prefill_graph_s_buckets(), R._PF_GRAPH_S_LADDER)

    def test_an_explicit_list_still_wins(self):
        self.env(TND_MAX_PREFILL_TOKENS=8192, TND_V4_PREFILL_GRAPH_S_BUCKETS="64,128")
        self.assertEqual(R.prefill_graph_s_buckets(), (64, 128))


class SingleRowShapeTest(_Env):
    def test_a_full_budget_single_row_shape_exists(self):
        self.env(TND_MAX_PREFILL_TOKENS=8192)
        self.assertIn((1, 8192), R.graph_shapes())

    def test_the_budget_does_not_widen_the_multi_row_grid(self):
        """Only B=1 is admitted past max_tokens: (2, 4096) and (4, 2048) stay out."""
        self.env(TND_MAX_PREFILL_TOKENS=8192)
        shapes = R.graph_shapes()
        self.assertNotIn((2, 4096), shapes)
        self.assertNotIn((4, 2048), shapes)
        self.assertTrue(all(b * s <= R._PF_GRAPH_MAX_TOKENS or b == 1 for b, s in shapes))

    def test_exactly_four_shapes_are_added_at_budget_8192(self):
        self.env(TND_MAX_PREFILL_TOKENS=8192)
        with_budget = set(R.graph_shapes())
        self.env(TND_V4_PREFILL_GRAPH_FOLLOW_BUDGET=0)
        without = set(R.graph_shapes())
        self.assertEqual(sorted(with_budget - without), [(1, 3072), (1, 4096), (1, 6144), (1, 8192)])
        self.assertEqual(without - with_budget, set())

    def test_the_flag_off_reproduces_the_old_grid(self):
        self.env(TND_MAX_PREFILL_TOKENS=8192, TND_V4_PREFILL_GRAPH_FOLLOW_BUDGET=0)
        self.assertEqual(R.graph_shapes(),
                         R.graph_shapes(s_buckets=R._PF_GRAPH_S_LADDER, budget=1))


class StepTokenGateTest(_Env):
    def test_the_gate_follows_the_budget(self):
        self.env(TND_MAX_PREFILL_TOKENS=8192)
        self.assertEqual(R.prefill_graph_max_step_tokens(), 8192)

    def test_the_gate_never_falls_below_the_2026_09_24_constant(self):
        self.env(TND_MAX_PREFILL_TOKENS=1024)
        self.assertEqual(R.prefill_graph_max_step_tokens(), R._PF_GRAPH_MAX_TOKENS)

    def test_an_explicit_gate_still_wins(self):
        self.env(TND_MAX_PREFILL_TOKENS=8192, TND_V4_PREFILL_GRAPH_MAX_STEP_TOKENS=512)
        self.assertEqual(R.prefill_graph_max_step_tokens(), 512)

    def test_a_full_budget_prompt_plans_one_single_row_replay(self):
        """The point of the whole plan: at budget 8,192 an 8,192-token prompt
        groups instead of being returned eager as `long_prompt`."""
        self.env(TND_MAX_PREFILL_TOKENS=8192)
        groups, eager = R.plan_graph_groups([(0, 8192)], R.graph_shapes())
        self.assertEqual(eager, [])
        self.assertEqual(groups, [([0], 1, 8192)])

    def test_the_same_prompt_is_eager_with_the_flag_off(self):
        self.env(TND_MAX_PREFILL_TOKENS=8192, TND_V4_PREFILL_GRAPH_FOLLOW_BUDGET=0)
        groups, eager = R.plan_graph_groups([(0, 8192)], R.graph_shapes())
        self.assertEqual(groups, [])
        self.assertEqual(eager, [0])


class ReserveTest(_Env):
    def test_the_reserve_grows_with_the_largest_shape(self):
        self.env(TND_MAX_PREFILL_TOKENS=8192)
        self.assertGreater(R.prefill_graph_reserve_gb(), R._PF_GRAPH_RESERVE_GB)

    def test_a_small_budget_reserves_the_old_flat_value(self):
        self.env(TND_MAX_PREFILL_TOKENS=2048)
        self.assertEqual(R.prefill_graph_reserve_gb(), R._PF_GRAPH_RESERVE_GB)

    def test_an_explicit_reserve_still_wins(self):
        self.env(TND_MAX_PREFILL_TOKENS=8192, TND_V4_PREFILL_GRAPH_RESERVE_GB=3)
        self.assertEqual(R.prefill_graph_reserve_gb(), 3.0)


class OneGpuCapTest(_Env):
    """V4 cold-TTFT work, change 2: on one GPU the graph families stop at
    `deepseek_v4_env.graph_max_rows` (2,048 rows): past it a graph saved at most 3 %
    on 1x B200 and its pool is KV the server never gets."""
    CAP = None                               # the default, unset

    def test_a_16384_budget_graphs_chunks_up_to_2048_rows_only(self):
        """The case the change makes true: the derived chunk sizes and the (B, S)
        prompt length stop at 2,048 rows, while the budget stays 16,384."""
        self.env(TND_MAX_PREFILL_TOKENS=16384)
        self.assertEqual(R.chunk_graph_rows(128), (2048, 1024, 512, 256, 128))
        self.assertEqual(R.prefill_graph_budget(), 2048)
        self.assertEqual(max(s for _, s in R.graph_shapes()), 2048)
        groups, eager = R.plan_graph_groups([(0, 16384)], R.graph_shapes())
        self.assertEqual((groups, eager), ([], [0]))          # a full-budget prompt runs eager

    def test_the_cap_is_a_no_op_at_or_under_it_and_off_at_zero(self):
        """Boundaries: a 2,048 budget is unchanged; TND_V4_GRAPH_MAX_ROWS=0 restores the
        families that follow the budget; an explicit chunk list is captured as given."""
        self.env(TND_MAX_PREFILL_TOKENS=2048)
        self.assertEqual(R.chunk_graph_rows(128), (2048, 1024, 512, 256, 128))
        self.env(TND_MAX_PREFILL_TOKENS=8192, TND_V4_GRAPH_MAX_ROWS=0)
        self.assertEqual(R.chunk_graph_rows(128)[0], 8192)
        self.assertEqual(R.prefill_graph_budget(), 8192)
        self.env(TND_V4_GRAPH_MAX_ROWS="", TND_V4_CHUNK_GRAPH_ROWS="8192,4096")
        self.assertEqual(R.chunk_graph_rows(128), (8192, 4096))

    def test_ep_and_tp_keep_the_uncapped_families(self):
        """The census measured one GPU; under EP or TP the sizes follow the budget."""
        for k in ("TND_EP_WORLD_SIZE", "TND_TP_WORLD_SIZE"):
            self.env(TND_MAX_PREFILL_TOKENS=8192, **{k: 2})
            self.assertEqual(R.prefill_graph_budget(), 8192, k)
            self.assertEqual(R.chunk_graph_rows(128)[0], 8192, k)
            os.environ.pop(k)

    def test_an_explicit_cap_applies_under_ep_and_moves_no_exchange(self):
        """V4 EP coverage, row 5: under EP the operator's
        TND_V4_GRAPH_MAX_ROWS caps the convoy's (1, S, T_pad) graphs, the A/B arm of a
        multi-GPU run. The pad grid every rank's exchanges are padded to and the ragged
        gate (how many forwards a step makes) stay where they were."""
        bound = 16512
        self.env(TND_MAX_PREFILL_TOKENS=16384, TND_EP_WORLD_SIZE=4)
        grid = R.ep_pad_grid(bound)
        gate = R.lockstep_ragged_max_step_tokens()
        self.assertEqual(R.prefill_graph_budget(), 16384)
        self.assertEqual(max(s for _, s, _ in R.lockstep_graph_shapes(bound)), 16384)
        self.env(TND_V4_GRAPH_MAX_ROWS=2048)
        self.assertTrue(R.graph_cap_on())
        self.assertEqual(R.prefill_graph_budget(), 2048)
        self.assertEqual(max(s for _, s, _ in R.lockstep_graph_shapes(bound)), 2048)
        self.assertEqual(R.ep_pad_grid(bound), grid)
        self.assertEqual(R.lockstep_ragged_max_step_tokens(), gate)
        self.assertEqual(gate, 16384)
        # boundary: 0 is "no cap", under EP as on one GPU
        self.env(TND_V4_GRAPH_MAX_ROWS=0)
        self.assertEqual(R.prefill_graph_budget(), 16384)


class CaptureDropsAnOomShapeTest(_Env):
    def test_an_out_of_memory_shape_is_dropped_and_the_rest_capture(self):
        """One OOM must not abort the load; the shape leaves `shapes`."""
        g = R._PrefillGraphs.__new__(R._PrefillGraphs)
        g.shapes = [(1, 8192), (1, 4096), (2, 256)]
        g.lockstep_shapes = []
        g.cols, g.bt_dtype = 4, "int32"
        done = []

        def fake_capture(model, Bb, Sb, dev, pad=None):
            if (Bb, Sb) == (1, 8192):
                raise RuntimeError("CUDA out of memory. Tried to allocate 6.00 GiB")
            done.append((Bb, Sb))

        g._capture = fake_capture
        import torch
        real_empty = torch.cuda.empty_cache
        torch.cuda.empty_cache = lambda: None
        try:
            g.capture_all(_FakeModel())
        finally:
            torch.cuda.empty_cache = real_empty
        self.assertEqual(done, [(1, 4096), (2, 256)])
        self.assertEqual(g.shapes, [(1, 4096), (2, 256)])

    def test_any_error_drops_that_shape_only(self):
        """Since the planner's load-time captures, any failure (a capture-unsafe
        op, not only an out-of-memory) drops that shape: before, it left the loop and
        the chunk family after it was never built."""
        g = R._PrefillGraphs.__new__(R._PrefillGraphs)
        g.shapes = [(1, 256), (1, 128)]
        g.lockstep_shapes = []
        g.cols, g.bt_dtype = 4, "int32"
        done = []

        def fake_capture(model, Bb, Sb, dev, pad=None):
            if Sb == 256:
                raise ValueError("operation not permitted when stream is capturing")
            done.append((Bb, Sb))

        g._capture = fake_capture
        import torch
        real_empty = torch.cuda.empty_cache
        torch.cuda.empty_cache = lambda: None
        try:
            with self.assertLogs("tnd.models.deepseek_v4_runner", level="WARNING") as logs:
                g.capture_all(_FakeModel())
        finally:
            torch.cuda.empty_cache = real_empty
        self.assertEqual(done, [(1, 128)])
        self.assertEqual(g.shapes, [(1, 128)])
        self.assertTrue(any("not permitted" in m for m in logs.output), logs.output)


class _FakeModel:
    class stack:
        class lm_head:
            class weight:
                device = "cpu"


if __name__ == "__main__":
    unittest.main()
