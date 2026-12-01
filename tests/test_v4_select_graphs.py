"""The SELECTING decode step has a graph-safe form: the indexer lane gathered
at a static width (docs/plans/2026-09-28-deepseek-v4-flash-70m-tpm-b200-b300.md
Step 1).

WHY THESE TESTS EXIST. Past `graph_ctx_limit` (2,051 tokens on V4-Flash) a CSA
layer's lightning indexer picks `index_topk` of its compressed entries, and
every such decode step ran eagerly: the indexer lane (`kmax_comp=0`) sized its
gather from ``int(n_comp.max())``, a device->host read a CUDA-graph capture
refuses. At the target traffic (prompts of ~32k tokens) that is every decode
step. The fix gives the lane a static width per context bucket
(``plan(kmax=)``), so `_decode_paged(select_kmax=)` makes no host read and
`_SelectGraphs` can capture it. These tests hold, on the CPU:

* the graph-safe selecting step makes no host read and no host-scalar write;
* it computes what the eager selecting step computes, one block and three;
* what the eager step refuses from the host (unkeyed blocks) and what only a
  static width can get wrong (a context past the bucket) is counted on the
  device, and the runner raises from it;
* the host-side bucket choice, the refusals, and the default-off switch.

The GPU test (capture + replay against eager) needs CUDA and is skipped here.
"""
from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))
sys.path.insert(0, _HERE)

import torch  # noqa: E402

from test_v4_decode_indexer import BS, CFG  # noqa: E402
from test_v4_cuda_graph_safety import (  # noqa: E402
    _Cache, forbid_host_reads, forbid_host_scalar_writes, stacked_model)
from tnd.models.deepseek_v4_paged_compressor import V4PagedCompressor  # noqa: E402
from tnd.models import deepseek_v4_runner as runner_mod  # noqa: E402

RATIO = 4                      # the toy model's CSA ratio (CFG compress_ratios)


def prefill(m, tokens, blocks):
    """Prefill ``tokens`` into the blocks ``blocks`` (one sequence)."""
    n = len(tokens)
    pos = torch.arange(n)
    bt = torch.tensor([blocks])
    slots = torch.tensor([blocks[p // BS] * BS + p % BS for p in range(n)])
    return m(torch.tensor(tokens), pos, kv_cache=_Cache(), slot_mapping=slots,
             block_table=bt, query_start_loc=torch.tensor([0, n]), num_prefills=1)


def step_args(toks, positions, tables):
    """(ids, pos, slots, block_table) for one decode row per sequence."""
    cols = max(len(t) for t in tables)
    bt = torch.tensor([t + [t[-1]] * (cols - len(t)) for t in tables])
    slots = torch.tensor([t[p // BS] * BS + p % BS for t, p in zip(tables, positions)])
    return torch.tensor(toks), torch.tensor(positions), slots, bt


def lane_width(context: int) -> int:
    return context // RATIO


class PlanWidthTest(unittest.TestCase):
    """`V4PagedCompressor.plan(kmax=)`: the lane's static-width gather."""

    def lane(self):
        return V4PagedCompressor(2, 9, BS, RATIO, 32, device="cpu",
                                 dtype=torch.float32, entry_dtype=torch.float32,
                                 kmax_comp=0)

    def test_static_width_gathers_the_same_real_entries(self):
        c = self.lane()
        bt = torch.tensor([[1, 2, 3], [4, 5, 6]])
        pos = torch.tensor([300, 45])                  # 75 and 11 entries
        dyn = c.plan(bt, pos)
        sta = c.plan(bt, pos, graph_safe=True, kmax=96)
        self.assertEqual(96, sta["Kc"])
        n = dyn["Kc"]
        self.assertTrue(torch.equal(dyn["ent_valid"], sta["ent_valid"][:, :n]))
        self.assertFalse(sta["ent_valid"][:, n:].any(), "the padding is masked off")
        v = dyn["ent_valid"]
        self.assertTrue(torch.equal(dyn["ent_blocks"][v], sta["ent_blocks"][:, :n][v]))
        self.assertTrue(torch.equal(dyn["ent_offs"][v], sta["ent_offs"][:, :n][v]))
        self.assertFalse(sta["overflow"].any())
        self.assertIsNone(dyn["overflow"], "the dynamic gather cannot overflow")

    def test_a_context_past_the_width_is_flagged_on_the_device(self):
        c = self.lane()
        pos = torch.tensor([300, 45])
        p = c.plan(torch.tensor([[1, 2, 3], [4, 5, 6]]), pos, graph_safe=True, kmax=32)
        self.assertEqual([True, False], p["overflow"].tolist())

    def test_a_graph_safe_gather_without_a_width_is_refused(self):
        with self.assertRaisesRegex(ValueError, "needs a static width"):
            self.lane().plan(torch.tensor([[1]]), torch.tensor([20]), graph_safe=True)

    def test_the_static_width_plan_makes_no_host_read(self):
        c = self.lane()
        with forbid_host_reads(), forbid_host_scalar_writes():
            c.plan(torch.tensor([[1, 2, 3]]), torch.tensor([300]), graph_safe=True, kmax=96)


class GraphSafeSelectingStepTest(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(1)
        self.toks = torch.randint(0, 64, (400,)).tolist()

    def pair(self, seqs):
        """Two models with the same prefilled state: ``seqs`` = [(len, blocks)]."""
        a, b = stacked_model(), stacked_model()
        for mm in (a, b):
            for i, (n, blocks) in enumerate(seqs):
                prefill(mm, self.toks[i * 7:i * 7 + n], blocks)
        return a, b

    def run_both(self, seqs, kmax):
        a, b = self.pair(seqs)
        toks = [self.toks[i * 7 + n] for i, (n, _) in enumerate(seqs)]
        ids, pos, sl, bt = step_args(toks, [n for n, _ in seqs], [bl for _, bl in seqs])
        ctx = max(n for n, _ in seqs) + 1
        self.assertGreater(ctx, a.graph_ctx_limit, "the step must select")
        eager = b._decode_paged(ids, pos, sl, bt, ctx)
        with forbid_host_reads(), forbid_host_scalar_writes():
            safe = a._decode_paged(ids, pos, sl, bt, 0, select_kmax=kmax)
        return a, safe, eager

    def assert_same(self, safe, eager):
        self.assertTrue(torch.equal(safe.argmax(-1), eager.argmax(-1)))
        rel = (safe - eager).detach().norm() / eager.detach().norm()
        self.assertLess(float(rel), 1e-4, f"rel-L2 {float(rel):.2e}")

    def test_one_block_equals_the_eager_selecting_step(self):
        _, safe, eager = self.run_both([(44, [1])], kmax=lane_width(64))
        self.assert_same(safe, eager)

    def test_a_batch_over_three_blocks_equals_the_eager_step(self):
        # 300 tokens span blocks 1-3 (75 entries); the second row has 11.
        _, safe, eager = self.run_both([(300, [1, 2, 3]), (44, [4])],
                                       kmax=lane_width(384))
        self.assert_same(safe, eager)

    def test_a_row_under_index_topk_passes_through(self):
        # One row selects, one has fewer entries than index_topk: the second
        # attends all of them, as the eager step does.
        _, safe, eager = self.run_both([(44, [1]), (6, [2])], kmax=lane_width(64))
        self.assert_same(safe, eager)

    def test_the_capture_warmup_touches_no_live_state(self):
        """`_SelectGraphs._capture` warms up and records with EVERY row a dummy:
        slot -1, block table = trash, position 0. Block 1 is live here; with
        selection on, the step must still write only the trash block, make no
        host read, and count no fault."""
        a = stacked_model()
        prefill(a, self.toks[:300], [1, 2, 3])
        comps = a._comps
        before = {k: (c.m.clone(), c.l.clone(), c.acc.clone(), c.entries.clone())
                  for k, c in comps.items()}
        pool_before = a._win.pool.clone()
        g = runner_mod._SelectGraphs([4])
        buf = g._alloc(a, 4, torch.tensor([[1, 2, 3]]))
        with forbid_host_reads(), forbid_host_scalar_writes():
            for _ in range(2):
                out = a._decode_paged(buf["ids"], buf["pos"], buf["sl"], buf["bt"], 0,
                                      select_kmax=lane_width(384))
        self.assertEqual((4, 64), tuple(out.shape))
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual([0, 0], comps["index"].select_faults.tolist())
        for k, c in comps.items():
            for name, x, y in zip(("m", "l", "acc", "entries"), before[k],
                                  (c.m, c.l, c.acc, c.entries)):
                self.assertTrue(torch.equal(x[:, :-1], y[:, :-1]),
                                f"arena {k}.{name} changed outside the trash block")
        n_live = a._trash_block * BS
        self.assertTrue(torch.equal(pool_before[:, :n_live], a._win.pool[:, :n_live]),
                        "the window arena changed outside the trash block")

    def test_the_fault_counters_stay_zero_on_a_clean_history(self):
        a, _, _ = self.run_both([(44, [1])], kmax=lane_width(64))
        self.assertEqual([0, 0], a._comps["index"].select_faults.tolist())

    def test_unkeyed_blocks_are_counted_not_scored_silently(self):
        a = stacked_model()
        prefill(a, self.toks[:44], [1])
        a._comps["index"]._indexer_keyed[1] = False          # a history written without the indexer path
        ids, pos, sl, bt = step_args([self.toks[44]], [44], [[1]])
        a._decode_paged(ids, pos, sl, bt, 0, select_kmax=lane_width(64))
        self.assertGreater(int(a._comps["index"].select_faults[0]), 0)

    def test_a_bucket_too_small_is_counted(self):
        a = stacked_model()
        prefill(a, self.toks[:44], [1])
        ids, pos, sl, bt = step_args([self.toks[44]], [44], [[1]])
        a._decode_paged(ids, pos, sl, bt, 0, select_kmax=4)      # 11 entries, width 4
        self.assertEqual(1, int(a._comps["index"].select_faults[1]))


class StackContractTest(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(2)
        self.m = stacked_model()
        prefill(self.m, torch.randint(0, 64, (44,)).tolist(), [1])
        self.args = step_args([3], [44], [[1]])

    def call(self, **kw):
        ids, pos, sl, bt = self.args
        return self.m.stack.decode_step_paged(ids.view(-1, 1), self.m._win, bt, pos, sl,
                                              comps=self.m._comps, **kw)

    def test_graph_safe_selecting_needs_a_width(self):
        with self.assertRaisesRegex(ValueError, "static width"):
            self.call(select=True, graph_safe=True)

    def test_graph_safe_must_be_told_whether_it_selects(self):
        with self.assertRaisesRegex(ValueError, "must be told"):
            self.call(select=None, graph_safe=True)


class BucketChoiceTest(unittest.TestCase):

    def setUp(self):
        self.m = stacked_model()
        self.lim = self.m.graph_ctx_limit                   # 11 on the toy model

    def test_the_family_is_on_by_default_and_off_with_zero(self):
        """Default ON since 2026-10-13 (decode 113-121 -> 17.3 ms per token on a
        B300); ``TND_V4_SELECT_GRAPHS=0`` turns the family off."""
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TND_V4_SELECT_GRAPHS", None)
            self.assertNotEqual((), runner_mod.select_ctx_buckets())
        with mock.patch.dict(os.environ, {"TND_V4_SELECT_GRAPHS": "0"}):
            self.assertEqual((), runner_mod.select_ctx_buckets())
            self.assertIsNone(self.m.select_kmax_for(self.lim + 100))

    def test_smallest_bucket_that_holds_the_context(self):
        env = {"TND_V4_SELECT_GRAPHS": "1", "TND_V4_SELECT_GRAPH_CTX": "256,64,1024"}
        with mock.patch.dict(os.environ, env):
            self.assertIsNone(self.m.select_kmax_for(self.lim), "under the limit: no selection")
            self.assertEqual(64 // RATIO, self.m.select_kmax_for(self.lim + 1))
            self.assertEqual(64 // RATIO, self.m.select_kmax_for(64))
            self.assertEqual(256 // RATIO, self.m.select_kmax_for(65))
            self.assertEqual(1024 // RATIO, self.m.select_kmax_for(1024))
            self.assertIsNone(self.m.select_kmax_for(1025), "past the largest bucket: eager")

    def test_a_bucket_under_the_limit_is_never_chosen(self):
        env = {"TND_V4_SELECT_GRAPHS": "1", "TND_V4_SELECT_GRAPH_CTX": f"{self.lim},512"}
        with mock.patch.dict(os.environ, env):
            self.assertEqual(512 // RATIO, self.m.select_kmax_for(self.lim + 1))

    def test_the_width_holds_every_entry_of_the_bucket(self):
        env = {"TND_V4_SELECT_GRAPHS": "1", "TND_V4_SELECT_GRAPH_CTX": "64"}
        with mock.patch.dict(os.environ, env):
            kmax = self.m.select_kmax_for(64)
        # context 64 = positions 0..63; the last holds (63 + 1) // 4 entries
        self.assertEqual((63 + 1) // RATIO, kmax)


class FaultRefusalTest(unittest.TestCase):
    """`_check_select_faults`: the host side of the device counters."""

    def model_with_faults(self, unkeyed, overflow):
        m = stacked_model()
        prefill(m, torch.randint(0, 64, (20,)).tolist(), [1])
        # What `_queue_select_faults` leaves behind a replay (pinned on CUDA).
        m._select_faults_host = torch.tensor([unkeyed, overflow], dtype=torch.int64)
        m._comps["index"].select_faults.copy_(m._select_faults_host)
        return m

    def test_the_queued_copy_is_what_the_check_reads(self):
        m = stacked_model()
        prefill(m, torch.randint(0, 64, (20,)).tolist(), [1])
        m._comps["index"].select_faults.fill_(0)
        m._comps["index"].select_faults[0:1].fill_(2)
        if torch.cuda.is_available():
            m._queue_select_faults()
        else:                                   # pin_memory needs CUDA; the copy is the same
            m._select_faults_host = m._comps["index"].select_faults.clone()
        with self.assertRaisesRegex(NotImplementedError, "2 closed blocks"):
            m._check_select_faults()

    def test_unkeyed_blocks_raise_once_then_clear(self):
        m = self.model_with_faults(3, 0)
        with self.assertRaisesRegex(NotImplementedError, "no persisted indexer keys"):
            m._check_select_faults()
        self.assertEqual([0, 0], m._comps["index"].select_faults.tolist())
        m._check_select_faults()                           # cleared: the next step is judged alone

    def test_an_overflow_raises(self):
        m = self.model_with_faults(0, 1)
        with self.assertRaisesRegex(RuntimeError, "more compressed entries than its context bucket"):
            m._check_select_faults()

    def test_no_family_no_check(self):
        m = stacked_model()
        m._check_select_faults()


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class SelectGraphReplayTest(unittest.TestCase):
    """Capture a selecting step, replay it, and compare with the eager step."""

    def test_capture_and_replay_match_eager(self):
        torch.manual_seed(3)
        toks = torch.randint(0, 64, (400,)).tolist()
        env = {"TND_V4_SELECT_GRAPHS": "1", "TND_V4_SELECT_GRAPH_CTX": "384"}
        with mock.patch.dict(os.environ, env):
            a, b = stacked_model("cuda"), stacked_model("cuda")
            for mm in (a, b):
                prefill(mm, toks[:300], [1, 2, 3])
            a._select_graphs = runner_mod._SelectGraphs([1, 2, 4])
            ids, pos, sl, bt = (t.cuda() for t in step_args([toks[300]], [300], [[1, 2, 3]]))
            got = a._decode_step(ids, pos, sl, bt, 301)
            want = b._decode_paged(ids, pos, sl, bt, 301)
        self.assertEqual(1, a._select_graphs.replays, "the step must have replayed a graph")
        self.assertTrue(torch.equal(got.argmax(-1), want.argmax(-1)))
        rel = (got.float() - want.float()).norm() / want.float().norm()
        self.assertLess(float(rel), 1e-3, f"rel-L2 {float(rel):.2e}")


if __name__ == "__main__":
    unittest.main()
