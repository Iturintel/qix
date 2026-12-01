"""DeepSeek-V4 chunk graphs at several row sizes, the runner half of "the prefill
chunk size chooses itself" (V4 automatic
prefill budget, L1).

Pins:
  * `chunk_graph_rows` reads `TND_V4_CHUNK_GRAPH_ROWS` as a comma list, largest
    first, without duplicates; `chunk_graph_shape` keeps its ``(rows, ctx)``
    contract;
  * `_ChunkGraphSet` replays a chunk only when its length equals a captured
    size, routes the replay to that size, and sums the replays; with one size it
    picks the same bucket as that size's `_ChunkGraphs` alone;
  * `capture_chunk_graph_set` captures largest first; an out-of-memory capture
    drops that size, frees what it held, and the smaller sizes still capture;
  * the runner replays a chunk through the set and the served logits and
    arenas equal the eager road's (CPU twin: the "graph" is an eager run of the
    static buffers, as in `tests/test_v4_chunk_graphs_runner.py`).
"""
from __future__ import annotations

import os
import sys
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from tnd.models import deepseek_v4_runner as R  # noqa: E402
from tnd.models.deepseek_v4_runner import (  # noqa: E402
    _ChunkGraphs,
    _ChunkGraphSet,
    capture_chunk_graph_set,
    chunk_graph_rows,
    chunk_graph_shape,
)

_LOG = "tnd.models.deepseek_v4_runner"
_CTX = (4096, 8192, 16384, 32768, 65536)


def _env(**kv):
    """`os.environ` with the chunk-graph vars removed, then ``kv`` set."""
    env = {k: v for k, v in os.environ.items()
           if k not in ("TND_V4_CHUNK_GRAPH_ROWS", "TND_V4_CHUNK_GRAPH_CTX")}
    env.update(kv)
    return mock.patch.dict(os.environ, env, clear=True)


class ChunkGraphRowsTest(unittest.TestCase):

    def test_default_is_one_size_of_2048(self):
        with _env():
            self.assertEqual((2048,), chunk_graph_rows())
            # the context ladder follows the block table since 2026-11-09:
            # the default is the doubling list up to 1,048,576
            self.assertEqual((2048, R._CHUNK_CTX_DEFAULT), chunk_graph_shape())

    def test_a_list_comes_back_largest_first(self):
        with _env(TND_V4_CHUNK_GRAPH_ROWS="2048,8192,4096"):
            self.assertEqual((8192, 4096, 2048), chunk_graph_rows())

    def test_duplicates_blanks_and_non_positive_sizes_drop_out(self):
        with _env(TND_V4_CHUNK_GRAPH_ROWS=" 4096, 2048 ,4096,,0,-128"):
            self.assertEqual((4096, 2048), chunk_graph_rows())

    def test_shape_keeps_its_contract_and_names_the_largest_size(self):
        with _env(TND_V4_CHUNK_GRAPH_ROWS="4096", TND_V4_CHUNK_GRAPH_CTX="16384,8192"):
            self.assertEqual((4096, (8192, 16384)), chunk_graph_shape())
        with _env(TND_V4_CHUNK_GRAPH_ROWS="2048,8192"):
            self.assertEqual((8192, R._CHUNK_CTX_DEFAULT), chunk_graph_shape())

    def test_shape_refuses_a_list_with_no_positive_size(self):
        with _env(TND_V4_CHUNK_GRAPH_ROWS="0"):
            self.assertEqual((), chunk_graph_rows())
            with self.assertRaises(ValueError):
                chunk_graph_shape()

    def test_junk_raises(self):
        with _env(TND_V4_CHUNK_GRAPH_ROWS="2048,lots"):
            with self.assertRaises(ValueError):
                chunk_graph_rows()


class _FakeMember:
    """A `_ChunkGraphs` stand-in: replays a chunk of exactly ``rows`` rows in
    bucket ``C`` and records what it was asked."""

    def __init__(self, rows, C, pads=(None,)):
        self.rows, self.C = rows, C
        self.pads = tuple(pads)
        self.replays = 0
        self.runs = []
        self.covered_calls = 0

    def bucket_for(self, p, s):
        return self.C if s == self.rows else None

    def has(self, C, pad=None):
        return C == self.C and pad in self.pads

    def covered(self, model, bt_row, p):
        self.covered_calls += 1
        return True

    def run(self, model, C, ids, slots, bt_row, p, pad=None):
        self.runs.append((C, p) if pad is None else (C, p, pad))
        self.replays += 1
        return torch.full((4,), float(self.rows))


class ChunkGraphSetTest(unittest.TestCase):

    def _set(self):
        a, b, c = _FakeMember(8192, 16384), _FakeMember(2048, 4096), _FakeMember(4096, 8192)
        return _ChunkGraphSet([a, b, c]), a, b, c

    def test_rows_are_the_captured_sizes_ascending(self):
        cs, *_ = self._set()
        self.assertEqual((2048, 4096, 8192), cs.rows)

    def test_the_key_names_the_size_equal_to_the_chunk(self):
        cs, *_ = self._set()
        self.assertEqual((4096, 8192), cs.bucket_for(4096, 4096))
        self.assertEqual((8192, 16384), cs.bucket_for(4096, 8192))
        self.assertEqual((2048, 4096), cs.bucket_for(2048, 2048))

    def test_a_chunk_of_no_captured_size_stays_eager(self):
        cs, *_ = self._set()
        self.assertIsNone(cs.bucket_for(4096, 2421), "a ragged chunk has no graph")
        self.assertIsNone(cs.bucket_for(4096, 6144))

    def test_run_replays_the_keyed_size_and_replays_sum(self):
        cs, a, b, c = self._set()
        key = cs.bucket_for(4096, 4096)
        out = cs.run(None, key, None, None, None, 4096)
        self.assertEqual(4096.0, float(out[0]))
        self.assertEqual([(8192, 4096)], c.runs)
        self.assertEqual([], a.runs)
        self.assertEqual([], b.runs)
        cs.run(None, cs.bucket_for(8192, 8192), None, None, None, 8192)
        cs.run(None, cs.bucket_for(8192, 8192), None, None, None, 8192)
        self.assertEqual(3, cs.replays)
        self.assertEqual((2, 0, 1), (a.replays, b.replays, c.replays))

    def test_has_and_run_carry_the_convoy_pad(self):
        # Under the EP convoy a member's graphs are keyed (bucket, T_pad); the
        # lockstep caller asks `has(key, T_pad)` and replays with `pad=T_pad`.
        a = _FakeMember(2048, 4096, pads=(2048, 2176))
        b = _FakeMember(4096, 8192, pads=(4352,))
        cs = _ChunkGraphSet([a, b])
        key = cs.bucket_for(2048, 2048)
        self.assertTrue(cs.has(key, 2176))
        self.assertFalse(cs.has(key, 4352), "that pad belongs to the other size")
        self.assertFalse(cs.has(key), "no pad-free graph under the convoy")
        self.assertFalse(cs.has((1024, 4096), 2176), "no 1,024-row size was captured")
        cs.run(None, key, None, None, None, 2048, pad=2176)
        self.assertEqual([(4096, 2048, 2176)], a.runs)
        self.assertEqual([], b.runs)

    def test_off_ep_has_answers_without_a_pad(self):
        cs, a, *_ = self._set()
        self.assertTrue(cs.has(cs.bucket_for(8192, 8192)))
        self.assertFalse(cs.has(cs.bucket_for(8192, 8192), 2176))

    def test_covered_asks_one_member(self):
        cs, a, b, c = self._set()
        self.assertTrue(cs.covered(None, None, 4096))
        self.assertEqual(1, a.covered_calls + b.covered_calls + c.covered_calls)

    def test_an_empty_set_is_refused(self):
        with self.assertRaises(ValueError):
            _ChunkGraphSet([])

    def test_one_size_picks_what_that_size_alone_picks(self):
        # V4-Flash serving shape: 2,048-row chunks, 128-token blocks, window 128.
        cg = _ChunkGraphs(2048, [4096, 8192], 256, torch.int32, 128, window=128)
        cs = _ChunkGraphSet([cg])
        for any_start in (False, True):
            cg.any_start = any_start
            for p in (0, 64, 128, 192, 1301, 2048, 2049, 2176, 6144, 8192):
                for s in (1592, 2047, 2048, 2049, 4096):
                    want = cg.bucket_for(p, s)
                    got = cs.bucket_for(p, s)
                    if want is None:
                        self.assertIsNone(got, (p, s, any_start))
                    else:
                        self.assertEqual((2048, want), got, (p, s, any_start))

    def test_several_sizes_replay_only_exact_lengths(self):
        sizes = (2048, 4096, 8192)
        cs = _ChunkGraphSet([_ChunkGraphs(r, _CTX, 512, torch.int32, 128, window=128)
                             for r in sizes])
        self.assertEqual((4096, 8192), cs.bucket_for(4096, 4096))
        self.assertEqual((8192, 16384), cs.bucket_for(8192, 8192))
        self.assertEqual((2048, 4096), cs.bucket_for(128, 2048))
        self.assertEqual((4096, 8192), cs.bucket_for(128, 4096))
        self.assertIsNone(cs.bucket_for(4096, 3072), "no size is 3,072 rows")
        self.assertIsNone(cs.bucket_for(65536, 2048), "ends past the largest bucket")


class CaptureChunkGraphSetTest(unittest.TestCase):
    """`capture_chunk_graph_set` with the captures replaced: the loop's order, its
    failure handling and its result. Under the convoy `_ChunkGraphs.capture_all`
    (size-major, an out-of-memory propagates); off it one (size, bucket) at a time,
    `_ChunkFamily.capture_at_load` (the planner's load-time captures)."""

    def _capture(self, fail, rows=(2048, 8192, 4096), cols=512, pads_for=None):
        order, members = [], []

        def capture_all(cg, model):
            order.append(cg.rows)
            members.append(cg)
            cg._graphs[max(cg.buckets)] = object()      # a capture that got that far
            cg._buf[max(cg.buckets)] = {}
            cg._pool = object()
            err = fail.get(cg.rows)
            if err is not None:
                raise err

        def capture_at_load(f, slot, rows_, warm, priced):
            order.append(rows_)
            m = f.cs._by_rows[rows_]
            if m not in members:
                members.append(m)
            err = fail.get(rows_)
            if err is not None:
                raise err
            m._graphs[f.C] = object()
            m._buf[f.C] = {}
            return (1.0, 0.5, 0, 0.0, 0.0)

        with mock.patch.object(_ChunkGraphs, "capture_all", capture_all), \
                mock.patch.object(_ChunkGraphs, "prepare", lambda cg, model: None), \
                mock.patch.object(R._ChunkFamily, "capture_at_load", capture_at_load), \
                mock.patch.object(R.torch.cuda, "empty_cache") as empty:
            cs = capture_chunk_graph_set(types.SimpleNamespace(), rows, _CTX, cols, torch.int32, 128,
                                         window=128, pads_for=pads_for)
        return cs, order, members, empty

    @staticmethod
    def _by_bucket(order):
        """The off-convoy order as runs of descending sizes, one run per bucket."""
        runs = [[order[0]]] if order else []
        for r in order[1:]:
            (runs[-1].append(r) if r < runs[-1][-1] else runs.append([r]))
        return runs

    @staticmethod
    def _grid(*grid):
        """A `pads_for` over a fixed EP pad grid: a size keeps the values that hold it."""
        return lambda r: tuple(t for t in grid if t >= r)

    def test_off_ep_every_size_has_the_pad_free_key_only(self):
        _, _, members, _ = self._capture({})
        self.assertEqual({(None,)}, {m.pads for m in members})

    def test_under_the_convoy_each_size_keeps_the_pads_that_hold_it(self):
        _, order, members, _ = self._capture({}, pads_for=self._grid(2048, 2176, 4352, 8320))
        self.assertEqual([8192, 4096, 2048], order)
        self.assertEqual({8192: (8320,), 4096: (4352, 8320), 2048: (2048, 2176, 4352, 8320)},
                         {m.rows: m.pads for m in members})

    def test_under_the_convoy_a_size_no_pad_holds_is_skipped(self):
        with self.assertLogs(_LOG, level="WARNING") as logs:
            cs, order, _, _ = self._capture({}, pads_for=self._grid(2048, 2176))
        self.assertEqual([2048], order, "8,192 and 4,096 rows fit no pad: never captured")
        self.assertEqual((2048,), cs.rows)
        self.assertTrue(any("8192-row" in m and "pad" in m for m in logs.output), logs.output)

    def test_under_the_convoy_an_empty_grid_captures_nothing(self):
        cs, order, _, _ = self._capture({}, pads_for=self._grid())
        self.assertEqual([], order)
        self.assertIsNone(cs)

    def test_under_the_convoy_out_of_memory_propagates(self):
        # Every rank must capture the same keys in the same order; a rank that
        # dropped a size alone would leave its peers waiting in the exchange.
        oom = torch.cuda.OutOfMemoryError("CUDA out of memory")
        with self.assertRaises(torch.cuda.OutOfMemoryError):
            self._capture({8192: oom}, pads_for=self._grid(2176, 4352, 8320))

    def test_largest_first_and_every_size_kept(self):
        with self.assertLogs(_LOG, level="INFO") as logs:
            cs, order, _, empty = self._capture({})
        runs = self._by_bucket(order)
        self.assertEqual([8192, 4096, 2048], runs[0], "the widest bucket holds every size")
        self.assertTrue(all(r == sorted(r, reverse=True) for r in runs), runs)
        self.assertEqual((2048, 4096, 8192), cs.rows)
        self.assertTrue(any("2048,4096,8192" in m for m in logs.output), logs.output)

    def test_out_of_memory_on_8192_keeps_4096_and_2048(self):
        oom = torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 3.00 GiB")
        with self.assertLogs(_LOG, level="WARNING") as logs:
            cs, order, members, empty = self._capture({8192: oom})
        self.assertEqual([8192, 4096, 2048], self._by_bucket(order)[0],
                         "the smaller sizes still capture")
        self.assertEqual((2048, 4096), cs.rows)
        dropped = members[0]
        self.assertEqual(8192, dropped.rows)
        self.assertEqual({}, dropped._graphs, "no graph of the failed size is kept")
        self.assertEqual([], dropped.buckets, "and none of its buckets is offered")
        self.assertTrue(any("8192" in m and "out of memory" in m for m in logs.output),
                        logs.output)

    def test_a_runtime_error_saying_out_of_memory_is_dropped_too(self):
        err = RuntimeError("CUDA error: out of memory")
        cs, _, _, _ = self._capture({8192: err, 4096: err})
        self.assertEqual((2048,), cs.rows)

    def test_any_other_error_costs_that_size_only(self):
        """Since the planner's load-time captures: a capture-unsafe op in one
        size (the 2026-11-17 B200 failure) no longer takes the family down."""
        with self.assertLogs(_LOG, level="WARNING") as logs:
            cs, _, _, _ = self._capture(
                {8192: RuntimeError("operation not permitted when stream is capturing")})
        self.assertEqual((2048, 4096), cs.rows)
        self.assertTrue(any("operation not permitted" in m for m in logs.output), logs.output)

    def test_no_size_captured_leaves_an_empty_set(self):
        """The set stays attached (the planner may record a size into it later), with
        no size the server publishes as a prefill budget."""
        oom = torch.cuda.OutOfMemoryError("out of memory")
        with self.assertLogs(_LOG, level="WARNING") as logs:
            cs, _, _, _ = self._capture({8192: oom, 4096: oom, 2048: oom})
        self.assertEqual((), cs.rows)
        self.assertTrue(any("NOT captured at any" in m for m in logs.output), logs.output)

    def test_a_size_without_a_bucket_is_skipped(self):
        # 64 columns of 128-token blocks hold 8,192 tokens: no bucket is >= 16,384,
        # the two chunks an 8,192-row graph needs.
        with self.assertLogs(_LOG, level="WARNING") as logs:
            cs, order, _, _ = self._capture({}, cols=64)
        self.assertNotIn(8192, order)
        self.assertEqual([4096, 2048], self._by_bucket(order)[0])
        self.assertEqual((2048, 4096), cs.rows)
        self.assertTrue(any("8192-row" in m for m in logs.output), logs.output)

    def test_one_size_is_a_set_of_one(self):
        cs, order, members, _ = self._capture({}, rows=(2048,))
        self.assertEqual({2048}, set(order))
        self.assertEqual((2048,), cs.rows)
        self.assertEqual((2048, 4096), cs.bucket_for(2048, 2048))
        self.assertEqual(members[0].bucket_for(2048, 2048), cs.bucket_for(2048, 2048)[1])


class RunnerReplaysThroughTheSetTest(unittest.TestCase):
    """The toy V4 runner with a two-size set: the 256-row chunk replays on the
    256-row member, the 128-row member stays idle, and the result equals the
    eager road."""

    def test_the_chunk_replays_on_its_own_size_and_equals_eager(self):
        import test_v4_chunk_graphs_runner as cgr
        import test_v4_chunk_prefill_road as road
        torch.manual_seed(5)
        tokens = torch.randint(0, road.VOCAB, (cgr.N,)).tolist()

        def run(graphs: bool):
            m = road._model()
            cgr._forward(m, tokens[:cgr.ROWS], 0)
            members = []
            if graphs:
                for rows in (cgr.ROWS, cgr.ROWS // 2):
                    cg = cgr._EagerChunkGraphs(rows, [cgr.CTX], cgr.COLS, cgr._bt().dtype,
                                               cgr.BS)
                    for C in cg.buckets:
                        cg._capture(m, C, "cpu")
                    members.append(cg)
                m._chunk_graphs = _ChunkGraphSet(members)
            out = cgr._forward(m, tokens[cgr.ROWS:cgr.N], cgr.ROWS)
            return m, out[-1], members

        a, want, _ = run(graphs=False)
        b, got, members = run(graphs=True)
        self.assertEqual(1, b._chunk_graphs.replays)
        self.assertEqual((1, 0), tuple(cg.replays for cg in members),
                         "the 256-row chunk replays on the 256-row member only")
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)
        ea, eb = cgr._arenas(a), cgr._arenas(b)
        for k in ea:
            torch.testing.assert_close(eb[k], ea[k], rtol=1e-4, atol=1e-4, msg=f"arena {k}")


if __name__ == "__main__":
    unittest.main()
