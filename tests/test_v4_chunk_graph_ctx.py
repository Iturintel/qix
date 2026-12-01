"""The chunk-graph context ladder follows the server's context limit
(V4 chunk-graph context follows the context).

Pins:
  * `chunk_graph_ctx` defaults to doubling buckets 4,096 ... 1,048,576 when
    `TND_V4_CHUNK_GRAPH_CTX` is unset or empty; a named list is taken as is;
  * `chunk_ctx_buckets_for` clips the ladder to what the block table and the
    RoPE tables reach and adds the reach itself when the operator named no
    list -- and is the identity on a 32k or 64k server (today's buckets);
  * with the ladder a chunk ending past 65,536 has a bucket; with the old list
    it was refused with reason `past_context_bucket`;
  * `_ChunkGraphs.capture_all` drops ONE bucket on an out-of-memory off the
    convoy, keeps the smaller ones, takes a fresh pool and stream, and reports
    the drop; under the convoy, and on any other error, it raises as before;
  * `capture_chunk_graph_set` hands the fresh pool on to the smaller sizes and
    drops a size whose every bucket was dropped.
"""
from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from tnd.models import deepseek_v4_runner as R  # noqa: E402
from tnd.models.deepseek_v4_runner import (  # noqa: E402
    _CHUNK_CTX_DEFAULT,
    _ChunkGraphs,
    _no_cut_reason,
    capture_chunk_graph_set,
    chunk_ctx_buckets_for,
    chunk_ctx_env_set,
    chunk_graph_ctx,
)

_LOG = "tnd.models.deepseek_v4_runner"
_OLD = (4096, 8192, 16384, 32768, 65536)        # the fixed list before 2026-11-09
BS = 128
M = 1 << 20                                     # V4-Flash's max_position_embeddings


def _env(**kv):
    env = {k: v for k, v in os.environ.items()
           if k not in ("TND_V4_CHUNK_GRAPH_ROWS", "TND_V4_CHUNK_GRAPH_CTX")}
    env.update(kv)
    return mock.patch.dict(os.environ, env, clear=True)


class LadderTest(unittest.TestCase):

    def test_default_doubles_from_4096_to_the_models_maximum(self):
        with _env():
            got = chunk_graph_ctx()
        self.assertEqual(_CHUNK_CTX_DEFAULT, got)
        self.assertEqual(4096, got[0])
        self.assertEqual(M, got[-1])
        self.assertEqual(9, len(got))
        self.assertTrue(all(b == a * 2 for a, b in zip(got, got[1:])))
        self.assertEqual(_OLD, got[:5], "the old list is the ladder's first five rungs")

    def test_a_named_list_is_taken_as_is(self):
        with _env(TND_V4_CHUNK_GRAPH_CTX="16384,8192"):
            self.assertEqual((8192, 16384), chunk_graph_ctx())
            self.assertTrue(chunk_ctx_env_set())

    def test_an_empty_or_blank_env_is_the_default(self):
        for raw in ("", "  "):
            with _env(TND_V4_CHUNK_GRAPH_CTX=raw):
                self.assertEqual(_CHUNK_CTX_DEFAULT, chunk_graph_ctx())
                self.assertFalse(chunk_ctx_env_set())
        with _env():
            self.assertFalse(chunk_ctx_env_set())


class ClipTest(unittest.TestCase):
    """`chunk_ctx_buckets_for(cols, block_size, rope_len, rows)` with the default ladder."""

    def _clip(self, cols, rope=M, rows=128, **kw):
        return chunk_ctx_buckets_for(cols, BS, rope, rows, buckets=_CHUNK_CTX_DEFAULT,
                                     env_set=kw.pop("env_set", False), **kw)

    def test_a_32k_block_table_gives_todays_buckets(self):
        # 256 columns of 128: the B200 census run's table (2026-11-08)
        self.assertEqual((4096, 8192, 16384, 32768), self._clip(256))

    def test_a_64k_block_table_gives_the_old_list(self):
        self.assertEqual(_OLD, self._clip(512))

    def test_a_200k_server_gets_the_rungs_it_reaches_and_the_reach(self):
        # 1,563 columns hold 200,064 tokens: 131,072 is the last rung under it
        self.assertEqual((4096, 8192, 16384, 32768, 65536, 131072, 200064), self._clip(1563))

    def test_a_1m_server_gets_the_whole_ladder_and_nothing_more(self):
        self.assertEqual(_CHUNK_CTX_DEFAULT, self._clip(M // BS))

    def test_the_rope_tables_clip_the_reach(self):
        self.assertEqual(_OLD, self._clip(M // BS, rope=65536),
                         "65,536 is a rung: nothing added")
        self.assertEqual(_OLD + (69888,), self._clip(M // BS, rope=70000),
                         "70,000 rounded down to a block is the reach")

    def test_a_named_list_gets_no_reach_bucket(self):
        got = chunk_ctx_buckets_for(1563, BS, M, 128, buckets=(4096, 8192, 1 << 30), env_set=True)
        self.assertEqual((4096, 8192), got, "clipped to the reach, nothing appended")

    def test_a_named_list_keeps_the_first_rung_at_or_above_the_rope_tables(self):
        # a chunk may END anywhere inside the tables; 16,384 serves ends in (8,192, 10,000]
        got = chunk_ctx_buckets_for(1563, BS, 10000, 128, buckets=_OLD, env_set=True)
        self.assertEqual((4096, 8192, 16384), got)
        got = chunk_ctx_buckets_for(1563, BS, 8192, 128, buckets=_OLD, env_set=True)
        self.assertEqual((4096, 8192), got, "8,192 is at the tables' length: the last kept")

    def test_the_two_chunk_floor_applies_to_the_reach_too(self):
        self.assertEqual((), self._clip(96, rows=8192), "12,288 tokens hold no two 8,192-row chunks")
        self.assertEqual((16384, 20480), self._clip(160, rows=8192))

    def test_degenerate_inputs(self):
        self.assertEqual((), self._clip(0))
        self.assertEqual((), chunk_ctx_buckets_for(256, 0, M, 128, buckets=_CHUNK_CTX_DEFAULT))
        self.assertEqual((4096, 8192, 16384, 32768), self._clip(256, rope=None),
                         "no RoPE length: the block table alone bounds the reach")
        self.assertEqual((4096, 8192, 16384, 32768), self._clip(256, rope=0))

    def test_reads_the_env_when_not_told(self):
        with _env():
            self.assertEqual((4096, 8192, 16384, 32768), chunk_ctx_buckets_for(256, BS, M, 128))
        with _env(TND_V4_CHUNK_GRAPH_CTX="8192,4096"):
            self.assertEqual((4096, 8192), chunk_ctx_buckets_for(1563, BS, M, 128))


class ReplayPastTheOldLimitTest(unittest.TestCase):
    """`bucket_for` and `_no_cut_reason` with the ladder against the old list, on
    a 1M block table (8,192 columns) and a 200k one."""

    def _cg(self, buckets, cols):
        return _ChunkGraphs(8192, buckets, cols, torch.long, BS, window=128)

    def test_a_chunk_at_100k_context_replays_with_the_ladder(self):
        cols = M // BS
        new = self._cg(chunk_ctx_buckets_for(cols, BS, M, 8192, buckets=_CHUNK_CTX_DEFAULT,
                                             env_set=False), cols)
        old = self._cg(_OLD, cols)
        p = 98304                                  # block-aligned start, 96k of context
        self.assertEqual(131072, new.bucket_for(p, 8192))
        self.assertEqual(M, new.bucket_for(M - 8192, 8192), "the last chunk of a 1M prompt")
        self.assertIsNone(old.bucket_for(p, 8192))
        self.assertEqual("past_context_bucket", _no_cut_reason(old, p, 8192))
        self.assertEqual("no_recording", _no_cut_reason(new, p, 3072),
                         "inside a bucket; only the size is missing")

    def test_the_reach_bucket_serves_the_end_of_a_200k_table(self):
        cols = 1563
        cg = self._cg(chunk_ctx_buckets_for(cols, BS, M, 8192, buckets=_CHUNK_CTX_DEFAULT,
                                            env_set=False), cols)
        self.assertEqual([16384, 32768, 65536, 131072, 200064], cg.buckets)
        p = 1485 * BS                              # 190,080: ends at 198,272
        self.assertEqual(200064, cg.bucket_for(p, 8192))
        self.assertIsNone(cg.bucket_for(1500 * BS, 8192), "192,000 + 8,192 is past the table")
        self.assertEqual("past_context_bucket", _no_cut_reason(cg, 1500 * BS, 8192))


class _Fake(_ChunkGraphs):
    """`_ChunkGraphs` whose capture records nothing: ``fail`` names the buckets
    whose capture raises ``err`` (an out-of-memory unless told otherwise)."""

    def __init__(self, *a, fail=(), err=None, **kw):
        super().__init__(*a, **kw)
        self.fail = set(fail)
        self.err = err
        self.order: list = []

    def _capture(self, model, C, dev, pad=None, warm=0, eager_prices=True):
        self.order.append(C)
        if C in self.fail:
            raise self.err or torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate")
        self._graphs[self.key(C, pad)] = object()
        self._buf[self.key(C, pad)] = {}


def _model(rope=M):
    w = SimpleNamespace(device=torch.device("cpu"))
    stack = SimpleNamespace(lm_head=SimpleNamespace(weight=w),
                            _rope_plain=torch.empty((rope, 0)),
                            _rope_compressed=torch.empty((rope, 0)))
    return SimpleNamespace(stack=stack)


class CaptureAllDropsOneBucketTest(unittest.TestCase):

    def setUp(self):
        p = mock.patch.object(_ChunkGraphs, "any_start_ok", staticmethod(lambda model: False))
        p.start()
        self.addCleanup(p.stop)
        # The fake model lives on the CPU. With a GPU visible, `capture_all` would
        # take a fresh CUDA pool and stream for that CPU device after a drop and
        # raise; the mocks hold the same with or without a GPU. The pool test below
        # patches CUDA in itself.
        c = mock.patch.object(R.torch.cuda, "is_available", return_value=False)
        c.start()
        self.addCleanup(c.stop)

    def _cg(self, fail=(), pads=(None,), err=None, buckets=(16384, 32768, 65536), cols=512):
        return _Fake(8192, buckets, cols, torch.long, BS, window=128, pads=pads, fail=fail, err=err)

    def test_the_largest_bucket_out_of_memory_keeps_the_smaller_ones(self):
        cg = self._cg(fail={65536})
        with self.assertLogs(_LOG, level="WARNING") as logs:
            dropped = cg.capture_all(_model())
        self.assertEqual([65536, 32768, 16384], cg.order, "largest first, the rest still captured")
        self.assertEqual([65536], dropped)
        self.assertEqual([16384, 32768], cg.buckets)
        self.assertNotIn(65536, cg._graphs)
        self.assertTrue(cg.has(32768) and cg.has(16384))
        self.assertIsNone(cg.bucket_for(65536 - 8192, 8192), "past the largest kept bucket")
        self.assertTrue(any("65536" in m and "out of memory" in m for m in logs.output), logs.output)

    def test_a_middle_bucket_out_of_memory_keeps_both_neighbours(self):
        cg = self._cg(fail={32768})
        with self.assertLogs(_LOG, level="WARNING"):
            dropped = cg.capture_all(_model())
        self.assertEqual([32768], dropped)
        self.assertEqual([16384, 65536], cg.buckets)
        self.assertEqual(65536, cg.bucket_for(32768 - 8192, 8192), "the next bucket up serves it")

    def test_a_fresh_pool_and_stream_follow_a_drop(self):
        cg = self._cg(fail={65536})
        pool0, stream0 = object(), object()
        cg._pool, cg._stream = pool0, stream0
        pools = iter([object()])
        streams = iter([object()])
        with mock.patch.object(R.torch.cuda, "is_available", return_value=True), \
                mock.patch.object(R.torch.cuda, "graph_pool_handle", side_effect=lambda: next(pools)), \
                mock.patch.object(R.torch.cuda, "Stream", side_effect=lambda device=None: next(streams)), \
                mock.patch.object(R.torch.cuda, "empty_cache"), \
                self.assertLogs(_LOG, level="WARNING"):
            cg.capture_all(_model())
        self.assertIsNot(pool0, cg._pool)
        self.assertIsNot(stream0, cg._stream)

    def test_under_the_convoy_an_out_of_memory_propagates(self):
        cg = self._cg(fail={65536}, pads=(8320,))
        with self.assertRaises(torch.cuda.OutOfMemoryError):
            cg.capture_all(_model())

    def test_any_other_error_propagates(self):
        cg = self._cg(fail={65536}, err=RuntimeError("operation not permitted when stream is capturing"))
        with self.assertRaisesRegex(RuntimeError, "not permitted"):
            cg.capture_all(_model())

    def test_no_drop_returns_an_empty_list(self):
        cg = self._cg()
        with self.assertLogs(_LOG, level="INFO"):
            self.assertEqual([], cg.capture_all(_model()))
        self.assertEqual([16384, 32768, 65536], cg.buckets)

    def test_buckets_past_the_rope_tables_are_not_captured(self):
        cg = self._cg()
        with self.assertLogs(_LOG, level="INFO") as logs:
            dropped = cg.capture_all(_model(rope=32768))
        self.assertEqual([], dropped, "not an out-of-memory drop")
        self.assertEqual([32768, 16384], cg.order)
        self.assertEqual([16384, 32768], cg.buckets)
        self.assertTrue(any("RoPE" in m and "65536" in m for m in logs.output), logs.output)

    def test_the_first_bucket_at_or_above_the_rope_tables_is_kept(self):
        # tables of 20,000 positions: 32,768 serves chunk ends in (16,384, 20,000]
        cg = self._cg()
        with self.assertLogs(_LOG, level="INFO"):
            cg.capture_all(_model(rope=20000))
        self.assertEqual([16384, 32768], cg.buckets)
        self.assertEqual(32768, cg.bucket_for(92 * BS, 8192), "ends at 19,968, inside the tables")
        self.assertIsNone(cg.bucket_for(16384, 8192), "a padded end of 24,576 is past them")

    def test_a_bucket_wider_than_short_rope_tables_still_captures(self):
        # the toy models' case: one 1,024 bucket, tables shorter than it
        cg = _Fake(256, [1024], 8, torch.long, BS, window=8)
        with self.assertLogs(_LOG, level="INFO"):
            cg.capture_all(_model(rope=512))
        self.assertEqual([1024], cg.buckets)
        self.assertEqual(1024, cg.bucket_for(128, 256))

    def test_every_bucket_out_of_memory_leaves_no_graph(self):
        cg = self._cg(fail={16384, 32768, 65536})
        with self.assertLogs(_LOG, level="WARNING"):
            dropped = cg.capture_all(_model())
        self.assertEqual([65536, 32768, 16384], dropped)
        self.assertEqual([], cg.buckets)
        self.assertEqual({}, cg._graphs)


class CaptureSetAfterADropTest(unittest.TestCase):
    """`capture_chunk_graph_set` off the convoy with `_ChunkFamily.capture_at_load`
    replaced: one (size, bucket) per capture (the planner's load-time captures).
    A failed bucket costs that bucket; the sizes after it keep the set's one pool."""

    def _run(self, fail, rows=(8192, 4096, 2048)):
        seen = []

        def capture_at_load(f, slot, r, warm, priced):
            m = f.cs._by_rows[r]
            seen.append((r, f.C, m._pool, m._stream))
            if (r, f.C) in fail or (r, None) in fail:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory")
            m._graphs[f.C] = object()
            return (1.0, 0.5, 0, 0.0, 0.0)

        pools = iter(object() for _ in range(8))
        streams = iter(object() for _ in range(8))
        with mock.patch.object(R._ChunkFamily, "capture_at_load", capture_at_load), \
                mock.patch.object(_ChunkGraphs, "prepare", lambda cg, model: None), \
                mock.patch.object(R, "shared_pool", lambda fam: None), \
                mock.patch.object(R.torch.cuda, "is_available", return_value=True), \
                mock.patch.object(R.torch.cuda, "graph_pool_handle", side_effect=lambda: next(pools)), \
                mock.patch.object(R.torch.cuda, "Stream", side_effect=lambda device=None: next(streams)), \
                mock.patch.object(R.torch.cuda, "memory_reserved", return_value=0), \
                mock.patch.object(R.torch.cuda, "empty_cache"):
            cs = capture_chunk_graph_set(_model(), rows, _OLD, 512, torch.long, BS, window=128)
        return cs, seen

    def test_a_failed_bucket_keeps_one_pair_for_every_size(self):
        with self.assertLogs(_LOG, level="WARNING"):
            cs, seen = self._run({(8192, 65536)})
        self.assertEqual((2048, 4096, 8192), cs.rows)
        self.assertEqual(1, len({(p, st) for _, _, p, st in seen}), "one pool and stream")
        self.assertNotIn(65536, cs._by_rows[8192].buckets, "the failed bucket is not offered")
        self.assertIn(65536, cs._by_rows[4096].buckets, "the other sizes keep it")

    def test_a_size_with_every_bucket_failed_is_not_in_rows(self):
        with self.assertLogs(_LOG, level="WARNING") as logs:
            cs, _ = self._run({(8192, None)})
        self.assertEqual((2048, 4096), cs.rows, "8,192 rows has no graph: not a budget candidate")
        self.assertTrue(any("capture failed 8192" in m for m in logs.output), logs.output)


if __name__ == "__main__":
    unittest.main()
