"""Which CUDA-graph family captures into which memory pool (`tnd.graph_pool`).

Step 1c of the V4 KV pool size work: the
graph families that never replay at the same time share one pool, so their capture
peaks overlap instead of adding. These tests run on the CPU. They hold:

* the assignment: on unless ``TND_GRAPH_POOL_SHARE=0``; with it on, decode, select,
  prefill and chunk in one pool; one pool
  per side when the overlap split enqueues the prefill half first
  (``TND_OVERLAP_DECODE_FIRST=0``); every family on its own pool with
  sharing off or under EP/TP with peers; the P-bound selecting family
  and the verify family always on their own;
* the handle life cycle: one handle per group until `reset` (the probe's graphs were
  released) or `renew` (a failed capture), never reused;
* the wiring: `CUDAGraphRunner`, `_SelectGraphs`, `capture_chunk_graph_set` and
  `_PrefillGraphs` take the registry's (pool, stream); the chunk sizes capture largest
  first; an out-of-memory size costs that size and the rest keep the shared pool
  (the planner's load-time captures).

The GPU checks (greedy output with sharing on and off, reserved memory after the
captures) are in tests/test_graph_pool_share_gpu.py.
"""
from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from tnd import graph_pool as gp  # noqa: E402

_ENV_KEYS = ("TND_GRAPH_POOL_SHARE", "TND_OVERLAP_MODE", "TND_OVERLAP_DECODE_FIRST",
             "TND_EP_WORLD_SIZE", "TND_TP_WORLD_SIZE", "WORLD_SIZE")


class _EnvCase(unittest.TestCase):
    """Each test starts from the defaults and a registry that makes fake handles."""

    def setUp(self):
        self._saved = {k: os.environ.get(k) for k in _ENV_KEYS}
        for k in _ENV_KEYS:
            os.environ.pop(k, None)
        os.environ["TND_GRAPH_POOL_SHARE"] = "1"            # explicit; the default test is below
        self._count = 0

        def handle():
            self._count += 1
            return (0, self._count)

        self.reg = gp._Registry()
        self.reg._make_handle = handle
        self.reg._make_stream = lambda group: f"stream:{group}"
        self._patch = mock.patch.object(gp, "REGISTRY", self.reg)
        self._patch.start()
        # the stub streams a family's own-pool fallback makes (`gp.stable_stream`) stay here
        self._stable = mock.patch.dict(gp._STABLE, clear=True)
        self._stable.start()

    def tearDown(self):
        self._stable.stop()
        self._patch.stop()
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class AssignmentTest(_EnvCase):

    def test_sharing_is_on_unless_switched_off(self):
        os.environ.pop("TND_GRAPH_POOL_SHARE")
        self.assertTrue(gp.share_enabled())
        self.assertTrue(all(gp.group_of(f) == "all" for f in gp.SHARED_FAMILIES))
        os.environ["TND_GRAPH_POOL_SHARE"] = "0"
        self.assertFalse(gp.share_enabled())
        self.assertTrue(all(gp.group_of(f) is None for f in gp.SHARED_FAMILIES))
        self.assertIsNone(gp.shared_pool("decode"))

    def test_by_default_the_four_families_share_one_group(self):
        self.assertEqual({f: gp.group_of(f) for f in gp.SHARED_FAMILIES},
                         {"decode": "all", "select": "all", "prefill": "all", "chunk": "all"})

    def test_lazy_and_side_stream_families_keep_their_own_pool(self):
        for f in ("select_p", "verify", "dense_prefill", "bert", "anything"):
            self.assertIsNone(gp.group_of(f), f)

    def test_the_switch_gives_every_family_its_own_pool(self):
        for v in ("0", "false", "off", "no"):
            os.environ["TND_GRAPH_POOL_SHARE"] = v
            self.assertFalse(gp.share_enabled())
            self.assertTrue(all(gp.group_of(f) is None for f in gp.SHARED_FAMILIES), v)
        os.environ["TND_GRAPH_POOL_SHARE"] = "1"
        self.assertEqual(gp.group_of("chunk"), "all")

    def test_prefill_half_enqueued_first_splits_the_sides(self):
        os.environ["TND_OVERLAP_DECODE_FIRST"] = "0"
        self.assertTrue(gp.sides_can_overlap())
        self.assertEqual({f: gp.group_of(f) for f in gp.SHARED_FAMILIES},
                         {"decode": "decode", "select": "decode",
                          "prefill": "prefill", "chunk": "prefill"})

    def test_no_overlap_split_means_one_group_whatever_the_order(self):
        os.environ["TND_OVERLAP_MODE"] = "0"
        os.environ["TND_OVERLAP_DECODE_FIRST"] = "0"
        self.assertFalse(gp.sides_can_overlap())
        self.assertEqual(gp.group_of("prefill"), "all")

    def test_peers_turn_sharing_off(self):
        os.environ["TND_EP_WORLD_SIZE"] = "8"
        self.assertIsNone(gp.group_of("decode"))
        os.environ["TND_EP_WORLD_SIZE"] = "1"
        self.assertEqual(gp.group_of("decode"), "all")
        os.environ["TND_TP_WORLD_SIZE"] = "2"
        self.assertIsNone(gp.group_of("select"))


class LifeCycleTest(_EnvCase):

    def test_one_handle_and_one_stream_for_the_group(self):
        a = gp.shared_pool("decode")
        b = gp.shared_pool("prefill")
        c = gp.shared_pool("chunk")
        self.assertEqual(a, b)
        self.assertEqual(b, c)
        self.assertEqual(a[1], "stream:all")
        self.assertEqual(self.reg.families(), {"all": ["decode", "prefill", "chunk"]})
        self.assertIsNone(gp.shared_pool("verify"))

    def test_split_sides_get_two_handles_and_two_streams(self):
        os.environ["TND_OVERLAP_DECODE_FIRST"] = "0"
        d, s = gp.shared_pool("decode"), gp.shared_pool("select")
        p, c = gp.shared_pool("prefill"), gp.shared_pool("chunk")
        self.assertEqual(d, s)
        self.assertEqual(p, c)
        self.assertNotEqual(d[0], p[0])
        self.assertEqual((d[1], p[1]), ("stream:decode", "stream:prefill"))

    def test_reset_makes_a_fresh_handle(self):
        a = gp.shared_pool("decode")
        gp.reset_shared_pools()
        b = gp.shared_pool("decode")
        self.assertNotEqual(a[0], b[0])

    def test_renew_keeps_the_stream_and_moves_every_later_family(self):
        a = gp.shared_pool("chunk")
        r = gp.renew_shared_pool("chunk")
        self.assertNotEqual(a[0], r[0])
        self.assertEqual(a[1], r[1])
        self.assertEqual(gp.shared_pool("select"), r)

    def test_renew_without_sharing_is_none(self):
        os.environ["TND_GRAPH_POOL_SHARE"] = "0"
        self.assertIsNone(gp.renew_shared_pool("chunk"))
        self.assertIsNone(gp.shared_pool("chunk"))

    def test_summary_names_the_families(self):
        gp.shared_pool("decode")
        gp.shared_pool("select")
        self.assertIn("all: decode, select", gp.summary())
        os.environ["TND_GRAPH_POOL_SHARE"] = "0"
        self.assertIn("one per family", gp.summary())


class _Stream:
    def wait_stream(self, other):
        pass


class WiringTest(_EnvCase):
    """The capture sites read the registry; no GPU, the CUDA calls are stubbed."""

    def test_select_graphs_take_the_shared_pool_and_the_p_family_does_not(self):
        from tnd.models.deepseek_v4_runner import _SelectGraphs
        self.reg._make_stream = lambda group: _Stream()
        calls = []
        model = mock.Mock()
        model._decode_paged = lambda *a, **k: calls.append(1)
        buf = {"ids": None, "pos": None, "sl": None, "bt": None, "slots": None}
        with mock.patch.object(torch.cuda, "Stream", return_value=_Stream()), \
                mock.patch.object(torch.cuda, "current_stream", return_value=_Stream()), \
                mock.patch.object(torch.cuda, "stream"), \
                mock.patch.object(torch.cuda, "synchronize"), \
                mock.patch.object(torch.cuda, "graph_pool_handle", return_value=("own", 1)):
            g = _SelectGraphs([1, 2])
            g._warm(model, buf, 64)
            self.assertEqual((g._pool, g._stream), self.reg.get("select"))
            p = _SelectGraphs([1], family="select_p")
            p._warm(model, buf, 64)
            self.assertEqual(p._pool, ("own", 1))
            os.environ["TND_GRAPH_POOL_SHARE"] = "0"
            off = _SelectGraphs([1])
            off._warm(model, buf, 64)
            self.assertEqual(off._pool, ("own", 1))
        self.assertEqual(len(calls), 6)                 # two warm-ups each

    def test_unbind_keeps_the_p_family_apart(self):
        from tnd.models.deepseek_v4_runner import V4ForCausalLM, _SelectGraphs
        m = mock.Mock(spec=[])
        m._select_graphs = _SelectGraphs([1, 2])
        m._select_graphs_p = _SelectGraphs([1], family="select_p")
        m._verify_graphs = None
        V4ForCausalLM.unbind_kv_cache(m)
        self.assertEqual(m._select_graphs.family, "select")
        self.assertEqual(m._select_graphs_p.family, "select_p")

    def _chunk_set(self, R, rows_list, fail=()):
        """`capture_chunk_graph_set` off the convoy with the CUDA work stubbed:
        `_ChunkFamily.capture_at_load` records (rows, bucket, pool) and puts a graph
        in the member, or raises an out-of-memory for a (rows, bucket) in ``fail``."""
        seen = []

        def capture_at_load(f, slot, rows, warm, priced):
            m = f.cs._by_rows[rows]
            seen.append((rows, f.C, m._pool, m._stream))
            if (rows, f.C) in fail:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory")
            m._graphs[f.C] = object()
            return (1.0, 0.5, 0, 0.0, 0.0)

        model = mock.Mock()
        with mock.patch.object(torch.cuda, "is_available", return_value=True), \
                mock.patch.object(torch.cuda, "memory_reserved", return_value=0), \
                mock.patch.object(torch.cuda, "empty_cache"), \
                mock.patch.object(R._ChunkGraphs, "prepare", lambda cg, model: None), \
                mock.patch.object(R._ChunkFamily, "capture_at_load", capture_at_load):
            cs = R.capture_chunk_graph_set(model, rows_list, [16384], cols=256,
                                           bt_dtype=torch.int32, block_size=128)
        return cs, seen

    def test_chunk_sizes_capture_largest_first_into_the_shared_pool(self):
        from tnd.models import deepseek_v4_runner as R
        cs, seen = self._chunk_set(R, [1024, 4096, 2048])
        shared = self.reg.get("chunk")
        self.assertEqual(seen, [(4096, 16384, *shared), (2048, 16384, *shared),
                                (1024, 16384, *shared)])
        self.assertEqual(cs._shared, shared)
        self.assertEqual(cs.rows, (1024, 2048, 4096))

    def test_an_oom_size_costs_that_size_and_keeps_the_shared_pool(self):
        """Since the planner's load-time captures: `graph_pool.capture` ends the
        allocator's recording on a failure, so the sizes after an out-of-memory keep
        capturing into the SAME shared pool (a renewal split it in two)."""
        from tnd.models import deepseek_v4_runner as R
        first = self.reg.get("chunk")
        cs, seen = self._chunk_set(R, [4096, 2048], fail={(4096, 16384)})
        self.assertEqual([(r, p) for r, _, p, _ in seen], [(4096, first[0]), (2048, first[0])])
        self.assertEqual(self.reg.get("select")[0], first[0], "later families share it too")
        self.assertEqual(cs.rows, (2048,))
        self.assertEqual(cs._by_rows[4096].buckets, [], "the failed bucket is not offered")

    def test_the_convoy_chunk_path_keeps_a_pool_per_size(self):
        from tnd.models import deepseek_v4_runner as R
        order = []
        model = mock.Mock()
        with mock.patch.object(torch.cuda, "is_available", return_value=True), \
                mock.patch.object(R._ChunkGraphs, "capture_all",
                                  lambda cg, m: order.append(cg._pool)):
            R.capture_chunk_graph_set(model, [2048], [16384], cols=256, bt_dtype=torch.int32,
                                      block_size=128, pads_for=lambda r: (2048,))
        self.assertEqual(order, [None])
        self.assertEqual(self.reg.families(), {})

    def test_the_decode_runner_takes_the_shared_handle(self):
        # CUDAGraphRunner.__init__ needs the C++ buffers; read the one line that picks
        # the pool instead of building the runner.
        import inspect
        from tnd import cuda_graph
        src = inspect.getsource(cuda_graph.CUDAGraphRunner.__init__)
        self.assertIn('shared_pool("decode")', src)


if __name__ == "__main__":
    unittest.main()
