"""DeepSeek-V4.1 decode CUDA graphs (``tnd.models.deepseek_v41_graphs``) on the CPU.

Part of running V4.1 on V4's kernels, step D.

The CUDA steps of the bank (`can_replay`, `_warm`, `_record`, `_replay`) are
replaced by eager runs over the same static buffers (`_CpuBank`), as V4's
``tests/test_v4_select_graphs_ep.py`` does. What is pinned:

1. The key list is pure arithmetic over static values (the same on every EP
   rank) and stops at the first context bucket a block table can reach.
2. A replay equals the eager step at the same context bucket, bit for bit,
   with the bank's dummy tail rows present.
3. The step at a context bucket decodes the same tokens as the step at the
   exact ``max_seq_len`` (the width only pads the indexer; it does not change
   what is selected).
4. The captured region reads nothing back from the GPU.
5. ``forward`` routes: replay when the step fits a captured key; eager with the
   reason otherwise (context past the largest bucket; under EP, a batch that is
   not a bucket). The runner's own capture shape (``max_seq_len=0``, every
   slot -1) runs without a host read.
6. The serve model's contract: ``supports_cuda_graph`` and its conditions,
   ``graph_ctx_limit``, ``cuda_graph_ok``, ``capture_select_graphs`` (refuses
   before a forward has run; captures every key after one), and
   ``unbind_kv_cache`` drops the bank.

    python3 -m pytest tests/test_deepseek_v41_decode_graphs.py -v
"""
from __future__ import annotations

import contextlib
import os
import sys
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

BS = 16
LENS = (40, 23, 33)
TABLES = ([5, 9, 2, 7, 11, 13], [1, 3, 14, 4, 6, 8], [10, 12, 15, 16, 17, 18])
CTX = "64,128,256"            # the tiny model: block tables of 6 x 16 = 96 tokens
BUCKETS = (1, 2, 4, 8)


def _env(**kw):
    base = {"TND_V41_DECODE_ROAD": "fast", "TND_V41_GRAPH_CTX": CTX, "TND_V41_DECODE_GRAPHS": "1"}
    base.update(kw)
    return mock.patch.dict(os.environ, base)


def _slots(bt_row, positions):
    return torch.tensor([int(bt_row[p // BS]) * BS + p % BS for p in positions])


if torch is not None:
    from tnd.models.deepseek_v41_graphs import V41DecodeGraphs

    class _CpuBank(V41DecodeGraphs):
        """The bank with its CUDA steps run eagerly on the same static buffers."""

        @staticmethod
        def can_replay(ids):
            return True

        def _warm(self, buf, ctx):
            self._run_static(buf, ctx)

        def _record(self, key, buf, ctx):
            buf["out"] = self._run_static(buf, ctx)
            self._graphs[key] = ("recorded", ctx)

        def _replay(self, key):
            buf = self._buf[key]
            buf["out"] = self._run_static(buf, self._graphs[key][1])


@unittest.skipIf(torch is None, "torch not installed")
class Base(unittest.TestCase):
    def setUp(self):
        from test_deepseek_v41_model import _pair
        _, self.args, _, self.eager = _pair()
        g = torch.Generator().manual_seed(11)
        self.prompts = [torch.randint(0, self.args.vocab_size, (n,), generator=g) for n in LENS]
        self.bt = torch.tensor(TABLES, dtype=torch.int32)
        self._env = _env()
        self._env.start()

    def tearDown(self):
        self._env.stop()

    def _runner(self):
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        return V41PagedRunner(self.eager, num_blocks=24, block_size=BS)

    def _prefill(self, r):
        for i, x in enumerate(self.prompts):
            n = x.numel()
            r(x, torch.arange(n), slot_mapping=_slots(self.bt[i], range(n)),
              block_table=self.bt[i:i + 1], query_start_loc=torch.tensor([0, n]))

    def _decode_inputs(self):
        toks = torch.tensor([3, 7, 11])
        pos = torch.tensor(LENS)
        sm = torch.stack([_slots(self.bt[i], [int(pos[i])])[0] for i in range(3)])
        return toks, pos, sm

    def _bank(self, r):
        from tnd.models.deepseek_v41_graphs import ctx_buckets
        g = _CpuBank(r, BUCKETS, ctx_buckets())
        g.capture_all(g.keys(self.bt.shape[1], BS), self.bt[:1])
        return g


class Keys(Base):
    def test_key_list_is_static_and_stops_at_the_reachable_context(self):
        r = self._runner()
        g = _CpuBank(r, BUCKETS, (64, 128, 256))
        keys = g.keys(cols=6, block_size=16)          # 96 tokens reachable: 64, then 128 >= 96
        self.assertEqual(keys, [(Bb, c) for Bb in (8, 4, 2, 1) for c in (128, 64)])
        self.assertEqual(g.keys(cols=20, block_size=16), [(Bb, c) for Bb in (8, 4, 2, 1)
                                                            for c in (256, 128, 64)])

    def test_select(self):
        r = self._runner()
        g = self._bank(r)
        bt = self.bt
        self.assertEqual(g.select(3, 41, bt, ep=False)[0], (4, 64, 6, torch.int32))
        self.assertEqual(g.select(3, 65, bt, ep=False)[0], (4, 128, 6, torch.int32))
        # 256 is a bucket but a 96-token block table never reaches it: not captured
        self.assertEqual(g.select(3, 129, bt, ep=False), (None, "key not captured"))
        self.assertEqual(g.select(3, 257, bt, ep=False), (None, "context past the largest bucket"))
        self.assertEqual(g.select(3, 41, bt, ep=True), (None, "EP: batch is not a graph bucket"))
        self.assertEqual(g.select(4, 41, bt, ep=True)[0], (4, 64, 6, torch.int32))
        self.assertEqual(g.select(9, 41, bt, ep=False), (None, "batch past the largest bucket"))
        self.assertEqual(g.select(3, 0, bt, ep=False), (None, "no max_seq_len"))

    def test_env(self):
        from tnd.models import deepseek_v41_graphs as G
        with _env(TND_V41_GRAPH_CTX="128,64"):
            self.assertEqual(G.ctx_buckets(), (64, 128))
        with _env(TND_V41_GRAPH_CTX="63"), self.assertRaises(ValueError):
            G.ctx_buckets()
        with _env(TND_V41_DECODE_GRAPHS="0"):
            self.assertFalse(G.graphs_on())
        with _env(TND_V41_DECODE_GRAPHS="yes"), self.assertRaises(ValueError):
            G.graphs_on()


class Replay(Base):
    def test_replay_equals_the_eager_step_at_the_same_bucket(self):
        toks, pos, sm = self._decode_inputs()
        with torch.inference_mode():
            r = self._runner(); self._prefill(r)
            want = r._decode_at(toks, pos, sm.long(), self.bt, 64)
            r2 = self._runner(); self._prefill(r2)
            g = self._bank(r2)
            got = g.run(g.select(3, 41, self.bt, ep=False)[0], 3, toks, pos, sm.long(), self.bt)
        self.assertTrue(torch.equal(want, got), (want - got).abs().max())
        self.assertEqual(g.replays, 1)

    def test_bucket_width_decodes_the_same_tokens_as_the_exact_width(self):
        """The default tiny model (top-4 of 4 candidate positions) ties on every
        query, and a bucket width breaks a tie among -inf entries differently from
        the exact width; the real model (top-512 of 16,384) ties only on equal bf16
        scores. This test's model has top-2 of 8, as the real one is shaped."""
        from test_deepseek_v41_model import _pair
        _, _, _, self.eager = _pair(index_topk=2, candidate_topk_blocks=4)
        toks, pos, sm = self._decode_inputs()
        with torch.inference_mode():
            r = self._runner(); self._prefill(r)
            exact = r._decode_at(toks, pos, sm.long(), self.bt, 41)
            r2 = self._runner(); self._prefill(r2)
            wide = r2._decode_at(toks, pos, sm.long(), self.bt, 128)
        self.assertTrue(torch.equal(exact.argmax(-1), wide.argmax(-1)))
        torch.testing.assert_close(exact, wide, atol=1e-3, rtol=1e-3)

    def test_the_captured_region_reads_nothing_back(self):
        from test_deepseek_v41_decode_road import _no_host_reads
        toks, pos, sm = self._decode_inputs()
        with torch.inference_mode():
            r = self._runner(); self._prefill(r)
            g = _CpuBank(r, BUCKETS, (64, 128))
            buf = g._alloc(4, self.bt.shape[1], self.bt.dtype, self.bt.device)
            buf["ids"][:3].copy_(toks); buf["pos"][:3].copy_(pos); buf["sl"][:3].copy_(sm)
            buf["bt"][:3].copy_(self.bt)
            with _no_host_reads(self.eager):
                out = g._run_static(buf, 64)
        self.assertEqual(tuple(out.shape), (4, self.args.vocab_size))
        self.assertTrue(torch.isfinite(out[:3]).all())


class Routing(Base):
    def test_forward_replays_when_the_step_fits(self):
        """Routing: a step at context 41 replays the (4, 64) key and returns what the
        eager step at that bucket returns. (Against the exact width 41 the logits
        differ where an index-score tie breaks differently: x86 bf16, 2026-10-25.)"""
        toks, pos, sm = self._decode_inputs()
        with torch.inference_mode():
            r = self._runner(); self._prefill(r)
            want = r._decode_at(toks, pos, sm.long(), self.bt, 64)
            exact = r._decode_at(toks, pos, sm.long(), self.bt, 41)
            r2 = self._runner(); self._prefill(r2)
            r2.graphs = self._bank(r2)
            got = r2(toks, pos, slot_mapping=sm, block_table=self.bt, num_decodes=3,
                     num_prefills=0, max_seq_len=41)
            self.assertEqual(r2.graph_replays, 1)
            self.assertTrue(torch.equal(got, want), (got - want).abs().max())
            self.assertTrue(torch.equal(got.argmax(-1), exact.argmax(-1)))
            # past the largest bucket: eager, with the reason
            r2(toks, pos + 1, slot_mapping=sm, block_table=self.bt, num_decodes=3,
               num_prefills=0, max_seq_len=300)
            self.assertEqual(r2.graph_replays, 1)
            self.assertEqual(r2._graph_eager, {"context past the largest bucket": 1})

    def test_under_ep_only_a_bucket_sized_batch_replays(self):
        toks, pos, sm = self._decode_inputs()
        plan = types.SimpleNamespace(tokens=3, multi_rows=0, has_single=True, has_prefill=False,
                                     pad_rows=frozenset())
        with torch.inference_mode():
            r = self._runner(); self._prefill(r)
            r.graphs = self._bank(r)
            r.set_ep_lockstep(plan)
            self.assertTrue(r._decode_only_convoy())
            r(toks, pos, slot_mapping=sm, block_table=self.bt, num_decodes=3, num_prefills=0,
              max_seq_len=41)
            self.assertEqual(r.graph_replays, 0)
            self.assertEqual(r._graph_eager, {"EP: batch is not a graph bucket": 1})
            # a prefilling convoy is not the decode step at all
            r.set_ep_lockstep(plan._replace(has_prefill=True) if hasattr(plan, "_replace")
                              else types.SimpleNamespace(**{**vars(plan), "has_prefill": True}))
            self.assertFalse(r._decode_only_convoy())

    def test_the_runners_capture_shape_runs_without_host_reads(self):
        """What `CUDAGraphRunner._capture` sends: ids 1, positions 0, slots -1, block
        table 0, max_seq_len 0 -- every row a dummy."""
        from test_deepseek_v41_decode_road import _no_host_reads
        B = 4
        with torch.inference_mode():
            r = self._runner(); self._prefill(r)
            kw = dict(slot_mapping=torch.full((B,), -1), block_table=torch.zeros(B, 6, dtype=torch.int32),
                      num_decodes=B, num_prefills=0, max_seq_len=0)
            with _no_host_reads(self.eager):
                out = r(torch.ones(B, dtype=torch.long), torch.zeros(B, dtype=torch.long), **kw)
            same = r._decode_at(torch.ones(B, dtype=torch.long), torch.zeros(B, dtype=torch.long),
                                torch.full((B,), -1), torch.zeros(B, 6, dtype=torch.int32), 64)
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(torch.equal(out, same))


@unittest.skipIf(torch is None, "torch not installed")
class ServeContract(unittest.TestCase):
    def setUp(self):
        from test_deepseek_v41_model import _pair
        from tnd.models.deepseek_v41_serve import V41ServeModel
        _, self.args, _, self.eager = _pair()
        self.model = V41ServeModel(self.eager)
        self._env = _env()
        self._env.start()

    def tearDown(self):
        self._env.stop()

    def test_supports_cuda_graph_and_its_conditions(self):
        m = self.model
        self.assertFalse(m.supports_cuda_graph)      # the tiny model's torch MoE is not stacked
        for blk in self.eager.layers:
            blk.ffn.stacked = True                   # the real model under EP: stacked experts
        self.assertTrue(m.supports_cuda_graph)
        self.assertEqual(m.graph_ctx_limit, 64)
        self.assertTrue(m.cuda_graph_ok(64))
        self.assertFalse(m.cuda_graph_ok(65))
        with _env(TND_V41_DECODE_GRAPHS="0"):
            self.assertFalse(m.supports_cuda_graph)
        with _env(TND_V41_DECODE_ROAD="reference"):
            self.assertFalse(m.supports_cuda_graph)
        with _env(TND_V41_PROFILE="1"):
            self.assertFalse(m.supports_cuda_graph)
        self.eager.layers[0].ffn.stacked = False
        self.assertFalse(m.supports_cuda_graph)
        self.eager.layers[0].ffn.stacked = True
        m.window_planes = 2
        self.assertFalse(m.supports_cuda_graph)

    def test_capture_refuses_before_a_forward_and_captures_after_one(self):
        from tnd.models.deepseek_v41_serve import V41ServeModel
        m = self.model
        m.prepare_for_graph_capture(BUCKETS)
        kv = types.SimpleNamespace(num_blocks=24, block_size=BS)
        x = torch.randint(0, self.args.vocab_size, (40,), generator=torch.Generator().manual_seed(2))
        bt = torch.tensor([[5, 9, 2, 7, 11, 13]], dtype=torch.int32)
        # the tiny model's MoE is torch (not stacked); the contract is what is under test
        with torch.inference_mode(), \
                mock.patch.object(V41ServeModel, "supports_cuda_graph",
                                  new_callable=mock.PropertyMock, return_value=True), \
                mock.patch("tnd.models.deepseek_v41_graphs.V41DecodeGraphs", _CpuBank):
            with self.assertLogs("tnd.models.deepseek_v41_serve", level="WARNING") as cm:
                m.capture_select_graphs()
            self.assertIn("no forward has run", cm.output[0])
            m(x, torch.arange(40), kv_cache=kv, slot_mapping=_slots(bt[0], range(40)),
              block_table=bt, query_start_loc=torch.tensor([0, 40]))
            m.capture_select_graphs()
            g = m._runner.graphs
            self.assertIsInstance(g, _CpuBank)
            self.assertEqual(sorted(g._graphs), sorted(g.key(Bb, c, bt) for Bb in BUCKETS for c in (64, 128)))
            # the next decode step replays
            m(torch.tensor([3]), torch.tensor([40]), kv_cache=kv,
              slot_mapping=_slots(bt[0], [40]), block_table=bt, num_decodes=1, num_prefills=0,
              max_seq_len=41)
            self.assertEqual(m.graph_hits(), {"replays": 1, "eager": {}, "chunk_replays": 0,
                                              "chunk_eager": {}})
        m.unbind_kv_cache()
        self.assertIsNone(m._runner)
        self.assertEqual(m.graph_hits(), {})


if __name__ == "__main__":
    unittest.main()
