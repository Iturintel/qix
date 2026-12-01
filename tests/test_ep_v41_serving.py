"""DeepSeek-V4.1 served under expert parallelism (DEP), on CPU.

Plan: the V4.1-Flash 8x B300 placement design, Phase 2.

What is pinned:
1. Through ``tnd.model_loader.load_model`` with ``TND_EP_WORLD_SIZE=2``, each
   rank loads its share: 4 of the 8 routed experts per layer, and its row shard
   of every Engram table (the bytes of rows ``[lo, lo + part)``, kept FP8).
2. ``V41ServeModel.attach_ep_dispatcher`` (the runner's EP hook) attaches the
   dispatcher to every MoE layer and gives each row-sharded Engram table an
   exchange whose capacity is the token budget x ids per token; with no transport
   given it builds ``NcclTransport`` on the dispatcher.
3. Two ranks, Engram split two ways, run one lockstep step through
   ``V41ServeModel``: each rank's logits equal a lone run of its own batch with
   whole tables (within 1e-5). Experts stay whole on each rank here, as in
   ``tests/test_ep_v41_lockstep.py``: the MoE all-to-all is the C++ dispatcher's,
   tested on its own.

    /opt/homebrew/bin/python3.11 -m pytest tests/test_ep_v41_serving.py -v
"""
from __future__ import annotations

import os
import sys
import tempfile
import threading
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


def _fake_dispatcher(rank, world=2, max_tokens=8):
    return types.SimpleNamespace(world_size=lambda: world, rank=lambda: rank,
                                 max_tokens=lambda: max_tokens)


@unittest.skipIf(torch is None, "torch not installed")
class PerRankLoad(unittest.TestCase):
    def setUp(self):
        from test_deepseek_v41_serve_wiring import _tiny, _write_checkpoint
        from test_deepseek_v41_weights import SyntheticCheckpoint
        self.sc = SyntheticCheckpoint("test_from_a_mapping")
        self.sc.setUp()
        self.raw, self.cfg, self.hasher = _tiny()
        self.dir = tempfile.TemporaryDirectory()
        _write_checkpoint(self.dir.name, self.sc.ckpt, self.raw)

    def tearDown(self):
        self.dir.cleanup()

    def test_each_rank_loads_its_share(self):
        from tnd.model_loader import load_model
        n_local = self.cfg.n_routed_experts // 2
        for rank in (0, 1):
            env = {"TND_V41_SERVE": "1", "TND_EP_WORLD_SIZE": "2", "TND_EP_RANK": str(rank)}
            with mock.patch.dict(os.environ, env), \
                    mock.patch("tnd.models.deepseek_v41_serve.build_hasher", return_value=self.hasher):
                model, _ = load_model(self.dir.name, dtype="auto", device="cpu")
            self.assertEqual(model.load_report["experts"], self.cfg.n_layers * n_local * 3, rank)
            tables = [(i, blk.engram.embed) for i, blk in enumerate(model.model.layers)
                      if blk.engram is not None]
            self.assertTrue(tables)
            for i, t in tables:
                self.assertEqual((t.lo, t.part), (rank * t.part, -(-t.num_embeddings // 2)))
                n = min(t.part, t.num_embeddings - t.lo)
                key = f"layers.{i}.engram.embed.weight"
                self.assertEqual(t.weight.dtype, torch.float8_e4m3fn)
                self.assertTrue(torch.equal(t.weight[:n].view(torch.uint8),
                                            self.sc.ckpt[key][t.lo:t.lo + n].view(torch.uint8)), key)


@unittest.skipIf(torch is None, "torch not installed")
class AttachHook(unittest.TestCase):
    def _served(self, rank, world=2):
        from test_deepseek_v41_serve_wiring import _tiny
        from tnd.models.deepseek_v41_model import V41Model
        from tnd.models.deepseek_v41_serve import V41ServeModel
        _, cfg, hasher = _tiny()
        return cfg, V41ServeModel(V41Model(cfg, hasher, 1, 256, eager_caches=False,
                                           stacked_experts=True, engram_shard=(rank, world)))

    def test_moe_layers_and_engram_tables_are_wired(self):
        from tnd._ep_runner import _moe_modules
        from tnd.models.deepseek_v41_engram import EngramLayout
        from tnd.models.deepseek_v41_engram_ep import ThreadTransport
        cfg, model = self._served(0)
        d = _fake_dispatcher(0, max_tokens=8)
        model.attach_ep_dispatcher(d, transport=ThreadTransport.group(2)[0])
        moe = _moe_modules(model.model)
        self.assertTrue(moe)
        self.assertTrue(all(m._ep_dispatcher is d for m in moe))
        cols = EngramLayout.from_config(cfg).n_hash_cols
        self.assertEqual(sorted(model.model.engram_lookup), list(cfg.engram_layer_ids))
        for ex in model.model.engram_lookup.values():
            self.assertEqual(ex.x.capacity, 8 * cols)

    def test_the_default_transport_is_nccl(self):
        from tnd.models.row_exchange import NcclTransport
        _, model = self._served(1)
        model.attach_ep_dispatcher(_fake_dispatcher(1))
        for ex in model.model.engram_lookup.values():
            self.assertIsInstance(ex.x.t, NcclTransport)
            self.assertEqual((ex.x.t.world, ex.x.t.rank), (2, 1))

    def test_whole_tables_need_no_exchange(self):
        _, model = self._served(0, world=1)
        model.attach_ep_dispatcher(_fake_dispatcher(0, world=1))
        self.assertIsNone(model.model.engram_lookup)


@unittest.skipIf(torch is None, "torch not installed")
class LockstepThroughTheServeModel(unittest.TestCase):
    def setUp(self):
        from test_deepseek_v41_serve_wiring import _tiny
        from test_deepseek_v41_weights import SyntheticCheckpoint
        from test_ep_v41_lockstep import _Recorder
        sc = SyntheticCheckpoint("test_from_a_mapping")
        sc.setUp()
        self.ckpt = sc.ckpt
        _, self.cfg, self.hasher = _tiny()
        self.rec = _Recorder()
        from tnd import _ep_ops
        for name in ("ep_dispatch", "ep_combine"):
            p = mock.patch.object(_ep_ops, name, getattr(self.rec, name))
            p.start()
            self.addCleanup(p.stop)

    def _model(self, engram_shard):
        from tnd.models.deepseek_v41_model import V41Model
        from tnd.models.deepseek_v41_serve import V41ServeModel
        from tnd.models.deepseek_v41_weights import load_v41_state
        tree = V41Model(self.cfg, self.hasher, 1, 256, eager_caches=False,
                        stacked_experts=True, engram_shard=engram_shard)
        load_v41_state(tree, self.ckpt, self.ckpt.__getitem__)
        return V41ServeModel(tree)

    def _batch(self, toks, bt, T):
        n = toks.numel()
        sm = torch.tensor([int(bt[p // BS]) * BS + p % BS for p in range(n)])
        pads = list(range(1, 1 + T - n))
        ids = torch.cat([toks, torch.zeros(T - n, dtype=torch.long)])
        pos = torch.cat([torch.arange(n), torch.zeros(T - n, dtype=torch.long)])
        slots = torch.cat([sm, torch.full((T - n,), -1)])
        bts = torch.stack([bt] + [torch.full((4,), -1, dtype=torch.int32)] * (T - n))
        qsl = torch.tensor([0, n] + [n + k + 1 for k in range(T - n)])
        return ids, pos, slots, bts, qsl, frozenset(pads)

    def test_each_rank_matches_a_lone_run(self):
        from tnd._ep_runner import EpLockstepPlan
        from tnd.models.deepseek_v41_engram_ep import ThreadTransport
        g = torch.Generator().manual_seed(4)
        seqs = [torch.randint(0, self.cfg.vocab_size, (n,), generator=g) for n in (12, 9)]
        bts = [torch.tensor([1, 2, 3, 4], dtype=torch.int32),
               torch.tensor([5, 6, 7, 8], dtype=torch.int32)]
        pool = types.SimpleNamespace(num_blocks=16, block_size=BS)

        want = []
        for r in range(2):
            lone = self._model((0, 1))
            # Same MoE path as the EP run (dispatch/combine through the recorder);
            # world 1 keeps the Engram tables whole, so no exchange is built.
            lone.attach_ep_dispatcher(_fake_dispatcher(0, world=1, max_tokens=12))
            # A world-1 rank runs its experts in place in serving; this reference
            # must take the same dispatch/combine path as the ranks it is compared
            # with at 1e-5, so it forces the loopback exchange.
            for blk in lone.model.layers:
                blk.ffn._ep_force_exchange = True
            self.rec.local.rank = -1
            ids, pos, sm, bt, qsl, _ = self._batch(seqs[r], bts[r], seqs[r].numel())
            with torch.inference_mode():
                want.append(lone(ids, pos, kv_cache=pool, slot_mapping=sm, block_table=bt,
                                 query_start_loc=qsl)[int(qsl[1]) - 1])

        tr = ThreadTransport.group(2, timeout=60)
        models = []
        for r in range(2):
            m = self._model((r, 2))
            m.attach_ep_dispatcher(_fake_dispatcher(r, max_tokens=12), transport=tr[r])
            models.append(m)
        got, errors = [None, None], []

        def step(r):
            try:
                self.rec.local.rank = r
                ids, pos, sm, bt, qsl, pads = self._batch(seqs[r], bts[r], 12)
                models[r].set_ep_lockstep(EpLockstepPlan(12, 1, False, True, pads))
                with torch.inference_mode():
                    got[r] = models[r](ids, pos, kv_cache=pool, slot_mapping=sm, block_table=bt,
                                       query_start_loc=qsl)[int(qsl[1]) - 1]
            except Exception as e:  # noqa: BLE001 - surfaced below
                errors.append((r, e))

        ths = [threading.Thread(target=step, args=(r,)) for r in range(2)]
        [t.start() for t in ths]
        [t.join(timeout=120) for t in ths]
        self.assertFalse(errors, errors)
        for r in range(2):
            torch.testing.assert_close(got[r], want[r], rtol=0, atol=1e-5)
        calls = [sum(e.calls for e in m.model.engram_lookup.values()) for m in models]
        self.assertEqual(calls[0], calls[1])


if __name__ == "__main__":
    unittest.main()
