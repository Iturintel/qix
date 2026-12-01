"""DeepSeek-V4.1 across EP ranks: the per-GPU budget, and each rank loading its share.

Placement plan (the V4.1-Flash 8x B300 placement design)
Phases 1-3, the CPU half.

1. Budget, on the real config. ``rank_weight_bytes`` builds TND's tree on the
   meta device, so it is checked against the shapes' own arithmetic:
   - routed experts: 48 per rank at world 8, packed FP4 plus E8M0 per 32;
   - Engram tables: ``ceil(rows / 8)`` rows of 256 FP8 values plus 8 scales;
   - the KV arenas: 44,264 bytes per token slot today, 40,960 of them the
     window.
   A configuration whose weights do not fit is refused before loading.
2. Loading at EP world 4, from a synthetic checkpoint in the real formats:
   - each rank's stacked buffers hold exactly its experts' packed bytes, at slot
     ``global - offset``, and the four ranks together hold every expert once;
   - other ranks' experts are skipped with a count;
   - each rank's Engram shard holds exactly its rows, read through ``get_rows``
     and never as a whole table.
3. A stacked tree (world 1) runs on CPU and decodes the same token as the
   per-expert tree. Logits differ only by summation order, within 5e-3.

    python3 -m pytest tests/test_ep_v41_placement.py -v
"""
from __future__ import annotations

import json
import os
import sys
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

_FIX = os.path.join(_HERE, "fixtures", "deepseek_v41")


def _real_cfg():
    from tnd.models.deepseek_v41 import V41Config
    with open(os.path.join(_FIX, "config.json")) as fh:
        return V41Config.from_dict(json.load(fh))


@unittest.skipIf(torch is None, "torch not installed")
class Budget(unittest.TestCase):
    def test_dep8_lines_follow_the_shapes(self):
        from tnd.models.deepseek_v41_budget import rank_weight_bytes
        cfg = _real_cfg()
        w = rank_weight_bytes(cfg, world=8)
        d, inter, local = cfg.dim, cfg.moe_inter_dim, cfg.n_routed_experts // 8
        per_expert = (2 * inter * d // 2 + 2 * inter * d // 32) + (d * inter // 2 + d * inter // 32)
        self.assertEqual(w["routed_experts"], cfg.n_layers * local * per_expert)
        rows = sum(-(-n // 8) for n in cfg.engram_num_embeddings)
        self.assertEqual(w["engram_tables"], rows * (cfg.engram_head_dim + cfg.engram_head_dim // 32))
        self.assertEqual(w["total"], sum(v for k, v in w.items() if k != "total"))
        self.assertAlmostEqual(w["routed_experts"] / 1e9, 36.10, places=1)
        self.assertAlmostEqual(w["engram_tables"] / 1e9, 25.34, places=1)

    def test_world_4_holds_twice_the_experts_and_engram(self):
        from tnd.models.deepseek_v41_budget import rank_weight_bytes
        cfg = _real_cfg()
        w8, w4 = rank_weight_bytes(cfg, 8), rank_weight_bytes(cfg, 4)
        self.assertEqual(w4["routed_experts"], 2 * w8["routed_experts"])
        self.assertEqual(w4["attention"], w8["attention"])          # replicated

    def test_kv_bytes_per_token_today(self):
        from tnd.models.deepseek_v41_budget import kv_bytes_per_token
        kv = kv_bytes_per_token(_real_cfg())
        # The window is FP8 + a scale byte per 32 values (it was bf16, 40 * 512 * 2).
        self.assertEqual(kv["window"], 40 * (512 + 512 // 32))
        self.assertEqual(kv["compressed"], 3 * 512 * 2 / 2 + 512 * 2)
        self.assertEqual(kv["index_keys"], 3 * 128 * 2 / 2 + 128 * 2)
        self.assertAlmostEqual(kv["total"], 24424.0)

    def test_dep8_fits_and_ep2_is_refused(self):
        from tnd.models.deepseek_v41_budget import rank_budget
        cfg = _real_cfg()
        b = rank_budget(cfg, 8, 268 * 10**9)
        self.assertGreater(b.kv, 100 * 10**9)
        self.assertEqual(b.kv, b.usable - b.weights - b.ep_buffers - b.reserve)
        with self.assertRaisesRegex(ValueError, "does not fit at EP world 2"):
            rank_budget(cfg, 2, 268 * 10**9)


@unittest.skipIf(torch is None, "torch not installed")
class ShardedLoading(unittest.TestCase):
    WORLD = 4

    def setUp(self):
        from test_deepseek_v41_weights import SyntheticCheckpoint
        from deepseek_v41_reference import tiny_hf_config
        from tnd.models.deepseek_v41 import V41Config
        from tnd.models.deepseek_v41_engram import EngramLayout, NgramHasher
        sc = SyntheticCheckpoint("test_from_a_mapping")
        sc.setUp()
        self.ckpt = sc.ckpt
        self.cfg = V41Config.from_dict(tiny_hf_config())
        self.hasher = NgramHasher(EngramLayout.from_config(self.cfg),
                                  list(range(self.cfg.vocab_size)), 2, self.cfg.vocab_size)

    def _rank_tree(self, rank: int, world: int):
        from tnd.models.deepseek_v41_model import V41Model
        with mock.patch.dict(os.environ, {"TND_EP_WORLD_SIZE": str(world),
                                          "TND_EP_RANK": str(rank)}):
            return V41Model(self.cfg, self.hasher, 1, 64, stacked_experts=True,
                            engram_shard=(rank, world))

    def test_each_rank_holds_its_experts_and_rows(self):
        from tnd.models.deepseek_v41_weights import SKIP_OTHER_RANK, load_v41_state
        from tnd.models.deepseek_v4_stacked_experts import V4StackedExperts
        E, W = self.cfg.n_routed_experts, self.WORLD
        n_local = E // W
        seen_rows = {}
        for rank in range(W):
            tree = self._rank_tree(rank, W)
            full_reads = []

            def get(key, _c=self.ckpt):
                if ".engram.embed." in key:
                    full_reads.append(key)
                return _c[key]

            def get_rows(key, lo, hi, _c=self.ckpt):
                return _c[key][lo:hi]

            rep = load_v41_state(tree, self.ckpt, get, get_rows)
            self.assertEqual(full_reads, [], "a row shard read a whole Engram table")
            # 2 keys (weight, scale) x 3 matrices x (E - n_local) experts, per layer
            self.assertEqual(rep["skipped"][SKIP_OTHER_RANK],
                             self.cfg.n_layers * 3 * 2 * (E - n_local))
            for li, blk in enumerate(tree.layers):
                st = blk.ffn.experts_stacked
                self.assertEqual(blk.ffn.ep_expert_offset, rank * n_local)
                ref = V4StackedExperts(n_local, self.cfg.dim, self.cfg.moe_inter_dim,
                                       self.cfg.swiglu_limit)
                for e in range(n_local):
                    g = rank * n_local + e
                    for which in ("w1", "w2", "w3"):
                        k = f"layers.{li}.ffn.experts.{g}.{which}"
                        ref.assign(e, which, self.ckpt[k + ".weight"], self.ckpt[k + ".scale"])
                for buf in ("w13_packed", "w13_scale", "w2_packed", "w2_scale"):
                    self.assertTrue(torch.equal(getattr(st, buf), getattr(ref, buf)),
                                    f"rank {rank} layer {li} {buf}")
                if blk.engram is not None:
                    t = blk.engram.embed
                    key = f"layers.{li}.engram.embed.weight"
                    hi = min(t.hi, t.num_embeddings)
                    got = t.weight[: hi - t.lo].view(torch.uint8)
                    self.assertTrue(torch.equal(got, self.ckpt[key][t.lo:hi].view(torch.uint8)))
                    seen_rows.setdefault(li, []).append((t.lo, hi))
        for li, spans in seen_rows.items():
            spans.sort()
            n = self.ckpt[f"layers.{li}.engram.embed.weight"].shape[0]
            self.assertEqual(spans[0][0], 0)
            self.assertEqual(spans[-1][1], n)
            for (a, b), (c, _d) in zip(spans, spans[1:]):
                self.assertEqual(b, c, "the row shards leave a gap or overlap")

    def test_a_missing_local_expert_is_refused(self):
        from tnd.models.deepseek_v41_weights import load_v41_state
        bad = {k: v for k, v in self.ckpt.items()
               if not k.startswith("layers.0.ffn.experts.0.w2.")}
        with self.assertRaisesRegex(RuntimeError, "local expert weights"):
            load_v41_state(self._rank_tree(0, self.WORLD), bad, bad.__getitem__)

    def test_a_stacked_tree_decodes_like_the_per_expert_tree(self):
        from tnd.models.deepseek_v41_model import V41Model
        from tnd.models.deepseek_v41_weights import load_v41_state
        flat = V41Model(self.cfg, self.hasher, 1, 64)
        stacked = V41Model(self.cfg, self.hasher, 1, 64, stacked_experts=True)
        load_v41_state(flat, self.ckpt, self.ckpt.__getitem__)
        load_v41_state(stacked, self.ckpt, self.ckpt.__getitem__)
        x = torch.randint(0, self.cfg.vocab_size, (1, 20), generator=torch.Generator().manual_seed(1))
        with torch.inference_mode():
            a, b = flat(x, 0), stacked(x, 0)
        torch.testing.assert_close(b, a, rtol=0, atol=5e-3)
        self.assertEqual(int(a.argmax()), int(b.argmax()))


if __name__ == "__main__":
    unittest.main()
