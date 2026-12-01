"""An MoE expert is not the dense MLP's width, and the loader used to think so.

A MoE decoder layer carries THREE MLP widths:

    dense MLP            intermediate_size                        GLM-5.2: 12288
    routed experts       moe_intermediate_size                    GLM-5.2:  2048
    shared expert        moe_intermediate_size * n_shared_experts  GLM-5.2:  2048 (n=1)

`shard_tensor` matched `down_proj.weight` on the SUFFIX and validated every one of
them against the dense width, so any MoE model at TP>1 was refused:

    RuntimeError: TP shard of 'layers.77.mlp.experts.105.down_proj.weight':
      expected 12288 columns from the config geometry, checkpoint has 2048.

models/deepseek.py already shards the modules by the right widths (local_moe_inter,
mlp.shared_experts.intermediate_size) -- the loader was the half that disagreed, so
loader and model could never both be right.

Geometry here is zai-org/GLM-5.2-FP8's actual config, read from the hub: hidden 6144,
64 heads, intermediate 12288, moe_intermediate 2048, 256 routed + 1 shared expert.
"""

from __future__ import annotations

import os
import sys
import types
import unittest

# `tnd` is not installed; it is imported out of ./python.
#
# Same setup as the sibling loader tests, with build/ inserted FIRST so python/
# ends up ahead of it: build/ holds a cmake-staged COPY of the whole package, and
# a stale one shadowing the source is what made these tests pass alone and fail
# when another module imported `tnd` first.
_HERE = os.path.dirname(os.path.abspath(__file__))
_PYTHON_DIR = os.path.join(os.path.dirname(_HERE), "python")
_BUILD_DIR = os.environ.get("TND_BUILD_DIR", os.path.join(os.path.dirname(_HERE), "build"))
if os.path.isdir(_BUILD_DIR):
    sys.path.insert(0, _BUILD_DIR)
sys.path.insert(0, _PYTHON_DIR)


GLM52 = dict(
    hidden_size=6144, num_attention_heads=64, num_key_value_heads=64, head_dim=64,
    intermediate_size=12288, moe_intermediate_size=2048,
    n_routed_experts=256, n_shared_experts=1, vocab_size=154880,
)


def _tp(world: int, rank: int = 0, **over):
    """Build a TpShard through the real deducer, with env as the only input."""
    from tnd.config import tp_shard_dims
    cfg = types.SimpleNamespace(**{**GLM52, **over})
    old = (os.environ.get("TND_TP_WORLD_SIZE"), os.environ.get("TND_TP_RANK"))
    os.environ["TND_TP_WORLD_SIZE"] = str(world)
    os.environ["TND_TP_RANK"] = str(rank)
    try:
        return tp_shard_dims(cfg)
    finally:
        for k, v in zip(("TND_TP_WORLD_SIZE", "TND_TP_RANK"), old):
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class TpShardCarriesTheMoeWidthsTest(unittest.TestCase):
    def test_the_three_widths_are_distinct_and_rank_local(self):
        tp = _tp(8)
        self.assertEqual(12288 // 8, tp.intermediate_size)              # 1536
        self.assertEqual(2048 // 8, tp.moe_intermediate_size)           #  256
        self.assertEqual(2048 * 1 // 8, tp.shared_expert_intermediate_size)

    def test_a_dense_config_leaves_the_moe_widths_unset(self):
        """No moe_intermediate_size in the config means "this model has no
        experts", which is None, not a number that happens to equal the dense
        width. The fallback to the dense width lives in _tp_role_rows, so a
        dense model is sharded exactly as before -- assert that too, since it is
        the property that actually matters."""
        from tnd.model_loader import _moe_width, _tp_role_rows
        tp = _tp(8, moe_intermediate_size=None, n_shared_experts=0)
        self.assertIsNone(tp.moe_intermediate_size)
        self.assertIsNone(tp.shared_expert_intermediate_size)
        # A dense gate/up row count is unchanged by any of this.
        self.assertEqual(
            tp.intermediate_size,
            _tp_role_rows("gate", tp, _moe_width("layers.0.mlp.gate_proj.weight", tp)),
        )

    def test_the_new_fields_are_optional_so_old_call_sites_still_build(self):
        """Adding these as REQUIRED fields broke all six TpShard(...) sites,
        including the MLA rebuild in model_loader. Keep them defaulted."""
        from tnd.config import TpShard
        tp = TpShard(
            world=1, rank=0, hidden_size=64, head_dim=8, num_heads=8,
            num_kv_heads=8, intermediate_size=128, vocab_size=32,
            vocab_padded=32, vocab_unpadded=32,
        )
        self.assertIsNone(tp.moe_intermediate_size)
        self.assertIsNone(tp.shared_expert_intermediate_size)

    def test_shared_width_scales_with_n_shared(self):
        """n_shared_experts == 1 makes shared and routed coincide on GLM-5.2.
        That is a coincidence, not a rule, so pin the general case."""
        tp = _tp(8, n_shared_experts=2)
        self.assertEqual(2048 * 2 // 8, tp.shared_expert_intermediate_size)
        self.assertNotEqual(tp.moe_intermediate_size,
                            tp.shared_expert_intermediate_size)

    def test_a_world_that_splits_an_expert_is_refused(self):
        """Same law as every other dimension: refuse, do not shard partially."""
        with self.assertRaises(RuntimeError) as cm:
            _tp(8, moe_intermediate_size=2050)
        self.assertIn("moe_intermediate_size", str(cm.exception))
        self.assertIn("partial expert shard", str(cm.exception))


class ShardTensorPicksTheWidthByKeyTest(unittest.TestCase):
    """The load that used to fail, and the dense one that must not change."""

    def setUp(self):
        import torch
        from tnd.model_loader import shard_tensor
        self.torch, self.shard = torch, shard_tensor
        self.tp = _tp(8)

    def _col(self, key, cols):
        return self.shard(key, None, self.torch.zeros(6144, cols), self.tp)

    def _row(self, key, role, rows):
        return self.shard(key, role, self.torch.zeros(rows, 6144), self.tp)

    def test_the_reported_failure_now_loads(self):
        """layers.77.mlp.experts.105.down_proj.weight, 2048 wide as the FP8
        checkpoint stores it -> 256 columns on this rank."""
        out = self._col("layers.77.mlp.experts.105.down_proj.weight", 2048)
        self.assertEqual(256, out.shape[1])

    def test_dense_down_proj_is_untouched(self):
        out = self._col("layers.1.mlp.down_proj.weight", 12288)
        self.assertEqual(1536, out.shape[1])

    def test_shared_expert_down_proj_uses_the_shared_width(self):
        out = self._col("layers.77.mlp.shared_experts.down_proj.weight", 2048)
        self.assertEqual(256, out.shape[1])

    def test_expert_gate_and_up_rows_use_the_moe_width(self):
        for role in ("gate", "up"):
            with self.subTest(role):
                out = self._row(f"layers.77.mlp.experts.3.{role}_proj.weight", role, 2048)
                self.assertEqual(256, out.shape[0])

    def test_dense_gate_rows_are_untouched(self):
        out = self._row("layers.1.mlp.gate_proj.weight", "gate", 12288)
        self.assertEqual(1536, out.shape[0])

    def test_an_expert_at_the_dense_width_is_still_refused(self):
        """The guard must stay a guard: a tensor that matches NEITHER width is a
        checkpoint the config does not describe."""
        with self.assertRaises(RuntimeError) as cm:
            self._col("layers.77.mlp.experts.105.down_proj.weight", 12288)
        self.assertIn("Refusing to slice", str(cm.exception))

    def test_attention_o_proj_is_unaffected(self):
        out = self._col("layers.1.self_attn.o_proj.weight", 64 * 64)
        self.assertEqual(64 * 64 // 8, out.shape[1])


if __name__ == "__main__":
    unittest.main()
