"""TP+EP hybrid composition tests for DeepSeek/GLM-5.2 MoE.

Phase 2 of the MoE inference architecture upgrade composes tensor-parallel
attention/dense-FFN with expert-parallel routed experts on a single rank grid.
These tests verify the composition invariants:

* Env readers ``moe_ep_hybrid()`` and ``mla_chunk_prefill()`` default OFF and
  activate on ``1``/``true``/``True``.
* The loader's ``shard_tensor`` leaves MoE expert and shared-expert weights
  unchanged when the hybrid is active (EP index-shards them; TP shards only
  attention/dense-FFN/vocab).
* ``TndDeepseekV2ForCausalLM.shard_for_tp`` under hybrid does NOT
  intermediate-shard routed experts and does NOT shard shared experts, while
  still TP-sharding attention.
* ``DeepseekMoE.forward`` skips the MoE-layer TP all-reduce when hybrid is
  active (``ep_combine`` already returns the complete routed sum and shared
  experts are replicated).
* A real 2×GPU parity gate loads DeepSeek-V2-Lite with TP=2/EP=2 hybrid and
  compares greedy-decode logits against the TP=1/EP=1 reference.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

_HERE = os.path.dirname(__file__)
_PYTHON_DIR = os.path.join(_HERE, "..", "python")
_BUILD_DIR = os.environ.get("TND_BUILD_DIR", os.path.join(_HERE, "..", "build"))
sys.path.insert(0, _PYTHON_DIR)
if os.path.isdir(_BUILD_DIR):
    sys.path.insert(0, _BUILD_DIR)


def _set_env(**kv: str):
    for k, v in kv.items():
        os.environ[k] = str(v)


def _clear_env(*keys: str):
    for k in keys:
        os.environ.pop(k, None)


# ----------------------------------------------------------------------
# Env readers (no torch required).
# ----------------------------------------------------------------------
class TestHybridEnvReaders(unittest.TestCase):
    def test_moe_ep_hybrid_defaults_off(self):
        from tnd.config import moe_ep_hybrid

        _clear_env("TND_MOE_EP_HYBRID")
        self.assertFalse(moe_ep_hybrid())

    def test_moe_ep_hybrid_activates(self):
        from tnd.config import moe_ep_hybrid

        for value in ("1", "true", "True"):
            with self.subTest(value=value):
                _set_env(TND_MOE_EP_HYBRID=value)
                self.assertTrue(moe_ep_hybrid())
        _clear_env("TND_MOE_EP_HYBRID")

    def test_mla_chunk_prefill_defaults_off(self):
        from tnd.config import mla_chunk_prefill

        _clear_env("TND_MLA_CHUNK_PREFILL")
        self.assertFalse(mla_chunk_prefill())

    def test_mla_chunk_prefill_activates(self):
        from tnd.config import mla_chunk_prefill

        for value in ("1", "true", "True"):
            with self.subTest(value=value):
                _set_env(TND_MLA_CHUNK_PREFILL=value)
                self.assertTrue(mla_chunk_prefill())
        _clear_env("TND_MLA_CHUNK_PREFILL")


# ----------------------------------------------------------------------
# Loader guard: shard_tensor leaves MoE expert/shared-expert weights
# unchanged under the hybrid flag, but still shards dense MLP/vocab.
# ----------------------------------------------------------------------
@unittest.skipUnless(
    os.environ.get("TND_TEST_TORCH_AVAILABLE", "auto") != "0",
    "torch import gated by environment",
)
class TestHybridLoaderGuard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch  # noqa: F401
        except ImportError as e:
            raise unittest.SkipTest(f"torch not available: {e}")

    def _make_tp(self, world: int, rank: int):
        from tnd.config import TpShard

        # TpShard fields used by shard_tensor for row/col roles.
        return TpShard(
            world=world,
            rank=rank,
            num_attention_heads=4,
            num_kv_heads=1,
            head_dim=8,
            intermediate_size=64,
            q_size=8,
            vocab_size=32,
            vocab_unpadded=30,
            vocab_padded=32,
        )

    def test_expert_gate_up_unchanged_under_hybrid(self):
        from tnd.model_loader import shard_tensor

        _set_env(TND_MOE_EP_HYBRID="1", TND_TP_WORLD_SIZE="2", TND_TP_RANK="0")
        try:
            import torch

            weight = torch.arange(64 * 32, dtype=torch.float32).view(64, 32)
            out = shard_tensor(
                "layers.0.mlp.experts.0.gate_up_proj.weight",
                "gate",
                weight,
                self._make_tp(2, 0),
            )
            self.assertEqual(out.shape, weight.shape)
            self.assertTrue(torch.equal(out, weight))
        finally:
            _clear_env("TND_MOE_EP_HYBRID", "TND_TP_WORLD_SIZE", "TND_TP_RANK")

    def test_shared_expert_down_unchanged_under_hybrid(self):
        from tnd.model_loader import shard_tensor

        _set_env(TND_MOE_EP_HYBRID="1", TND_TP_WORLD_SIZE="2", TND_TP_RANK="0")
        try:
            import torch

            weight = torch.arange(32 * 64, dtype=torch.float32).view(32, 64)
            out = shard_tensor(
                "layers.0.mlp.shared_experts.down_proj.weight",
                None,
                weight,
                self._make_tp(2, 0),
            )
            self.assertEqual(out.shape, weight.shape)
            self.assertTrue(torch.equal(out, weight))
        finally:
            _clear_env("TND_MOE_EP_HYBRID", "TND_TP_WORLD_SIZE", "TND_TP_RANK")

    def test_dense_mlp_still_sharded_when_hybrid_off(self):
        from tnd.model_loader import shard_tensor

        _clear_env("TND_MOE_EP_HYBRID")
        _set_env(TND_TP_WORLD_SIZE="2", TND_TP_RANK="0")
        try:
            import torch

            weight = torch.arange(128 * 32, dtype=torch.float32).view(128, 32)
            out = shard_tensor(
                "layers.0.mlp.gate_up_proj.weight",
                "gate",
                weight,
                self._make_tp(2, 0),
            )
            # Column-parallel over intermediate dim: 128 -> 64 per rank.
            self.assertEqual(out.shape, (64, 32))
        finally:
            _clear_env("TND_MOE_EP_HYBRID", "TND_TP_WORLD_SIZE", "TND_TP_RANK")


# ----------------------------------------------------------------------
# Model-level composition invariants (requires torch).
# ----------------------------------------------------------------------
@unittest.skipUnless(
    os.environ.get("TND_TEST_TORCH_AVAILABLE", "auto") != "0",
    "torch import gated by environment",
)
class TestHybridShardForTp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch  # noqa: F401
        except ImportError as e:
            raise unittest.SkipTest(f"torch not available: {e}")

    def _tiny_config(self):
        """Minimal config for a 1-layer DeepSeek-V2-Lite-ish model."""
        return SimpleNamespace(
            vocab_size=32,
            hidden_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=1,
            qk_nope_head_dim=8,
            qk_rope_head_dim=4,
            v_head_dim=12,
            kv_lora_rank=16,
            intermediate_size=64,
            moe_intermediate_size=64,
            n_routed_experts=8,
            num_experts_per_tok=2,
            first_k_dense_replace=0,
            norm_topk_prob=False,
            routed_scaling_factor=1.0,
            scoring_func="softmax",
            topk_method="greedy",
            n_group=1,
            rms_norm_eps=1e-6,
            max_position_embeddings=128,
            rope_theta=10000.0,
            rope_scaling=None,
        )

    def test_hybrid_does_not_intermediate_shard_experts(self):
        from tnd.config import TpShard
        from tnd.models.deepseek import TndDeepseekV2ForCausalLM

        _set_env(TND_MOE_EP_HYBRID="1", TND_TP_WORLD_SIZE="2", TND_TP_RANK="0")
        try:
            cfg = self._tiny_config()
            model = TndDeepseekV2ForCausalLM(cfg)
            tp = TpShard(
                world=2,
                rank=0,
                num_attention_heads=cfg.num_attention_heads,
                num_kv_heads=cfg.num_key_value_heads,
                head_dim=cfg.qk_nope_head_dim + cfg.qk_rope_head_dim,
                intermediate_size=cfg.intermediate_size,
                q_size=cfg.qk_nope_head_dim + cfg.qk_rope_head_dim,
                vocab_size=cfg.vocab_size,
                vocab_unpadded=cfg.vocab_size,
                vocab_padded=cfg.vocab_size,
            )
            model.shard_for_tp(tp)

            mlp = model.layers[0].mlp
            self.assertIsInstance(mlp.__class__.__name__, str)
            # Under hybrid, routed experts keep full moe_intermediate_size.
            for expert in mlp.experts:
                self.assertEqual(expert.intermediate_size, cfg.moe_intermediate_size)
                self.assertEqual(
                    expert.gate_up_proj.weight.shape[0],
                    2 * cfg.moe_intermediate_size,
                )
            # Shared experts stay replicated (full width).
            self.assertIsNotNone(mlp.shared_experts)
            self.assertEqual(
                mlp.shared_experts.gate_up_proj.weight.shape[0],
                2 * cfg.moe_intermediate_size,
            )
            # Attention WAS TP-sharded: head count halved.
            self.assertEqual(model.num_heads, cfg.num_attention_heads // 2)
        finally:
            _clear_env("TND_MOE_EP_HYBRID", "TND_TP_WORLD_SIZE", "TND_TP_RANK")

    def test_non_hybrid_intermediate_shards_experts(self):
        from tnd.config import TpShard
        from tnd.models.deepseek import TndDeepseekV2ForCausalLM

        _clear_env("TND_MOE_EP_HYBRID")
        _set_env(TND_TP_WORLD_SIZE="2", TND_TP_RANK="0")
        try:
            cfg = self._tiny_config()
            model = TndDeepseekV2ForCausalLM(cfg)
            tp = TpShard(
                world=2,
                rank=0,
                num_attention_heads=cfg.num_attention_heads,
                num_kv_heads=cfg.num_key_value_heads,
                head_dim=cfg.qk_nope_head_dim + cfg.qk_rope_head_dim,
                intermediate_size=cfg.intermediate_size,
                q_size=cfg.qk_nope_head_dim + cfg.qk_rope_head_dim,
                vocab_size=cfg.vocab_size,
                vocab_unpadded=cfg.vocab_size,
                vocab_padded=cfg.vocab_size,
            )
            model.shard_for_tp(tp)

            mlp = model.layers[0].mlp
            for expert in mlp.experts:
                self.assertEqual(expert.intermediate_size, cfg.moe_intermediate_size // 2)
                self.assertEqual(
                    expert.gate_up_proj.weight.shape[0],
                    cfg.moe_intermediate_size,
                )
        finally:
            _clear_env("TND_MOE_EP_HYBRID", "TND_TP_WORLD_SIZE", "TND_TP_RANK")


class TestHybridForwardReduceGuard(unittest.TestCase):
    """MoE-layer all-reduce must be suppressed under the hybrid composition."""

    @classmethod
    def setUpClass(cls):
        try:
            import torch  # noqa: F401
        except ImportError as e:
            raise unittest.SkipTest(f"torch not available: {e}")

    def _tiny_moe_config(self):
        return SimpleNamespace(
            hidden_size=64,
            n_routed_experts=8,
            num_experts_per_tok=2,
            intermediate_size=64,
            moe_intermediate_size=64,
            norm_topk_prob=False,
            routed_scaling_factor=1.0,
            scoring_func="softmax",
            topk_method="greedy",
            n_group=1,
        )

    def test_no_all_reduce_when_hybrid_active(self):
        import torch
        from tnd.models.deepseek import DeepseekMoE

        cfg = self._tiny_moe_config()
        moe = DeepseekMoE(cfg)
        moe._use_fused = False
        moe._ep_hybrid = True
        moe._tp_group = object()
        reduce_mock = mock.MagicMock()
        moe._tp_all_reduce = reduce_mock

        x = torch.randn(2, cfg.hidden_size, dtype=torch.bfloat16)
        # _route is deterministic softmax + topk; naive forward runs on CPU.
        _ = moe(x)
        reduce_mock.assert_not_called()

    def test_all_reduce_when_hybrid_inactive(self):
        import torch
        from tnd.models.deepseek import DeepseekMoE

        cfg = self._tiny_moe_config()
        moe = DeepseekMoE(cfg)
        moe._use_fused = False
        moe._ep_hybrid = False
        moe._tp_group = object()
        reduce_mock = mock.MagicMock(return_value=torch.zeros(2, cfg.hidden_size, dtype=torch.bfloat16))
        moe._tp_all_reduce = reduce_mock

        x = torch.randn(2, cfg.hidden_size, dtype=torch.bfloat16)
        _ = moe(x)
        reduce_mock.assert_called_once()


# ----------------------------------------------------------------------
# 2×GPU parity gate (skipped unless weights + 2 GPUs are available).
# ----------------------------------------------------------------------
class TestHybridGpuParity(unittest.TestCase):
    """Real TP=2/EP=2 hybrid vs TP=1/EP=1 reference on DeepSeek-V2-Lite."""

    def test_hybrid_parity(self):
        try:
            import torch
        except ImportError as e:
            raise unittest.SkipTest(f"torch not available: {e}")

        if torch.cuda.device_count() < 2:
            self.skipTest("Hybrid parity needs 2 GPUs")

        # Reuse the EP parity rig's capability/weight discovery.
        from tests import test_ep_parity_deepseek as ep_module

        if not ep_module._OK:
            self.skipTest(ep_module._SKIP)
        if ep_module._WEIGHTS_PATH is None:
            self.skipTest(ep_module._WEIGHTS_DETAIL)
        if not ep_module._SEAM_OK:
            self.skipTest(ep_module._SEAM_SKIP)

        # The rig compares EP=2 against EP=1. With TND_MOE_EP_HYBRID=1 and
        # tp_world_size=2, the EP=2 path becomes the TP+EP hybrid; the EP=1
        # reference remains TP=1/EP=1. The worker now sets TND_TP_WORLD_SIZE/
        # TND_TP_RANK, loads with the loader's TP sharding, and attaches a real
        # TpGroup so the forward collectives fire.
        os.environ["TND_MOE_EP_HYBRID"] = "1"
        try:
            with tempfile.TemporaryDirectory(prefix="tp-ep-hybrid-") as out_dir:
                summary = ep_module.run_parity(
                    ep_module._WEIGHTS_PATH,
                    out_dir,
                    n_tokens=8,
                    world_size=2,
                    tp_world_size=2,
                    eager_only=True,
                    buckets=(1,),
                )
            self.assertEqual(summary["verdict"], "PASS")
        finally:
            os.environ.pop("TND_MOE_EP_HYBRID", None)


if __name__ == "__main__":
    unittest.main()
