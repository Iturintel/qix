"""`shard_for_tp` runs three times per served model. It must divide once.

WHAT HAPPENED (8xB300, GLM-5.2-FP8, TP=8, 2026-08-26). Every request died in
the MoE's shared expert:

    RuntimeError: blockfp8_linear: x K=4 != weight K=256

4 is 2048 / 8 / 8 / 8. The shared expert's width was divided by the world size
three times, because `shard_for_tp` is called three times on the way to serving:

    load_model            -> shard_for_tp(TpShard geometry)
    attach_tp_group       -> shard_for_tp(real TpGroup)
    serve.py              -> shard_for_tp(tp_group)

and the shared-expert branch read the value it had itself written:

    shared_I = mlp.shared_experts.intermediate_size   # already local
    local_shared_I = shared_I // world
    mlp.shared_experts.intermediate_size = local_shared_I

Every other width in that method already divides a CONFIG value -- `local_I`
from `intermediate_size`, `local_moe_inter` from `moe_intermediate_size`, and
attention through `global_num_attention_heads`, which stamps the global count on
first read precisely so a second call divides 64 rather than the 8 the first
call wrote back. The shared expert was the one width still reading its own
output, and the method's docstring promised idempotence the whole time.

WHY IT STAYED HIDDEN. Before the dense FP8-resident path, repeated calls shrank
the weights and the split width TOGETHER, so the module stayed self-consistent.
`_install_blockfp8_linear` REPLACES `down_proj` with a `BlockFP8Linear` built
from the checkpoint payload, and later `_shard_linear_in` calls do not narrow
it -- so `down_proj` kept the correct K=256 while `intermediate_size` kept
shrinking, and the disagreement finally had somewhere to show up.

These tests call the real `shard_for_tp` repeatedly on a CPU meta-model. No GPU,
no checkpoint, no collectives.
"""
from __future__ import annotations

import os
import sys
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
_BUILD = os.environ.get("TND_BUILD_DIR", os.path.join(_REPO, "build"))
if os.path.isdir(_BUILD):
    sys.path.insert(0, _BUILD)
sys.path.insert(0, os.path.join(_REPO, "python"))

import torch  # noqa: E402


def _glm_config():
    """GLM-5.2's MoE geometry, the numbers from the failure."""
    return types.SimpleNamespace(
        hidden_size=6144, num_attention_heads=64, num_key_value_heads=64,
        head_dim=64, intermediate_size=12288, moe_intermediate_size=2048,
        n_routed_experts=8, n_shared_experts=1, num_experts_per_tok=2,
        vocab_size=1024, v_head_dim=128, kv_lora_rank=512, q_lora_rank=1536,
        qk_nope_head_dim=192, qk_rope_head_dim=64, num_hidden_layers=1,
        rms_norm_eps=1e-6, max_position_embeddings=4096, rope_theta=10000.0,
        first_k_dense_replace=0, attention_bias=False, torch_dtype="bfloat16",
    )


class _Geom:
    """The TpShard-shaped object the loader passes (world/rank FIELDS)."""
    def __init__(self, world, rank):
        self.world, self.rank = world, rank


class SharedExpertWidthIsIdempotentTest(unittest.TestCase):
    """THE REGRESSION, stated as arithmetic: three calls, one division."""

    WORLD = 8

    def _moe_layer(self):
        from tnd.models.deepseek import DeepseekMoE
        cfg = _glm_config()
        with torch.device("meta"):
            moe = DeepseekMoE(cfg)
        return moe, cfg

    def test_the_shared_expert_starts_at_the_global_width(self):
        moe, cfg = self._moe_layer()
        self.assertIsNotNone(moe.shared_experts)
        self.assertEqual(cfg.moe_intermediate_size * cfg.n_shared_experts,
                         moe.shared_experts.intermediate_size)

    def test_three_calls_divide_exactly_once(self):
        """2048 -> 256, and STAYS 256. Before the fix: 256 -> 32 -> 4."""
        from tnd.models.deepseek import TndDeepseekV2ForCausalLM
        cfg = _glm_config()
        with torch.device("meta"):
            model = TndDeepseekV2ForCausalLM(cfg)
        want = cfg.moe_intermediate_size * cfg.n_shared_experts // self.WORLD
        seen = []
        for _ in range(3):
            model.shard_for_tp(_Geom(self.WORLD, 0))
            mlp = model.layers[0].mlp
            if getattr(mlp, "shared_experts", None) is not None:
                seen.append(mlp.shared_experts.intermediate_size)
        if not seen:
            self.skipTest("layer 0 is not an MoE layer in this config")
        self.assertEqual([want] * 3, seen,
                         f"shared expert width must be {want} after every call; "
                         f"got {seen} -- it is dividing its own output")

    def test_the_routed_experts_and_dense_mlp_were_already_idempotent(self):
        """Pins that the fix did not need to change them -- they divide a
        config value, which is why only the shared expert broke."""
        from tnd.models.deepseek import TndDeepseekV2ForCausalLM
        cfg = _glm_config()
        with torch.device("meta"):
            model = TndDeepseekV2ForCausalLM(cfg)
        want = cfg.moe_intermediate_size // self.WORLD
        for _ in range(3):
            model.shard_for_tp(_Geom(self.WORLD, 0))
        mlp = model.layers[0].mlp
        if getattr(mlp, "experts", None):
            self.assertEqual(want, mlp.experts[0].intermediate_size)


class LoaderGeometryIsNotKeptAsTheGroupTest(unittest.TestCase):
    """`shard_for_tp(TpShard)` (the loader's call) must leave `_tp_group` unset. A stored TpShard
    made `maybe_attach_tp_group` skip the real group, so no rank ever all-reduced."""

    def test_a_tp_shard_is_not_stored_but_a_real_group_is(self):
        from unittest import mock
        from tnd.config import tp_shard_dims
        from tnd.models.deepseek import TndDeepseekV2ForCausalLM
        cfg = _glm_config()
        with torch.device("meta"):
            model = TndDeepseekV2ForCausalLM(cfg)
        with mock.patch.dict(os.environ, {"TND_TP_WORLD_SIZE": "8", "TND_TP_RANK": "0"}):
            shard = tp_shard_dims(cfg)
        model.shard_for_tp(shard)
        self.assertIsNone(getattr(model, "_tp_group", None))
        group = _Geom(8, 0)
        model.shard_for_tp(group)
        self.assertIs(group, model._tp_group)


class TheArithmeticOfTheFailureTest(unittest.TestCase):
    """The numbers from the log, so the next reader does not re-derive them."""

    def test_four_is_two_thousand_forty_eight_divided_three_times(self):
        self.assertEqual(4, 2048 // 8 // 8 // 8)

    def test_one_division_is_the_correct_answer(self):
        self.assertEqual(256, 2048 // 8)


if __name__ == "__main__":
    unittest.main()
