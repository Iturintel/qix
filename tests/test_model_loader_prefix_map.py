"""The Qwen3.6 prefix rows in `_HF_TO_TND_PREFIX` move no other model's weight keys.

`_HF_TO_TND_PREFIX` (`python/tnd/model_loader.py`) is walked for every architecture. Qwen3.5/3.6 added three
`model.language_model.*` rows. This test maps a corpus of checkpoint key names through `_remap_key` with the table
as shipped and with those rows removed. Only keys under `model.language_model.` may map differently.

The corpus holds the key shapes of the architectures in `_MODEL_REGISTRY`: Llama/Qwen dense, Qwen3-MoE experts,
DeepSeek MLA and shared experts, gpt-oss, the Qwen3.6 vision tower and MTP layer. BERT keys take their own path
before the table and are covered by the BERT loader tests.
"""

from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO, "python"))

from tnd import model_loader                                            # noqa: E402
from tnd.models import _MODEL_REGISTRY                                  # noqa: E402

_NEW_PREFIX = "model.language_model."

_LAYER_SUFFIXES = (
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.q_proj.bias",
    "self_attn.o_proj.weight",
    "self_attn.q_norm.weight",
    "self_attn.kv_a_proj_with_mqa.weight",
    "self_attn.kv_b_proj.weight",
    "self_attn.sinks",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
    "mlp.gate.weight",
    "mlp.router.weight",
    "mlp.experts.3.gate_proj.weight",
    "mlp.experts.3.up_proj.weight",
    "mlp.experts.3.down_proj.weight",
    "mlp.experts.gate_up_proj_blocks",
    "mlp.shared_experts.gate_proj.weight",
    "mlp.shared_expert.up_proj.weight",
    "mlp.shared_expert_gate.weight",
    "linear_attn.in_proj_qkvz.weight",
    "linear_attn.A_log",
)

_TOP_KEYS = (
    "model.embed_tokens.weight",
    "model.norm.weight",
    "lm_head.weight",
    "model.visual.blocks.0.attn.qkv.weight",
    "model.visual.merger.mlp.0.weight",
    "mtp.layers.0.mlp.gate.weight",
    "model.mtp.fc.weight",
    "transformer.wte.weight",
)


def _corpus() -> list[str]:
    keys = list(_TOP_KEYS)
    for prefix in ("model.layers.0.", "model.layers.47.", _NEW_PREFIX + "layers.0."):
        keys += [prefix + s for s in _LAYER_SUFFIXES]
    keys += [_NEW_PREFIX + "embed_tokens.weight", _NEW_PREFIX + "norm.weight"]
    return keys


def _table_without_new_rows() -> dict[str, str]:
    return {k: v for k, v in model_loader._HF_TO_TND_PREFIX.items() if not k.startswith(_NEW_PREFIX)}


class PrefixMapMovesOnlyLanguageModelKeys(unittest.TestCase):

    def test_registry_has_architectures(self) -> None:
        self.assertIn("Qwen3_5MoeForConditionalGeneration", _MODEL_REGISTRY)
        self.assertGreater(len(_MODEL_REGISTRY), 10)

    def test_only_language_model_keys_move(self) -> None:
        old_table = _table_without_new_rows()
        self.assertEqual(len(model_loader._HF_TO_TND_PREFIX) - len(old_table), 3)
        moved = []
        for key in _corpus():
            new = model_loader._remap_key(key)
            with mock.patch.object(model_loader, "_HF_TO_TND_PREFIX", old_table):
                old = model_loader._remap_key(key)
            if new != old:
                moved.append(key)
        self.assertTrue(moved, "the corpus must exercise the new rows")
        self.assertEqual([k for k in moved if not k.startswith(_NEW_PREFIX)], [])

    def test_language_model_keys_land_on_the_text_tower(self) -> None:
        self.assertEqual(model_loader._remap_key(_NEW_PREFIX + "embed_tokens.weight"), ("embed_tokens.weight", None))
        self.assertEqual(model_loader._remap_key(_NEW_PREFIX + "norm.weight"), ("norm.weight", None))
        self.assertEqual(model_loader._remap_key(_NEW_PREFIX + "layers.0.mlp.gate_proj.weight"),
                         ("layers.0.mlp.gate_up_proj.weight", "gate"))
        self.assertEqual(model_loader._remap_key("model.visual.blocks.0.attn.qkv.weight"), (None, None))


if __name__ == "__main__":
    unittest.main()
