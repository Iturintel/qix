"""Kimi's wrapper is unwrapped, its towers dropped, and its gate opened.

Three separable things are pinned here, because each fails differently:

  * **The unwrap.** ``text_config`` becomes the config the rest of the loader
    sees. If this regresses, TP geometry / KV sizing / dtype resolution all
    read a config with no ``num_hidden_layers`` and size a model with no
    layers — a failure that surfaces far from its cause.

  * **The remap.** ``language_model.`` is stripped so every key lands on the
    DeepSeek loader unchanged, and ``vision_tower.``/``mm_projector.`` are
    dropped with a count. A silent drop and a correct drop look identical in
    the logs, so the count is asserted, not just the absence.

  * **The gate.** ``_reject_unsupported_checkpoint_quant`` reads config.json
    before any weight download. Kimi keeps ``quantization_config`` on
    ``text_config``, so a top-level-only read concludes "unquantized" and lets
    69,120 packed tensors reach the weight loop.

Config fixtures are the real shape of ``moonshotai/Kimi-K2.7-Code``, read
2026-09-23. Torch is needed only because model_loader imports it.
"""
from __future__ import annotations

import copy
import os
import sys
import types
import unittest

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "..", "python"))

ARCH = "KimiK25ForConditionalGeneration"

_QUANT = {
    "config_groups": {
        "group_0": {
            "targets": ["Linear"],
            "weights": {
                "num_bits": 4,
                "group_size": 32,
                "strategy": "group",
                "symmetric": True,
                "type": "int",
            },
        }
    },
    "format": "pack-quantized",
    "ignore": ["re:.*self_attn.*", "re:.*shared_experts.*"],
    "quant_method": "compressed-tensors",
    "quantization_status": "compressed",
}


def _text_config(**overrides):
    cfg = types.SimpleNamespace(
        architectures=["DeepseekV3ForCausalLM"],
        model_type="kimi_k2",
        hidden_size=7168,
        intermediate_size=18432,
        moe_intermediate_size=2048,
        num_hidden_layers=61,
        num_attention_heads=64,
        num_key_value_heads=64,
        n_routed_experts=384,
        n_shared_experts=1,
        num_experts_per_tok=8,
        first_k_dense_replace=1,
        kv_lora_rank=512,
        q_lora_rank=1536,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        vocab_size=163840,
        rms_norm_eps=1e-5,
        rope_theta=50000.0,
        max_position_embeddings=262144,
        scoring_func="sigmoid",
        topk_method="noaux_tc",
        quantization_config=copy.deepcopy(_QUANT),
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def _wrapper_config(text=None, **overrides):
    cfg = types.SimpleNamespace(
        architectures=[ARCH],
        model_type="kimi_k25",
        text_config=_text_config() if text is None else text,
        vision_config={"hidden_size": 1152},
        tie_word_embeddings=False,
        dtype="bfloat16",
        _name_or_path="moonshotai/Kimi-K2.7-Code",
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


class TestRegistryPlacement(unittest.TestCase):
    """Advertised as servable, and declared a wrapper."""

    def test_is_supported(self):
        from tnd.models import SUPPORTED_ARCHITECTURES

        self.assertIn(ARCH, SUPPORTED_ARCHITECTURES)

    def test_no_longer_refusing(self):
        from tnd.models import REFUSING_ARCHITECTURES

        self.assertNotIn(ARCH, REFUSING_ARCHITECTURES)

    def test_declared_a_wrapper(self):
        from tnd.models import WRAPPER_ARCHITECTURES

        self.assertIn(ARCH, WRAPPER_ARCHITECTURES)

    def test_unwrap_resolves(self):
        from tnd.models import get_text_tower_unwrap

        self.assertTrue(callable(get_text_tower_unwrap(ARCH)))

    def test_plain_architectures_have_no_unwrap(self):
        """None means 'already a text config' and must not be an error."""
        from tnd.models import get_text_tower_unwrap

        for arch in ("LlamaForCausalLM", "DeepseekV3ForCausalLM", "BertModel"):
            with self.subTest(arch=arch):
                self.assertIsNone(get_text_tower_unwrap(arch))


class TestUnwrap(unittest.TestCase):
    def test_returns_the_text_tower(self):
        from tnd.models.kimi_k25 import unwrap_text_config

        got = unwrap_text_config(_wrapper_config())
        self.assertEqual(got.architecture, "DeepseekV3ForCausalLM")
        self.assertEqual(got.config.num_hidden_layers, 61)
        self.assertEqual(got.config.n_routed_experts, 384)

    def test_prefix_and_drops(self):
        from tnd.models.kimi_k25 import unwrap_text_config

        got = unwrap_text_config(_wrapper_config())
        self.assertEqual(got.prefix, "language_model.")
        self.assertEqual(
            got.drop_prefixes, ("vision_tower.", "mm_projector.")
        )

    def test_carries_down_name_and_tying(self):
        """load_model reads these off the object it gets back."""
        from tnd.models.kimi_k25 import unwrap_text_config

        text = _text_config()
        for attr in ("_name_or_path", "tie_word_embeddings"):
            if hasattr(text, attr):
                delattr(text, attr)
        got = unwrap_text_config(_wrapper_config(text=text))
        self.assertEqual(got.config._name_or_path, "moonshotai/Kimi-K2.7-Code")
        self.assertIs(got.config.tie_word_embeddings, False)

    def test_does_not_override_what_the_tower_states(self):
        from tnd.models.kimi_k25 import unwrap_text_config

        text = _text_config(_name_or_path="the-tower-said-this")
        got = unwrap_text_config(_wrapper_config(text=text))
        self.assertEqual(got.config._name_or_path, "the-tower-said-this")

    def test_refuses_without_a_text_config(self):
        from tnd.models.kimi_k25 import unwrap_text_config

        with self.assertRaises(NotImplementedError) as ctx:
            unwrap_text_config(_wrapper_config(text_config=None))
        self.assertIn("no `text_config`", str(ctx.exception))

    def test_refuses_an_unimplemented_text_tower(self):
        from tnd.models.kimi_k25 import unwrap_text_config

        text = _text_config(architectures=["SomeFutureForCausalLM"])
        with self.assertRaises(NotImplementedError) as ctx:
            unwrap_text_config(_wrapper_config(text=text))
        self.assertIn("SomeFutureForCausalLM", str(ctx.exception))

    def test_refuses_asymmetric_experts(self):
        """Asymmetric carries a packed zero-point nothing here unpacks."""
        from tnd.models.kimi_k25 import unwrap_text_config

        q = copy.deepcopy(_QUANT)
        q["config_groups"]["group_0"]["weights"]["symmetric"] = False
        text = _text_config(quantization_config=q)
        with self.assertRaises(NotImplementedError) as ctx:
            unwrap_text_config(_wrapper_config(text=text))
        self.assertIn("symmetric", str(ctx.exception))

    def test_unquantized_tower_is_fine(self):
        """The wrapper is not inherently quantized; a bf16 Kimi would load."""
        from tnd.models.kimi_k25 import unwrap_text_config

        text = _text_config(quantization_config=None)
        got = unwrap_text_config(_wrapper_config(text=text))
        self.assertEqual(got.architecture, "DeepseekV3ForCausalLM")

    def test_no_gaps_on_the_real_config(self):
        from tnd.models.kimi_k25 import kimi_k25_missing_capabilities

        self.assertEqual(kimi_k25_missing_capabilities(_wrapper_config()), [])


class TestRemap(unittest.TestCase):
    """Stripping happens before every other arm of _remap_key."""

    def setUp(self):
        from tnd.model_loader import _remap_key

        self.remap = _remap_key
        self.prefix = "language_model."
        self.drops = ("vision_tower.", "mm_projector.")

    def _map(self, key, tnd_keys=None):
        return self.remap(key, tnd_keys, self.prefix, self.drops)

    def test_strips_to_the_deepseek_layout(self):
        cases = {
            "language_model.model.embed_tokens.weight": "embed_tokens.weight",
            "language_model.model.norm.weight": "norm.weight",
            "language_model.lm_head.weight": "lm_head.weight",
            "language_model.model.layers.3.input_layernorm.weight":
                "layers.3.input_layernorm.weight",
            "language_model.model.layers.3.self_attn.kv_b_proj.weight":
                "layers.3.self_attn.kv_b_proj.weight",
            "language_model.model.layers.3.mlp.gate.weight":
                "layers.3.mlp.gate.weight",
        }
        for hf, want in cases.items():
            with self.subTest(hf=hf):
                self.assertEqual(self._map(hf)[0], want)

    def test_mla_q_proj_is_not_swept_into_qkv(self):
        """MLA has no fused qkv; a stripped key must still map 1:1."""
        got, role = self._map(
            "language_model.model.layers.3.self_attn.q_a_proj.weight",
            frozenset({"layers.3.self_attn.q_a_proj.weight"}),
        )
        self.assertEqual(got, "layers.3.self_attn.q_a_proj.weight")
        self.assertIsNone(role)

    def test_expert_gate_up_still_fuses(self):
        """Stripping must not disturb the gate/up fusion below it."""
        got, role = self._map(
            "language_model.model.layers.3.mlp.shared_experts.gate_proj.weight"
        )
        self.assertEqual(
            got, "layers.3.mlp.shared_experts.gate_up_proj.weight"
        )
        self.assertEqual(role, "gate")

    def test_drops_non_text_towers(self):
        for key in (
            "vision_tower.encoder.layers.0.attn.q_proj.weight",
            "mm_projector.linear_1.weight",
        ):
            with self.subTest(key=key):
                self.assertEqual(self._map(key), (None, None))

    def test_unprefixed_key_gets_no_target(self):
        """An unexpected fourth tower must not be mapped onto the text model."""
        self.assertEqual(self._map("audio_tower.layers.0.weight"), (None, None))

    def test_no_prefix_means_unchanged_behaviour(self):
        """Every non-wrapper checkpoint must map exactly as before."""
        from tnd.model_loader import _remap_key

        for key in (
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.o_proj.weight",
            "lm_head.weight",
            "bert.encoder.layer.0.attention.self.query.weight",
        ):
            with self.subTest(key=key):
                self.assertEqual(_remap_key(key), _remap_key(key, None, None, ()))


class TestDeliberateSkipCount(unittest.TestCase):
    def test_towers_are_counted_not_silent(self):
        from tnd.model_loader import _classify_deliberate_skip

        drops = ("vision_tower.", "mm_projector.")
        self.assertEqual(
            _classify_deliberate_skip("vision_tower.x.weight", 61, drops),
            "wrapper_tower",
        )
        self.assertEqual(
            _classify_deliberate_skip("mm_projector.linear_1.weight", 61, drops),
            "wrapper_tower",
        )

    def test_text_tensors_are_not_classified_as_towers(self):
        from tnd.model_loader import _classify_deliberate_skip

        self.assertIsNone(
            _classify_deliberate_skip(
                "model.layers.3.self_attn.o_proj.weight", 61,
                ("vision_tower.", "mm_projector."),
            )
        )

    def test_existing_categories_unchanged_without_drops(self):
        from tnd.model_loader import _classify_deliberate_skip

        self.assertEqual(_classify_deliberate_skip("mtp.0.weight", 61), "mtp")
        self.assertEqual(
            _classify_deliberate_skip("model.layers.99.weight", 61), "mtp"
        )


class TestCheckpointQuantGate(unittest.TestCase):
    def test_reads_quant_config_nested_in_text_config(self):
        from tnd.model_loader import _checkpoint_quant_config

        raw = {"text_config": {"quantization_config": _QUANT}}
        self.assertEqual(
            _checkpoint_quant_config(raw)["quant_method"], "compressed-tensors"
        )

    def test_top_level_wins_when_both_present(self):
        from tnd.model_loader import _checkpoint_quant_config

        raw = {
            "quantization_config": {"quant_method": "fp8"},
            "text_config": {"quantization_config": _QUANT},
        }
        self.assertEqual(_checkpoint_quant_config(raw)["quant_method"], "fp8")

    def test_unquantized_stays_none(self):
        from tnd.model_loader import _checkpoint_quant_config

        self.assertIsNone(_checkpoint_quant_config({"text_config": {}}))
        self.assertIsNone(_checkpoint_quant_config({}))

    def test_kimi_passes_the_gate(self):
        from tnd.model_loader import _reject_unsupported_checkpoint_quant

        raw = {
            "architectures": [ARCH],
            "text_config": {"quantization_config": copy.deepcopy(_QUANT)},
        }
        _reject_unsupported_checkpoint_quant(raw, "moonshotai/Kimi-K2.7-Code")

    def test_asymmetric_still_refused_and_names_the_width(self):
        from tnd.model_loader import _reject_unsupported_checkpoint_quant

        q = copy.deepcopy(_QUANT)
        q["config_groups"]["group_0"]["weights"]["symmetric"] = False
        raw = {"text_config": {"quantization_config": q}}
        with self.assertRaises(RuntimeError) as ctx:
            _reject_unsupported_checkpoint_quant(raw, "some/model")
        self.assertIn("4-bit weights", str(ctx.exception))

    def test_nvfp4_still_refused(self):
        """The 17-minute GLM-5.2-NVFP4 failure must stay prevented."""
        from tnd.model_loader import _reject_unsupported_checkpoint_quant

        raw = {
            "quantization_config": {
                "quant_method": "modelopt",
                "config_groups": {
                    "group_0": {"weights": {"num_bits": 4, "group_size": 16}}
                },
            }
        }
        with self.assertRaises(RuntimeError) as ctx:
            _reject_unsupported_checkpoint_quant(raw, "nvidia/GLM-5.2-NVFP4")
        self.assertIn("modelopt", str(ctx.exception))

    def test_other_compressed_tensors_formats_still_refused(self):
        from tnd.model_loader import _reject_unsupported_checkpoint_quant

        q = copy.deepcopy(_QUANT)
        q["format"] = "int-quantized"
        raw = {"text_config": {"quantization_config": q}}
        with self.assertRaises(RuntimeError):
            _reject_unsupported_checkpoint_quant(raw, "some/model")

    def test_fp8_unaffected(self):
        from tnd.model_loader import _reject_unsupported_checkpoint_quant

        raw = {
            "quantization_config": {
                "quant_method": "fp8", "weight_block_size": [128, 128],
            }
        }
        _reject_unsupported_checkpoint_quant(raw, "zai-org/GLM-5.2-FP8")


if __name__ == "__main__":
    unittest.main()
