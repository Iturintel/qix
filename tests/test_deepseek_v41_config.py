"""DeepSeek-V4.1: TND reads its config, works out each layer's role, and refuses.

The fixtures are the two config files shipped in deepseek-ai/DeepSeek-V4.1-Flash
(MIT licence), copied unchanged on 2026-10-11:

- ``tests/fixtures/deepseek_v41/config.json``: the Hugging Face config, nested
  under ``text_config``, Hugging Face field names.
- ``tests/fixtures/deepseek_v41/inference_config.json``: ``inference/config.json``,
  the reference implementation's own ``ModelArgs`` in its own field names.

Comparing the parse of the first with the second checks the renames against the
checkpoint's authors, not against our reading of them.

What these tests pin:
1. ``V41Config.from_dict(config.json)`` equals ``inference/config.json`` on every
   shared field.
2. ``layer_roles`` reproduces the reference's source/reader rules
   (``SharedAttentionRuntime``) on the real 43-entry ``compress_ratios``.
3. 890 bytes of compressed KV and index keys per token.
4. ``load_model``, ``LLM`` and ``tnd.serve`` refuse V4.1 before AutoConfig, with
   the work list. The registry lists it as refusing, never as servable.
5. The V4 checks no longer match V4.1.

    python3 -m pytest tests/test_deepseek_v41_config.py -v
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_REPO, "python"))

from tnd.models.deepseek_v41 import (  # noqa: E402
    V41Config,
    is_deepseek_v4,
    is_deepseek_v41,
    kv_bytes_per_token,
    layer_roles,
    missing_capabilities,
    refuse_deepseek_v41,
    refuse_deepseek_v41_dir,
)

_FIX = os.path.join(_HERE, "fixtures", "deepseek_v41")


def _hf() -> dict:
    with open(os.path.join(_FIX, "config.json")) as fh:
        return json.load(fh)


def _ref() -> dict:
    with open(os.path.join(_FIX, "inference_config.json")) as fh:
        return json.load(fh)


def _cfg(**text_overrides) -> V41Config:
    raw = _hf()
    raw["text_config"].update(text_overrides)
    return V41Config.from_dict(raw)


class ConfigMatchesTheReference(unittest.TestCase):
    def test_every_shared_field_equals_inference_config(self):
        cfg = _cfg()
        ref = _ref()
        shared = [k for k in ref if hasattr(cfg, k)]
        self.assertGreaterEqual(len(shared), 50)
        for k in shared:
            want = tuple(ref[k]) if isinstance(ref[k], list) else ref[k]
            self.assertEqual(getattr(cfg, k), want, k)

    def test_quantisation_and_vision_are_read(self):
        cfg = _cfg()
        self.assertEqual(cfg.weight_block_size, (32, 32))
        self.assertEqual(cfg.scale_fmt, "ue8m0")
        self.assertEqual(cfg.expert_dtype, "fp4")
        self.assertTrue(cfg.has_vision)

    def test_a_flat_config_parses_like_the_nested_one(self):
        raw = _hf()
        flat = dict(raw["text_config"])
        flat["quantization_config"] = raw["quantization_config"]
        a, b = V41Config.from_dict(raw), V41Config.from_dict(flat)
        self.assertEqual(a.compress_ratios, b.compress_ratios)
        self.assertEqual(a.weight_block_size, b.weight_block_size)
        self.assertFalse(b.has_vision)

    def test_a_missing_role_field_names_itself(self):
        raw = _hf()
        del raw["text_config"]["kv_source_layer_ids"]
        with self.assertRaisesRegex(ValueError, "kv_source_layers"):
            V41Config.from_dict(raw)

    def test_a_non_integer_layer_id_is_refused(self):
        raw = _hf()
        raw["text_config"]["kv_source_layer_ids"] = [2, "8"]
        with self.assertRaisesRegex(ValueError, "not an integer"):
            V41Config.from_dict(raw)


class LayerRolesOnTheRealConfig(unittest.TestCase):
    def setUp(self):
        self.roles = layer_roles(_cfg())

    def test_one_role_per_ratio_entry(self):
        self.assertEqual(len(self.roles), 43)
        self.assertEqual([r.layer for r in self.roles if r.is_draft], [40, 41, 42])

    def test_window_only_layers(self):
        for layer in (0, 1, 40, 41, 42):
            r = self.roles[layer]
            self.assertEqual(r.ratio, 0)
            self.assertIsNone(r.kv_from)
            self.assertIsNone(r.topk_from)

    def test_each_compressed_layer_reads_the_last_kv_source(self):
        want = {**{l: 2 for l in range(2, 8)}, **{l: 8 for l in range(8, 14)},
                **{l: 14 for l in range(14, 20)}, **{l: 20 for l in range(20, 40)}}
        self.assertEqual({r.layer: r.kv_from for r in self.roles if r.kv_from is not None}, want)
        self.assertEqual([r.layer for r in self.roles if r.kv_source], [2, 8, 14, 20])

    def test_selection_sources_and_reuse(self):
        self.assertEqual([r.layer for r in self.roles if r.index_source],
                         [2, 8, 14, 20, 24, 28, 32, 36])
        self.assertEqual(self.roles[23].topk_from, 20)
        self.assertEqual(self.roles[27].topk_from, 24)
        self.assertEqual(self.roles[39].topk_from, 36)
        self.assertEqual(self.roles[19].topk_from, 14)

    def test_index_keys_come_from_layers_that_are_both_sources(self):
        keys = {r.layer: r.index_keys_from for r in self.roles if r.index_source}
        self.assertEqual(keys, {2: 2, 8: 8, 14: 14, 20: 20, 24: 20, 28: 20, 32: 20, 36: 20})

    def test_candidates(self):
        self.assertEqual([r.layer for r in self.roles if r.candidate_source], [20])
        self.assertEqual([r.layer for r in self.roles if r.uses_candidates], [24, 28, 32, 36])

    def test_engram_and_draft_targets(self):
        self.assertEqual([r.layer for r in self.roles if r.engram], [1, 14])
        self.assertEqual([r.layer for r in self.roles if r.dspark_target], [37, 38, 39])

    def test_890_bytes_per_token(self):
        # 288 (layer 20) + 3 x 288 / 2 (layers 2, 8, 14) + 68 + 3 x 68 / 2
        self.assertEqual(kv_bytes_per_token(_cfg()), 890.0)


# sha256 of both files at DeepSeek-V4.1-Flash-1017 @ 1bae0e1088993b9b82de08f59de5be5a34e42170
# (perf/v41-select-fused ba07e8d6).
_SHA256_1017 = {
    "config.json": "8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879",
    "inference_config.json": "2e84f45cf1dac8c7fcbb200e96667d4b913275690668ed496f24c7747207a809",
}


class The1017Release(unittest.TestCase):
    def test_the_fixtures_are_its_files(self):
        for name, want in _SHA256_1017.items():
            with open(os.path.join(_FIX, name), "rb") as fh:
                self.assertEqual(hashlib.sha256(fh.read()).hexdigest(), want, name)

    def test_decode_selection_layers(self):
        cfg = _cfg()
        self.assertEqual(cfg.compress_ratios, (0, 0) + (2,) * 18 + (1,) * 20 + (0, 0, 0))
        self.assertEqual({r.layer: r.ratio for r in layer_roles(cfg) if r.index_source},
                         {2: 2, 8: 2, 14: 2, 20: 1, 24: 1, 28: 1, 32: 1, 36: 1})
        self.assertEqual(cfg.candidate_source_layer, 20)
        self.assertEqual((cfg.index_topk, cfg.window_size), (512, 128))
        self.assertEqual((cfg.candidate_topk_blocks, cfg.candidate_block_size), (2048, 8))


class RolesTheReferenceCouldNotRun(unittest.TestCase):
    def test_wrong_number_of_ratios(self):
        with self.assertRaisesRegex(ValueError, "43"):
            layer_roles(_cfg(compress_ratios=[0] * 42))

    def test_a_reader_before_any_source(self):
        ratios = _hf()["text_config"]["compress_ratios"]
        with self.assertRaisesRegex(ValueError, "no KV source"):
            layer_roles(_cfg(compress_ratios=[0, 2] + ratios[2:]))

    def test_a_reader_whose_source_has_another_ratio(self):
        ratios = list(_hf()["text_config"]["compress_ratios"])
        ratios[21] = 2
        with self.assertRaisesRegex(ValueError, "ratio"):
            layer_roles(_cfg(compress_ratios=ratios))

    def test_a_draft_stage_that_compresses(self):
        ratios = list(_hf()["text_config"]["compress_ratios"])
        ratios[41] = 2
        with self.assertRaisesRegex(ValueError, "DSparkAttention"):
            layer_roles(_cfg(compress_ratios=ratios))

    def test_a_candidate_layer_without_an_indexer(self):
        with self.assertRaisesRegex(ValueError, "does not run an indexer"):
            layer_roles(_cfg(candidate_source_layer_id=21))

    def test_a_ratio_run_that_does_not_open_with_an_index_source(self):
        # Layer 20 starts the ratio-1 run. Without its own indexer it would
        # reuse layer 14's ratio-2 selection.
        with self.assertRaisesRegex(ValueError, "would reuse the selection"):
            layer_roles(_cfg(index_source_layer_ids=[2, 8, 14, 24, 28, 32, 36],
                             candidate_source_layer_id=-1))


class TheRefusal(unittest.TestCase):
    def test_it_lists_the_work_in_build_order(self):
        with self.assertRaises(NotImplementedError) as cm:
            refuse_deepseek_v41(_hf(), "deepseek-ai/DeepSeek-V4.1-Flash")
        msg = str(cm.exception)
        # Since 2026-11-25 the list holds only what is not built (FP4 KV storage, DSpark), and
        # the message says how V4.1 is served: TND_V41_SERVE=1, which tnd-serve's profile sets.
        order = ["TND_V41_SERVE=1", "deepseek-v41-flash.json", "FP4", "DSpark",
                 "plan-2026-10-11-v41-flash-model-port.md"]
        pos = [msg.find(s) for s in order]
        self.assertNotIn(-1, pos, msg)
        self.assertEqual(pos, sorted(pos), msg)
        self.assertTrue(msg.startswith("deepseek-ai/DeepSeek-V4.1-Flash: "))

    def test_items_only_when_the_config_asks(self):
        what = " ".join(w for w, _ in missing_capabilities(
            _cfg(engram_layer_ids=[], engram_num_embeddings=[],
                 num_nextn_predict_layers=0, compress_ratios=_hf()["text_config"]["compress_ratios"][:40])))
        self.assertNotIn("Engram", what)
        self.assertNotIn("DSpark", what)

    def test_other_configs_pass_through(self):
        self.assertIsNone(refuse_deepseek_v41({"model_type": "deepseek_v4",
                                               "architectures": ["DeepseekV4ForCausalLM"]}))
        self.assertIsNone(refuse_deepseek_v41({"model_type": "qwen2"}))
        self.assertIsNone(refuse_deepseek_v41([]))

    def test_a_broken_v41_config_is_a_value_error_not_a_refusal(self):
        raw = _hf()
        del raw["text_config"]["compress_ratios"]
        with self.assertRaises(ValueError):
            refuse_deepseek_v41(raw)

    def test_the_server_check_reads_config_json_in_the_model_dir(self):
        with tempfile.TemporaryDirectory() as d:
            refuse_deepseek_v41_dir(d)  # no config.json: nothing to refuse
            with open(os.path.join(d, "config.json"), "w") as fh:
                json.dump(_hf(), fh)
            with self.assertRaises(NotImplementedError):
                refuse_deepseek_v41_dir(d)


class TheEntryPointsRefuseBeforeAutoConfig(unittest.TestCase):
    """transformers 5.18 has no deepseek_v41: AutoConfig must never be reached."""

    def _no_autoconfig(self):
        return mock.patch("transformers.AutoConfig.from_pretrained",
                          side_effect=AssertionError("AutoConfig reached"))

    def _raw(self):
        return mock.patch("transformers.PretrainedConfig.get_config_dict",
                          return_value=(_hf(), {}))

    def test_load_model(self):
        try:
            from tnd import model_loader
        except ImportError as e:  # torch absent on this host
            self.skipTest(f"tnd.model_loader not importable: {e}")
        with self._raw(), self._no_autoconfig():
            with self.assertRaisesRegex(NotImplementedError, "DeepSeek-V4.1"):
                model_loader.load_model("deepseek-ai/DeepSeek-V4.1-Flash", device="cpu")

    def test_llm(self):
        try:
            from tnd.llm import LLM
        except ImportError as e:
            self.skipTest(f"tnd.llm not importable: {e}")
        with self._raw(), self._no_autoconfig(), \
                mock.patch("tnd.llm.Tokenizer"), \
                mock.patch("tnd.llm.AutoConfig.from_pretrained",
                           side_effect=AssertionError("AutoConfig reached")):
            with self.assertRaisesRegex(NotImplementedError, "DeepSeek-V4.1"):
                LLM("deepseek-ai/DeepSeek-V4.1-Flash", device="cpu")


class Registry(unittest.TestCase):
    def test_registered_refusing_and_not_servable(self):
        from tnd.models import (REFUSING_ARCHITECTURES, SUPPORTED_ARCHITECTURES,
                                get_model_class)
        self.assertIn("DeepseekV41ForCausalLM", REFUSING_ARCHITECTURES)
        self.assertNotIn("DeepseekV41ForCausalLM", SUPPORTED_ARCHITECTURES)
        cls = get_model_class("DeepseekV41ForCausalLM")
        with self.assertRaisesRegex(NotImplementedError, "Missing, in build order"):
            cls(_hf())

    def test_a_config_object_is_accepted_too(self):
        from tnd.models.deepseek_v41 import TndDeepseekV41ForCausalLM
        obj = types.SimpleNamespace(to_dict=lambda: copy.deepcopy(_hf()))
        with self.assertRaises(NotImplementedError):
            TndDeepseekV41ForCausalLM(obj)


class TheV4ChecksNoLongerMatchV41(unittest.TestCase):
    def test_predicates(self):
        self.assertTrue(is_deepseek_v41("deepseek_v41"))
        self.assertTrue(is_deepseek_v41("deepseek_v41_text"))
        self.assertTrue(is_deepseek_v41(None, ["DeepseekV41ForCausalLM"]))
        self.assertFalse(is_deepseek_v41("deepseek_v4", ["DeepseekV4ForCausalLM"]))
        # The old expression, mt.startswith("deepseek_v4") or "V4" in arch,
        # says True for both of these.
        self.assertFalse(is_deepseek_v4("deepseek_v41", ["DeepseekV41ForCausalLM"]))
        self.assertFalse(is_deepseek_v4(None, ["DeepseekV41ForCausalLM"]))
        self.assertTrue(is_deepseek_v4("deepseek_v4", ["DeepseekV4ForCausalLM"]))
        self.assertTrue(is_deepseek_v4("", ["DeepseekV4ForCausalLM"]))
        self.assertFalse(is_deepseek_v4("deepseek_v3", ["DeepseekV3ForCausalLM"]))

    def test_the_indexer_policy_does_not_take_the_v4_branch_for_v41(self):
        try:
            from tnd.model_loader import _dsa_indexer_policy
        except ImportError as e:
            self.skipTest(f"tnd.model_loader not importable: {e}")
        # A V4.1-typed config with a ratio-4 layer and an index_topk: the V4
        # branch would call it "required"; it is not a V4 model.
        cfg = types.SimpleNamespace(model_type="deepseek_v41",
                                    architectures=["DeepseekV41ForCausalLM"],
                                    index_topk=512, compress_ratios=[0, 4])
        self.assertEqual(_dsa_indexer_policy(cfg), "optional")


if __name__ == "__main__":
    unittest.main()
