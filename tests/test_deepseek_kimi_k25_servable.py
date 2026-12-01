"""Kimi-K2.5 / K2.7 is servable, and still says why when a checkpoint is not.

Measured against ``moonshotai/Kimi-K2.7-Code`` on 2026-09-23: the checkpoint's
``text_config`` is a ``DeepseekV3ForCausalLM`` TND serves, its 208,550 tensors
are nested under ``language_model.`` beside ``vision_tower.`` and
``mm_projector.``, and its routed experts are compressed-tensors
``pack-quantized`` int4 with ``group_size=32``.

This file used to pin the REFUSAL. The epic that made the model servable
(Kimi K2.5 INT4) turned every one of those
assertions inside out, so the file was rewritten rather than deleted: the
distinctions it was protecting are still the ones that matter, they just point
the other way now. What survives unchanged:

  * **Servable is a property of a CHECKPOINT.** A Kimi-shaped config whose text
    tower TND does not implement, or whose experts are asymmetric, still gets
    an itemised account instead of a crash in the weight loop.
  * **The message must never say "Unsupported architecture".** That was the
    original failure mode — true, and pointing the reader at a missing
    transformer that was not missing.
  * **The module stays torch-free at import.** The benchmark harness's arch
    preflight reads it in an environment with no torch, and an import-time
    ``import torch`` would turn a clean REFUSE/OK verdict into a SKIP.

Unwrap mechanics, key remapping and the pre-download quant gate are pinned in
``tests/test_kimi_k25_unwrap.py``; this file does not duplicate them.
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

_PACK_QUANT = {
    "quant_method": "compressed-tensors",
    "format": "pack-quantized",
    "config_groups": {
        "group_0": {
            "weights": {
                "num_bits": 4,
                "group_size": 32,
                "symmetric": True,
                "strategy": "group",
            },
        },
    },
}


def _k27_config(**overrides):
    """The shape of the real Kimi-K2.7-Code ``config.json``, trimmed."""
    text = types.SimpleNamespace(
        architectures=["DeepseekV3ForCausalLM"],
        model_type="kimi_k2",
        hidden_size=7168,
        num_hidden_layers=61,
        n_routed_experts=384,
        kv_lora_rank=512,
        quantization_config=copy.deepcopy(_PACK_QUANT),
    )
    cfg = types.SimpleNamespace(
        architectures=[ARCH],
        model_type="kimi_k25",
        text_config=text,
        vision_config={},
        _name_or_path="moonshotai/Kimi-K2.7-Code",
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


class TestRegistryPlacement(unittest.TestCase):
    def test_registered(self):
        from tnd.models import REGISTERED_ARCHITECTURES

        self.assertIn(ARCH, REGISTERED_ARCHITECTURES)

    def test_advertised_as_servable(self):
        """A cell reading SUPPORTED_ARCHITECTURES may now schedule Kimi.

        This is the assertion the benchmark harness's arch preflight makes
        (its `arch_support_check.py`); it is the difference between
        REFUSE and OK on a hunt.
        """
        from tnd.models import SUPPORTED_ARCHITECTURES

        self.assertIn(ARCH, SUPPORTED_ARCHITECTURES)

    def test_supported_and_refusing_never_overlap(self):
        """One set is 'can serve', not 'has an entry'. Still true when empty."""
        from tnd.models import REFUSING_ARCHITECTURES, SUPPORTED_ARCHITECTURES

        self.assertEqual(
            set(), set(SUPPORTED_ARCHITECTURES) & set(REFUSING_ARCHITECTURES),
        )

    def test_resolves_to_the_wrapper_class(self):
        from tnd.models import get_model_class

        cls = get_model_class(ARCH)
        self.assertEqual("TndKimiK25ForCausalLM", cls.__name__)


class TestServableCheckpoint(unittest.TestCase):
    def test_the_real_config_has_no_gaps(self):
        from tnd.models.kimi_k25 import kimi_k25_missing_capabilities

        self.assertEqual(kimi_k25_missing_capabilities(_k27_config()), [])

    def test_unquantized_checkpoint_also_loads(self):
        """A bf16 Kimi is not refused for lacking a quantization_config."""
        from tnd.models.kimi_k25 import kimi_k25_missing_capabilities

        cfg = _k27_config()
        del cfg.text_config.quantization_config
        self.assertEqual(kimi_k25_missing_capabilities(cfg), [])

    def test_reads_a_dict_text_config(self):
        """`AutoConfig` is not always present; a raw dict must work too."""
        from tnd.models.kimi_k25 import kimi_k25_missing_capabilities

        cfg = types.SimpleNamespace(
            architectures=[ARCH],
            model_type="kimi_k25",
            text_config={"architectures": ["DeepseekV3ForCausalLM"]},
        )
        self.assertEqual(kimi_k25_missing_capabilities(cfg), [])


class TestRefusalContent(unittest.TestCase):
    """What a genuinely unservable Kimi-shaped checkpoint is told."""

    def _refusal(self, config) -> str:
        from tnd.models.kimi_k25 import unwrap_text_config

        with self.assertRaises(NotImplementedError) as ctx:
            unwrap_text_config(config)
        return str(ctx.exception)

    def test_names_the_model(self):
        cfg = _k27_config()
        del cfg.text_config
        self.assertIn("Kimi-K2.7-Code", self._refusal(cfg))

    def test_reports_a_missing_text_config(self):
        cfg = _k27_config()
        del cfg.text_config
        self.assertIn("no `text_config`", self._refusal(cfg))

    def test_reports_an_unimplemented_text_tower(self):
        cfg = _k27_config()
        cfg.text_config.architectures = ["SomeFutureForCausalLM"]
        msg = self._refusal(cfg)
        self.assertIn("SomeFutureForCausalLM", msg)
        self.assertIn("does not implement", msg)

    def test_reports_an_unreadable_quantization_format(self):
        cfg = _k27_config()
        cfg.text_config.quantization_config["config_groups"]["group_0"][
            "weights"
        ]["symmetric"] = False
        msg = self._refusal(cfg)
        self.assertIn("compressed-tensors", msg)
        self.assertIn("symmetric=False", msg)

    def test_does_not_claim_the_architecture_is_unknown(self):
        """The original failure mode, asserted against directly."""
        cfg = _k27_config()
        del cfg.text_config
        self.assertNotIn("Unsupported architecture", self._refusal(cfg))


class TestTorchFreeFallbackAgrees(unittest.TestCase):
    """The torch-free quant verdict must match the real parser exactly.

    ``kimi_k25._quant_gap`` keeps a dict-reading copy of the acceptance rule
    for the environment where ``tnd.quant.compressed_tensors`` (and therefore
    torch) cannot be imported. Two copies of a rule drift; this pins them
    together across every variant that matters, so a change to the parser that
    is not mirrored here fails loudly.
    """

    def _variants(self):
        base = copy.deepcopy(_PACK_QUANT)
        yield "real", base
        for field, value in (
            ("symmetric", False),
            ("strategy", "channel"),
            ("num_bits", 8),
            ("num_bits", 2),
            ("group_size", 12),
            ("group_size", 64),
        ):
            v = copy.deepcopy(_PACK_QUANT)
            v["config_groups"]["group_0"]["weights"][field] = value
            yield f"{field}={value}", v
        v = copy.deepcopy(_PACK_QUANT)
        v["format"] = "int-quantized"
        yield "format=int-quantized", v
        v = copy.deepcopy(_PACK_QUANT)
        v["quant_method"] = "awq"
        yield "quant_method=awq", v

    def test_fallback_matches_parser(self):
        import tnd.models.kimi_k25 as k25
        from tnd.quant.compressed_tensors import parse_pack_quantized_config

        for label, quant in self._variants():
            with self.subTest(variant=label):
                real_ok = parse_pack_quantized_config(quant) is not None
                # Force the torch-free branch by making the import fail.
                saved = sys.modules.get("tnd.quant.compressed_tensors")
                sys.modules["tnd.quant.compressed_tensors"] = None
                try:
                    fallback_ok = k25._quant_gap(quant) is None
                finally:
                    if saved is None:
                        sys.modules.pop("tnd.quant.compressed_tensors", None)
                    else:
                        sys.modules["tnd.quant.compressed_tensors"] = saved
                self.assertEqual(
                    real_ok, fallback_ok,
                    f"{label}: parser says {real_ok}, torch-free copy says "
                    f"{fallback_ok}",
                )


class TestTorchFree(unittest.TestCase):
    """The harness preflight imports this without torch installed."""

    def test_module_has_no_torch_import(self):
        import ast

        src = os.path.join(_HERE, "..", "python", "tnd", "models", "kimi_k25.py")
        with open(src, encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        # Parse rather than grep: the module's prose mentions torch, and an
        # `assertNotIn("torch", source)` would trip over its own docstring.
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertNotIn("torch", imported)


if __name__ == "__main__":
    unittest.main(verbosity=2)
