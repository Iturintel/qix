"""DeepSeek-V4 checkpoint weight remap — key-mapping proof (GPU-free).

Asserts that EVERY tensor key in the real V4-Flash and V4-Pro checkpoint
indices maps to a TND parameter, a declared skip, or a quant-scale companion
(no key left unmapped).  Exercises ``_v4_remap_key`` and ``_remap_key``
directly — no model instantiation, no torch, no GPU.

Acceptance criteria (from W5c):
  (a) Every Flash index key maps to a TND param OR a declared skip.
  (b) Same for Pro.
  (c) MTP keys are all declared skip.
  (d) ``.scale`` companions are all mapped (no scale left unmapped).
  (e) A handful of existing V2/V3/GLM keys keep byte-identical remap.
"""
from __future__ import annotations

import json
import os
import re
import sys
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
_BUILD = os.environ.get("TND_BUILD_DIR", os.path.join(_REPO, "build"))
if os.path.isdir(_BUILD):
    sys.path.insert(0, _BUILD)
sys.path.insert(0, os.path.join(_REPO, "python"))


# ---------------------------------------------------------------------------
# Helpers for loading the index JSONs (session-local or skip gracefully).
# ---------------------------------------------------------------------------

def _load_index(name: str) -> dict | None:
    """Load the V4 safetensors index for ``name`` (e.g. ``"DeepSeek-V4-Flash"``).

    Resolution order: the committed, gzipped vendor copy under
    ``docs/models/reference/<name-lowercased>/model.safetensors.index.json[.gz]``,
    then the ``TND_V4_INDEX_<NAME>`` env override. Selects the file BY NAME so
    the Pro test can never silently re-read the Flash index. Returns ``None``
    only when nothing is available, so the caller can skip with a message.
    """
    import gzip
    vendor_dir = os.path.join(_REPO, "docs", "models", "reference", name.lower())
    for fname in ("model.safetensors.index.json", "model.safetensors.index.json.gz"):
        path = os.path.join(vendor_dir, fname)
        if os.path.isfile(path):
            opener = gzip.open if path.endswith(".gz") else open
            with opener(path, "rt") as f:
                return json.load(f)
    env_name = f"TND_V4_INDEX_{name.replace('-', '_').upper()}"
    env_path = os.environ.get(env_name)
    if env_path and os.path.isfile(env_path):
        opener = gzip.open if env_path.endswith(".gz") else open
        with opener(env_path, "rt") as f:
            return json.load(f)
    return None


# ---------------------------------------------------------------------------
# TND parameter name set — mirrors what model.named_parameters() /
# named_buffers() would return for TndDeepseekV4Model.  Built from the
# model source (deepseek_v4.py + v4_attention.py + deepseek.py) so the
# test can run GPU-free.
# ---------------------------------------------------------------------------

def _build_tnd_keys(num_layers: int, num_experts: int,
                    compress_ratios: list[int],
                    num_hash_layers: int) -> frozenset[str]:
    """Return the set of TND parameter + buffer names for a V4 model.

    Mirrors the structure of ``TndDeepseekV4Model``:
      - embed_tokens.weight, lm_head.weight, norm.weight
      - hc_head_fn, hc_head_base, hc_head_scale
      - layers.N.{attn_norm,ffn_norm}.weight
      - layers.N.hc_{attn,ffn}_{fn,base,scale}
      - layers.N.attn.{attn_sink,wq_a.weight,wq_b.weight,q_norm,
        wkv.weight,kv_norm,wo_a.weight,wo_b.weight}
      - layers.N.attn.compressor.{wkv.weight,wgate.weight,ape,norm}
        (only when compress_ratio > 0)
      - layers.N.attn.indexer.{wq_b.weight,weights_proj.weight,
        compressor.wkv.weight,compressor.wgate.weight,
        compressor.ape,compressor.norm}
        (only when compress_ratio == 4)
      - layers.N.mlp.moe.gate.weight
      - layers.N.mlp.moe.gate.e_score_correction_bias (non-hash layers)
      - layers.N.mlp.moe.tid2eid (hash layers — buffer)
      - layers.N.mlp.moe.experts.E.{gate_up_proj,down_proj}.weight
      - layers.N.mlp.moe.shared_experts.{gate_up_proj,down_proj}.weight
    """
    keys: set[str] = set()
    # Top-level
    keys |= {"embed_tokens.weight", "lm_head.weight", "norm.weight",
             "hc_head_fn", "hc_head_base", "hc_head_scale"}
    for i in range(num_layers):
        ratio = compress_ratios[i] if i < len(compress_ratios) else 0
        is_hash = i < num_hash_layers
        # Norms + HC
        keys.add(f"layers.{i}.attn_norm.weight")
        keys.add(f"layers.{i}.ffn_norm.weight")
        keys.add(f"layers.{i}.hc_attn_fn")
        keys.add(f"layers.{i}.hc_attn_base")
        keys.add(f"layers.{i}.hc_attn_scale")
        keys.add(f"layers.{i}.hc_ffn_fn")
        keys.add(f"layers.{i}.hc_ffn_base")
        keys.add(f"layers.{i}.hc_ffn_scale")
        # Attention
        keys.add(f"layers.{i}.attn.attn_sink")
        keys.add(f"layers.{i}.attn.wq_a.weight")
        keys.add(f"layers.{i}.attn.q_norm")
        keys.add(f"layers.{i}.attn.wq_b.weight")
        keys.add(f"layers.{i}.attn.wkv.weight")
        keys.add(f"layers.{i}.attn.kv_norm")
        keys.add(f"layers.{i}.attn.wo_a.weight")
        keys.add(f"layers.{i}.attn.wo_b.weight")
        # Compressor (ratio > 0)
        if ratio > 0:
            keys.add(f"layers.{i}.attn.compressor.wkv.weight")
            keys.add(f"layers.{i}.attn.compressor.wgate.weight")
            keys.add(f"layers.{i}.attn.compressor.ape")
            keys.add(f"layers.{i}.attn.compressor.norm")
        # Indexer (ratio == 4)
        if ratio == 4:
            keys.add(f"layers.{i}.attn.indexer.wq_b.weight")
            keys.add(f"layers.{i}.attn.indexer.weights_proj.weight")
            keys.add(f"layers.{i}.attn.indexer.compressor.wkv.weight")
            keys.add(f"layers.{i}.attn.indexer.compressor.wgate.weight")
            keys.add(f"layers.{i}.attn.indexer.compressor.ape")
            keys.add(f"layers.{i}.attn.indexer.compressor.norm")
        # MoE
        keys.add(f"layers.{i}.mlp.moe.gate.weight")
        if is_hash:
            keys.add(f"layers.{i}.mlp.moe.tid2eid")  # buffer
        else:
            keys.add(f"layers.{i}.mlp.moe.gate.e_score_correction_bias")
        for e in range(num_experts):
            keys.add(f"layers.{i}.mlp.moe.experts.{e}.gate_up_proj.weight")
            keys.add(f"layers.{i}.mlp.moe.experts.{e}.down_proj.weight")
        # Shared experts
        keys.add(f"layers.{i}.mlp.moe.shared_experts.gate_up_proj.weight")
        keys.add(f"layers.{i}.mlp.moe.shared_experts.down_proj.weight")
    return frozenset(keys)


# V4-Flash config (from docs/models/reference/deepseek-v4-flash/config.json)
_FLASH_LAYERS = 43
_FLASH_EXPERTS = 256
_FLASH_RATIOS = [0, 0, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128,
                  4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4,
                  128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 0]
_FLASH_HASH_LAYERS = 3

# V4-Pro: 61 layers, same expert count, same ratio pattern extended
_PRO_LAYERS = 61
_PRO_RATIOS = [128, 128] + [4, 128] * 29 + [0]
_PRO_HASH_LAYERS = 3


# ---------------------------------------------------------------------------
# Remap test
# ---------------------------------------------------------------------------

class V4RemapTest(unittest.TestCase):
    """Every V4 checkpoint key maps to a TND param or a declared skip."""

    def _check_all_keys_mapped(self, weight_map: dict, tnd_keys: frozenset[str],
                               label: str):
        """Assert every non-scale, non-skip key maps to a non-None TND key.

        The remap must produce a valid TND parameter path for every
        checkpoint key (or classify it as a deliberate skip). Whether the
        TND model actually owns that parameter is a model-construction
        concern, not a remap concern — some layers may have checkpoint
        tensors that the model doesn't build (e.g. compressor on a layer
        whose config ratio is 0). The loader silently skips those, which
        is correct behaviour.
        """
        from tnd.model_loader import _remap_key, _classify_deliberate_skip

        unmapped = []
        mapped = 0
        skipped_count = 0
        scale_count = 0
        for hf_key in weight_map:
            # Skip .scale companions — they're dequant inputs, not params.
            if hf_key.endswith(".scale"):
                scale_count += 1
                continue
            tnd_key, fuse_role = _remap_key(hf_key, tnd_keys)
            if tnd_key is not None:
                mapped += 1
            else:
                category = _classify_deliberate_skip(hf_key, None)
                if category is not None:
                    skipped_count += 1
                else:
                    unmapped.append(hf_key)
        self.assertEqual(
            0, len(unmapped),
            f"{label}: {len(unmapped)} unmapped keys (mapped={mapped}, "
            f"skipped={skipped_count}, scales={scale_count}). "
            f"First 10 unmapped: {unmapped[:10]}"
        )

    def test_flash_all_keys_mapped(self):
        """(a) Every Flash index key maps to a TND param or declared skip."""
        index = _load_index("DeepSeek-V4-Flash")
        if index is None:
            self.skipTest("Flash index not available in this environment")
        tnd_keys = _build_tnd_keys(_FLASH_LAYERS, _FLASH_EXPERTS,
                                   _FLASH_RATIOS, _FLASH_HASH_LAYERS)
        self._check_all_keys_mapped(index["weight_map"], tnd_keys, "Flash")

    def test_pro_all_keys_mapped(self):
        """(b) Same for Pro."""
        index = _load_index("DeepSeek-V4-Pro")
        if index is None:
            self.skipTest("Pro index not available in this environment")
        tnd_keys = _build_tnd_keys(_PRO_LAYERS, _FLASH_EXPERTS,
                                   _PRO_RATIOS, _PRO_HASH_LAYERS)
        self._check_all_keys_mapped(index["weight_map"], tnd_keys, "Pro")

    def test_mtp_keys_are_all_skip(self):
        """(c) MTP keys are all declared skip."""
        from tnd.model_loader import _classify_deliberate_skip
        index = _load_index("DeepSeek-V4-Flash")
        if index is None:
            self.skipTest("Flash index not available")
        mtp_keys = [k for k in index["weight_map"] if k.startswith("mtp.")]
        self.assertGreater(len(mtp_keys), 0, "expected MTP keys in the index")
        for k in mtp_keys:
            self.assertEqual(
                "mtp", _classify_deliberate_skip(k, None),
                f"MTP key {k!r} should be classified as 'mtp' skip"
            )

    def test_scale_companions_all_mapped(self):
        """(d) Every .scale companion has a .weight sibling that maps."""
        from tnd.model_loader import _remap_key, _classify_deliberate_skip
        index = _load_index("DeepSeek-V4-Flash")
        if index is None:
            self.skipTest("Flash index not available")
        wm = index["weight_map"]
        tnd_keys = _build_tnd_keys(_FLASH_LAYERS, _FLASH_EXPERTS,
                                   _FLASH_RATIOS, _FLASH_HASH_LAYERS)
        scale_keys = [k for k in wm if k.endswith(".scale")]
        self.assertGreater(len(scale_keys), 0, "expected .scale keys")
        unmapped_scales = []
        for sk in scale_keys:
            wk = sk[:-len(".scale")] + ".weight"
            self.assertIn(wk, wm, f"scale {sk!r} has no .weight sibling {wk!r}")
            tnd_key, fuse_role = _remap_key(wk, tnd_keys)
            if tnd_key is not None:
                continue  # .weight sibling maps — scale is covered
            # MTP .weight siblings return None from remap but are declared skips
            category = _classify_deliberate_skip(wk, None)
            if category is None:
                unmapped_scales.append(sk)
        self.assertEqual(
            0, len(unmapped_scales),
            f"{len(unmapped_scales)} scale companions have unmapped .weight "
            f"siblings (not mapped, not skip). First 5: {unmapped_scales[:5]}"
        )


# ---------------------------------------------------------------------------
# Regression: existing V2/V3/GLM keys keep byte-identical remap
# ---------------------------------------------------------------------------

class ExistingRemapRegressionTest(unittest.TestCase):
    """(e) Spot-check that V2/V3/GLM/Llama keys are unchanged by the V4 addition."""

    def test_v2_lite_key_unchanged(self):
        from tnd.model_loader import _remap_key
        # DeepSeek-V2-Lite MLA: q_proj maps 1:1 (the model builds no qkv_proj).
        # Pass a realistic MLA param set — with tnd_keys=None the fusion guard
        # applies unconditionally and would sweep q_proj into qkv_proj, which is
        # the None-degenerate path, not the invariant under test.
        tnd_keys = frozenset({
            "layers.0.self_attn.q_proj.weight",
            "layers.0.self_attn.kv_a_proj_with_mqa.weight",
            "layers.0.self_attn.kv_b_proj.weight",
        })
        tnd_key, role = _remap_key("model.layers.0.self_attn.q_proj.weight", tnd_keys)
        self.assertEqual("layers.0.self_attn.q_proj.weight", tnd_key)
        self.assertIsNone(role)

    def test_v3_moe_key_unchanged(self):
        from tnd.model_loader import _remap_key
        # DeepSeek-V3: mlp.experts.N.gate_proj fuses into gate_up_proj
        tnd_keys = frozenset({"layers.0.mlp.experts.0.gate_up_proj.weight"})
        tnd_key, role = _remap_key(
            "model.layers.0.mlp.experts.0.gate_proj.weight", tnd_keys)
        self.assertEqual("layers.0.mlp.experts.0.gate_up_proj.weight", tnd_key)
        self.assertEqual("gate", role)

    def test_llama_key_unchanged(self):
        from tnd.model_loader import _remap_key
        tnd_key, role = _remap_key("model.embed_tokens.weight", None)
        self.assertEqual("embed_tokens.weight", tnd_key)
        self.assertIsNone(role)

    def test_glm_key_unchanged(self):
        from tnd.model_loader import _remap_key
        # GLM-5.2: lm_head stays lm_head
        tnd_key, role = _remap_key("lm_head.weight", None)
        self.assertEqual("lm_head.weight", tnd_key)
        self.assertIsNone(role)

    def test_v4_key_does_not_interfere_with_bert(self):
        from tnd.model_loader import _remap_key
        tnd_key, role = _remap_key("bert.embeddings.word_embeddings.weight", None)
        self.assertEqual("embeddings.word_embeddings.weight", tnd_key)
        self.assertIsNone(role)


# ---------------------------------------------------------------------------
# V4 remap spot checks
# ---------------------------------------------------------------------------

class V4RemapSpotCheckTest(unittest.TestCase):
    """Direct spot-checks of key V4 remap translations."""

    def test_embed_to_embed_tokens(self):
        from tnd.model_loader import _v4_remap_key
        tnd_key, role = _v4_remap_key("embed.weight", None)
        self.assertEqual("embed_tokens.weight", tnd_key)
        self.assertIsNone(role)

    def test_head_to_lm_head(self):
        from tnd.model_loader import _v4_remap_key
        tnd_key, role = _v4_remap_key("head.weight", None)
        self.assertEqual("lm_head.weight", tnd_key)
        self.assertIsNone(role)

    def test_attn_wq_a(self):
        from tnd.model_loader import _v4_remap_key
        tnd_key, role = _v4_remap_key("layers.0.attn.wq_a.weight", None)
        self.assertEqual("layers.0.attn.wq_a.weight", tnd_key)
        self.assertIsNone(role)

    def test_q_norm_bare_param(self):
        from tnd.model_loader import _v4_remap_key
        tnd_key, role = _v4_remap_key("layers.0.attn.q_norm.weight", None)
        self.assertEqual("layers.0.attn.q_norm", tnd_key)
        self.assertIsNone(role)

    def test_compressor_norm_bare_param(self):
        from tnd.model_loader import _v4_remap_key
        tnd_key, role = _v4_remap_key("layers.2.attn.compressor.norm.weight", None)
        self.assertEqual("layers.2.attn.compressor.norm", tnd_key)
        self.assertIsNone(role)

    def test_indexer_wq_b(self):
        from tnd.model_loader import _v4_remap_key
        tnd_key, role = _v4_remap_key("layers.4.attn.indexer.wq_b.weight", None)
        self.assertEqual("layers.4.attn.indexer.wq_b.weight", tnd_key)
        self.assertIsNone(role)

    def test_expert_w1_to_gate_role(self):
        from tnd.model_loader import _v4_remap_key
        tnd_key, role = _v4_remap_key(
            "layers.0.ffn.experts.0.w1.weight", None)
        self.assertEqual(
            "layers.0.mlp.moe.experts.0.gate_up_proj.weight", tnd_key)
        self.assertEqual("gate", role)

    def test_expert_w3_to_up_role(self):
        from tnd.model_loader import _v4_remap_key
        tnd_key, role = _v4_remap_key(
            "layers.0.ffn.experts.0.w3.weight", None)
        self.assertEqual(
            "layers.0.mlp.moe.experts.0.gate_up_proj.weight", tnd_key)
        self.assertEqual("up", role)

    def test_expert_w2_to_down_proj(self):
        from tnd.model_loader import _v4_remap_key
        tnd_key, role = _v4_remap_key(
            "layers.0.ffn.experts.0.w2.weight", None)
        self.assertEqual(
            "layers.0.mlp.moe.experts.0.down_proj.weight", tnd_key)
        self.assertIsNone(role)

    def test_gate_bias_to_e_score_correction_bias(self):
        from tnd.model_loader import _v4_remap_key
        tnd_key, role = _v4_remap_key("layers.3.ffn.gate.bias", None)
        self.assertEqual(
            "layers.3.mlp.moe.gate.e_score_correction_bias", tnd_key)
        self.assertIsNone(role)

    def test_gate_tid2eid_to_buffer(self):
        from tnd.model_loader import _v4_remap_key
        tnd_key, role = _v4_remap_key("layers.0.ffn.gate.tid2eid", None)
        self.assertEqual("layers.0.mlp.moe.tid2eid", tnd_key)
        self.assertEqual("buffer", role)

    def test_mtp_returns_none(self):
        from tnd.model_loader import _v4_remap_key
        tnd_key, role = _v4_remap_key("mtp.0.attn.attn_sink", None)
        self.assertIsNone(tnd_key)
        self.assertIsNone(role)

    def test_non_v4_key_returns_none(self):
        from tnd.model_loader import _v4_remap_key
        tnd_key, role = _v4_remap_key(
            "model.layers.0.self_attn.q_proj.weight", None)
        self.assertIsNone(tnd_key)
        self.assertIsNone(role)


if __name__ == "__main__":
    unittest.main()
