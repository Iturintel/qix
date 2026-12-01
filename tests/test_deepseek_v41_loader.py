"""DeepSeek-V4.1 checkpoint keys against the reference model's parameter names.

``tests/fixtures/deepseek_v41/checkpoint_keys.json`` is the real
``model.safetensors.index.json`` key list (96,085 keys, commit ``2cba9e4``) with
each ``.experts.<i>.`` collapsed to ``.experts.{e}.``. The test expands it with
the recorded expert counts, then checks the expansion's sha256 against the real
sorted list's. So everything below runs on the exact checkpoint key set.

What it pins (model plan Phase 1, first gate):
1. Every loadable key names a parameter of the reference model built on the real
   43-layer layout, at tiny width. Every parameter is named by a key.
2. A ``.scale`` key is either a parameter (the Engram tables' scales, which stay
   FP8) or folds into a ``.weight`` key that is a parameter (the bf16 tree).
3. The only skips are 266 vision keys and 43 image-token routing biases.
4. 32x32 FP8 blocks dequantise as weight x 2**(scale - 127), block by block.

    python3 -m pytest tests/test_deepseek_v41_loader.py -v
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

from tnd.models.deepseek_v41_loader import (  # noqa: E402
    LOAD, SKIP, SKIP_VISION, SKIP_VL_BIAS, classify_v41_key, coverage, scale_partner)

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

_FIX = os.path.join(_HERE, "fixtures", "deepseek_v41")


def _checkpoint_keys() -> list[str]:
    with open(os.path.join(_FIX, "checkpoint_keys.json")) as fh:
        fx = json.load(fh)
    out = []
    for k in fx["keys"]:
        if "{e}" in k:
            n = fx["experts_per_mtp_stage"] if k.startswith("mtp.") else fx["experts_per_layer"]
            out += [k.replace("{e}", str(e)) for e in range(n)]
        else:
            out.append(k)
    out.sort()
    digest = hashlib.sha256(("\n".join(out) + "\n").encode()).hexdigest()
    assert len(out) == fx["n_keys"] and digest == fx["sha256_sorted_keys"], \
        "the expanded fixture is not the checkpoint's key list"
    return out


class Classify(unittest.TestCase):
    def test_rules(self):
        self.assertEqual(classify_v41_key("layers.3.attn.wq_a.weight"),
                         (LOAD, "layers.3.attn.wq_a.weight"))
        self.assertEqual(classify_v41_key("layers.3.attn.wq_a.scale"),
                         (LOAD, "layers.3.attn.wq_a.scale"))
        self.assertEqual(scale_partner("layers.3.attn.wq_a.scale"), "layers.3.attn.wq_a.weight")
        self.assertIsNone(scale_partner("layers.3.attn.wq_a.weight"))
        self.assertEqual(classify_v41_key("vision.blocks.0.attn.qkv.weight"), (SKIP, SKIP_VISION))
        self.assertEqual(classify_v41_key("image_newline"), (SKIP, SKIP_VISION))
        self.assertEqual(classify_v41_key("mtp.2.ffn.gate.bias_vl"), (SKIP, SKIP_VL_BIAS))
        self.assertEqual(classify_v41_key("mtp.2.ffn.gate.bias"), (LOAD, "mtp.2.ffn.gate.bias"))

    def test_the_fixture_is_the_real_key_list(self):
        self.assertEqual(len(_checkpoint_keys()), 96085)


@unittest.skipIf(torch is None, "torch not installed")
class CheckpointCoversTheReferenceModel(unittest.TestCase):
    def test_both_directions(self):
        from deepseek_v41_reference import tiny_reference

        with open(os.path.join(_FIX, "config.json")) as fh:
            t = json.load(fh)["text_config"]
        # The real layout and expert counts; tiny widths.
        _, _, tr = tiny_reference(
            n_layers=40, n_mtp_layers=3, compress_ratios=tuple(t["compress_ratios"]),
            kv_source_layers=tuple(t["kv_source_layer_ids"]),
            index_source_layers=tuple(t["index_source_layer_ids"]),
            candidate_source_layer=t["candidate_source_layer_id"],
            engram_layer_ids=(1, 14), engram_num_embeddings=(420, 452),
            dspark_target_layer_ids=(37, 38, 39), dim=64, moe_inter_dim=32,
            n_routed_experts=t["n_routed_experts"], n_activated_experts=6,
            dspark_n_routed_experts=t["dspark_n_routed_experts"],
            dspark_n_activated_experts=3, q_lora_rank=32, o_lora_rank=16,
            max_seq_len=64, max_batch_size=1, engram_max_ngram_size=4,
            engram_n_heads=8, engram_head_dim=32)
        rep = coverage(_checkpoint_keys(), (n for n, _ in tr.named_parameters()))
        self.assertEqual(rep["unmapped"], [])
        self.assertEqual(rep["unfilled"], [])
        self.assertEqual(rep["skipped"], {SKIP_VISION: 266, SKIP_VL_BIAS: 43})
        self.assertEqual(len(rep["loaded"]) + len(rep["folded"]) + 266 + 43, 96085)
        # The Engram tables keep their scales as parameters; every other scale
        # folds into its bf16 weight in this tree.
        self.assertIn("layers.1.engram.embed.scale", rep["loaded"])
        self.assertIn("layers.14.engram.embed.scale", rep["loaded"])
        self.assertTrue(all(k.endswith(".scale") for k in rep["folded"]))


@unittest.skipIf(torch is None, "torch not installed")
class Fp8Blocks32(unittest.TestCase):
    def test_each_32x32_block_gets_its_own_power_of_two(self):
        from tnd.models.deepseek_v4_quant import dequant_fp8_block_e8m0

        g = torch.Generator().manual_seed(0)
        w = (torch.randn(64, 96, generator=g) * 50).to(torch.float8_e4m3fn)
        e = torch.randint(120, 134, (2, 3), generator=g, dtype=torch.int32)
        scale = e.to(torch.uint8).view(torch.float8_e8m0fnu)
        got = dequant_fp8_block_e8m0(w, scale, block=(32, 32), out_dtype=torch.float32)
        want = w.float() * torch.exp2(e.float() - 127).repeat_interleave(32, 0).repeat_interleave(32, 1)
        self.assertTrue(torch.equal(got, want))


if __name__ == "__main__":
    unittest.main()
