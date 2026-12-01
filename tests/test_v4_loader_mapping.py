"""2f: every V4 checkpoint tensor must have a rule, and every parameter a source.

THE CLASS OF BUG THIS EXISTS FOR. Three times in two days a parameter was
sharded or renamed with no matching loader rule, and each was found on a paid GPU
node after the weights had downloaded (see
tests/test_model_loader_sharded_params_have_rules.py). Coverage has to be
checkable statically, in BOTH directions:

  * an unmapped checkpoint key means a tensor is silently dropped, leaving a
    randomly-initialised parameter that produces fluent nonsense;
  * an unfilled model parameter is the same failure seen from the other side.

So `remap_v4_key` RAISES on an unrecognised key rather than returning None, and
`mapping_report` reports both directions.

THE KEY LIST IS SYNTHESISED from the checkpoint's documented structure rather
than downloaded, so this test is hermetic. It was validated against the real
`model.safetensors.index.json` of deepseek-ai/DeepSeek-V4-Flash -- 69,187
tensors, 46 shards, 148.6 GiB -- and the synthetic list reproduces the same
counts. If a real index is present at /tmp/v4f_index.json the test cross-checks
against it too.

CHECKPOINT FACTS PINNED HERE, because each contradicts a plausible assumption:
  41 compressor sets  -- every compressing layer has one (21 CSA + 20 HCA)
  21 indexer sets     -- only CSA layers select
   3 gate.tid2eid     -- == num_hash_layers
  40 gate.bias        -- the 3 hash-routing layers have NO gate bias
"""
from __future__ import annotations

import json
import os
import re
import sys
import unittest
from collections import Counter

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

from tnd.models.deepseek_v4_loader import (  # noqa: E402
    SKIP_MTP,
    SKIP_SCALE,
    mapping_report,
    remap_v4_key,
    skip_reason,
)
from tnd.models.deepseek_v4_stack import V4LayerStack  # noqa: E402

FLASH = [0, 0] + [4, 128] * 20 + [4] + [0]
N_LAYERS, N_EXPERTS, N_HASH, N_MTP = 43, 256, 3, 1
FP8 = ("wq_a", "wq_b", "wkv", "wo_a", "wo_b")     # carry a .scale sibling


def synth_keys() -> list[str]:
    """The V4-Flash key list, from the documented structure."""
    k: list[str] = ["embed.weight", "norm.weight", "head.weight",
                    "hc_head_fn", "hc_head_base", "hc_head_scale"]
    for li, ratio in enumerate(FLASH[:N_LAYERS]):
        p = f"layers.{li}"
        k += [f"{p}.attn_norm.weight", f"{p}.ffn_norm.weight"]
        for h in ("attn", "ffn"):
            k += [f"{p}.hc_{h}_fn", f"{p}.hc_{h}_base", f"{p}.hc_{h}_scale"]
        k += [f"{p}.attn.attn_sink", f"{p}.attn.q_norm.weight",
              f"{p}.attn.kv_norm.weight"]
        for w in FP8:
            k += [f"{p}.attn.{w}.weight", f"{p}.attn.{w}.scale"]
        if ratio:
            k += [f"{p}.attn.compressor.wkv.weight",
                  f"{p}.attn.compressor.wgate.weight",
                  f"{p}.attn.compressor.ape",
                  f"{p}.attn.compressor.norm.weight"]
            if ratio == 4:
                k += [f"{p}.attn.indexer.wq_b.weight",
                      f"{p}.attn.indexer.wq_b.scale",
                      f"{p}.attn.indexer.weights_proj.weight",
                      f"{p}.attn.indexer.compressor.wkv.weight",
                      f"{p}.attn.indexer.compressor.wgate.weight",
                      f"{p}.attn.indexer.compressor.ape",
                      f"{p}.attn.indexer.compressor.norm.weight"]
        k.append(f"{p}.ffn.gate.weight")
        if li >= N_HASH:                     # hash layers carry no gate bias
            k.append(f"{p}.ffn.gate.bias")
        if li < N_HASH:
            k.append(f"{p}.ffn.gate.tid2eid")
        for e in range(N_EXPERTS):
            for w in ("w1", "w2", "w3"):
                k += [f"{p}.ffn.experts.{e}.{w}.weight",
                      f"{p}.ffn.experts.{e}.{w}.scale"]
        for w in ("w1", "w2", "w3"):
            k += [f"{p}.ffn.shared_experts.{w}.weight",
                  f"{p}.ffn.shared_experts.{w}.scale"]
    for mi in range(N_MTP):
        # The real MTP key set (1,575 tensors on Flash, read from the index on
        # 2026-09-15): a window-only attention (no compressor, no indexer),
        # the full FFN with a gate bias (past the hash layers), e_proj/h_proj
        # with scales, the three RMSNorms and its own head reduction.
        p = f"mtp.{mi}"
        k += [f"{p}.attn_norm.weight", f"{p}.ffn_norm.weight"]
        for h in ("attn", "ffn"):
            k += [f"{p}.hc_{h}_fn", f"{p}.hc_{h}_base", f"{p}.hc_{h}_scale"]
        k += [f"{p}.attn.attn_sink", f"{p}.attn.q_norm.weight", f"{p}.attn.kv_norm.weight"]
        for w in FP8:
            k += [f"{p}.attn.{w}.weight", f"{p}.attn.{w}.scale"]
        k += [f"{p}.ffn.gate.weight", f"{p}.ffn.gate.bias"]
        for e in range(N_EXPERTS):
            for w in ("w1", "w2", "w3"):
                k += [f"{p}.ffn.experts.{e}.{w}.weight", f"{p}.ffn.experts.{e}.{w}.scale"]
        for w in ("w1", "w2", "w3"):
            k += [f"{p}.ffn.shared_experts.{w}.weight", f"{p}.ffn.shared_experts.{w}.scale"]
        for w in ("e_proj", "h_proj"):
            k += [f"{p}.{w}.weight", f"{p}.{w}.scale"]
        k += [f"{p}.enorm.weight", f"{p}.hnorm.weight", f"{p}.norm.weight",
              f"{p}.hc_head_fn", f"{p}.hc_head_base", f"{p}.hc_head_scale"]
    return k


def build_stack(n_mtp_layers: int = 0):
    return V4LayerStack(
        compress_ratios=FLASH, num_layers=N_LAYERS, dim=32, n_heads=4,
        head_dim=32, rope_head_dim=8, q_lora_rank=16, o_lora_rank=8, o_groups=2,
        window_size=8, max_seq_len=512, vocab_size=100, hc_mult=4,
        index_n_heads=4, index_head_dim=8, index_topk=512,
        n_mtp_layers=n_mtp_layers)


class SynthFixtureTest(unittest.TestCase):
    """If the fixture drifts from the checkpoint, every test below lies."""

    def test_counts_match_the_real_checkpoint_structure(self):
        c = Counter(re.sub(r"\.\d+\.", ".N.", k) for k in synth_keys())
        self.assertEqual(41, c["layers.N.attn.compressor.ape"],
                         "21 CSA + 20 HCA layers compress")
        self.assertEqual(21, c["layers.N.attn.indexer.weights_proj.weight"],
                         "only CSA layers select")
        self.assertEqual(N_HASH, c["layers.N.ffn.gate.tid2eid"])
        self.assertEqual(N_LAYERS - N_HASH, c["layers.N.ffn.gate.bias"],
                         "hash-routing layers carry no gate bias")
        self.assertEqual(N_LAYERS * N_EXPERTS, c["layers.N.ffn.experts.N.w1.weight"])
        self.assertEqual(1575, sum(1 for k in synth_keys() if k.startswith("mtp.")),
                         "the MTP block's tensor count, from the real index")

    @unittest.skipUnless(os.path.exists("/tmp/v4f_index.json"),
                         "real index not present")
    def test_cross_checks_against_a_real_index_when_available(self):
        real = json.load(open("/tmp/v4f_index.json"))["weight_map"].keys()
        pat = re.compile(r"\.\d+\.")
        rc = Counter(pat.sub(".N.", k) for k in real)
        sc = Counter(pat.sub(".N.", k) for k in synth_keys())
        for name in ("layers.N.attn.compressor.ape",
                     "layers.N.attn.indexer.weights_proj.weight",
                     "layers.N.ffn.gate.tid2eid", "layers.N.ffn.gate.bias",
                     "layers.N.attn.wo_a.weight",
                     "layers.N.ffn.experts.N.w1.weight"):
            self.assertEqual(rc[name], sc[name], f"{name} count drifted")


class CoverageTest(unittest.TestCase):

    # Built ONCE: 43 layers x 256 experts is ~13 s to construct, and rebuilding
    # it per test method turned this file into a minute of wall time.
    @classmethod
    def setUpClass(cls):
        cls.keys = synth_keys()
        cls.stack = build_stack()
        # state_dict(), not named_parameters(): `gate.tid2eid` is a non-trainable
        # int32 buffer, and it must still be LOADED. Checking only parameters
        # reports three phantom holes on the hash-routing layers and, worse,
        # would let a real buffer go unfilled unnoticed.
        cls.names = list(cls.stack.state_dict().keys())
        cls.report = mapping_report(cls.keys, cls.names)

    def test_no_checkpoint_key_falls_through(self):
        """THE GUARD. Every key maps or has a stated skip reason."""
        self.assertEqual([], self.report["unmapped"])

    def test_every_model_parameter_has_a_source(self):
        """An unfilled parameter keeps its random init and is never noticed."""
        self.assertEqual([], self.report["unfilled"])

    def test_the_skips_are_the_two_intended_classes_only(self):
        self.assertEqual({SKIP_SCALE, SKIP_MTP}, set(self.report["skipped"]))
        self.assertGreater(self.report["skipped"][SKIP_MTP], 0)
        self.assertGreater(self.report["skipped"][SKIP_SCALE], 0)

    def test_every_mapped_key_has_somewhere_to_land(self):
        """With the V4 MoE attached this is now exact in both directions: no
        checkpoint tensor is dropped and no model entry is left at its random
        init."""
        self.assertEqual([], self.report["missing_in_model"])

    def test_the_hash_lookup_buffer_is_covered(self):
        """`gate.tid2eid` is a buffer, not a parameter. A coverage check written
        against named_parameters() misses it -- and an unloaded routing table
        sends every token of the first three layers to expert 0."""
        self.assertIn("blocks.0.ffn.gate.tid2eid", self.names)
        self.assertIn("blocks.0.ffn.gate.tid2eid", set(self.report["mapped"].values()))

    def test_the_report_is_not_vacuous(self):
        self.assertGreater(len(self.report["mapped"]), 500)
        self.assertGreater(len(self.names), 500)


class MTPCoverageTest(unittest.TestCase):
    """With the MTP block built (`n_mtp_layers=1`) every `mtp.0.*` tensor lands
    and no `mtp.*` entry of the model is left unfilled."""

    @classmethod
    def setUpClass(cls):
        cls.keys = synth_keys()
        cls.stack = build_stack(n_mtp_layers=1)
        cls.names = list(cls.stack.state_dict().keys())
        cls.report = mapping_report(cls.keys, cls.names, with_mtp=True)

    def test_nothing_falls_through_and_nothing_is_unfilled(self):
        self.assertEqual([], self.report["unmapped"])
        self.assertEqual([], self.report["missing_in_model"])
        self.assertEqual([], self.report["unfilled"])

    def test_only_scales_are_skipped(self):
        self.assertEqual({SKIP_SCALE}, set(self.report["skipped"]))

    def test_the_mtp_renames(self):
        self.assertEqual("mtp.attn.attn_sink", remap_v4_key("mtp.0.attn.attn_sink", with_mtp=True))
        self.assertEqual("mtp.enorm_weight", remap_v4_key("mtp.0.enorm.weight", with_mtp=True))
        self.assertEqual("mtp.hnorm_weight", remap_v4_key("mtp.0.hnorm.weight", with_mtp=True))
        self.assertEqual("mtp.norm_weight", remap_v4_key("mtp.0.norm.weight", with_mtp=True))
        self.assertEqual("mtp.attn_norm_weight", remap_v4_key("mtp.0.attn_norm.weight", with_mtp=True))
        self.assertEqual("mtp.attn.q_norm_weight", remap_v4_key("mtp.0.attn.q_norm.weight", with_mtp=True))
        self.assertEqual("mtp.hc_head_fn", remap_v4_key("mtp.0.hc_head_fn", with_mtp=True))
        self.assertEqual("mtp.e_proj.weight", remap_v4_key("mtp.0.e_proj.weight", with_mtp=True))
        self.assertIsNone(remap_v4_key("mtp.0.e_proj.weight"), "skipped without the block")
        with self.assertRaises(KeyError):
            remap_v4_key("mtp.1.e_proj.weight", with_mtp=True)


class RenameTest(unittest.TestCase):

    def test_top_level_renames(self):
        self.assertEqual("final_norm_weight", remap_v4_key("norm.weight"))
        self.assertEqual("lm_head.weight", remap_v4_key("head.weight"))
        self.assertEqual("embed.weight", remap_v4_key("embed.weight"))
        self.assertEqual("hc_head_fn", remap_v4_key("hc_head_fn"))

    def test_layers_becomes_blocks(self):
        self.assertEqual("blocks.7.attn.attn_sink",
                         remap_v4_key("layers.7.attn.attn_sink"))

    def test_flattened_rmsnorms(self):
        self.assertEqual("blocks.3.attn_norm_weight",
                         remap_v4_key("layers.3.attn_norm.weight"))
        self.assertEqual("blocks.3.attn.q_norm_weight",
                         remap_v4_key("layers.3.attn.q_norm.weight"))
        self.assertEqual("blocks.3.attn.kv_norm_weight",
                         remap_v4_key("layers.3.attn.kv_norm.weight"))

    def test_compressor_and_indexer_paths_are_identity(self):
        """These modules were NAMED to match the checkpoint, so no rule is
        needed beyond the layers->blocks prefix."""
        for tail in ("attn.compressor.wkv.weight", "attn.compressor.ape",
                     "attn.compressor.norm.weight",
                     "attn.indexer.weights_proj.weight",
                     "attn.indexer.compressor.ape"):
            self.assertEqual(f"blocks.5.{tail}", remap_v4_key(f"layers.5.{tail}"))

    def test_scales_and_mtp_are_skipped_with_a_reason(self):
        self.assertEqual(SKIP_SCALE, skip_reason("layers.0.attn.wq_a.scale"))
        self.assertEqual(SKIP_MTP, skip_reason("mtp.0.attn.attn_sink"))
        self.assertIsNone(skip_reason("layers.0.attn.wq_a.weight"))
        self.assertIsNone(remap_v4_key("layers.0.attn.wq_a.scale"))

    def test_an_unrecognised_key_raises_rather_than_dropping(self):
        with self.assertRaises(KeyError) as cm:
            remap_v4_key("encoder.block.0.some_new_thing.weight")
        self.assertIn("randomly-initialised", str(cm.exception))

    def test_a_new_top_level_tensor_would_be_caught(self):
        """The failure mode this protects: a checkpoint revision adds a tensor
        and the loader quietly ignores it."""
        with self.assertRaises(KeyError):
            remap_v4_key("brand_new_global.weight")


if __name__ == "__main__":
    unittest.main(verbosity=2)
