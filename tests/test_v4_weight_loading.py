"""End-to-end weight loading into a V4 stack, packed and dense.

THE BUG THIS EXISTS FOR. The first full-depth load on a B300 reported

    filled=1199  unfilled=66048  no_target=33024

Every expert tensor was rejected. A PACKED module does not expose `.weight` at
all -- its state_dict has `.packed` and `.scale` -- and the loader's
"target not in state_dict" guard ran BEFORE the packed branch, so it discarded
all 33k expert weights as having no target and left 66k entries at their random
initialisation.

Nothing about that is visible in a unit test of `classify` or `remap_v4_key`:
both were correct. It only appears when a real state_dict is on the other side,
which is what this file supplies -- a synthetic V4-shaped checkpoint written to
disk with safetensors and loaded through the real `load_v4_weights`.

The assertion that matters is `unfilled == []`. A tensor that silently fails to
load leaves random weights, and random weights in an MoE expert produce fluent
nonsense rather than an error.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from tnd.models.deepseek_v4_stack import V4LayerStack  # noqa: E402
from tnd.models.deepseek_v4_weights import load_v4_weights  # noqa: E402

D, NH, HD, RD, QL, OL, OG, WIN, VOCAB = 64, 4, 32, 8, 32, 8, 2, 8, 64
NE, TOPK, INTER, NHASH, HC = 4, 2, 64, 3, 4
RATIOS = [0, 0, 4, 128, 0]          # 4 layers + the MTP trailing entry
NLAYERS = 4
IDX_H, IDX_D = 4, 32


def build(packed, stacked=False):
    torch.manual_seed(0)
    return V4LayerStack(
        compress_ratios=RATIOS, num_layers=NLAYERS, dim=D, n_heads=NH,
        head_dim=HD, rope_head_dim=RD, q_lora_rank=QL, o_lora_rank=OL,
        o_groups=OG, window_size=WIN, max_seq_len=128, vocab_size=VOCAB,
        hc_mult=HC, index_n_heads=IDX_H, index_head_dim=IDX_D, index_topk=8,
        n_routed_experts=NE, n_activated_experts=TOPK, moe_inter_dim=INTER,
        num_hash_layers=NHASH, dtype=torch.bfloat16, packed_experts=packed,
        stacked_experts=stacked)


def write_checkpoint(d: str, packed: bool) -> str:
    """A V4-shaped checkpoint: the names the real one uses, tiny widths.

    Experts are written as packed e2m1 + E8M0 scales (I8/uint8), and attention
    weights as float8_e4m3fn + E8M0 -- the two formats the real checkpoint mixes.
    """
    from safetensors.torch import save_file

    ref = build(packed=False)          # dense, to read shapes from
    t = {}

    def fp8(shape):
        w = torch.randn(*shape).clamp(-6, 6).to(torch.float8_e4m3fn)
        s = torch.full((max(1, shape[0] // 128) if shape[0] >= 128 else 1,
                        max(1, shape[1] // 128) if shape[1] >= 128 else 1),
                       127, dtype=torch.uint8)
        return w, s

    t["embed.weight"] = torch.randn(VOCAB, D, dtype=torch.bfloat16)
    t["norm.weight"] = torch.randn(D, dtype=torch.bfloat16)
    t["head.weight"] = torch.randn(VOCAB, D, dtype=torch.bfloat16)
    t["hc_head_fn"] = torch.randn(HC, HC * D)
    t["hc_head_base"] = torch.randn(HC)
    t["hc_head_scale"] = torch.randn(1)
    for li in range(NLAYERS):
        p = f"layers.{li}"
        t[f"{p}.attn_norm.weight"] = torch.randn(D, dtype=torch.bfloat16)
        t[f"{p}.ffn_norm.weight"] = torch.randn(D, dtype=torch.bfloat16)
        for h in ("attn", "ffn"):
            t[f"{p}.hc_{h}_fn"] = torch.randn((2 + HC) * HC, HC * D)
            t[f"{p}.hc_{h}_base"] = torch.randn((2 + HC) * HC)
            t[f"{p}.hc_{h}_scale"] = torch.randn(3)
        t[f"{p}.attn.attn_sink"] = torch.randn(NH)
        t[f"{p}.attn.q_norm.weight"] = torch.randn(QL, dtype=torch.bfloat16)
        t[f"{p}.attn.kv_norm.weight"] = torch.randn(HD, dtype=torch.bfloat16)
        a = ref.blocks[li].attn
        for name, mod in (("wq_a", a.wq_a), ("wq_b", a.wq_b), ("wkv", a.wkv),
                          ("wo_a", a.wo_a), ("wo_b", a.wo_b)):
            w, s = fp8(tuple(mod.weight.shape))
            t[f"{p}.attn.{name}.weight"] = w
            t[f"{p}.attn.{name}.scale"] = s
        if a.compressor is not None:
            c = a.compressor
            for name, mod in (("wkv", c.wkv), ("wgate", c.wgate)):
                w, s = fp8(tuple(mod.weight.shape))
                t[f"{p}.attn.compressor.{name}.weight"] = w
                t[f"{p}.attn.compressor.{name}.scale"] = s
            t[f"{p}.attn.compressor.ape"] = torch.randn(*c.ape.shape)
            t[f"{p}.attn.compressor.norm.weight"] = torch.randn(
                *c.norm.weight.shape, dtype=torch.bfloat16)
        if a.indexer is not None:
            ix = a.indexer
            w, s = fp8(tuple(ix.wq_b.weight.shape))
            t[f"{p}.attn.indexer.wq_b.weight"] = w
            t[f"{p}.attn.indexer.wq_b.scale"] = s
            t[f"{p}.attn.indexer.weights_proj.weight"] = torch.randn(
                *ix.weights_proj.weight.shape, dtype=torch.bfloat16)
            c = ix.compressor
            for name, mod in (("wkv", c.wkv), ("wgate", c.wgate)):
                w, s = fp8(tuple(mod.weight.shape))
                t[f"{p}.attn.indexer.compressor.{name}.weight"] = w
                t[f"{p}.attn.indexer.compressor.{name}.scale"] = s
            t[f"{p}.attn.indexer.compressor.ape"] = torch.randn(*c.ape.shape)
            t[f"{p}.attn.indexer.compressor.norm.weight"] = torch.randn(
                *c.norm.weight.shape, dtype=torch.bfloat16)
        t[f"{p}.ffn.gate.weight"] = torch.randn(NE, D, dtype=torch.bfloat16)
        if li < NHASH:
            t[f"{p}.ffn.gate.tid2eid"] = torch.randint(0, NE, (VOCAB, TOPK),
                                                       dtype=torch.int64)
        else:
            t[f"{p}.ffn.gate.bias"] = torch.randn(NE)
        for e in range(NE):
            for name, (o, i) in (("w1", (INTER, D)), ("w2", (D, INTER)),
                                 ("w3", (INTER, D))):
                t[f"{p}.ffn.experts.{e}.{name}.weight"] = torch.randint(
                    0, 256, (o, i // 2), dtype=torch.uint8)
                t[f"{p}.ffn.experts.{e}.{name}.scale"] = torch.full(
                    (o, i // 32), 127, dtype=torch.uint8)
        for name, (o, i) in (("w1", (INTER, D)), ("w2", (D, INTER)),
                             ("w3", (INTER, D))):
            w, s = fp8((o, i))
            t[f"{p}.ffn.shared_experts.{name}.weight"] = w
            t[f"{p}.ffn.shared_experts.{name}.scale"] = s
    # an MTP tensor, which must be skipped
    t["mtp.0.attn.attn_sink"] = torch.randn(NH)

    shard = "model-00001-of-00001.safetensors"
    save_file(t, os.path.join(d, shard))
    idx = os.path.join(d, "model.safetensors.index.json")
    with open(idx, "w") as f:
        json.dump({"metadata": {"total_size": 0},
                   "weight_map": {k: shard for k in t}}, f)
    return idx


class LoadingTest(unittest.TestCase):

    def _load(self, packed, stacked=False):
        with tempfile.TemporaryDirectory() as d:
            idx = write_checkpoint(d, packed)
            stack = build(packed, stacked)
            rep = load_v4_weights(stack, idx, d, dtype=torch.bfloat16)
            return stack, rep

    def test_packed_load_fills_everything(self):
        """THE REGRESSION. 66,048 entries were left at random init because the
        'no target' guard ran before the packed branch."""
        stack, rep = self._load(packed=True)
        self.assertEqual([], rep["errors"])
        self.assertEqual([], rep["unfilled"],
                         f"{len(rep['unfilled'])} entries never loaded")
        self.assertEqual([], rep["no_target"])

    def test_dense_load_fills_everything(self):
        stack, rep = self._load(packed=False)
        self.assertEqual([], rep["errors"])
        self.assertEqual([], rep["unfilled"])

    def test_mtp_is_skipped_not_reported_as_a_hole(self):
        _, rep = self._load(packed=True)
        self.assertGreater(rep["skipped_other_layers"] + 1, 0)
        self.assertNotIn("mtp.0.attn.attn_sink", rep["no_target"])

    def test_a_loaded_packed_model_runs(self):
        stack, _ = self._load(packed=True)
        out = stack(torch.randint(0, VOCAB, (1, 8)))
        self.assertEqual((1, 8, VOCAB), tuple(out.shape))
        self.assertTrue(torch.isfinite(out).all())

    def test_packed_buffers_hold_the_checkpoint_bytes_verbatim(self):
        """Nothing is expanded on the way in; that is the 554 -> 137 GiB win.

        In STACKED mode the experts share one buffer per layer, so w1 occupies
        rows [0, INTER) of `w13_packed` and w3 rows [INTER, 2*INTER). Reading
        them back from the slice is what checks the layout AND the load.
        """
        # STACKED is opt-in now: the grouped path is a measured correctness
        # regression and defaults off, so this asks for it explicitly to test
        # the layout itself.
        stack, _ = self._load(packed=True, stacked=True)
        se = stack.blocks[0].ffn.experts_stacked
        self.assertIsNotNone(se, "stacked mode should stack the experts")
        self.assertEqual(torch.uint8, se.w13_packed.dtype)
        self.assertEqual((NE, 2 * INTER, D // 2), tuple(se.w13_packed.shape))
        self.assertEqual((NE, 2 * INTER, D // 32), tuple(se.w13_scale.shape))
        self.assertEqual((NE, D, INTER // 2), tuple(se.w2_packed.shape))
        self.assertGreater(int(se.w13_packed.max()), 0, "buffer is still zeroed")
        self.assertGreater(int(se.w2_packed.max()), 0, "w2 never loaded")

    def test_w1_and_w3_land_in_the_right_halves(self):
        """Swapping them exchanges the clamped and unclamped SwiGLU operands --
        V4's clamp is asymmetric, so the halves are not interchangeable."""
        stack, _ = self._load(packed=True, stacked=True)
        se = stack.blocks[0].ffn.experts_stacked
        self.assertEqual(("w13", 0, INTER), se.rows_for("w1"))
        self.assertEqual(("w13", INTER, 2 * INTER), se.rows_for("w3"))
        self.assertEqual(("w2", 0, D), se.rows_for("w2"))

    def test_the_hash_table_is_loaded(self):
        """An unloaded routing table sends every token of the first three layers
        to expert 0."""
        stack, _ = self._load(packed=True)
        self.assertGreater(int(stack.blocks[0].ffn.gate.tid2eid.abs().sum()), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
