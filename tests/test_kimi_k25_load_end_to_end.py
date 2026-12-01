"""A Kimi-shaped sharded checkpoint loads: prefix stripped, towers dropped, experts packed.

Everything else in this epic tests one seam in isolation. This test writes a
real sharded safetensors checkpoint to disk — ``language_model.`` prefix,
``vision_tower.``/``mm_projector.`` towers, ``first_k_dense_replace`` dense
layer 0, MoE layer 1 whose routed experts are compressed-tensors
``pack-quantized`` triples — builds the actual ``TndDeepseekV2ForCausalLM`` on
meta exactly as ``load_model`` does, and runs the real
``_load_sharded_safetensors`` over it.

It is the only test that would catch the seams disagreeing with each other:
a remap that strips correctly but a planning pass that never routes the packed
tensors, a residency that fills correctly from a store the walk never hands it,
or a fill that silently leaves experts unwritten because the synthesized
``.weight`` key is not in the shard.

Shapes are the real Kimi ratios shrunk: hidden 128, moe_intermediate 64,
group_size 32, 4 routed experts, 2 layers. The expert geometry per projection
is therefore gate/up [64, 128] -> packed [64, 16] + scale [64, 4], and down
[128, 64] -> packed [128, 8] + scale [128, 2].

``load_model`` itself is not called: it needs ``transformers.AutoConfig`` and
that is not installable in this environment. The unwrap it performs is pinned
separately in ``test_kimi_k25_unwrap.py``; what this file exercises is
everything downstream of it.
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import types
import unittest

import torch
from safetensors.torch import save_file

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "..", "python"))

from tnd.quant.compressed_tensors import (  # noqa: E402
    dequantize_group_symmetric,
    unpack_int4_from_int32,
)

PREFIX = "language_model."
DROPS = ("vision_tower.", "mm_projector.")
GROUP = 32

H = 128          # hidden_size
INTER = 256      # intermediate_size (dense layer 0)
MOE_I = 64       # moe_intermediate_size
NEXP = 4         # n_routed_experts
VOCAB = 256
LAYERS = 2


def _config():
    return types.SimpleNamespace(
        architectures=["DeepseekV3ForCausalLM"], model_type="kimi_k2",
        hidden_size=H, intermediate_size=INTER, moe_intermediate_size=MOE_I,
        num_hidden_layers=LAYERS, num_attention_heads=4, num_key_value_heads=4,
        n_routed_experts=NEXP, n_shared_experts=1, num_experts_per_tok=2,
        first_k_dense_replace=1, kv_lora_rank=32, q_lora_rank=64,
        qk_nope_head_dim=16, qk_rope_head_dim=8, v_head_dim=16,
        vocab_size=VOCAB, rms_norm_eps=1e-5, rope_theta=10000.0,
        max_position_embeddings=1024, scoring_func="sigmoid",
        topk_method="noaux_tc", norm_topk_prob=True, n_group=1, topk_group=1,
        routed_scaling_factor=1.0, moe_layer_freq=1, tie_word_embeddings=False,
        quantization_config={
            "quant_method": "compressed-tensors",
            "format": "pack-quantized",
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {
                        "num_bits": 4, "group_size": GROUP,
                        "symmetric": True, "strategy": "group",
                    },
                }
            },
            "ignore": [
                "re:.*self_attn.*", "re:.*shared_experts.*",
                r"re:.*mlp\.(gate|up|gate_up|down)_proj.*",
                "re:.*lm_head.*", "re:.*vision_tower.*",
                "re:.*mm_projector.*",
            ],
        },
    )


def _pack(value: torch.Tensor, num_bits: int = 4):
    """Literal transcription of upstream ``pack_to_int32``, packed_dim=1."""
    value = value.to(torch.int32) + (1 << (num_bits - 1))
    rows, cols = value.shape
    packed_cols = math.ceil(cols * num_bits / 32)
    num_groups = math.ceil(cols / 32)
    value_g = value.reshape(rows * num_groups, 32)
    out_g = torch.zeros(rows * num_groups, num_bits, dtype=torch.int32)
    elem_i = torch.arange(32, dtype=torch.int32)
    word_idx = (elem_i * num_bits // 32).long()
    bit_off = (elem_i * num_bits) % 32
    out_g.scatter_add_(
        1, word_idx.unsqueeze(0).expand(rows * num_groups, -1),
        value_g << bit_off.unsqueeze(0),
    )
    return out_g.view(rows, num_groups * num_bits)[:, :packed_cols]


def _bf16(*shape, seed):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(*shape, generator=g, dtype=torch.float32) - 0.5).to(
        torch.bfloat16
    )


def _q(rows, cols, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(-8, 8, (rows, cols), generator=g, dtype=torch.int8)


def _build_checkpoint(path: str) -> dict[str, torch.Tensor]:
    """Write a two-shard Kimi-shaped checkpoint; return the expert truth."""
    shard_a: dict[str, torch.Tensor] = {}
    shard_b: dict[str, torch.Tensor] = {}
    truth: dict[str, torch.Tensor] = {}
    m = PREFIX + "model."

    shard_a[m + "embed_tokens.weight"] = _bf16(VOCAB, H, seed=1)
    shard_b[PREFIX + "lm_head.weight"] = _bf16(VOCAB, H, seed=2)
    shard_b[m + "norm.weight"] = _bf16(H, seed=3)

    for L in range(LAYERS):
        dst = shard_a if L == 0 else shard_b
        p = f"{m}layers.{L}."
        dst[p + "input_layernorm.weight"] = _bf16(H, seed=10 + L)
        dst[p + "post_attention_layernorm.weight"] = _bf16(H, seed=20 + L)
        dst[p + "self_attn.q_a_proj.weight"] = _bf16(64, H, seed=30 + L)
        dst[p + "self_attn.q_a_layernorm.weight"] = _bf16(64, seed=40 + L)
        dst[p + "self_attn.q_b_proj.weight"] = _bf16(96, 64, seed=50 + L)
        dst[p + "self_attn.kv_a_proj_with_mqa.weight"] = _bf16(40, H, seed=60 + L)
        dst[p + "self_attn.kv_a_layernorm.weight"] = _bf16(32, seed=70 + L)
        dst[p + "self_attn.kv_b_proj.weight"] = _bf16(H, 32, seed=80 + L)
        dst[p + "self_attn.o_proj.weight"] = _bf16(H, 64, seed=90 + L)

        if L == 0:
            # first_k_dense_replace=1: a plain MLP, NOT quantized.
            dst[p + "mlp.gate_proj.weight"] = _bf16(INTER, H, seed=100)
            dst[p + "mlp.up_proj.weight"] = _bf16(INTER, H, seed=101)
            dst[p + "mlp.down_proj.weight"] = _bf16(H, INTER, seed=102)
            continue

        dst[p + "mlp.gate.weight"] = _bf16(NEXP, H, seed=110)
        dst[p + "mlp.gate.e_score_correction_bias"] = _bf16(NEXP, seed=111)
        # shared experts are in `ignore`: plain bf16
        dst[p + "mlp.shared_experts.gate_proj.weight"] = _bf16(MOE_I, H, seed=120)
        dst[p + "mlp.shared_experts.up_proj.weight"] = _bf16(MOE_I, H, seed=121)
        dst[p + "mlp.shared_experts.down_proj.weight"] = _bf16(H, MOE_I, seed=122)

        for e in range(NEXP):
            for frag in ("gate", "up", "down"):
                rows, cols = (H, MOE_I) if frag == "down" else (MOE_I, H)
                seed = 200 + e * 10 + "gate up down".split().index(frag)
                q = _q(rows, cols, seed)
                g = torch.Generator().manual_seed(seed + 5)
                scale = (
                    torch.rand(rows, cols // GROUP, generator=g) + 0.5
                ).to(torch.bfloat16)
                base = f"{p}mlp.experts.{e}.{frag}_proj"
                dst[base + ".weight_packed"] = _pack(q)
                dst[base + ".weight_scale"] = scale
                dst[base + ".weight_shape"] = torch.tensor(
                    [rows, cols], dtype=torch.int32
                )
                truth[f"{e}.{frag}"] = (q, scale)

    # Towers a text-only load drops.
    for i in range(3):
        shard_a[f"vision_tower.encoder.layers.{i}.attn.q_proj.weight"] = _bf16(
            8, 8, seed=300 + i
        )
    shard_b["mm_projector.linear_1.weight"] = _bf16(8, 8, seed=310)
    shard_b["mm_projector.linear_2.weight"] = _bf16(8, 8, seed=311)

    save_file(shard_a, os.path.join(path, "model-00001-of-00002.safetensors"))
    save_file(shard_b, os.path.join(path, "model-00002-of-00002.safetensors"))
    weight_map = {k: "model-00001-of-00002.safetensors" for k in shard_a}
    weight_map.update({k: "model-00002-of-00002.safetensors" for k in shard_b})
    with open(os.path.join(path, "model.safetensors.index.json"), "w") as fh:
        json.dump({"metadata": {}, "weight_map": weight_map}, fh)
    return truth


class TestKimiShapedLoad(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.path = cls._tmp.name
        cls.truth = _build_checkpoint(cls.path)
        cls.config = _config()

        from tnd.models import get_model_class
        from tnd.model_loader import _load_sharded_safetensors

        with torch.device("meta"):
            cls.model = get_model_class("DeepseekV3ForCausalLM")(cls.config)
        _load_sharded_safetensors(
            cls.model,
            cls.path,
            os.path.join(cls.path, "model.safetensors.index.json"),
            torch.bfloat16,
            "cpu",
            cls.config,
            PREFIX,
            DROPS,
        )
        cls.moe = cls.model.layers[1].mlp

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    # -- the text tower ----------------------------------------------------
    def test_dense_tensors_are_filled_not_meta(self):
        """A `language_model.`-prefixed key that never mapped stays on meta."""
        for name in (
            "embed_tokens.weight",
            "norm.weight",
            "lm_head.weight",
            "layers.0.self_attn.kv_b_proj.weight",
            "layers.1.self_attn.o_proj.weight",
            "layers.0.input_layernorm.weight",
        ):
            with self.subTest(name=name):
                p = self.model.get_parameter(name)
                self.assertFalse(
                    p.is_meta, f"{name} was never filled (remap missed it)"
                )

    def test_dense_layer0_mlp_fused_from_gate_and_up(self):
        w = self.model.get_parameter("layers.0.mlp.gate_up_proj.weight")
        self.assertFalse(w.is_meta)
        self.assertEqual(tuple(w.shape), (2 * INTER, H))
        self.assertTrue(torch.equal(w[:INTER], _bf16(INTER, H, seed=100)))
        self.assertTrue(torch.equal(w[INTER:], _bf16(INTER, H, seed=101)))

    def test_shared_experts_stay_bf16(self):
        """`ignore` exempts them; they must not go through the packed path."""
        w = self.model.get_parameter(
            "layers.1.mlp.shared_experts.gate_up_proj.weight"
        )
        self.assertFalse(w.is_meta)
        self.assertIs(w.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(w[:MOE_I], _bf16(MOE_I, H, seed=120)))

    # -- the packed experts ------------------------------------------------
    def test_expert_stacks_exist_and_are_packed(self):
        self.assertTrue(self.moe._int4_resident)
        self.assertEqual(
            tuple(self.moe.w1_packed.shape), (NEXP, 2 * MOE_I, H // 8)
        )
        self.assertEqual(
            tuple(self.moe.w2_packed.shape), (NEXP, H, MOE_I // 8)
        )
        self.assertIs(self.moe.w1_packed.dtype, torch.int32)

    def test_every_expert_value_survived_the_walk(self):
        """The end-to-end assertion: disk bytes == resident values."""
        for e in range(NEXP):
            for frag in ("gate", "up", "down"):
                with self.subTest(expert=e, frag=frag):
                    q, scale = self.truth[f"{e}.{frag}"]
                    if frag == "down":
                        got_q = unpack_int4_from_int32(
                            self.moe.w2_packed[e], width=MOE_I, biased=False
                        )
                        got_s = self.moe.w2_scale[e]
                    else:
                        r0 = 0 if frag == "gate" else MOE_I
                        got_q = unpack_int4_from_int32(
                            self.moe.w1_packed[e, r0:r0 + MOE_I],
                            width=H, biased=False,
                        )
                        got_s = self.moe.w1_scale[e, r0:r0 + MOE_I]
                    self.assertTrue(torch.equal(got_q, q))
                    self.assertTrue(torch.equal(got_s, scale))

    def test_dequantized_experts_match_the_source(self):
        q, scale = self.truth["2.down"]
        want = dequantize_group_symmetric(q, scale, GROUP, dtype=torch.float32)
        got_q = unpack_int4_from_int32(
            self.moe.w2_packed[2], width=MOE_I, biased=False
        )
        got = dequantize_group_symmetric(
            got_q, self.moe.w2_scale[2], GROUP, dtype=torch.float32
        )
        self.assertTrue(torch.equal(got, want))

    def test_per_expert_linears_were_dropped(self):
        """finalize() runs, so the meta husks are gone and never materialize."""
        self.assertIsNone(self.moe.experts)

    def test_resident_report_shows_the_saving(self):
        rep = self.model._int4_resident_report
        self.assertEqual(rep["group_size"], GROUP)
        self.assertLess(rep["resident_bytes"] * 2, rep["dequantized_bytes"])

    # -- what must NOT have happened ---------------------------------------
    def test_no_dense_expert_tensor_was_ever_created(self):
        """`w1`/`w2` are the bf16 stacks; their existence would be the bug."""
        self.assertFalse(hasattr(self.moe, "w1") and self.moe.w1 is not None)
        self.assertFalse(hasattr(self.moe, "w2") and self.moe.w2 is not None)

    def test_vision_towers_left_no_parameters(self):
        names = {n for n, _ in self.model.named_parameters()}
        self.assertFalse(
            any("vision" in n or "mm_projector" in n for n in names)
        )


class TestTowerDropIsCounted(unittest.TestCase):
    """335 unexplained unmapped tensors look exactly like a broken remap."""

    def test_counts_are_logged(self):
        from tnd.model_loader import _classify_deliberate_skip

        seen = 0
        for i in range(3):
            if _classify_deliberate_skip(
                f"vision_tower.encoder.layers.{i}.attn.q_proj.weight",
                LAYERS, DROPS,
            ) == "wrapper_tower":
                seen += 1
        for k in ("mm_projector.linear_1.weight", "mm_projector.linear_2.weight"):
            if _classify_deliberate_skip(k, LAYERS, DROPS) == "wrapper_tower":
                seen += 1
        self.assertEqual(seen, 5)


if __name__ == "__main__":
    unittest.main()
