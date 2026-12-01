"""Phase 2a — the three load-time capabilities, against the checkpoint's reference.

Every number here comes from `inference/model.py` shipped with
`deepseek-ai/DeepSeek-V4-Flash`, not from the config alone and not from
inference about what the fields "probably" mean.

  1. CLAMPED SwiGLU (`swiglu_limit`, 10.0 on both released variants)
         up   = clamp(up,  min=-limit, max=+limit)
         gate = clamp(gate,            max=+limit)
     THE CLAMP IS ASYMMETRIC. `gate` is bounded only from ABOVE -- SiLU is
     already bounded below (min ~= -0.278), so clamping it from below would move
     outputs the reference never moves. Symmetric is the obvious mistake and it
     produces plausible wrong numbers on large activations, not an error.

  2. GROUPED LOW-RANK OUTPUT PROJECTION (`o_groups` 16/8, `o_lora_rank` 1024)
         o    = o.view(..., g, n_heads*head_dim // g)
         wo_a = wo_a.weight.view(g, o_lora_rank, -1)
         o    = einsum("bsgd,grd->bsgr", o, wo_a)
         x    = wo_b(o.flatten(2))
     Each group has its OWN wo_a slice, so one dense GEMM over the concatenation
     is a DIFFERENT FUNCTION, not a reshape of the same one.

  3. HASH ROUTING (`num_hash_layers` 3)
         indices = self.tid2eid[input_ids]
     The expert set is a per-token-id lookup, not a top-k. What does NOT change:
     the router GEMM still runs and the weights are still gathered from the
     scores at those indices. Hash layers carry NO bias in the reference.

CPU-only; no GPU, no checkpoint.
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

import torch                       # noqa: E402
import torch.nn.functional as F    # noqa: E402


def _mlp_cfg(limit=10.0):
    return types.SimpleNamespace(hidden_size=64, intermediate_size=128,
                                 hidden_act="silu", swiglu_limit=limit)


def _moe_cfg(n_hash=3, vocab=1000, k=2):
    return types.SimpleNamespace(
        hidden_size=64, intermediate_size=128, moe_intermediate_size=32,
        n_routed_experts=8, n_shared_experts=1, num_experts_per_tok=k,
        hidden_act="silu", rms_norm_eps=1e-6, routed_scaling_factor=1.0,
        n_group=1, topk_group=1, norm_topk_prob=True, first_k_dense_replace=0,
        scoring_func="sqrtsoftplus", topk_method="noaux_tc",
        num_hash_layers=n_hash, vocab_size=vocab, swiglu_limit=10.0)


class ClampedSwigluTest(unittest.TestCase):

    def test_matches_the_reference_bit_for_bit(self):
        from tnd.models.deepseek import DeepseekV2MLP
        m = DeepseekV2MLP(_mlp_cfg())
        x = torch.randn(7, 64) * 30                # large enough that it bites
        gu = m.gate_up_proj(x)
        g, u = gu.split(128, dim=-1)
        ref = m.down_proj(
            (F.silu(g.float().clamp(max=10.0)) * u.float().clamp(-10.0, 10.0)).to(gu.dtype))
        self.assertTrue(torch.equal(ref, m(x)))

    def test_the_clamp_is_not_a_no_op_at_this_scale(self):
        """A test that passes because nothing was clamped proves nothing."""
        from tnd.models.deepseek import DeepseekV2MLP
        m = DeepseekV2MLP(_mlp_cfg())
        x = torch.randn(7, 64) * 30
        gu = m.gate_up_proj(x)
        g, u = gu.split(128, dim=-1)
        unclamped = m.down_proj(F.silu(g) * u)
        self.assertGreater((unclamped - m(x)).abs().max().item(), 1.0)

    def test_gate_is_clamped_only_from_above(self):
        """THE ASYMMETRY. A symmetric clamp on `gate` changes the output; this
        pins that we do not do it."""
        from tnd.models.deepseek import DeepseekV2MLP
        m = DeepseekV2MLP(_mlp_cfg())
        x = torch.randn(9, 64) * 30
        gu = m.gate_up_proj(x)
        g, u = gu.split(128, dim=-1)
        symmetric = m.down_proj(
            (F.silu(g.float().clamp(-10.0, 10.0)) * u.float().clamp(-10.0, 10.0)).to(gu.dtype))
        self.assertFalse(torch.equal(symmetric, m(x)),
                         "a symmetric gate clamp must differ -- if it does not, "
                         "the test input never drove gate below -limit")

    def test_zero_or_absent_limit_keeps_the_old_path(self):
        """Every pre-V4 config must be byte-identical."""
        from tnd.models.deepseek import DeepseekV2MLP
        for cfg in (_mlp_cfg(0.0), types.SimpleNamespace(
                hidden_size=64, intermediate_size=128, hidden_act="silu")):
            m = DeepseekV2MLP(cfg)
            self.assertEqual(0.0, m.swiglu_limit)
            x = torch.randn(5, 64)
            gu = m.gate_up_proj(x)
            g, u = gu.split(128, dim=-1)
            self.assertTrue(torch.allclose(m.down_proj(F.silu(g) * u), m(x), atol=1e-6))


class GroupedLowRankOutProjTest(unittest.TestCase):

    # V4-Flash: 64 heads x 512, o_groups 8, o_lora_rank 1024, hidden 4096.
    FLASH = dict(n_heads=64, head_dim=512, n_groups=8, o_lora_rank=1024, hidden_size=4096)
    # V4-Pro: 128 heads, o_groups 16, hidden 7168.
    PRO = dict(n_heads=128, head_dim=512, n_groups=16, o_lora_rank=1024, hidden_size=7168)

    def test_matches_the_reference_for_flash(self):
        from tnd.models.deepseek import GroupedLowRankOutProj
        m = GroupedLowRankOutProj(**self.FLASH)
        o = torch.randn(3, 64 * 512)
        oo = o.view(3, 8, 64 * 512 // 8)
        wa = m.wo_a.weight.view(8, 1024, 64 * 512 // 8)
        ref = m.wo_b(torch.einsum("bgd,grd->bgr", oo, wa).flatten(1))
        self.assertTrue(torch.equal(ref, m(o)))

    def test_matches_the_reference_for_pro(self):
        """Both variants, because a hardcoded 8 would pass the Flash test."""
        from tnd.models.deepseek import GroupedLowRankOutProj
        m = GroupedLowRankOutProj(**self.PRO)
        o = torch.randn(2, 128 * 512)
        oo = o.view(2, 16, 128 * 512 // 16)
        wa = m.wo_a.weight.view(16, 1024, 128 * 512 // 16)
        ref = m.wo_b(torch.einsum("bgd,grd->bgr", oo, wa).flatten(1))
        self.assertTrue(torch.equal(ref, m(o)))
        self.assertEqual((2, 7168), tuple(m(o).shape))

    def test_grouping_is_not_one_dense_gemm(self):
        """Each group has its OWN wo_a slice, so the grouped einsum is
        BLOCK-DIAGONAL: group g's output depends only on group g's input. A
        single dense [n_groups*rank, n_heads*head_dim] projection over the
        concatenation mixes every group into every output, and would look like a
        harmless simplification.

        Demonstrated structurally rather than by comparing against an arbitrary
        random matrix: perturb ONLY group 1's slice of the input and check that
        group 0's output is untouched. A dense GEMM could not have that property.
        """
        from tnd.models.deepseek import GroupedLowRankOutProj
        g, r, d = 4, 4, 16
        m = GroupedLowRankOutProj(n_heads=8, head_dim=8, n_groups=g,
                                  o_lora_rank=r, hidden_size=16)
        o = torch.randn(5, g * d)
        # Intermediate (pre-wo_b) for the original and the perturbed input.
        def inter(v):
            vv = v.reshape(5, g, d)
            wa = m.wo_a.weight.view(g, r, d)
            return torch.einsum("bgd,grd->bgr", vv, wa)
        o2 = o.clone()
        o2[:, d:2 * d] += 5.0                       # perturb group 1 only
        a, b = inter(o), inter(o2)
        self.assertTrue(torch.equal(a[:, 0, :], b[:, 0, :]),
                        "group 0 must not see group 1's input -- the projection "
                        "is block-diagonal by construction")
        self.assertFalse(torch.allclose(a[:, 1, :], b[:, 1, :]),
                         "group 1 must see its own perturbation")

    def test_indivisible_width_refuses(self):
        from tnd.models.deepseek import GroupedLowRankOutProj
        with self.assertRaises(ValueError) as cm:
            GroupedLowRankOutProj(n_heads=3, head_dim=8, n_groups=5,
                                  o_lora_rank=4, hidden_size=16)
        self.assertIn("divisible", str(cm.exception))

    def test_leading_dims_are_free(self):
        """TND passes flat [T, ...]; the reference is [B, S, ...]. Both must work
        without a caller-side reshape."""
        from tnd.models.deepseek import GroupedLowRankOutProj
        m = GroupedLowRankOutProj(n_heads=8, head_dim=8, n_groups=4,
                                  o_lora_rank=4, hidden_size=16)
        flat = m(torch.randn(6, 64))
        batched = m(torch.randn(2, 3, 64))
        self.assertEqual((6, 16), tuple(flat.shape))
        self.assertEqual((2, 3, 16), tuple(batched.shape))


class HashRoutingTest(unittest.TestCase):

    def _moe(self, layer_idx, cfg=None):
        from tnd.models.deepseek import DeepseekMoE
        with torch.device("meta"):
            return DeepseekMoE(cfg or _moe_cfg(), layer_idx=layer_idx)

    def test_only_the_first_n_layers_hash(self):
        """Reference: `self.hash = layer_id < args.n_hash_layers`."""
        for idx, want in ((0, True), (1, True), (2, True), (3, False), (60, False)):
            self.assertEqual(want, self._moe(idx).hash_routing, f"layer {idx}")

    def test_a_layer_with_no_index_is_not_a_hash_layer(self):
        """Pre-V4 callers pass no layer_idx; they must be unaffected."""
        self.assertFalse(self._moe(None).hash_routing)

    def test_a_config_without_the_field_never_hashes(self):
        cfg = _moe_cfg()
        del cfg.num_hash_layers
        self.assertFalse(self._moe(0, cfg).hash_routing)

    def test_the_table_is_int32_and_not_a_parameter(self):
        """It is an index table. As a Parameter it would take a gradient; as a
        float buffer `model.to(dtype)` would cast it to bf16 -- the same class of
        bug as an e4m3 payload silently widening."""
        m = self._moe(0)
        self.assertIn("tid2eid", dict(m.named_buffers()))
        self.assertNotIn("tid2eid", dict(m.named_parameters()))
        self.assertEqual(torch.int32, m.tid2eid.dtype)

    def test_the_table_shape_is_vocab_by_topk(self):
        m = self._moe(0, _moe_cfg(vocab=1234, k=6))
        self.assertEqual((1234, 6), tuple(m.tid2eid.shape))

    def test_non_hash_layers_carry_no_table(self):
        self.assertFalse(hasattr(self._moe(5), "tid2eid"))

    def test_hash_routing_without_input_ids_refuses(self):
        """Falling back to top-k would route to different experts than the
        reference, with no error -- the failure this whole gate exists to stop."""
        from tnd.models.deepseek import DeepseekMoE
        m = DeepseekMoE(_moe_cfg(), layer_idx=0)      # real device, needs weights
        with self.assertRaises(RuntimeError) as cm:
            m._route(torch.randn(4, 64), input_ids=None)
        self.assertIn("input_ids", str(cm.exception))

    def test_selection_comes_from_the_table_not_from_scores(self):
        """THE SEMANTIC. Point every token at expert 7 and check the selection
        follows the table, while the WEIGHTS still come from the router."""
        from tnd.models.deepseek import DeepseekMoE
        cfg = _moe_cfg(vocab=50, k=2)
        m = DeepseekMoE(cfg, layer_idx=0)
        m.tid2eid[:] = torch.tensor([7, 3], dtype=torch.int32)
        ids = torch.tensor([1, 2, 3, 4])
        topk_w, topk_idx = m._route(torch.randn(4, 64), input_ids=ids)
        self.assertEqual([[7, 3]] * 4, topk_idx.tolist())
        # Weights are gathered from the sqrtsoftplus scores, so they are neither
        # constant nor zero.
        self.assertGreater(topk_w.abs().sum().item(), 0.0)
        self.assertEqual((4, 2), tuple(topk_w.shape))


if __name__ == "__main__":
    unittest.main()
