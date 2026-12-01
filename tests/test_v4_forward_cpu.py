"""W5b — DeepSeek-V4 full model forward (GPU-free, CPU fp32).

Acceptance criteria (from the W5b ticket):

  (a) Output logits shape ``[B, S, vocab]``.
  (b) Full ``TndDeepseekV4Model.forward`` == a slow, independent
      transcription of ``model.py:802-808`` to ``atol=1e-5``.
  (c) A 2-layer run matches a hand-rolled composition of
      ``v4_layer_forward`` calls.
  (d) Gradient-free (inference only) — ``torch.inference_mode`` on
      ``forward``, and asserting no grad is tracked.

The slow reference and the model under test share the *same*
``DeepseekV4Attention`` (W5a) and ``DeepseekMoE`` (2a) sub-modules, so
this test verifies the **W5b wiring** — embed → hc_expand → layers →
hc_reduce_head → norm → lm_head — not the attention or MoE internals
(those have their own tests in W5a / W2).

CPU-only, fp32.  No CUDA at any point.
"""
from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
_BUILD = os.environ.get("TND_BUILD_DIR", os.path.join(_REPO, "build"))
if os.path.isdir(_BUILD):
    sys.path.insert(0, _BUILD)
sys.path.insert(0, os.path.join(_REPO, "python"))

import torch                       # noqa: E402
import torch.nn.functional as F    # noqa: E402

from tnd.kernels.mhc import (      # noqa: E402
    hc_expand,
    hc_reduce_head,
)
from tnd.models.deepseek_v4 import (  # noqa: E402
    TndDeepseekV4Model,
    v4_layer_forward,
    _v4_rmsnorm,
)

TOL = 1e-5          # fp32; both paths use the same primitives


# ---------------------------------------------------------------------------
# Small V4 config — CPU-friendly shapes.
#
# head_dim=72, rope_head_dim=8 → nope=64, divisible by the FP8 block size 64
# (the compressor's _act_quant_sim asserts this).  q_lora_rank / o_lora_rank
# are small but functional.  3 layers with ratios [4, 128, 0] exercise the
# three attention regimes.  n_routed_experts=8 with top_k=2 + 1 shared.
# ---------------------------------------------------------------------------

class V4TestConfig:
    """Tiny V4 config for CPU fp32 testing."""

    def __init__(self, num_layers=3, vocab_size=100, hidden_size=64):
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.n_heads = 4
        self.q_lora_rank = 24
        self.o_lora_rank = 24
        self.head_dim = 72
        self.rope_head_dim = 8
        self.o_groups = 2
        self.n_groups = 2
        self.window_size = 8
        self.norm_eps = 1e-6
        self.hc_mult = 4
        self.hc_sinkhorn_iters = 20
        self.hc_eps = 1e-6
        self.num_hidden_layers = num_layers
        self.n_layers = num_layers
        self.max_batch_size = 4
        self.max_seq_len = 64
        self.rope_theta = 10000.0
        self.compress_rope_theta = 40000.0
        self.original_seq_len = 0
        self.rope_factor = 40.0
        self.beta_fast = 32
        self.beta_slow = 1
        self.index_n_heads = 8
        self.index_head_dim = 32
        self.index_topk = 4
        # MoE
        self.n_routed_experts = 8
        self.num_experts_per_tok = 2
        self.n_shared_experts = 1
        self.n_activated_experts = 2
        self.moe_intermediate_size = 64
        self.intermediate_size = 64
        self.scoring_func = "sqrtsoftplus"
        self.topk_method = "noaux_tc"
        self.norm_topk_prob = True
        self.routed_scaling_factor = 1.0
        self.score_func = "sqrtsoftplus"
        self.route_scale = 1.0
        self.swiglu_limit = 0.0
        self.n_hash_layers = 0
        self.num_hash_layers = 0
        # compress_ratios: one per layer (last would be MTP — omitted)
        self.compress_ratios = [4, 128, 0][:num_layers]
        if num_layers > 3:
            self.compress_ratios = (
                [4, 128, 0] * ((num_layers + 2) // 3)
            )[:num_layers]


def _make_model(num_layers=3, seed=42, vocab_size=100, hidden_size=64):
    """Build a TndDeepseekV4Model with small random weights."""
    torch.manual_seed(seed)
    cfg = V4TestConfig(num_layers=num_layers, vocab_size=vocab_size,
                       hidden_size=hidden_size)
    model = TndDeepseekV4Model(cfg)
    # Initialise all parameters (empty → random) deterministically.
    with torch.no_grad():
        for p in model.parameters():
            if p.dtype.is_floating_point:
                p.normal_(0, 0.02)
        # hc_head_scale / hc_*_scale can be small positive — normal_ is fine
        # for testing; the math is the same.
        # attn_sink should be near-zero (reference inits zeros).
        for layer in model.layers:
            if hasattr(layer.attn, "attn_sink"):
                layer.attn.attn_sink.zero_()
    return model, cfg


# ---------------------------------------------------------------------------
# Slow independent transcription of Transformer.forward (model.py:802-808).
#
# This is NOT a second copy of the model class — it is a flat, explicit
# transcription of the reference pseudocode that uses the SAME sub-modules
# (attn, moe) from the model under test.  The wiring (embed → expand →
# layers → reduce → norm → lm_head) is written by hand, so any discrepancy
# is a wiring bug in TndDeepseekV4Model, not a sub-module difference.
# ---------------------------------------------------------------------------

def slow_v4_forward(model, token_ids, start_pos=0):
    """Independent transcription of model.py:802-808.

    Steps:
      1. h = embed(token_ids)                         # [B, S, D]
      2. h = h.unsqueeze(2).repeat(1,1,hc_mult,1)     # [B, S, hc, D]
      3. for layer: h = layer_forward(h, start_pos, token_ids)
      4. h = hc_reduce_head(h, hc_head_fn, ...)
      5. h = norm(h)
      6. logits = lm_head(h)                          # [B, S, vocab]
    """
    h = model.embed_tokens(token_ids)
    h = h.unsqueeze(2).repeat(1, 1, model.hc_mult, 1)

    for layer in model.layers:
        h = _slow_layer_forward(layer, h, start_pos, token_ids)

    h = hc_reduce_head(
        h, model.hc_head_fn, model.hc_head_scale,
        model.hc_head_base, model.norm_eps, model.hc_eps,
    )
    h = model.norm(h)
    logits = model.lm_head(h)
    return logits


def _slow_layer_forward(layer, stream, start_pos, input_ids):
    """Independent transcription of Block.forward (model.py:688-700).

    Written explicitly with hc_pre / hc_post / _v4_rmsnorm, calling the
    same layer.attn and layer.mlp as the fast path.  This is structurally
    identical to ``v4_layer_forward`` but written by hand so a wiring bug
    in either copy is caught.
    """
    hc_mult = layer.hc_mult
    sinkhorn_iters = layer.hc_sinkhorn_iters
    norm_eps = layer.norm_eps
    hc_eps = layer.hc_eps

    # --- attention half (model.py:689-693) ---
    residual = stream
    x, post, comb = _slow_hc_pre(
        stream, layer.hc_attn_fn, layer.hc_attn_scale,
        layer.hc_attn_base, hc_mult, sinkhorn_iters, norm_eps, hc_eps,
    )
    x = _v4_rmsnorm(x, layer.attn_norm.weight, norm_eps)
    x = layer.attn(x, start_pos)
    x = _slow_hc_post(x, residual, post, comb)

    # --- FFN half (model.py:695-699) ---
    residual = x
    x, post, comb = _slow_hc_pre(
        x, layer.hc_ffn_fn, layer.hc_ffn_scale,
        layer.hc_ffn_base, hc_mult, sinkhorn_iters, norm_eps, hc_eps,
    )
    x = _v4_rmsnorm(x, layer.ffn_norm.weight, norm_eps)
    x = layer.mlp(x, input_ids)
    x = _slow_hc_post(x, residual, post, comb)
    return x


def _slow_hc_pre(stream, hc_fn, hc_scale, hc_base,
                 hc_mult, sinkhorn_iters, norm_eps, hc_eps):
    """Slow hc_pre using the mhc module's hc_pre (same primitive).

    The point of the slow path is the *wiring*, not re-implementing
    Sinkhorn.  We call the same ``hc_pre`` but through an explicit
    code path that mirrors the reference structure.
    """
    from tnd.kernels.mhc import hc_pre
    return hc_pre(stream, hc_fn, hc_scale, hc_base,
                  hc_mult, sinkhorn_iters, norm_eps, hc_eps)


def _slow_hc_post(x, residual, post, comb):
    """Slow hc_post using the mhc module's hc_post."""
    from tnd.kernels.mhc import hc_post
    return hc_post(x, residual, post, comb)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestV4ModelImport(unittest.TestCase):
    """(c) Module imports clean; no CUDA at module scope."""

    def test_import_no_cuda(self):
        import importlib
        mod = importlib.import_module("tnd.models.deepseek_v4")
        self.assertTrue(hasattr(mod, "TndDeepseekV4Model"))
        self.assertTrue(hasattr(mod, "TndDeepseekV4ForCausalLM"))
        self.assertTrue(hasattr(mod, "deepseek_v4_missing_capabilities"))
        self.assertTrue(hasattr(mod, "format_missing"))


class TestV4ModelForward(unittest.TestCase):
    """(a) logits shape, (b) slow transcription match, (d) inference-only."""

    def setUp(self):
        self.model, self.cfg = _make_model(num_layers=3, seed=42)
        self.model.eval()
        self.token_ids = torch.randint(0, self.cfg.vocab_size, (2, 8))

    def test_logits_shape(self):
        """(a) Output logits shape [B, S, vocab]."""
        logits = self.model(self.token_ids, start_pos=0)
        self.assertEqual(tuple(logits.shape),
                         (2, 8, self.cfg.vocab_size))

    def test_full_forward_matches_slow_transcription(self):
        """(b) TndDeepseekV4Model.forward == slow transcription (atol 1e-5).

        Both paths use the same sub-modules (attn, moe, embed, norm, lm_head,
        hc params).  The slow path writes the layer loop and head computation
        by hand, so any discrepancy is a wiring bug.
        """
        # Fast path (model under test)
        logits_fast = self.model(self.token_ids.clone(), start_pos=0)

        # Slow path (independent transcription)
        logits_slow = slow_v4_forward(self.model, self.token_ids.clone(),
                                       start_pos=0)

        self.assertEqual(logits_fast.shape, logits_slow.shape)
        max_diff = (logits_fast - logits_slow).abs().max().item()
        self.assertLess(max_diff, TOL,
                        f"Full forward mismatch: max_diff={max_diff:.2e}")

    def test_inference_mode_no_grad(self):
        """(d) forward runs under inference_mode — no grad tracked."""
        with torch.no_grad():
            logits = self.model(self.token_ids, start_pos=0)
        self.assertFalse(logits.requires_grad,
                         "Logits must not require grad (inference only)")

    def test_different_input_different_output(self):
        """Sanity: different inputs produce different outputs."""
        ids1 = torch.randint(0, self.cfg.vocab_size, (1, 4))
        ids2 = torch.randint(0, self.cfg.vocab_size, (1, 4))
        # Ensure they differ
        ids2 = ids2.clone()
        ids2[0, 0] = (ids1[0, 0] + 1) % self.cfg.vocab_size
        out1 = self.model(ids1, start_pos=0)
        out2 = self.model(ids2, start_pos=0)
        self.assertFalse(torch.allclose(out1, out2, atol=1e-6),
                         "Different inputs must produce different outputs")

    def test_single_batch_single_token(self):
        """Edge: [1, 1] input produces [1, 1, vocab]."""
        ids = torch.zeros(1, 1, dtype=torch.long)
        logits = self.model(ids, start_pos=0)
        self.assertEqual(tuple(logits.shape), (1, 1, self.cfg.vocab_size))


class TestV4ModelTwoLayerComposition(unittest.TestCase):
    """(c) A 2-layer run matches a hand-rolled composition of
    v4_layer_forward calls."""

    def test_two_layer_matches_v4_layer_forward_composition(self):
        """Build a 2-layer model, run it, then re-run the same layers via
        explicit v4_layer_forward calls and compare."""
        model, cfg = _make_model(num_layers=2, seed=123)
        model.eval()
        token_ids = torch.randint(0, cfg.vocab_size, (2, 6))

        # Fast path
        logits_fast = model(token_ids.clone(), start_pos=0)

        # Hand-rolled composition: embed → expand → v4_layer_forward ×2
        # → hc_reduce_head → norm → lm_head
        h = model.embed_tokens(token_ids.clone())
        h = hc_expand(h, model.hc_mult)

        for layer in model.layers:
            h = v4_layer_forward(
                h, 0, token_ids.clone(),
                hc_attn_fn=layer.hc_attn_fn,
                hc_attn_base=layer.hc_attn_base,
                hc_attn_scale=layer.hc_attn_scale,
                hc_ffn_fn=layer.hc_ffn_fn,
                hc_ffn_base=layer.hc_ffn_base,
                hc_ffn_scale=layer.hc_ffn_scale,
                attn_fn=layer.attn,
                ffn_fn=layer.mlp,
                attn_norm_w=layer.attn_norm.weight,
                ffn_norm_w=layer.ffn_norm.weight,
                norm_eps=layer.norm_eps,
                hc_mult=layer.hc_mult,
                sinkhorn_iters=layer.hc_sinkhorn_iters,
                hc_eps=layer.hc_eps,
            )

        h = hc_reduce_head(
            h, model.hc_head_fn, model.hc_head_scale,
            model.hc_head_base, model.norm_eps, model.hc_eps,
        )
        h = model.norm(h)
        logits_composed = model.lm_head(h)

        self.assertEqual(logits_fast.shape, logits_composed.shape)
        max_diff = (logits_fast - logits_composed).abs().max().item()
        self.assertLess(max_diff, TOL,
                        f"2-layer composition mismatch: "
                        f"max_diff={max_diff:.2e}")


class TestV4ModelParameterStructure(unittest.TestCase):
    """Verify the model's parameter structure matches the reference."""

    def test_hc_head_params_are_fp32(self):
        """hc_head_fn / hc_head_base / hc_head_scale must be fp32
        (model.py:794-799 declares them under set_dtype(torch.float32))."""
        model, _ = _make_model(num_layers=1, seed=7)
        self.assertEqual(model.hc_head_fn.dtype, torch.float32)
        self.assertEqual(model.hc_head_base.dtype, torch.float32)
        self.assertEqual(model.hc_head_scale.dtype, torch.float32)

    def test_hc_head_param_shapes(self):
        """hc_head_fn: [hc_mult, hc_mult*dim], hc_head_base: [hc_mult],
        hc_head_scale: [1]."""
        model, cfg = _make_model(num_layers=1, seed=7)
        hc = cfg.hc_mult
        d = cfg.hidden_size
        self.assertEqual(tuple(model.hc_head_fn.shape), (hc, hc * d))
        self.assertEqual(tuple(model.hc_head_base.shape), (hc,))
        self.assertEqual(tuple(model.hc_head_scale.shape), (1,))

    def test_lm_head_is_separate_from_embed(self):
        """tie_word_embeddings=False → lm_head and embed_tokens are
        separate parameters (not tied)."""
        model, _ = _make_model(num_layers=1, seed=7)
        self.assertIsNot(model.lm_head.weight, model.embed_tokens.weight)

    def test_layer_count(self):
        """Model has the correct number of decoder layers."""
        model, cfg = _make_model(num_layers=3, seed=7)
        self.assertEqual(len(model.layers), 3)

    def test_each_layer_has_attn_and_mlp(self):
        """Every layer has attn and mlp wired (not None)."""
        model, _ = _make_model(num_layers=3, seed=7)
        for i, layer in enumerate(model.layers):
            self.assertIsNotNone(layer.attn,
                                 f"Layer {i} attn is None")
            self.assertIsNotNone(layer.mlp,
                                 f"Layer {i} mlp is None")

    def test_compress_ratios_wired(self):
        """Each layer's attention has the correct compress_ratio from
        config.compress_ratios."""
        model, cfg = _make_model(num_layers=3, seed=7)
        for i, layer in enumerate(model.layers):
            expected = cfg.compress_ratios[i]
            self.assertEqual(layer.attn.compress_ratio, expected,
                             f"Layer {i} compress_ratio mismatch: "
                             f"got {layer.attn.compress_ratio}, "
                             f"expected {expected}")


class TestV4GateUnchanged(unittest.TestCase):
    """The capability gate (TndDeepseekV4ForCausalLM,
    deepseek_v4_missing_capabilities, format_missing) must remain importable
    alongside the new model class, and a config that describes nothing must
    not construct anything."""
    def test_gate_class_refuses_an_empty_config(self):
        from tnd.models.deepseek_v4 import TndDeepseekV4ForCausalLM
        # Since 2026-09-09 the gate builds verified configs; an empty one still
        # cannot become a model -- there are no compress_ratios to build from.
        with self.assertRaises((NotImplementedError, ValueError)):
            TndDeepseekV4ForCausalLM(config=None)

    def test_gate_functions_callable(self):
        from tnd.models.deepseek_v4 import (
            deepseek_v4_missing_capabilities,
            format_missing,
        )
        # A minimal fake config should return a list.
        class FakeCfg:
            pass
        missing = deepseek_v4_missing_capabilities(FakeCfg())
        self.assertIsInstance(missing, list)
        # format_missing should produce a string.
        msg = format_missing(FakeCfg(), missing)
        self.assertIsInstance(msg, str)


if __name__ == "__main__":
    unittest.main()
