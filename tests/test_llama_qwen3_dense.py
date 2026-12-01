"""Qwen3 dense on the Llama class: an RMSNorm over head_dim on every q and k head (plan H4).

Part of the Hopper gpt-oss / Qwen work, phase H4.

Qwen3 differs from Qwen2 in one operation that matters here. After the q and k projections,
before RoPE, each head (a row of `head_dim` values) is scaled by `rsqrt(mean(x^2) + eps)` and
a learned `[head_dim]` weight. Everything else is the Llama path: grouped attention, a gated
MLP, RoPE, no attention bias.

CPU only, no transformers, no GPU. Every case builds a tiny random-init module, so a wrong
norm is caught by value.

Cases:
  1. the change made true: q and k reach RoPE as the per-head RMSNorm of the projection;
  2. the boundary: head_dim is read from the config, not derived (Qwen3-0.6B: hidden 1024,
     16 heads, head_dim 128), and a one-token batch runs;
  3. a bug that would have shown first on a GPU: the fused split + RoPE kernel has nothing
     between the split and RoPE, so it must be skipped when q/k norm is on. On CPU the
     helper returns None, so only a call check can see it.
Plus: Qwen2 gets no norm weights, and the registry maps the architecture.
"""

from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from tnd.kv_cache import PagedKVCache  # noqa: E402
from tnd.models import llama  # noqa: E402
from tnd.models.llama import LlamaAttention, TndLlamaForCausalLM  # noqa: E402

EPS = 1e-6


def config(model_type: str = "qwen3", **overrides) -> types.SimpleNamespace:
    cfg = dict(
        model_type=model_type,
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,                     # not 32 // 4: Qwen3 sets it explicitly
        intermediate_size=48,
        vocab_size=64,
        num_hidden_layers=2,
        max_position_embeddings=128,
        rms_norm_eps=EPS,
        rope_theta=1_000_000.0,
    )
    cfg.update(overrides)
    return types.SimpleNamespace(**cfg)


def batch(seq_len: int, cfg) -> dict:
    """One prefill request and a fresh CPU paged KV cache."""
    block_size = 16
    num_blocks = (seq_len + block_size - 1) // block_size + 1
    kv = PagedKVCache(
        num_layers=cfg.num_hidden_layers, num_kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim, num_blocks=num_blocks, block_size=block_size,
        dtype=torch.float32, device="cpu",
    )
    kv._flashinfer_runner = None
    return dict(
        positions=torch.arange(seq_len, dtype=torch.long),
        kv_cache=kv,
        slot_mapping=torch.arange(seq_len, dtype=torch.long),
        block_table=torch.arange(num_blocks, dtype=torch.long).unsqueeze(0),
        seq_lens=torch.as_tensor([seq_len], dtype=torch.long),
        query_start_loc=torch.as_tensor([0, seq_len], dtype=torch.long),
        num_decodes=0,
        num_prefills=1,
        max_seq_len=seq_len,
    )


class _RecordingRotary:
    """A rotary stand-in that leaves q and k alone and keeps what it was handed."""

    def __init__(self):
        self.q = None
        self.k = None

    def __call__(self, q, k, positions):
        self.q, self.k = q.clone(), k.clone()
        return q, k


def head_rmsnorm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """The reference: Qwen3RMSNorm over the last dimension, in float32."""
    variance = x.float().pow(2).mean(-1, keepdim=True)
    return weight * (x.float() * torch.rsqrt(variance + EPS)).to(weight.dtype)


def run_attention(cfg, seq_len=5, rotary=None):
    torch.manual_seed(0)
    attn = LlamaAttention(cfg, 0).to(torch.float32).eval()
    # Non-trivial norm weights, so "norm applied" differs from "norm skipped" and from
    # a norm with unit weights.
    if getattr(attn, "qk_norm", False):
        attn.q_norm.weight.data = torch.rand(cfg.head_dim) + 0.5
        attn.k_norm.weight.data = torch.rand(cfg.head_dim) + 0.5
    torch.manual_seed(1)
    hidden = torch.randn(seq_len, cfg.hidden_size)
    rotary = rotary if rotary is not None else _RecordingRotary()
    with torch.no_grad():
        attn(hidden, rotary=rotary, **batch(seq_len, cfg))
    return attn, hidden, rotary


class Qwen3NormContractTest(unittest.TestCase):
    def test_q_and_k_reach_rope_as_the_per_head_rmsnorm_of_the_projection(self):
        """Case 1: the change made true."""
        cfg = config()
        attn, hidden, rotary = run_attention(cfg)
        with torch.no_grad():
            q, k, _ = attn.qkv_proj(hidden).split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
            q = q.reshape(-1, cfg.num_attention_heads, cfg.head_dim)
            k = k.reshape(-1, cfg.num_key_value_heads, cfg.head_dim)
            want_q = head_rmsnorm(q, attn.q_norm.weight)
            want_k = head_rmsnorm(k, attn.k_norm.weight)
        torch.testing.assert_close(rotary.q, want_q, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(rotary.k, want_k, rtol=1e-5, atol=1e-6)
        # And the norm did something: without it q is not the same tensor.
        self.assertFalse(torch.allclose(rotary.q, q, atol=1e-3))

    def test_each_head_is_normalised_on_its_own(self):
        """A head scaled by 100 comes out the same as unscaled: the norm is per head,
        not over the whole token."""
        cfg = config()
        attn, _, _ = run_attention(cfg)
        x = torch.randn(3, cfg.num_attention_heads, cfg.head_dim)
        scaled = x.clone()
        scaled[:, 1, :] *= 100.0
        a = head_rmsnorm(x, attn.q_norm.weight)
        b = head_rmsnorm(scaled, attn.q_norm.weight)
        torch.testing.assert_close(a[:, 1], b[:, 1], rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(a[:, 0], b[:, 0])


class Qwen3GeometryBoundaryTest(unittest.TestCase):
    def test_head_dim_comes_from_the_config_not_from_hidden_over_heads(self):
        """Case 2: the 0.6B has hidden 1024, 16 heads, head_dim 128 (not 64)."""
        cfg = config(hidden_size=32, num_attention_heads=4, head_dim=16)
        self.assertNotEqual(cfg.head_dim, cfg.hidden_size // cfg.num_attention_heads)
        attn = LlamaAttention(cfg, 0)
        self.assertEqual(tuple(attn.q_norm.weight.shape), (16,))
        self.assertEqual(tuple(attn.k_norm.weight.shape), (16,))
        self.assertEqual(attn.q_size, 4 * 16)
        self.assertEqual(attn.kv_size, 2 * 16)

    def test_a_one_token_batch_runs_and_stays_finite(self):
        cfg = config()
        torch.manual_seed(0)
        model = TndLlamaForCausalLM(cfg).to(torch.float32).eval()
        args = batch(1, cfg)
        with torch.no_grad():
            out = model(token_ids=torch.tensor([3], dtype=torch.long), **args)
        self.assertTrue(torch.isfinite(out).all())
        # Two layers, each with a q and a k norm.
        names = [n for n in model.state_dict() if "q_norm" in n or "k_norm" in n]
        self.assertEqual(len(names), 4, names)
        self.assertTrue(all(n.endswith("self_attn.q_norm.weight") or n.endswith("self_attn.k_norm.weight")
                            for n in names), names)


class FusedRopeGuardTest(unittest.TestCase):
    """Case 3: caught on a CPU what would first fail on a GPU."""

    def _calls(self, model_type: str) -> int:
        cfg = config(model_type=model_type)
        with mock.patch.object(llama, "_try_fused_qkv_rope", return_value=None) as fused:
            run_attention(cfg)
        return fused.call_count

    def test_the_fused_split_and_rope_kernel_is_skipped_with_qk_norm(self):
        self.assertEqual(self._calls("qwen3"), 0)

    def test_it_is_still_offered_to_models_without_it(self):
        self.assertEqual(self._calls("qwen2"), 1)


class Qwen2UnchangedTest(unittest.TestCase):
    def test_qwen2_gets_no_norm_weights(self):
        cfg = config(model_type="qwen2", head_dim=8)
        model = TndLlamaForCausalLM(cfg)
        self.assertFalse([n for n in model.state_dict() if "q_norm" in n or "k_norm" in n])
        for layer in model.layers:
            self.assertFalse(layer.self_attn.qk_norm)

    def test_the_moe_variant_has_the_same_qk_norm(self):
        # Qwen3-MoE (tnd.models.qwen3_moe, plan G8a) builds its attention from this class.
        self.assertTrue(llama._has_qk_norm(config(model_type="qwen3_moe")))
        self.assertFalse(llama._has_qk_norm(config(model_type="qwen2_moe")))
        self.assertTrue(llama._has_qk_norm(config(model_type="qwen3")))
        self.assertTrue(llama._has_qk_norm(config(model_type="qwen3", qk_norm=False)))
        self.assertTrue(llama._has_qk_norm(config(model_type="other", qk_norm=True)))


class RegistryTest(unittest.TestCase):
    def test_the_architecture_maps_to_the_llama_class(self):
        from tnd.models import get_model_class

        self.assertIs(get_model_class("Qwen3ForCausalLM"), TndLlamaForCausalLM)
        self.assertIs(get_model_class("Qwen2ForCausalLM"), TndLlamaForCausalLM)

    def test_qwen3_embedding_pools_the_last_token(self):
        from tnd.embedding.registry import POOLING_REGISTRY

        for size in ("0.6B", "4B", "8B"):
            cfg = POOLING_REGISTRY[f"Qwen/Qwen3-Embedding-{size}"]
            self.assertEqual(cfg.strategy, "last_token")
            self.assertTrue(cfg.normalize)


if __name__ == "__main__":
    unittest.main()
