"""DeepSeek sparse MoE correctness — no download (Phase 3).

Validates the real router+experts+shared-experts MoE (replacing the dense stub)
against a brute-force per-token oracle, and that a full tiny DeepSeek model with
MoE layers produces finite logits. Pure torch (no CUDA op / FlashInfer needed).

    python -m pytest tests/test_deepseek_moe.py -v
"""
from __future__ import annotations

import os
import sys
import types
import unittest

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "..", "python"))


def _ok() -> tuple[bool, str]:
    try:
        import torch  # noqa: F401
        import tnd.models.deepseek  # noqa: F401
        return True, ""
    except Exception as e:  # noqa: BLE001
        return False, f"setup: {e}"


def _torch_is_intact() -> bool:
    """Is torch in this process still usable?

    Several modules in this suite install a stub `torch` into `sys.modules` to
    import a wedge without the real library. When one of them does not put the
    whole `torch.*` module graph back, real torch is left spliced to the stub
    and the next `torch.tensor()` dies inside torch's own C layer with
    `storage_module && PyModule_Check(storage_module) INTERNAL ASSERT FAILED`.

    That is process damage done before this module ran, so skip rather than
    report a failure that points at the wrong code. Running this file on its
    own always exercises the real assertions.
    """
    try:
        import torch
        torch.tensor([0], dtype=torch.int32)
        return True
    except Exception:  # noqa: BLE001
        return False


_OK, _SKIP = _ok()
_POLLUTED = (
    "torch was corrupted by an earlier test's sys.modules stubbing; "
    "run this file alone"
)


def _cfg(**kw):
    base = dict(
        vocab_size=256, hidden_size=64, num_hidden_layers=3, num_attention_heads=4,
        num_key_value_heads=4, kv_lora_rank=32, q_lora_rank=None, qk_nope_head_dim=16,
        qk_rope_head_dim=8, v_head_dim=16, intermediate_size=128, rope_theta=10000.0,
        rope_scaling=None, max_position_embeddings=2048, rms_norm_eps=1e-6,
        attention_bias=False, first_k_dense_replace=1, moe_intermediate_size=48,
        n_routed_experts=8, n_shared_experts=1, num_experts_per_tok=2, moe_layer_freq=1,
        norm_topk_prob=False, routed_scaling_factor=1.0, eos_token_id=0,
    )
    base.update(kw)
    return types.SimpleNamespace(**base)


@unittest.skipUnless(_OK, _SKIP)
class TestDeepseekMoE(unittest.TestCase):

    def _brute_force(self, moe, x):
        """Per-token, per-selected-expert reference (unambiguous oracle)."""
        import torch
        T = x.shape[0]
        scores = moe.gate(x).softmax(dim=-1, dtype=torch.float32)
        topk_w, topk_idx = torch.topk(scores, moe.top_k, dim=-1)
        if moe.norm_topk_prob:
            topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)
        topk_w = (topk_w * moe.routed_scaling_factor).to(x.dtype)
        out = torch.zeros_like(x)
        for t in range(T):
            for j in range(moe.top_k):
                e = int(topk_idx[t, j])
                out[t] += moe.experts[e](x[t:t + 1])[0] * topk_w[t, j]
        if moe.shared_experts is not None:
            out = out + moe.shared_experts(x)
        return out

    def _run_moe_case(self, dtype, dev, **cfg_kw):
        import torch
        from tnd.models.deepseek import DeepseekMoE
        torch.manual_seed(7)
        cfg = _cfg(**cfg_kw)
        moe = DeepseekMoE(cfg).to(dev, dtype).eval()
        # This case validates the *naive* per-expert path against brute force;
        # pin it (forward now auto-stacks + frees experts on first CUDA call,
        # which the fused-path tests exercise explicitly).
        moe._use_fused = False
        for p in moe.parameters():
            if p.dim() >= 2:
                torch.nn.init.normal_(p, 0.0, 0.05)
        x = torch.randn(20, cfg.hidden_size, device=dev, dtype=dtype) * 0.5
        with torch.inference_mode():
            got = moe(x)
            ref = self._brute_force(moe, x)
        cos = torch.nn.functional.cosine_similarity(
            got.float().reshape(1, -1), ref.float().reshape(1, -1)).item()
        mad = (got.float() - ref.float()).abs().max().item()
        self.assertGreaterEqual(cos, 0.9999, f"MoE cos {cos:.6f}")
        self.assertLess(mad, 1e-2, f"MoE max-abs {mad:.5f}")

    def setUp(self):
        if not _torch_is_intact():
            self.skipTest(_POLLUTED)
        import torch
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float32 if self.dev == "cpu" else torch.float16

    def test_moe_vs_bruteforce(self):
        self._run_moe_case(self.dtype, self.dev)

    def test_moe_normalized_topk(self):
        self._run_moe_case(self.dtype, self.dev, norm_topk_prob=True,
                           routed_scaling_factor=2.5, num_experts_per_tok=3)

    def test_moe_fused_vs_bruteforce(self):
        """Fused Triton grouped-GEMM MoE vs the brute-force per-token oracle.

        Triton fused path needs a CUDA device — skip on CPU.
        """
        import torch
        if not torch.cuda.is_available():
            self.skipTest("fused MoE needs CUDA + Triton")
        from tnd.models.deepseek import DeepseekMoE
        torch.manual_seed(7)
        cfg = _cfg()
        moe = DeepseekMoE(cfg).to("cuda", torch.float16).eval()
        for p in moe.parameters():
            if p.dim() >= 2:
                torch.nn.init.normal_(p, 0.0, 0.05)
        moe.process_weights_after_loading()
        moe._use_fused = True
        x = torch.randn(20, cfg.hidden_size, device="cuda",
                        dtype=torch.float16) * 0.5
        with torch.inference_mode():
            got = moe(x)
            ref = self._brute_force(moe, x)
        cos = torch.nn.functional.cosine_similarity(
            got.float().reshape(1, -1), ref.float().reshape(1, -1)).item()
        mad = (got.float() - ref.float()).abs().max().item()
        self.assertGreaterEqual(cos, 0.999, f"fused MoE cos {cos:.6f}")
        self.assertLess(mad, 2e-2, f"fused MoE max-abs {mad:.5f}")

    def test_moe_fused_matches_naive(self):
        """Fused path (``_use_fused=True``) matches the naive loop path.

        Triton fused path needs a CUDA device — skip on CPU.
        """
        import torch
        if not torch.cuda.is_available():
            self.skipTest("fused MoE needs CUDA + Triton")
        from tnd.models.deepseek import DeepseekMoE
        torch.manual_seed(11)
        cfg = _cfg()
        moe = DeepseekMoE(cfg).to("cuda", torch.float16).eval()
        for p in moe.parameters():
            if p.dim() >= 2:
                torch.nn.init.normal_(p, 0.0, 0.05)
        moe.process_weights_after_loading()
        x = torch.randn(20, cfg.hidden_size, device="cuda",
                        dtype=torch.float16) * 0.5
        with torch.inference_mode():
            moe._use_fused = True
            got_fused = moe(x)
            moe._use_fused = False
            got_naive = moe(x)
        cos = torch.nn.functional.cosine_similarity(
            got_fused.float().reshape(1, -1),
            got_naive.float().reshape(1, -1)).item()
        self.assertGreaterEqual(cos, 0.999, f"fused-vs-naive cos {cos:.6f}")

    def test_moe_fused_graph_capturable(self):
        """The fused MoE replays correctly inside a CUDA graph (no host sync,
        fixed shapes) — the v46 DeepSeek decode graph captures the MoE."""
        import torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA graph needs a GPU")
        from tnd.models.deepseek import DeepseekMoE
        torch.manual_seed(5)
        cfg = _cfg()
        moe = DeepseekMoE(cfg).to("cuda", torch.float16).eval()
        for p in moe.parameters():
            if p.dim() >= 2:
                torch.nn.init.normal_(p, 0.0, 0.05)
        moe.process_weights_after_loading()
        moe._use_fused = True
        T = 16
        x = torch.randn(T, cfg.hidden_size, device="cuda", dtype=torch.float16) * 0.5
        with torch.inference_mode():
            # warmup (Triton JIT-compile outside capture)
            for _ in range(3):
                moe(x)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                static_out = moe(x)
            # replay with new inputs
            x2 = torch.randn(T, cfg.hidden_size, device="cuda", dtype=torch.float16) * 0.5
            x.copy_(x2)
            g.replay()
            torch.cuda.synchronize()
            ref = moe(x2)
        cos = torch.nn.functional.cosine_similarity(
            static_out.float().reshape(1, -1), ref.float().reshape(1, -1)).item()
        self.assertGreaterEqual(cos, 0.999, f"graph-replay MoE cos {cos:.6f}")

    # ---- DeepSeek-V4 sqrtsoftplus routing (EPIC-29) ----
    #
    # Before this branch existed, scoring_func="sqrtsoftplus" fell through to
    # the softmax arm: TND accepted the config, routed to different experts
    # than the checkpoint was trained for, and reported no error.

    def test_sqrtsoftplus_matches_the_reference_formula(self):
        """scores = sqrt(softplus(fp32 router logits)), bias for SELECTION only.

        Reference: deepseek-ai/DeepSeek-V4-Flash inference/model.py Gate.forward.
        """
        import torch
        import torch.nn.functional as F
        from tnd.models.deepseek import DeepseekMoE

        torch.manual_seed(0)
        cfg = _cfg(scoring_func="sqrtsoftplus", topk_method="noaux_tc",
                   norm_topk_prob=True, num_experts_per_tok=2)
        moe = DeepseekMoE(cfg).eval()
        moe.gate.e_score_correction_bias = torch.nn.Parameter(
            torch.randn(cfg.n_routed_experts), requires_grad=False)

        x = torch.randn(5, cfg.hidden_size)
        with torch.no_grad():
            topk_w, topk_idx = moe._route(x)

            logits = F.linear(x.float(), moe.gate.weight.float())
            scores = F.softplus(logits).sqrt()
            corrected = scores + moe.gate.e_score_correction_bias.float()
            exp_idx = torch.topk(corrected, cfg.num_experts_per_tok,
                                 dim=-1, sorted=False)[1]
            exp_w = scores.gather(-1, exp_idx)
            exp_w = exp_w / (exp_w.sum(dim=-1, keepdim=True) + 1e-20)
            exp_w = (exp_w * cfg.routed_scaling_factor).to(x.dtype)

        self.assertEqual(sorted(topk_idx.flatten().tolist()),
                         sorted(exp_idx.flatten().tolist()))
        torch.testing.assert_close(topk_w, exp_w, rtol=1e-5, atol=1e-6)

    def test_sqrtsoftplus_selects_differently_from_softmax(self):
        """The two are not interchangeable — which is why the silent fallthrough
        mattered. softplus().sqrt() is monotone in the logit but the ADDITIVE
        bias lands on a different scale, so the selected experts diverge."""
        import torch
        from tnd.models.deepseek import DeepseekMoE

        torch.manual_seed(3)
        common = dict(topk_method="noaux_tc", norm_topk_prob=True,
                      num_experts_per_tok=2, n_routed_experts=8)
        x = torch.randn(64, 64)

        sp = DeepseekMoE(_cfg(scoring_func="sqrtsoftplus", **common)).eval()
        sp.gate.e_score_correction_bias = torch.nn.Parameter(
            torch.randn(8) * 2.0, requires_grad=False)
        sm = DeepseekMoE(_cfg(scoring_func="softmax", **common)).eval()
        sm.gate.weight = torch.nn.Parameter(sp.gate.weight.detach().clone())

        with torch.no_grad():
            _, idx_sp = sp._route(x)
            _, idx_sm = sm._route(x)
        self.assertFalse(torch.equal(torch.sort(idx_sp, -1)[0],
                                     torch.sort(idx_sm, -1)[0]))

    def test_unknown_scoring_func_refuses_instead_of_using_softmax(self):
        from tnd.models.deepseek import DeepseekMoE
        with self.assertRaises(NotImplementedError) as ctx:
            DeepseekMoE(_cfg(scoring_func="gumbel"))
        self.assertIn("gumbel", str(ctx.exception))
        self.assertIn("sqrtsoftplus", str(ctx.exception))

    def test_non_softmax_scorer_without_norm_topk_prob_refuses(self):
        """The reference normalises unconditionally for every non-softmax
        scorer; TND keys off norm_topk_prob. Refuse the combination where the
        two would disagree rather than silently diverge."""
        import torch
        from tnd.models.deepseek import DeepseekMoE
        moe = DeepseekMoE(_cfg(scoring_func="sqrtsoftplus",
                               topk_method="noaux_tc",
                               norm_topk_prob=False)).eval()
        moe.gate.e_score_correction_bias = torch.nn.Parameter(
            torch.zeros(8), requires_grad=False)
        with self.assertRaises(NotImplementedError):
            with torch.no_grad():
                moe._route(torch.randn(2, 64))

    def test_softmax_without_norm_topk_prob_is_still_allowed(self):
        """The guard must not fire on the V2-Lite path it does not concern."""
        import torch
        from tnd.models.deepseek import DeepseekMoE
        moe = DeepseekMoE(_cfg(scoring_func="softmax",
                               norm_topk_prob=False)).eval()
        with torch.no_grad():
            w, _ = moe._route(torch.randn(2, 64))
        self.assertTrue(torch.isfinite(w).all())

    def test_full_model_with_moe_finite(self):
        """Tiny DeepSeek with MoE layers (first_k_dense_replace=1) → finite logits."""
        import torch
        from tnd.models.deepseek import TndDeepseekV2ForCausalLM
        cfg = _cfg(first_k_dense_replace=1)  # layer 0 dense, layers 1-2 MoE
        torch.manual_seed(3)
        model = TndDeepseekV2ForCausalLM(cfg).to(self.dev, self.dtype).eval()
        for p in model.parameters():
            if p.dim() >= 2:
                torch.nn.init.normal_(p, 0.0, 0.02)
        model.process_weights_after_loading()
        # Tiny attention runner only needed for decode; here just prefill (no cache read).
        from tnd.kv_cache import MLAPagedKVCache
        cache = MLAPagedKVCache(num_layers=cfg.num_hidden_layers, num_blocks=8,
                                block_size=16, kv_lora_rank=cfg.kv_lora_rank,
                                qk_rope_head_dim=cfg.qk_rope_head_dim,
                                dtype=self.dtype, device=self.dev)
        T = 6
        with torch.inference_mode():
            logits = model(
                token_ids=torch.arange(T, device=self.dev),
                positions=torch.arange(T, device=self.dev),
                kv_cache=cache,
                slot_mapping=torch.arange(T, dtype=torch.int32, device=self.dev),
                block_table=torch.zeros(1, 1, dtype=torch.int32, device=self.dev),
                seq_lens=torch.tensor([T], dtype=torch.int32, device=self.dev),
                query_start_loc=torch.tensor([0, T], dtype=torch.int32, device=self.dev),
                num_decodes=0, num_prefills=1, max_seq_len=T,
            )
        self.assertTrue(torch.isfinite(logits).all(), "non-finite logits with MoE")


if __name__ == "__main__":
    unittest.main(verbosity=2)
