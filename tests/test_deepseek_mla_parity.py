"""DeepSeekMLA attention-layer parity — GPU, NO download (plan item #4).

Builds a *tiny* synthetic DeepSeekMLA attention layer with random weights and
compares ONE decode step and a prefill forward against an in-test pure-PyTorch
**naive MLA reference** (fully materialized MHA — no paging, no W_UK/W_UV
absorption, no FlashInfer) wired to the SAME random weights and the SAME RoPE.

This is the oracle the design §5 calls for: it proves the absorption algebra
(§7.1), the paged ``reshape_and_cache_mla`` write path, and the FlashInfer MLA
decode wiring without any HuggingFace weight download.

Two configurations are exercised (design §5):
  * ``q_lora_rank = None``  — V2-Lite direct-``q_proj`` branch.
  * ``q_lora_rank = 96``    — V2/V3 ``q_a_proj`` + ``q_a_layernorm`` + ``q_b_proj``.

``rope_scaling = None`` so ``mscale = 1`` and ``sm_scale = 1/sqrt(P+R)`` exactly.

Tiny dims (design §5):
    hidden=256, H=4, kv_lora_rank=128, qk_nope=32, qk_rope=16, v=32.

Acceptance: cosine >= 0.999 AND max-abs < 1e-2 in fp16, decode + prefill, both
q-paths.

Skipped automatically when there is no GPU, FlashInfer-MLA is unavailable, or
the DeepSeek layer is not importable. Imports guarded for a torch-less host.

    python -m unittest tests.test_deepseek_mla_parity -v
    pytest tests/test_deepseek_mla_parity.py -v
"""
from __future__ import annotations

import os
import sys
import types
import unittest

_HERE = os.path.dirname(__file__)
_PYTHON_DIR = os.path.join(_HERE, "..", "python")
_BUILD_DIR = os.environ.get("TND_BUILD_DIR", os.path.join(_HERE, "..", "build"))
sys.path.insert(0, _PYTHON_DIR)
if os.path.isdir(_BUILD_DIR):
    sys.path.insert(0, _BUILD_DIR)


def _capabilities() -> tuple[bool, str]:
    try:
        import torch
        if not torch.cuda.is_available():
            return False, "no CUDA"
        from tnd.flashinfer_attention import mla_available
        if not mla_available():
            return False, "flashinfer.mla unavailable"
        from tnd.kv_cache import MLAPagedKVCache  # noqa: F401
        import tnd.models.deepseek  # noqa: F401
        return True, ""
    except Exception as e:
        return False, f"setup error: {e}"


_OK, _SKIP_REASON = _capabilities()


def _resolve_mla_layer_class():
    """Find the DeepSeekMLA attention-layer class in tnd.models.deepseek.

    The design names it 'DeepSeekMLA attention layer'; tolerate a couple of
    spelling variants so the parity test does not break on a cosmetic rename.
    """
    import tnd.models.deepseek as ds
    for name in ("DeepSeekMLA", "DeepseekMLA", "DeepseekV2Attention",
                 "DeepSeekV2Attention", "DeepseekV2MLAAttention"):
        cls = getattr(ds, name, None)
        if cls is not None:
            return cls, name
    return None, ""


def _make_config(q_lora_rank, *, hidden=256, num_heads=4, kv_lora_rank=128,
                 qk_nope_head_dim=32, qk_rope_head_dim=16, v_head_dim=32):
    """A SimpleNamespace mimicking the subset of a DeepSeek HF config the MLA
    layer reads. rope_scaling=None ⇒ mscale=1."""
    return types.SimpleNamespace(
        hidden_size=hidden,
        num_attention_heads=num_heads,
        num_key_value_heads=num_heads,
        kv_lora_rank=kv_lora_rank,
        q_lora_rank=q_lora_rank,
        qk_nope_head_dim=qk_nope_head_dim,
        qk_rope_head_dim=qk_rope_head_dim,
        v_head_dim=v_head_dim,
        rope_theta=10000.0,
        rope_scaling=None,
        max_position_embeddings=4096,
        rms_norm_eps=1e-6,
        attention_bias=False,
        first_k_dense_replace=0,
    )


@unittest.skipUnless(_OK, _SKIP_REASON)
class TestDeepSeekMLAParity(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        cls.device = "cuda"
        cls.dtype = torch.float16
        cls.page_size = 16
        cls.layer_cls, cls.layer_name = _resolve_mla_layer_class()

    # ------------------------------------------------------------------
    # In-test NAIVE reference — fully materialized MHA, no absorption, no
    # paging, no FlashInfer. Reads the SAME submodules off the TND layer so
    # weights are shared exactly. Mirrors design §7.1 prefill/decode algebra
    # but with materialized K/V over all positions (the oracle).
    # ------------------------------------------------------------------
    @staticmethod
    def _dim(layer, cfg, *names):
        """Resolve a dimension from the layer (preferred) or the config —
        hardens parity against a cosmetic attribute rename on the layer."""
        for n in names:
            if hasattr(layer, n):
                return getattr(layer, n)
        for n in names:
            if hasattr(cfg, n):
                return getattr(cfg, n)
        raise AttributeError(f"none of {names} on layer/config")

    def _naive_reference(self, layer, cfg, hidden_states, positions, rope):
        """Full materialized causal MHA over `hidden_states` (T tokens).

        Returns [T, hidden] — the per-token attention block output AFTER o_proj,
        same as the TND layer's forward returns for that segment.
        """
        torch = self.torch
        T = hidden_states.shape[0]
        H = self._dim(layer, cfg, "num_heads", "num_attention_heads")
        P = self._dim(layer, cfg, "qk_nope_head_dim")
        R = self._dim(layer, cfg, "qk_rope_head_dim")
        V = self._dim(layer, cfg, "v_head_dim")
        Lkv = self._dim(layer, cfg, "kv_lora_rank")
        sm_scale = (P + R) ** -0.5  # rope_scaling=None ⇒ mscale=1

        # ---- compressed latent path (shared with TND) ----
        c = layer.kv_a_proj_with_mqa(hidden_states)        # [T, Lkv+R]
        kv_c, k_pe = c.split([Lkv, R], dim=-1)             # [T,Lkv], [T,R]
        kv_c_n = layer.kv_a_layernorm(kv_c)                # [T, Lkv]

        # Materialize K_nope / V via kv_b_proj (NO absorption — naive path).
        kvb = layer.kv_b_proj(kv_c_n).view(T, H, P + V)    # [T,H,P+V]
        k_nope, v = kvb.split([P, V], dim=-1)              # [T,H,P], [T,H,V]

        # ---- query path (shared with TND) ----
        if getattr(layer, "q_lora_rank", None):
            q = layer.q_b_proj(layer.q_a_layernorm(layer.q_a_proj(hidden_states)))
        else:
            q = layer.q_proj(hidden_states)
        q = q.view(T, H, P + R)
        q_nope, q_pe = q.split([P, R], dim=-1)             # [T,H,P], [T,H,R]

        # ---- RoPE on the *_pe slices (k_pe is a single MQA head) ----
        # rope.forward(q, k, positions) applies to the last dim. We rope q_pe
        # (per-head) and k_pe (1 head) consistently with the TND layer.
        # DeepSeek de-interleaves the pe slice before RoPE (the TND layer does
        # this via _deinterleave_pe); the oracle must match.
        di = type(layer)._deinterleave_pe
        k_pe_h = di(k_pe).unsqueeze(1)                     # [T,1,R]
        q_pe_r, k_pe_r = rope(di(q_pe), k_pe_h, positions) # [T,H,R], [T,1,R]
        k_pe_exp = k_pe_r.expand(T, H, R)                  # broadcast MQA → H

        # ---- assemble full-width q/k (192-style: P+R) and run causal MHA ----
        q_full = torch.cat([q_nope, q_pe_r], dim=-1)       # [T,H,P+R]
        k_full = torch.cat([k_nope, k_pe_exp], dim=-1)     # [T,H,P+R]

        import torch.nn.functional as Fn
        # SDPA over [H, T, *] with Ev=V != E=P+R.
        q_s = q_full.transpose(0, 1)                       # [H,T,P+R]
        k_s = k_full.transpose(0, 1)                       # [H,T,P+R]
        v_s = v.transpose(0, 1)                            # [H,T,V]
        o = Fn.scaled_dot_product_attention(
            q_s, k_s, v_s, is_causal=True, scale=sm_scale,
        )                                                  # [H,T,V]
        o = o.transpose(0, 1).reshape(T, H * V)            # [T, H*V]
        return layer.o_proj(o)

    def _decode_reference(self, layer, cfg, prefix_hidden, new_hidden,
                          prefix_pos, new_pos, rope):
        """Naive decode: one new token attends to (prefix + itself) with the
        full materialized MHA. Returns [1, hidden]."""
        torch = self.torch
        all_hidden = torch.cat([prefix_hidden, new_hidden], dim=0)
        all_pos = torch.cat([prefix_pos, new_pos], dim=0)
        out = self._naive_reference(layer, cfg, all_hidden, all_pos, rope)
        return out[-1:].contiguous()  # last token only

    def _build_layer(self, q_lora_rank):
        torch = self.torch
        if self.layer_cls is None:
            self.skipTest(
                "DeepSeekMLA attention-layer class not found in "
                "tnd.models.deepseek (looked for DeepSeekMLA / DeepseekMLA / "
                "DeepseekV2Attention …)."
            )
        cfg = _make_config(q_lora_rank)
        torch.manual_seed(0x5EED + (q_lora_rank or 0))
        # The layer constructor signature mirrors LlamaAttention(config, layer_idx).
        layer = self.layer_cls(cfg, 0).to(device=self.device, dtype=self.dtype)
        # Randomize weights away from the (zero-bias / ones-norm) init so the
        # parity is non-trivial.
        for p in layer.parameters():
            if p.dim() >= 2:
                torch.nn.init.normal_(p, mean=0.0, std=0.02)
        layer.eval()
        # Finalize weight splits for absorption (W_UK_T / W_UV) — required
        # before the absorbed decode path.
        if hasattr(layer, "process_weights_after_loading"):
            layer.process_weights_after_loading()
        return layer, cfg

    def _make_rope(self, cfg):
        from tnd.rotary_embedding import get_rope
        # RoPE acts only on the qk_rope_head_dim slice.
        return get_rope(
            cfg.qk_rope_head_dim, cfg.max_position_embeddings,
            cfg.rope_theta, cfg.rope_scaling,
        ).to(self.device)

    def _make_mla_cache_and_runner(self, cfg):
        from tnd.kv_cache import MLAPagedKVCache
        from tnd.flashinfer_attention import FlashInferMLADecodeRunner
        num_blocks = 64
        cache = MLAPagedKVCache(
            num_layers=1, num_blocks=num_blocks, block_size=self.page_size,
            kv_lora_rank=cfg.kv_lora_rank, qk_rope_head_dim=cfg.qk_rope_head_dim,
            dtype=self.dtype, device=self.device,
        )
        runner = FlashInferMLADecodeRunner(
            max_num_seqs=4, max_blocks_per_seq=num_blocks // 4,
            page_size=self.page_size, num_heads=cfg.num_attention_heads,
            kv_lora_rank=cfg.kv_lora_rank, qk_rope_head_dim=cfg.qk_rope_head_dim,
            dtype=self.dtype, device=self.device,
        )
        cache._mla_runner = runner
        return cache, runner

    def _assert_parity(self, ref, got, tag):
        torch = self.torch
        ref_f = ref.float().reshape(-1)
        got_f = got.float().reshape(-1)
        self.assertEqual(ref.shape, got.shape, f"{tag}: shape mismatch")
        cos = torch.nn.functional.cosine_similarity(
            ref_f.unsqueeze(0), got_f.unsqueeze(0), dim=-1,
        ).item()
        max_abs = (ref_f - got_f).abs().max().item()
        self.assertGreaterEqual(
            cos, 0.999, f"{tag}: cosine {cos:.6f} < 0.999",
        )
        self.assertLess(
            max_abs, 1e-2, f"{tag}: max-abs {max_abs:.5f} >= 1e-2",
        )

    # ------------------------------------------------------------------
    # Prefill parity: a single sequence of T tokens through the TND layer's
    # prefill path vs the naive materialized-MHA reference.
    # ------------------------------------------------------------------
    def _run_prefill_case(self, q_lora_rank):
        torch = self.torch
        layer, cfg = self._build_layer(q_lora_rank)
        rope = self._make_rope(cfg)
        cache, runner = self._make_mla_cache_and_runner(cfg)

        T = 12
        hidden = (torch.randn(
            T, cfg.hidden_size, dtype=self.dtype, device=self.device) * 0.5)
        positions = torch.arange(T, dtype=torch.long, device=self.device)
        slot_mapping = torch.arange(T, dtype=torch.int32, device=self.device)
        seq_lens = torch.tensor([T], dtype=torch.int32, device=self.device)
        block_table = torch.arange(
            (T + self.page_size - 1) // self.page_size,
            dtype=torch.int32, device=self.device,
        ).view(1, -1)
        query_start_loc = torch.tensor(
            [0, T], dtype=torch.int32, device=self.device)

        with torch.inference_mode():
            got = layer(
                hidden_states=hidden,
                positions=positions,
                kv_cache=cache,
                slot_mapping=slot_mapping,
                block_table=block_table,
                seq_lens=seq_lens,
                query_start_loc=query_start_loc,
                num_decodes=0,
                num_prefills=1,
                max_seq_len=T,
            )
            ref = self._naive_reference(layer, cfg, hidden, positions, rope)

        self._assert_parity(ref, got, f"prefill q_lora_rank={q_lora_rank}")
        return layer, cfg, rope, cache, runner, hidden, positions

    # ------------------------------------------------------------------
    # Decode parity: prefill a prefix, then one decode step through the TND
    # absorbed-MQA path vs the naive reference over (prefix + new token).
    # ------------------------------------------------------------------
    def _run_decode_case(self, q_lora_rank):
        torch = self.torch
        layer, cfg = self._build_layer(q_lora_rank)
        rope = self._make_rope(cfg)
        cache, runner = self._make_mla_cache_and_runner(cfg)

        prefix_len = 7
        prefix_hidden = (torch.randn(
            prefix_len, cfg.hidden_size, dtype=self.dtype, device=self.device) * 0.5)
        prefix_pos = torch.arange(
            prefix_len, dtype=torch.long, device=self.device)
        prefix_slots = torch.arange(
            prefix_len, dtype=torch.int32, device=self.device)
        n_pref_blocks = (prefix_len + self.page_size - 1) // self.page_size

        # 1) Prefill the prefix so the latent cache holds [0..prefix_len).
        with torch.inference_mode():
            layer(
                hidden_states=prefix_hidden,
                positions=prefix_pos,
                kv_cache=cache,
                slot_mapping=prefix_slots,
                block_table=torch.arange(
                    n_pref_blocks, dtype=torch.int32, device=self.device).view(1, -1),
                seq_lens=torch.tensor(
                    [prefix_len], dtype=torch.int32, device=self.device),
                query_start_loc=torch.tensor(
                    [0, prefix_len], dtype=torch.int32, device=self.device),
                num_decodes=0,
                num_prefills=1,
                max_seq_len=prefix_len,
            )

        # 2) One decode step for the new token at position prefix_len.
        new_hidden = (torch.randn(
            1, cfg.hidden_size, dtype=self.dtype, device=self.device) * 0.5)
        new_pos = torch.tensor(
            [prefix_len], dtype=torch.long, device=self.device)
        new_slot = torch.tensor(
            [prefix_len], dtype=torch.int32, device=self.device)
        full_len = prefix_len + 1
        seq_lens = torch.tensor([full_len], dtype=torch.int32, device=self.device)
        block_table = torch.arange(
            (full_len + self.page_size - 1) // self.page_size,
            dtype=torch.int32, device=self.device).view(1, -1)
        query_start_loc = torch.tensor([0, 1], dtype=torch.int32, device=self.device)

        # The model_runner prepares the MLA runner once per decode step, passing
        # the model's MLA sm_scale (1/sqrt(P+R)) — FlashInfer bakes it into plan().
        runner.prepare(block_table, seq_lens, scale=layer.sm_scale)
        with torch.inference_mode():
            got = layer(
                hidden_states=new_hidden,
                positions=new_pos,
                kv_cache=cache,
                slot_mapping=new_slot,
                block_table=block_table,
                seq_lens=seq_lens,
                query_start_loc=query_start_loc,
                num_decodes=1,
                num_prefills=0,
                max_seq_len=full_len,
            )
            ref = self._decode_reference(
                layer, cfg, prefix_hidden, new_hidden, prefix_pos, new_pos, rope,
            )
        runner._plan_valid = False  # mirror model_runner post-forward reset

        self._assert_parity(ref, got, f"decode q_lora_rank={q_lora_rank}")

    # ------------------------------------------------------------------
    # Paged-prefill parity. The materialized-SDPA prefill arms attend only the
    # tokens handed to them THIS call, so a row whose prompt was fast-forwarded
    # onto a cached prefix silently loses that prefix. The absorbed paged arm
    # reads the latent cache instead. Two claims:
    #   A. cold prefill  — paged arm == naive reference (same attention, other route)
    #   B. cached prefix — paged arm == naive reference over prefix + new tokens,
    #      which is the case the old code could not express at all.
    # ------------------------------------------------------------------
    def _run_paged_prefill_cold(self, q_lora_rank):
        torch = self.torch
        layer, cfg = self._build_layer(q_lora_rank)
        rope = self._make_rope(cfg)
        cache, runner = self._make_mla_cache_and_runner(cfg)

        T = 12
        hidden = (torch.randn(
            T, cfg.hidden_size, dtype=self.dtype, device=self.device) * 0.5)
        positions = torch.arange(T, dtype=torch.long, device=self.device)
        slot_mapping = torch.arange(T, dtype=torch.int32, device=self.device)
        seq_lens = torch.tensor([T], dtype=torch.int32, device=self.device)
        block_table = torch.arange(
            (T + self.page_size - 1) // self.page_size,
            dtype=torch.int32, device=self.device).view(1, -1)
        qsl = torch.tensor([0, T], dtype=torch.int32, device=self.device)

        # The layer writes the latent for all rows at the top of forward, so the
        # cache is populated before attention reads it even on a cold step.
        runner.prepare_prefill(block_table, seq_lens, qsl, scale=layer.sm_scale)
        with torch.inference_mode():
            got = layer(
                hidden_states=hidden, positions=positions, kv_cache=cache,
                slot_mapping=slot_mapping, block_table=block_table,
                seq_lens=seq_lens, query_start_loc=qsl,
                num_decodes=0, num_prefills=1, max_seq_len=T,
            )
            ref = self._naive_reference(layer, cfg, hidden, positions, rope)
        runner._prefill_plan_valid = False

        self._assert_parity(
            ref, got, f"paged prefill cold q_lora_rank={q_lora_rank}")

    def _run_paged_prefill_cached(self, q_lora_rank):
        torch = self.torch
        layer, cfg = self._build_layer(q_lora_rank)
        rope = self._make_rope(cfg)
        cache, runner = self._make_mla_cache_and_runner(cfg)

        prefix_len, new_len = 8, 5
        full_len = prefix_len + new_len
        all_hidden = (torch.randn(
            full_len, cfg.hidden_size, dtype=self.dtype, device=self.device) * 0.5)
        all_pos = torch.arange(full_len, dtype=torch.long, device=self.device)
        n_blocks = (full_len + self.page_size - 1) // self.page_size
        block_table = torch.arange(
            n_blocks, dtype=torch.int32, device=self.device).view(1, -1)

        # 1) Lay the prefix down in the cache, exactly as a previous request
        #    would have left it.
        with torch.inference_mode():
            layer(
                hidden_states=all_hidden[:prefix_len],
                positions=all_pos[:prefix_len],
                kv_cache=cache,
                slot_mapping=torch.arange(
                    prefix_len, dtype=torch.int32, device=self.device),
                block_table=block_table,
                seq_lens=torch.tensor(
                    [prefix_len], dtype=torch.int32, device=self.device),
                query_start_loc=torch.tensor(
                    [0, prefix_len], dtype=torch.int32, device=self.device),
                num_decodes=0, num_prefills=1, max_seq_len=prefix_len,
            )

        # 2) The fast-forwarded step: new_len query tokens, but the row's paged
        #    length is the FULL prompt. seq_lens > q_len is the whole point —
        #    causal masking end-aligns the query window against the KV, so token
        #    j of this step attends [0, prefix_len + j].
        seq_lens = torch.tensor(
            [full_len], dtype=torch.int32, device=self.device)
        qsl = torch.tensor([0, new_len], dtype=torch.int32, device=self.device)
        runner.prepare_prefill(block_table, seq_lens, qsl, scale=layer.sm_scale)
        with torch.inference_mode():
            got = layer(
                hidden_states=all_hidden[prefix_len:],
                positions=all_pos[prefix_len:],
                kv_cache=cache,
                slot_mapping=torch.arange(
                    prefix_len, full_len, dtype=torch.int32, device=self.device),
                block_table=block_table,
                seq_lens=seq_lens,
                query_start_loc=qsl,
                num_decodes=0, num_prefills=1, max_seq_len=full_len,
            )
            # Reference: the whole prompt computed in one go; compare the tail.
            ref_full = self._naive_reference(layer, cfg, all_hidden, all_pos, rope)
            ref = ref_full[prefix_len:]
        runner._prefill_plan_valid = False

        self._assert_parity(
            ref, got, f"paged prefill cached q_lora_rank={q_lora_rank}")

    def test_paged_prefill_cold_q_lora_none(self):
        self._run_paged_prefill_cold(None)

    def test_paged_prefill_cached_q_lora_none(self):
        self._run_paged_prefill_cached(None)

    def test_paged_prefill_cached_q_lora_96(self):
        self._run_paged_prefill_cached(96)

    # ---- the four cases (prefill + decode × two q-paths) ----
    def test_prefill_q_lora_none(self):
        self._run_prefill_case(q_lora_rank=None)

    def test_prefill_q_lora_96(self):
        self._run_prefill_case(q_lora_rank=96)

    def test_decode_q_lora_none(self):
        self._run_decode_case(q_lora_rank=None)

    def test_decode_q_lora_96(self):
        self._run_decode_case(q_lora_rank=96)


if __name__ == "__main__":
    unittest.main(verbosity=2)
