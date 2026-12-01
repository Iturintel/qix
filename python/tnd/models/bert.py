"""BERT/RoBERTa-family encoder model with TND batch metadata.

Targets the production-dominant single-vector embedders (BGE-base/large,
all-MiniLM, gte-base, snowflake-arctic, etc.). These are *bidirectional*
encoders — no causal mask, absolute positional embeddings, token-type
embeddings (segment IDs), GELU activations, LayerNorm, no KV cache.

The forward signature mirrors ``TndLlamaForCausalLM.forward`` so the
``ModelRunner`` can dispatch uniformly. The kv_cache / block_table /
slot_mapping arguments are *accepted but unused* — BERT encoders don't
write KV cache (single bidirectional prefill pass per request).

Output convention: always returns ``(None, hidden_states)`` like a
decoder-only model with ``skip_lm_head=True``. The pooler attached by
``ModelRunner`` consumes ``hidden_states`` and produces the final
embedding vector.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

from tnd.attention import prefill_attention
from tnd.kv_cache import PagedKVCache

if TYPE_CHECKING:
    from transformers import PretrainedConfig


logger = logging.getLogger(__name__)

_TRITON_LAYERNORM_AVAILABLE: bool | None = None

# Frame B Phase 2 finding (2026-05-14, L4):
# Naive Triton fusion of (add + LayerNorm) does NOT beat cuDNN's nn.LayerNorm
# at BERT-base shapes on L4. Two benches:
#   - n_rows ~10  (bs=1, seq=10):    Triton +23% latency REGRESSION
#   - n_rows ~2048 (bs=32, seq=64):  ~±2% (noise-dominated)
# cuDNN's nn.LayerNorm at these row counts is already very well-tuned;
# our Triton kernel's per-launch overhead + naive reduction can't catch up.
# Effective default: threshold high enough that the fusion never triggers
# in production. The kernel + dispatch are kept (they're correct) so a
# specialist with autotuning + vectorized loads can revisit later.
# Real Frame B wins on encoders need either:
#   (a) a fused (Linear + add + LayerNorm) epilogue via CUTLASS, OR
#   (b) Triton autotuning across block_size / num_warps / num_stages.
# Override at runtime: set TND_FUSED_LN_MIN_ROWS=N to bench other thresholds.
import os as _os
_FUSED_LN_MIN_ROWS = int(_os.environ.get("TND_FUSED_LN_MIN_ROWS", 10**9))

# CUTLASS-1 (2026-05-24): fused Linear+GELU kernel for BertIntermediate.
# 1.38-1.92x over cuBLAS+F.gelu on BGE FFN shapes (M ∈ {1..16384}, K=768,
# N=3072). Gated by env var so it's easy to A/B. Activates only when the
# op is registered (libtnd_paged_cuda.so loaded with CUTLASS build) AND
# the model uses exact GELU (not tanh approx — CUTLASS epilogue is exact).
_USE_CUTLASS_LINEAR_GELU = _os.environ.get("TND_USE_CUTLASS_LINEAR_GELU", "1") == "1"

# Ensure libtnd_paged_cuda.so is loaded — tnd.sampler does this via
# torch.ops.load_library. Importing it here forces the registration of
# torch.ops.tnd_paged.cutlass_linear_gelu before BertIntermediate.forward
# runs (otherwise the hasattr check below races module import order).
try:
    import tnd.sampler  # noqa: F401
except Exception:
    pass
# Frame B Phase 1 (attempted 2026-05-19): route forward_padded through the
# Triton FA-2-style kernel (mask applied inside the inner loop) instead of
# torch SDPA-with-mask. Microbench: wins 1 of 7 BGE cells (bs=32 seq=512 at
# 1.41×); loses 0.3-0.7× at bs<=8 because of higher kernel-launch overhead
# than xformers' efficient_attention backend that SDPA-with-mask routes to.
# Opt-in only: ``TND_USE_TRITON_BERT_ATTN=1`` enables the kernel everywhere
# (will regress small batches). A per-bucket dispatch ("Triton at long-seq
# heavy-compute cells, SDPA elsewhere") could in principle capture the win
# without the regression, but the integration complexity outweighs the ~3.5%
# e2e gain — left for a future autotuned specialist pass.
_USE_TRITON_BERT_ATTN = _os.environ.get("TND_USE_TRITON_BERT_ATTN") == "1"


# SDPA backend selection (2026-05-25): PyTorch's default SDPA dispatcher
# routes BERT bidirectional attention with float additive mask to the
# memory-efficient backend, which materializes the full [bs, h, s, s]
# attention matrix. cuDNN's CUDNN_ATTENTION backend does FlashAttention-2-style
# block-wise attention with native mask support and is substantially faster
# at long-seq cells where memory-efficient is HBM-bound.
#
# L4 bench (2026-05-25, bench_embed_heavy_cells.py):
#   seq=512 cells: cuDNN -2.8% (bs=1), -5.3% (bs=8), -3.8% (bs=32) vs default
#   seq=128 cells: cuDNN +2.3% regression at bs=1 and bs=32
# Per-seq dispatch ships cuDNN when seq >= 256.
#
# TND_SDPA_BACKEND={auto,default,cudnn,math,efficient,flash}.
#   auto    — per-seq dispatch (cuDNN for seq>=256, else default). [default]
#   default — PyTorch's auto-dispatch everywhere
#   <name>  — force a single backend everywhere
_SDPA_BACKEND = _os.environ.get("TND_SDPA_BACKEND", "auto")
_SDPA_CUDNN_MIN_SEQ = int(_os.environ.get("TND_SDPA_CUDNN_MIN_SEQ", "256"))
_SDPA_BACKEND_CTX_CACHE: dict[str, object] = {}


def _resolve_sdpa_backend_name(seq: int) -> str | None:
    """Pick the SDPA backend name to force at this seq, or None for default."""
    if _SDPA_BACKEND == "default":
        return None
    if _SDPA_BACKEND == "auto":
        if seq < _SDPA_CUDNN_MIN_SEQ:
            return None  # short-seq: default backend wins
        return "cudnn"
    return _SDPA_BACKEND


def _sdpa_backend_context(seq: int):
    """Return a context manager for SDPA at this seq, or None for default dispatch."""
    name = _resolve_sdpa_backend_name(seq)
    if name is None:
        return None
    if name in _SDPA_BACKEND_CTX_CACHE:
        return _SDPA_BACKEND_CTX_CACHE[name]
    try:
        from torch.nn.attention import sdpa_kernel, SDPBackend
        mapping = {
            "cudnn":     [SDPBackend.CUDNN_ATTENTION],
            "math":      [SDPBackend.MATH],
            "efficient": [SDPBackend.EFFICIENT_ATTENTION],
            "flash":     [SDPBackend.FLASH_ATTENTION],
        }
        backends = mapping.get(name)
        if backends is None:
            _SDPA_BACKEND_CTX_CACHE[name] = None
            return None
        ctx_fn = lambda: sdpa_kernel(backends)
        _SDPA_BACKEND_CTX_CACHE[name] = ctx_fn
        return ctx_fn
    except Exception:
        _SDPA_BACKEND_CTX_CACHE[name] = None
        return None


def _run_sdpa(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    attn_mask: torch.Tensor, seq: int,
) -> torch.Tensor:
    """SDPA with per-seq backend dispatch + first-failure fallback.

    The chosen backend can raise at first use on torch builds older than the
    one v32 was developed against — e.g. ``CUDNN_ATTENTION`` on torch 2.6 +
    cuDNN 9.19 raises ``CUDNN_STATUS_NOT_INITIALIZED`` (EMBEDDING_OVERVIEW
    §11.1). On RuntimeError we blacklist that backend in the cache so future
    calls skip straight to default dispatch, then retry the current call with
    PyTorch's default. If the fallback also fails (e.g. genuine OOM) the
    underlying error surfaces.
    """
    ctx_fn = _sdpa_backend_context(seq)
    if ctx_fn is None:
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=False,
        )
    try:
        with ctx_fn():
            return F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, is_causal=False,
            )
    except RuntimeError as exc:
        name = _resolve_sdpa_backend_name(seq)
        if name is not None and _SDPA_BACKEND_CTX_CACHE.get(name) is not None:
            _SDPA_BACKEND_CTX_CACHE[name] = None
            logger.warning(
                "SDPA backend '%s' raised %s: %s. Falling back to PyTorch "
                "default dispatch for the rest of this process.",
                name, exc.__class__.__name__, exc,
            )
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=False,
        )


# CUTLASS-2 (2026-05-24): fused Linear+bias+residual via Z-scratch.
# Standalone microbench on L4:
#   BertSelfOutput shape K=N=768:  1.22-1.89x over cuBLAS+add at all M
#   BertOutput shape K=3072,N=768: 0.33-0.92x — LOSES (Z-scratch HBM cost
#       + bad tile fit at fixed 128x128x32). Dispatch must guard on K=N.
# Wins only at the SelfOutput site; ignored at the BertOutput site.
_USE_CUTLASS_LINEAR_BIAS_RESIDUAL = (
    _os.environ.get("TND_USE_CUTLASS_LINEAR_BIAS_RESIDUAL", "1") == "1"
)
# K2 (BertSelfOutput) dispatch threshold. Set to 128 to enable at all M
# (including bs=1 cells); 1024 was the original v29 gate. Tunable for A/B.
_K2_MIN_M = int(_os.environ.get("TND_K2_MIN_M", "1024"))


def _try_triton_layernorm():
    """Frame B Phase 2: fused add+LayerNorm kernel availability check.

    Cached so the import attempt happens once per process. Returns False
    if Triton isn't available OR if ``TND_DISABLE_FUSED_LN=1`` (used to
    A/B test the kernel vs the eager path).
    """
    global _TRITON_LAYERNORM_AVAILABLE
    if _TRITON_LAYERNORM_AVAILABLE is not None:
        return _TRITON_LAYERNORM_AVAILABLE
    import os
    if os.environ.get("TND_DISABLE_FUSED_LN") == "1":
        _TRITON_LAYERNORM_AVAILABLE = False
        return False
    try:
        from tnd.kernels.triton_kernels import fused_add_layernorm  # noqa: F401
        _TRITON_LAYERNORM_AVAILABLE = True
    except Exception:
        _TRITON_LAYERNORM_AVAILABLE = False
    return _TRITON_LAYERNORM_AVAILABLE


def _should_fuse_layernorm(dense_out: torch.Tensor) -> bool:
    """Decide per-call whether to use the Triton fusion or fall back to eager.

    The Triton kernel wins on throughput-shaped workloads but loses on tiny
    bs=1 latency-shaped ones (cuDNN's nn.LayerNorm is already optimized for
    small rows). The cutoff comes from microbenching on L4 — see _FUSED_LN_MIN_ROWS.
    """
    if not dense_out.is_cuda or not _try_triton_layernorm():
        return False
    # n_rows = product of all dims except the last (hidden_size).
    n_rows = 1
    for d in dense_out.shape[:-1]:
        n_rows *= d
    return n_rows >= _FUSED_LN_MIN_ROWS


class BertEmbeddings(nn.Module):
    """word + position + token_type embeddings + LayerNorm.

    Flat input shape: token_ids and positions are [num_tokens]. token_type
    defaults to zero (BGE/E5 do not use segment IDs).
    """

    def __init__(self, config: "PretrainedConfig") -> None:
        super().__init__()
        self.word_embeddings = nn.Embedding(
            config.vocab_size, config.hidden_size,
            padding_idx=getattr(config, "pad_token_id", 0),
        )
        self.position_embeddings = nn.Embedding(
            config.max_position_embeddings, config.hidden_size,
        )
        self.token_type_embeddings = nn.Embedding(
            getattr(config, "type_vocab_size", 2), config.hidden_size,
        )
        self.LayerNorm = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps,
        )

    def forward(
        self, token_ids: torch.Tensor, positions: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.word_embeddings(token_ids)
        x = x + self.position_embeddings(positions)
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(token_ids)
        x = x + self.token_type_embeddings(token_type_ids)
        return self.LayerNorm(x)


# CUTLASS-3 (2026-05-24): packed QKV projection. Lazy-build [3H, H] weight and
# [3H] bias at first forward, replace 3 separate F.linear calls with one
# CUTLASS kernel (cutlass_linear_bias). Bet: CUTLASS GEMM at QKV shape
# (K=768, N=2304) beats cuBLAS the same way it did at FFN-intermediate
# (K=768, N=3072) — 1.83-1.96x at small M, 1.38x at large M. Pure-Python
# packing alone (cuBLAS still) was noise on BGE/L4; CUTLASS swap is the
# part that should move the needle.
_USE_CUTLASS_QKV = _os.environ.get("TND_USE_CUTLASS_QKV", "1") == "1"


class BertSelfAttention(nn.Module):
    """Bidirectional Q/K/V attention (no causal mask, no GQA, no KV cache)."""

    def __init__(self, config: "PretrainedConfig") -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.hidden_size = config.hidden_size
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.query = nn.Linear(config.hidden_size, config.hidden_size)
        self.key = nn.Linear(config.hidden_size, config.hidden_size)
        self.value = nn.Linear(config.hidden_size, config.hidden_size)
        # Lazy-built at first forward when CUTLASS path eligible.
        self._qkv_weight: torch.Tensor | None = None
        self._qkv_bias: torch.Tensor | None = None

    def _maybe_build_packed_qkv(self, x: torch.Tensor) -> bool:
        """Return True if the CUTLASS-3 packed-QKV path is eligible for this call."""
        if not _USE_CUTLASS_QKV:
            return False
        if x.dtype != torch.float16 or not x.is_cuda:
            return False
        if not hasattr(torch.ops.tnd_paged, "cutlass_linear_bias"):
            return False
        if self._qkv_weight is None:
            with torch.no_grad():
                self._qkv_weight = torch.cat(
                    [self.query.weight, self.key.weight, self.value.weight], dim=0,
                ).contiguous()
                self._qkv_bias = torch.cat(
                    [self.query.bias, self.key.bias, self.value.bias], dim=0,
                ).contiguous()
        return True

    def forward(
        self,
        hidden_states: torch.Tensor,   # [num_tokens, hidden]
        query_start_loc: torch.Tensor, # [num_reqs + 1]
        num_prefills: int,
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        if self._maybe_build_packed_qkv(hidden_states):
            qkv = torch.ops.tnd_paged.cutlass_linear_bias(
                hidden_states, self._qkv_weight, self._qkv_bias,
            )
            q, k, v = qkv.split(self.hidden_size, dim=-1)
            q = q.view(num_tokens, self.num_heads, self.head_dim)
            k = k.view(num_tokens, self.num_heads, self.head_dim)
            v = v.view(num_tokens, self.num_heads, self.head_dim)
        else:
            q = self.query(hidden_states).view(num_tokens, self.num_heads, self.head_dim)
            k = self.key(hidden_states).view(num_tokens, self.num_heads, self.head_dim)
            v = self.value(hidden_states).view(num_tokens, self.num_heads, self.head_dim)

        out = prefill_attention(
            q, k, v, query_start_loc,
            num_prefills=num_prefills,
            num_queries_per_kv=1,           # no GQA in BERT
            is_causal=False,                # bidirectional
        )
        # out: [num_tokens, num_heads, head_dim]
        return out.reshape(num_tokens, self.hidden_size)

    def forward_padded(
        self, hidden_states: torch.Tensor,  # [bs, seq, hidden]
        attn_mask: torch.Tensor,            # [bs, 1, 1, seq] — additive (0 / -1e4)
    ) -> torch.Tensor:
        """Frame B Phase 4: fixed-shape forward for CUDA-graph capture.

        Default path: ``F.scaled_dot_product_attention`` with an attention
        mask (no varlen, no ``.item()`` calls).

        Frame B Phase 1 (opt-in via ``TND_USE_TRITON_BERT_ATTN=1``): routes
        through ``bidirectional_attention`` — a Triton FA-2-style kernel
        with the additive mask applied inside the inner loop. Goal: recover
        the FA-2 backend that SDPA loses when an explicit mask is passed.
        """
        bs, seq, _ = hidden_states.shape
        if self._maybe_build_packed_qkv(hidden_states):
            # CUTLASS path expects [M, K] 2D. Flatten [B, S, H] -> [B*S, H].
            x2 = hidden_states.reshape(bs * seq, self.hidden_size)
            qkv = torch.ops.tnd_paged.cutlass_linear_bias(
                x2, self._qkv_weight, self._qkv_bias,
            )
            q, k, v = qkv.split(self.hidden_size, dim=-1)
            q = q.view(bs, seq, self.num_heads, self.head_dim).transpose(1, 2)
            k = k.view(bs, seq, self.num_heads, self.head_dim).transpose(1, 2)
            v = v.view(bs, seq, self.num_heads, self.head_dim).transpose(1, 2)
        else:
            q = self.query(hidden_states).view(bs, seq, self.num_heads, self.head_dim).transpose(1, 2)
            k = self.key(hidden_states).view(bs, seq, self.num_heads, self.head_dim).transpose(1, 2)
            v = self.value(hidden_states).view(bs, seq, self.num_heads, self.head_dim).transpose(1, 2)
        # Phase 1 v3 per-bucket dispatch. Triton wins at compute-heavy
        # cells (M >= 256 or (bs*heads >= 1024 and M >= 128)); xformers
        # efficient_attention (what SDPA-with-mask routes to) wins at
        # small batch + short seq where kernel-dispatch overhead dominates.
        # The `if` is evaluated at capture trace time → each captured
        # bucket bakes in its chosen path.
        BH = bs * self.num_heads
        # E2E-validated dispatch (NOT microbench-validated — they disagreed):
        # Triton wins e2e only at single-query long-context (bs<=2, seq>=512).
        # At larger BH the Triton kernel's higher per-launch overhead and lower
        # SM occupancy fully eat its standalone-bench win when surrounded by
        # the rest of the encoder's kernels in a captured graph.
        use_triton = _USE_TRITON_BERT_ATTN and (BH <= 24 and seq >= 512)
        if use_triton:
            from tnd.kernels.bert_attention_triton import bidirectional_attention
            mask_1d = attn_mask.squeeze(1).squeeze(1)
            out = bidirectional_attention(q, k, v, mask_1d)
        else:
            # SDPA: bidirectional (is_causal=False), explicit mask for pad tokens.
            # Backend selection: see TND_SDPA_BACKEND comment above; default is
            # per-seq auto-dispatch (cuDNN for seq>=256, else PyTorch default).
            # _run_sdpa handles backend dispatch + first-failure fallback for
            # torch builds where the chosen backend can't initialize.
            out = _run_sdpa(q, k, v, attn_mask, seq)
        # [bs, num_heads, seq, head_dim] -> [bs, seq, hidden]
        return out.transpose(1, 2).contiguous().view(bs, seq, self.hidden_size)


class BertSelfOutput(nn.Module):
    """dense → residual-add → LayerNorm.

    Frame B Phase 2: uses Triton `fused_add_layernorm` when available.
    Falls back to the eager `nn.LayerNorm(dense(x) + residual)` path.

    CUTLASS-2 (2026-05-24): when fp16+CUDA and the kernel is registered, the
    `dense+residual` half runs through `cutlass_linear_bias_residual` (single
    CUTLASS GEMM with `LinearCombinationBiasElementwise` epilogue), and
    LayerNorm runs as a separate cuDNN `F.layer_norm` call. Wins at K=N=768
    (BertSelfOutput shape); the BertOutput shape (K=3072, N=768) regresses
    standalone so this fast path is restricted to the K==N case.
    """

    def __init__(self, config: "PretrainedConfig") -> None:
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.LayerNorm = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps,
        )

    def forward(self, attn_out: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        # CUTLASS-2 fast path. Eligibility: fp16 + CUDA + op registered + M-threshold.
        # M = B*S (flattened token count). The Z-scratch HBM write + F.layer_norm
        # downstream overhead make K2 regress vs the current cuBLAS+Triton-fused
        # path at small M (e2e bs=1 +5% with no threshold). Above M=256 the
        # CUTLASS GEMM speedup dominates.
        if (
            _USE_CUTLASS_LINEAR_BIAS_RESIDUAL
            and attn_out.dtype == torch.float16
            and attn_out.is_cuda
            and hasattr(torch.ops.tnd_paged, "cutlass_linear_bias_residual_no_z")
        ):
            # M is product of all dims except the last (hidden).
            # Threshold via TND_K2_MIN_M env var (default 1024). Original v29
            # gate was M >= 1024 because K2 + F.layer_norm regressed at smaller M.
            # v30 (Triton LN-only) + v33 (CLS slice) may have shifted the
            # picture — re-bench with different thresholds via the env var.
            m = 1
            for d in attn_out.shape[:-1]:
                m *= d
            if m >= _K2_MIN_M:
                orig_shape = attn_out.shape
                x2 = attn_out.contiguous().view(-1, orig_shape[-1])
                r2 = residual.contiguous().view(-1, orig_shape[-1])
                # No-store-Z variant: same fused Linear+bias+residual GEMM but
                # the LinearCombinationBiasElementwiseNoStoreZ epilogue
                # (kStoreZ=false) elides the [M, N] scratch HBM write that
                # capped the v29 e2e win.
                y2 = torch.ops.tnd_paged.cutlass_linear_bias_residual_no_z(
                    x2, self.dense.weight, self.dense.bias, r2,
                )
                y_pre_ln = y2.view(orig_shape)
                # Triton LN-only kernel beats F.layer_norm (cuDNN) at the
                # M=2048-16384 range relevant for this fast path; F.layer_norm
                # is the fallback for very wide rows (BLOCK > 16384).
                if _try_triton_layernorm():
                    from tnd.kernels.triton_kernels import layernorm_triton
                    return layernorm_triton(
                        y_pre_ln, self.LayerNorm.weight, self.LayerNorm.bias,
                        self.LayerNorm.eps,
                    )
                return F.layer_norm(
                    y_pre_ln, (y_pre_ln.shape[-1],),
                    self.LayerNorm.weight, self.LayerNorm.bias,
                    self.LayerNorm.eps,
                )
        dense_out = self.dense(attn_out)
        if _should_fuse_layernorm(dense_out):
            from tnd.kernels.triton_kernels import fused_add_layernorm
            return fused_add_layernorm(
                dense_out, residual,
                self.LayerNorm.weight, self.LayerNorm.bias,
                self.LayerNorm.eps,
            )
        return self.LayerNorm(dense_out + residual)


class BertAttention(nn.Module):
    """Wraps SelfAttention + SelfOutput. Matches HF nesting `attention.self` / `attention.output`."""

    def __init__(self, config: "PretrainedConfig") -> None:
        super().__init__()
        self.self = BertSelfAttention(config)
        self.output = BertSelfOutput(config)

    def forward(
        self, hidden_states: torch.Tensor,
        query_start_loc: torch.Tensor, num_prefills: int,
    ) -> torch.Tensor:
        attn_out = self.self(hidden_states, query_start_loc, num_prefills)
        return self.output(attn_out, hidden_states)

    def forward_padded(
        self, hidden_states: torch.Tensor, attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        attn_out = self.self.forward_padded(hidden_states, attn_mask)
        return self.output(attn_out, hidden_states)


class BertIntermediate(nn.Module):
    """FFN intermediate: dense → GELU."""

    def __init__(self, config: "PretrainedConfig") -> None:
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.intermediate_size)
        # HF BERT defaults to GELU (exact). RoBERTa uses GELU too.
        # Some checkpoints config "gelu_new" (tanh approx) — that's also fine.
        self.act_name = getattr(config, "hidden_act", "gelu")

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # CUTLASS-1 fast path: fused Linear + bias + GELU in one kernel.
        # 1.38-1.92x over cuBLAS+F.gelu on BGE FFN shapes (L4 run,
        # 2026-05-24).
        if (
            _USE_CUTLASS_LINEAR_GELU
            and self.act_name == "gelu"  # exact GELU only — CUTLASS epilogue is exact
            and hidden_states.dtype == torch.float16
            and hidden_states.is_cuda
            and hasattr(torch.ops.tnd_paged, "cutlass_linear_gelu")
        ):
            # Flatten [B, S, H] -> [B*S, H] for the GEMM; reshape back at the end.
            orig_shape = hidden_states.shape
            x2 = hidden_states.contiguous().view(-1, orig_shape[-1])
            y = torch.ops.tnd_paged.cutlass_linear_gelu(
                x2, self.dense.weight, self.dense.bias,
            )
            return y.view(*orig_shape[:-1], y.shape[-1])
        x = self.dense(hidden_states)
        if self.act_name in ("gelu_new", "gelu_pytorch_tanh"):
            return F.gelu(x, approximate="tanh")
        return F.gelu(x)


class BertOutput(nn.Module):
    """FFN output: dense → residual-add → LayerNorm.

    Same fusion pattern as BertSelfOutput (Frame B Phase 2). 24 fusion
    sites per BERT-base forward — 12 post-attention + 12 post-FFN.

    K3072 tile experiment (2026-05-25, L4). The 64×128×32
    tile WON standalone at K=3072 N=768 M ≤ 512 (1.04-1.29× over cuBLAS)
    but REGRESSED e2e (bs=1/seq=128 +12%). The standalone-vs-e2e gap is
    wider than K2-NoZ's; the K3072 CUTLASS kernel doesn't compose into
    the captured graph as well as cuBLAS does. Rolled back; BertOutput
    stays on the cuBLAS + Triton fused_add_layernorm path.
    """

    def __init__(self, config: "PretrainedConfig") -> None:
        super().__init__()
        self.dense = nn.Linear(config.intermediate_size, config.hidden_size)
        self.LayerNorm = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps,
        )

    def forward(self, ffn_out: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        dense_out = self.dense(ffn_out)
        if _should_fuse_layernorm(dense_out):
            from tnd.kernels.triton_kernels import fused_add_layernorm
            return fused_add_layernorm(
                dense_out, residual,
                self.LayerNorm.weight, self.LayerNorm.bias,
                self.LayerNorm.eps,
            )
        return self.LayerNorm(dense_out + residual)


class BertLayer(nn.Module):
    def __init__(self, config: "PretrainedConfig") -> None:
        super().__init__()
        self.attention = BertAttention(config)
        self.intermediate = BertIntermediate(config)
        self.output = BertOutput(config)

    def forward(
        self, hidden_states: torch.Tensor,
        query_start_loc: torch.Tensor, num_prefills: int,
    ) -> torch.Tensor:
        attn_block = self.attention(hidden_states, query_start_loc, num_prefills)
        ffn_int = self.intermediate(attn_block)
        return self.output(ffn_int, attn_block)

    def forward_padded(
        self, hidden_states: torch.Tensor, attn_mask: torch.Tensor,
        *, cls_only_after_sdpa: bool = False,
    ) -> torch.Tensor:
        """When `cls_only_after_sdpa=True`, the attention's SDPA still computes
        over all positions (needed so position 0 can attend to all K/V), but
        the output projection, residual+LN, FFN, and final residual+LN run on
        the position-0 slice only. Used by the LAST encoder layer when the
        downstream pooler is CLS — the other (seq-1)*bs FFN slots would be
        discarded by the pooler anyway, so skipping them saves real compute.
        """
        if cls_only_after_sdpa:
            # Inline BertAttention.forward_padded so we can slice between SDPA
            # and the output projection.
            attn_sdpa = self.attention.self.forward_padded(hidden_states, attn_mask)
            attn_sdpa = attn_sdpa[:, :1, :].contiguous()
            residual_cls = hidden_states[:, :1, :].contiguous()
            attn_block = self.attention.output(attn_sdpa, residual_cls)
            ffn_int = self.intermediate(attn_block)
            return self.output(ffn_int, attn_block)
        attn_block = self.attention.forward_padded(hidden_states, attn_mask)
        ffn_int = self.intermediate(attn_block)
        return self.output(ffn_int, attn_block)


# CLS-pool last-layer slice (2026-05-25): when the downstream pooler is CLS,
# only position 0 of the final hidden_states is used. The LAST BertLayer can
# slice to position 0 after its attention SDPA and skip 99% of the
# BertSelfOutput / BertIntermediate / BertOutput work on padding tokens.
# Estimated saving at bs=32/seq=512 (K=3072 site): ~3ms = 3.4% e2e.
_CLS_POOL_LAST_LAYER_SLICE = _os.environ.get("TND_CLS_POOL_LAST_LAYER_SLICE", "1") == "1"


class BertEncoder(nn.Module):
    def __init__(self, config: "PretrainedConfig") -> None:
        super().__init__()
        self.layer = nn.ModuleList(
            [BertLayer(config) for _ in range(config.num_hidden_layers)]
        )
        # Set to True by the runner (e.g. BertCUDAGraphRunner) when the
        # downstream pooler is CLS. The last layer slices to position 0
        # after its attention SDPA to skip downstream-discarded compute.
        self._cls_pool_last_layer_active: bool = False

    def forward(
        self, hidden_states: torch.Tensor,
        query_start_loc: torch.Tensor, num_prefills: int,
    ) -> torch.Tensor:
        for layer in self.layer:
            hidden_states = layer(hidden_states, query_start_loc, num_prefills)
        return hidden_states

    def forward_padded(
        self, hidden_states: torch.Tensor, attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        cls_slice_active = _CLS_POOL_LAST_LAYER_SLICE and self._cls_pool_last_layer_active
        last_idx = len(self.layer) - 1
        for i, layer in enumerate(self.layer):
            cls_only = cls_slice_active and i == last_idx
            hidden_states = layer.forward_padded(
                hidden_states, attn_mask, cls_only_after_sdpa=cls_only,
            )
        return hidden_states


class TndBertModel(nn.Module):
    """BERT/RoBERTa encoder for embedding workloads.

    ``forward`` signature matches ``TndLlamaForCausalLM.forward`` so
    ``ModelRunner`` can dispatch both uniformly. KV-cache-related args are
    accepted-and-ignored — bidirectional encoders don't grow a KV cache.
    """

    def __init__(self, config: "PretrainedConfig") -> None:
        super().__init__()
        self.config = config
        self.embeddings = BertEmbeddings(config)
        self.encoder = BertEncoder(config)
        # No lm_head — encoders produce raw hidden states for the pooler.

    def forward_padded(
        self, input_ids: torch.Tensor,        # [bs, seq] long
        attention_mask: torch.Tensor,         # [bs, seq] long (1 real, 0 pad)
        token_type_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Frame B Phase 4: fixed-shape padded forward, suitable for CUDA-graph capture.

        Unlike the varlen `forward()` above, this path:
          - Takes pre-padded [bs, seq] inputs.
          - Uses SDPA with explicit attention mask (no flash_attn_varlen,
            no .item() calls, no Python-side dynamic shapes).
          - Returns hidden_states of shape [bs, seq, hidden] — pad
            positions contain garbage but the downstream pooler
            (mean/cls) is mask-aware.
        """
        bs, seq = input_ids.shape
        # Positions: [0, 1, ..., seq-1] broadcast to [bs, seq]
        positions = torch.arange(seq, device=input_ids.device).unsqueeze(0).expand(bs, seq)
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)

        hidden_states = self.embeddings(input_ids, positions, token_type_ids)

        # Build additive attention mask: [bs, 1, 1, seq] of 0 (keep) or -inf (pad).
        # Avoiding -inf to prevent NaN propagation; -1e4 is safe in fp16.
        extended_mask = (1.0 - attention_mask.to(hidden_states.dtype)) * -1e4
        extended_mask = extended_mask.unsqueeze(1).unsqueeze(1)  # [bs, 1, 1, seq]

        hidden_states = self.encoder.forward_padded(hidden_states, extended_mask)
        return hidden_states

    @torch.inference_mode()
    def forward(
        self,
        token_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: PagedKVCache | None,  # noqa: ARG002 — accepted for interface parity
        slot_mapping: torch.Tensor | None,  # noqa: ARG002
        block_table: torch.Tensor | None,   # noqa: ARG002
        seq_lens: torch.Tensor | None,      # noqa: ARG002
        query_start_loc: torch.Tensor,
        num_decodes: int,                   # noqa: ARG002 — always 0 for encoders
        num_prefills: int,
        max_seq_len: int = 0,               # noqa: ARG002
        *,
        return_hidden_states: bool = False,  # noqa: ARG002 — always hidden_states
        skip_lm_head: bool = False,          # noqa: ARG002 — always skipped (no lm_head)
        token_type_ids: torch.Tensor | None = None,
    ):
        """Bidirectional encoder forward.

        Args:
            token_ids: [num_tokens] flat token IDs.
            positions: [num_tokens] absolute position per token (0-based per request).
            query_start_loc: [num_reqs + 1] CSR offsets.
            num_prefills: number of requests in the batch (all should be prefill;
                BERT encoders don't do autoregressive decode).
            token_type_ids: optional [num_tokens] segment IDs. Default zero
                (BGE / E5 / all-MiniLM don't use segments).

        Returns:
            ``(None, hidden_states)`` — same shape contract as
            ``TndLlamaForCausalLM.forward(skip_lm_head=True)``.
        """
        hidden_states = self.embeddings(token_ids, positions, token_type_ids)
        hidden_states = self.encoder(hidden_states, query_start_loc, num_prefills)
        return None, hidden_states
