"""DeepSeek-V4 lightning indexer — Triton scoring kernel (NVIDIA sm_103 / B300).

Transcribes the indexer's scoring and top-k selection from
``inference/model.py:402-433`` into a Triton kernel for the B300
(sm_103, Blackwell Ultra).

The hot path is the einsum ``bshd,btd->bsht`` followed by relu, head-sum,
causal masking, top-k, and offset/masking.  On GPU the einsum + relu +
head reduction are fused into a single kernel; top-k and the sentinel
masking remain in torch (``torch.topk`` is already efficient and the
sentinel logic is branchy).

GPU-gated: this module never touches CUDA at import time.  ``triton`` is
imported lazily inside the dispatch functions, and the caller is expected
to gate on :func:`indexer_triton_available` first.  Importing this module
on a CPU-only box is a no-op (it only pulls ``torch``).

Shapes (B300, per-call):

  q          [b, s, n_heads, head_dim]   bf16 — post-rotate, post-fp4-sim
  kv_cache   [b, n_kv, head_dim]         bf16 — compressed indexer KV
  weights    [b, s, n_heads]             fp32 — pre-scaled scoring weights
  → score    [b, s, n_kv]                fp32 — pre-topk index scores
"""
from __future__ import annotations

import torch

__all__ = [
    "indexer_triton_available",
    "indexer_score_triton",
]


def indexer_triton_available() -> bool:
    """True iff ``triton`` imports AND a CUDA GPU is present.

    Safe to call on CPU-only hosts — never raises.
    """
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Scoring kernel — model.py:420-421 + :425-426
# ---------------------------------------------------------------------------

def indexer_score_triton(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    start_pos: int,
    n_heads: int,
) -> torch.Tensor:
    """Fused einsum + relu + head-sum + causal mask → ``[b, s, n_kv]`` scores.

    Computes (model.py:420-421):

        index_score = einsum("bshd,btd->bsht", q, kv_cache)
        index_score = (index_score.relu() * weights.unsqueeze(-1)).sum(dim=2)

    then applies the prefill causal mask (model.py:425-426) when
    ``start_pos == 0``:

        mask[b, s, t] = (t >= (s+1) // ratio)
        index_score += where(mask, -inf, 0)

    ``q``:        ``[b, s, n_heads, head_dim]``
    ``kv_cache``: ``[b, n_kv, head_dim]``
    ``weights``:  ``[b, s, n_heads]``  (already scaled by softmax_scale * n_heads^-0.5)
    ``start_pos``: 0 for prefill (causal mask), >0 for decode (no mask).

    Returns ``[b, s, n_kv]`` fp32 scores ready for ``torch.topk``.
    """
    import triton
    import triton.language as tl

    b, s, nh, hd = q.size()
    n_kv = kv_cache.size(1)
    ratio = 4  # indexer always uses ratio-4 compressor
    q = q.contiguous()
    kv_cache = kv_cache.contiguous()
    weights = weights.contiguous()
    score = torch.empty(b, s, n_kv, dtype=torch.float32, device=q.device)

    BLOCK_HD = max(16, 1 << (hd - 1).bit_length())
    BLOCK_NKV = max(16, 1 << (n_kv - 1).bit_length())
    num_hd = triton.cdiv(hd, BLOCK_HD)
    num_nkv = triton.cdiv(n_kv, BLOCK_NKV)

    grid = (b, s, num_nkv)
    kernel = _make_score_kernel(tl)
    kernel[grid](
        q, kv_cache, weights, score,
        s, nh, hd, n_kv,
        start_pos, ratio,
        BLOCK_HD=BLOCK_HD, BLOCK_NKV=BLOCK_NKV,
        num_warps=4, num_stages=2,
    )
    return score


# ---------------------------------------------------------------------------
# Kernel builder (lazy — never compiled on CPU-only hosts)
# ---------------------------------------------------------------------------

def _make_score_kernel(tl):
    """Fused scoring kernel: einsum → relu → weighted head-sum → causal mask.

    One program per (b, s, n_kv_tile).  For each n_kv tile, accumulates
    over (n_heads, head_dim) the dot-product ``q[b,s,h,d] · kv[b,t,d]``,
    applies relu, multiplies by ``weights[b,s,h]``, sums over h, and
    applies the causal mask for prefill.
    """
    @tl.jit  # type: ignore[attr-defined]
    def _score_kernel(
        q_ptr,          # *bf16 [b, s, nh, hd]
        kv_ptr,         # *bf16 [b, n_kv, hd]
        w_ptr,          # *fp32 [b, s, nh]
        score_ptr,      # *fp32 [b, s, n_kv]
        s, nh, hd, n_kv,
        start_pos, ratio,
        BLOCK_HD: tl.constexpr,
        BLOCK_NKV: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_s = tl.program_id(1)
        pid_t = tl.program_id(2)

        offs_t = pid_t * BLOCK_NKV + tl.arange(0, BLOCK_NKV)
        mask_t = offs_t < n_kv

        acc = tl.zeros([BLOCK_NKV], dtype=tl.float32)

        # Accumulate over heads: for each h, compute dot(q[b,s,h,:], kv[b,t,:])
        # then relu, multiply by weights[b,s,h], sum over h.
        for h in range(nh):
            # Load weights[b, s, h]
            w_val = tl.load(w_ptr + pid_b * s * nh + pid_s * nh + h)

            # Dot product over head_dim (accumulated in fp32)
            dot = tl.zeros([BLOCK_NKV], dtype=tl.float32)
            for d_start in range(0, hd, BLOCK_HD):
                offs_d = d_start + tl.arange(0, BLOCK_HD)
                mask_d = offs_d < hd

                # q[b, s, h, d] — [BLOCK_HD]
                q_val = tl.load(
                    q_ptr + pid_b * s * nh * hd + pid_s * nh * hd + h * hd + offs_d,
                    mask=mask_d, other=0.0,
                ).to(tl.float32)

                # kv[b, t, d] — [BLOCK_NKV, BLOCK_HD]
                kv_val = tl.load(
                    kv_ptr + pid_b * n_kv * hd + offs_t[:, None] * hd + offs_d[None, :],
                    mask=mask_t[:, None] & mask_d[None, :], other=0.0,
                ).to(tl.float32)

                dot += tl.sum(kv_val * q_val[None, :], axis=1)

            # relu
            dot = tl.maximum(dot, 0.0)
            # weighted sum over heads
            acc += dot * w_val

        # Causal mask for prefill (model.py:425-426)
        if start_pos == 0:
            # mask[t] = (t >= (s+1) // ratio)
            threshold = (pid_s + 1) // ratio
            mask_causal = offs_t >= threshold
            acc = tl.where(mask_causal & mask_t, -float("inf"), acc)

        tl.store(
            score_ptr + pid_b * s * n_kv + pid_s * n_kv + offs_t,
            acc,
            mask=mask_t,
        )

    return _score_kernel
