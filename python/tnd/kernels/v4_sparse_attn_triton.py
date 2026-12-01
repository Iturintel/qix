"""DeepSeek-V4 sparse attention — Triton decode kernel (NVIDIA sm_103 / B300).

Transcribed from the checkpoint's ``inference/kernel.py`` ``sparse_attn_kernel``
(lines 276-352) and ``sparse_attn`` wrapper (355-368), re-expressed in Triton
for the B300 (sm_103, Blackwell Ultra) decode path.

GPU-gated: this module never touches CUDA at import time. ``triton`` is
imported lazily inside :func:`sparse_attn_triton`, and the caller is expected
to gate on :func:`sparse_attn_triton_available` first. Importing this module
on a CPU-only box is a no-op (it only pulls ``torch``).

Shapes (identical to the reference):

    q           [b, s, h, d]   bf16
    kv          [b, n, d]      bf16
    attn_sink   [h]            fp32
    topk_idxs   [b, s, topk]   int32  (``-1`` sentinel = skip)
    → out       [b, s, h, d]   bf16

Math (kernel.py:316-350):
  * online (FlashAttention-style) softmax across topk blocks
  * ``-1`` indices → kv=0, score=-inf (lines 323-327)
  * after the loop: ``sum_exp += exp(attn_sink[h] - scores_max[h])`` (346)
  * ``out = acc_o / sum_exp`` (348)
  * heads padded to a multiple of 16 (360-362), stripped after
"""
from __future__ import annotations

import torch

__all__ = ["sparse_attn_triton", "sparse_attn_triton_available"]


def sparse_attn_triton_available() -> bool:
    """True iff ``triton`` imports AND a CUDA GPU is present.

    Safe to call on CPU-only hosts — never raises.
    """
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


def sparse_attn_triton(
    q: torch.Tensor,
    kv: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    """Triton decode sparse attention with ``attn_sink`` and ``-1`` skip.

    Must be called with CUDA tensors; guard with
    :func:`sparse_attn_triton_available`. Mirrors ``kernel.py`` 355-368.
    """
    import triton
    import triton.language as tl

    b, s, h, d = q.size()
    orig_h = h

    # Pad heads to a multiple of 16 (kernel.py:360-362).
    pad_h = (16 - (h % 16)) % 16
    if pad_h:
        q = torch.cat([q, q.new_zeros(b, s, pad_h, d)], dim=2)
        attn_sink = torch.cat([attn_sink, attn_sink.new_zeros(pad_h)], dim=0)
    h_p = h + pad_h
    topk = topk_idxs.size(-1)
    n = kv.size(1)

    q = q.contiguous()
    kv = kv.contiguous()
    attn_sink = attn_sink.contiguous()
    topk_idxs = topk_idxs.contiguous()
    o = torch.empty(b, s, h_p, d, dtype=q.dtype, device=q.device)

    # --- Tile config for sm_103 decode ---
    # tl.dot requires both M and N dims ≥ 16 and powers of two.
    # BLOCK_H: head tile (M dim of the dot). Must be ≥16, power-of-2, ≤ h_p.
    BLOCK_H = 16
    while BLOCK_H * 2 <= h_p and BLOCK_H < 64:
        BLOCK_H *= 2
    # BLOCK_T: topk-dimension tile (N dim of the score dot, contraction of the
    # output dot). Must be ≥16, power-of-2.
    BLOCK_T = 64
    if BLOCK_T > topk:
        BLOCK_T = max(16, 1 << (topk - 1).bit_length())  # next pow2 ≥ topk
    # D: full head_dim as the contraction/inner dim. V4 uses 512 (power-of-2).
    # If D is not a power of 2, round up and mask loads (rare for V4).
    BLOCK_D = max(16, 1 << (d - 1).bit_length())
    num_blocks_t = triton.cdiv(topk, BLOCK_T)
    num_blocks_h = triton.cdiv(h_p, BLOCK_H)

    grid = (s, b, num_blocks_h)

    _sparse_attn_kernel = _make_kernel(tl)

    _sparse_attn_kernel[grid](
        q, kv, o, attn_sink, topk_idxs,
        n, topk,
        softmax_scale,
        S=s, H=h_p, D=d,
        BLOCK_T=BLOCK_T, BLOCK_H=BLOCK_H, BLOCK_D=BLOCK_D,
        NUM_BLOCKS_T=num_blocks_t,
        num_warps=8, num_stages=2,
    )

    if pad_h:
        o = o.narrow(2, 0, orig_h).contiguous()
    return o


def _make_kernel(tl):
    """Build and return the JIT kernel (called inside triton context).

    Defined as a closure over ``tl`` so the module never imports triton at
    scope — the caller (``sparse_attn_triton``) imports it first and passes
    it in.
    """
    @tl.jit  # type: ignore[attr-defined]
    def _sparse_attn_kernel(
        q_ptr,          # *bf16 [b, S, H, D]
        kv_ptr,         # *bf16 [b, N, D]
        o_ptr,          # *bf16 [b, S, H, D]
        attn_sink_ptr,  # *fp32 [H]
        topk_idxs_ptr,  # *i32 [b, S, TOPK]
        n_kv,           # int: kv seq dim N
        topk,           # int: indices per (b,s)
        scale,          # fp32: softmax scale
        S: tl.constexpr,
        H: tl.constexpr,
        D: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
        NUM_BLOCKS_T: tl.constexpr,
    ):
        pid_s = tl.program_id(0)   # seq position
        pid_b = tl.program_id(1)   # batch
        pid_h = tl.program_id(2)   # head block

        offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        offs_d = tl.arange(0, BLOCK_D)
        mask_h = offs_h < H
        mask_d = offs_d < D

        # Load q[b, pid_s, h_block, d] — [BLOCK_H, BLOCK_D] bf16
        q_base = pid_b * S * H * D + pid_s * H * D
        q_2d = tl.load(
            q_ptr + q_base + offs_h[:, None] * D + offs_d[None, :],
            mask=mask_h[:, None] & mask_d[None, :],
            other=0.0,
        )  # bf16

        # Accumulators (kernel.py:316-318)
        acc_o = tl.zeros((BLOCK_H, BLOCK_D), dtype=tl.float32)
        scores_max = tl.full((BLOCK_H,), -float("inf"), dtype=tl.float32)
        sum_exp = tl.zeros((BLOCK_H,), dtype=tl.float32)

        # Pipeline over topk blocks (kernel.py:321)
        for t in tl.range(0, NUM_BLOCKS_T, num_stages=2):
            offs_t = t * BLOCK_T + tl.arange(0, BLOCK_T)
            mask_t = offs_t < topk

            # Load indices; out-of-range → -1 (kernel.py:323)
            idxs = tl.load(
                topk_idxs_ptr + pid_b * S * topk + pid_s * topk + offs_t,
                mask=mask_t,
                other=-1,
            )
            valid = idxs >= 0

            # Gather kv[b, idx, d] for valid, 0 for invalid (kernel.py:325)
            kv_safe = tl.where(valid, idxs, 0)
            kv_2d = tl.load(
                kv_ptr + pid_b * n_kv * D + kv_safe[:, None] * D + offs_d[None, :],
                mask=valid[:, None] & mask_d[None, :],
                other=0.0,
            )  # [BLOCK_T, BLOCK_D] bf16

            # Scores: [BLOCK_H, BLOCK_T] = q @ kv^T * scale (kernel.py:328-330)
            scores = tl.dot(q_2d, tl.trans(kv_2d))  # bf16 dot → fp32 accum
            scores = scores * scale

            # Invalid → -inf (kernel.py:327)
            scores = tl.where(valid[None, :], scores, -float("inf"))

            # Online softmax (kernel.py:331-339)
            block_max = tl.max(scores, axis=1)             # [BLOCK_H]
            scores_max_prev = scores_max
            scores_max = tl.maximum(scores_max, block_max)
            scores_scale = tl.exp(scores_max_prev - scores_max)
            exp_scores = tl.exp(scores - scores_max[:, None])  # [BLOCK_H, BLOCK_T]
            block_sum = tl.sum(exp_scores, axis=1)            # [BLOCK_H]
            sum_exp = sum_exp * scores_scale + block_sum
            acc_o = acc_o * scores_scale[:, None]
            acc_o = acc_o + tl.dot(exp_scores.to(tl.bfloat16), kv_2d)

        # Sink term (kernel.py:346): sum_exp += exp(attn_sink - scores_max)
        sink = tl.load(attn_sink_ptr + offs_h, mask=mask_h, other=0.0)
        # Guard -inf scores_max (no valid keys): exp(sink - (-inf)) = inf
        # → output becomes 0/inf = 0.
        safe_max = tl.where(tl.isinf(scores_max), 0.0, scores_max)
        sum_exp = sum_exp + tl.exp(sink - safe_max)
        denom = tl.where(sum_exp == 0.0, 1.0, sum_exp)
        acc_o = acc_o / denom[:, None]

        # Store o[b, pid_s, h_block, d] (kernel.py:349-350)
        tl.store(
            o_ptr + q_base + offs_h[:, None] * D + offs_d[None, :],
            acc_o.to(tl.bfloat16),
            mask=mask_h[:, None] & mask_d[None, :],
        )

    return _sparse_attn_kernel
