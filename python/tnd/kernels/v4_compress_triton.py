"""DeepSeek-V4 compressor — Triton pooling kernels (NVIDIA sm_103 / B300).

Transcribed from the checkpoint's ``inference/model.py`` ``Compressor``
(lines 279-377) and re-expressed in Triton for the B300 (sm_103, Blackwell
Ultra) pooling GEMMs.

Two kernels:

  * **c4 (overlap):** The overlap path compresses ``[b, n, 2*ratio, d]``
    windows into ``[b, n, d]`` via softmax over ``dim=2`` and weighted sum.
    The input is the overlap-transformed ``kv`` and ``score`` tensors from
    ``Compressor.forward`` (model.py:339-342).

  * **c128 (non-overlap):** The non-overlap path compresses
    ``[b, n, ratio, coff*d]`` into ``[b, n, d]`` via softmax over the ratio
    dimension and weighted sum (model.py:337-342, non-overlap branch).

Both compute ``out = sum_r (softmax_r(score) * kv)`` — a GEMM-like
reduction where the weights are data-dependent (softmax of the gating
projection).

GPU-gated: this module never touches CUDA at import time. ``triton`` is
imported lazily inside the dispatch functions, and the caller is expected to
gate on :func:`compress_triton_available` first. Importing this module on a
CPU-only box is a no-op (it only pulls ``torch``).

Shapes (B300, per-compress-boundary call):

Prefill (start_pos == 0, overlap):
    kv       [b, n, 2*ratio, d]     fp32  — overlap-transformed
    score    [b, n, 2*ratio, d]     fp32  — overlap-transformed
    → out    [b, n, d]             fp32

Prefill (start_pos == 0, non-overlap):
    kv       [b, n, ratio, d]      fp32
    score    [b, n, ratio, d]      fp32
    → out    [b, n, d]             fp32

Decode (start_pos > 0, overlap):
    kv_state_cat    [b, 2*ratio, d]     fp32
    score_state_cat [b, 2*ratio, d]     fp32
    → out           [b, 1, d]          fp32

Decode (start_pos > 0, non-overlap):
    kv_state    [b, ratio, d]     fp32
    score_state [b, ratio, d]     fp32
    → out       [b, 1, d]        fp32

The kernel fuses softmax + weighted-sum in one pass: for each (b, n) tile,
load all ``R`` ratio entries, compute softmax over the ratio dimension, then
multiply and reduce.  ``R`` is small (4 or 8 for overlap, up to 128 for
non-overlap), so the ratio dimension fits in a single block.
"""
from __future__ import annotations

import torch

__all__ = [
    "compress_triton_available",
    "compress_pool_overlap_triton",
    "compress_pool_nonoverlap_triton",
]


def compress_triton_available() -> bool:
    """True iff ``triton`` imports AND a CUDA GPU is present.

    Safe to call on CPU-only hosts — never raises.
    """
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Overlap pooling kernel — model.py:339-342 (softmax dim=2, weighted sum)
# ---------------------------------------------------------------------------

def compress_pool_overlap_triton(
    kv: torch.Tensor,
    score: torch.Tensor,
) -> torch.Tensor:
    """Overlap-path pooling: ``out = sum_r (softmax_r(score) * kv)``.

    ``kv``:    ``[b, n, 2*ratio, d]`` fp32 — overlap-transformed.
    ``score``: ``[b, n, 2*ratio, d]`` fp32 — overlap-transformed.
    ``out``:   ``[b, n, d]`` fp32.

    Must be called with CUDA tensors; guard with
    :func:`compress_triton_available`.

    The softmax is over dim=2 (the 2*ratio window dimension), per (b, n, d).
    The weighted sum reduces dim=2.  For ratio=4, 2*ratio=8 — small enough to
    load entirely into a single block.
    """
    import triton
    import triton.language as tl

    b, n, r, d = kv.size()
    assert score.size() == kv.size(), "kv and score must have identical shapes"
    kv = kv.contiguous()
    score = score.contiguous()
    out = torch.empty(b, n, d, dtype=kv.dtype, device=kv.device)

    # Tile config: BLOCK_D covers the feature dimension, R is the full
    # ratio window (small, loaded in one shot).
    BLOCK_D = max(16, 1 << (d - 1).bit_length())
    BLOCK_R = max(8, 1 << (r - 1).bit_length())  # next pow2 >= r
    num_d = triton.cdiv(d, BLOCK_D)

    grid = (b, n, num_d)
    kernel = _make_overlap_kernel(tl)
    kernel[grid](
        kv, score, out,
        b, n, r, d,
        BLOCK_R=BLOCK_R, BLOCK_D=BLOCK_D,
        num_warps=4, num_stages=2,
    )
    return out


# ---------------------------------------------------------------------------
# Non-overlap pooling kernel — model.py:337-342 (non-overlap branch)
# ---------------------------------------------------------------------------

def compress_pool_nonoverlap_triton(
    kv: torch.Tensor,
    score: torch.Tensor,
) -> torch.Tensor:
    """Non-overlap pooling: ``out = sum_r (softmax_r(score) * kv)``.

    ``kv``:    ``[b, n, ratio, d]`` fp32.
    ``score``: ``[b, n, ratio, d]`` fp32.
    ``out``:   ``[b, n, d]`` fp32.

    Softmax over dim=2 (ratio), per (b, n, d).  For ratio=128, BLOCK_R=128
    loads the entire window — one block per (b, n, d_tile).
    """
    import triton
    import triton.language as tl

    b, n, r, d = kv.size()
    assert score.size() == kv.size(), "kv and score must have identical shapes"
    kv = kv.contiguous()
    score = score.contiguous()
    out = torch.empty(b, n, d, dtype=kv.dtype, device=kv.device)

    BLOCK_D = max(16, 1 << (d - 1).bit_length())
    BLOCK_R = max(16, 1 << (r - 1).bit_length())
    num_d = triton.cdiv(d, BLOCK_D)

    grid = (b, n, num_d)
    kernel = _make_nonoverlap_kernel(tl)
    kernel[grid](
        kv, score, out,
        b, n, r, d,
        BLOCK_R=BLOCK_R, BLOCK_D=BLOCK_D,
        num_warps=4, num_stages=2,
    )
    return out


# ---------------------------------------------------------------------------
# Kernel builders (lazy — never compiled on CPU-only hosts)
# ---------------------------------------------------------------------------

def _make_overlap_kernel(tl):
    """Overlap pooling kernel: softmax over R, weighted sum over R.

    One program per (b, n, d_tile).  Loads the full R window for a BLOCK_D
    slice, computes softmax over R, multiplies by kv, and stores the sum.
    """
    @tl.jit  # type: ignore[attr-defined]
    def _overlap_kernel(
        kv_ptr,         # *fp32 [b, n, R, D]
        score_ptr,      # *fp32 [b, n, R, D]
        out_ptr,        # *fp32 [b, n, D]
        b, n, R, D,
        BLOCK_R: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_d = tl.program_id(2)

        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        offs_r = tl.arange(0, BLOCK_R)
        mask_d = offs_d < D
        mask_r = offs_r < R

        base = pid_b * n * R * D + pid_n * R * D

        # Load kv[b, n, R, d_tile] and score[b, n, R, d_tile]
        # [BLOCK_R, BLOCK_D]
        kv_2d = tl.load(
            kv_ptr + base + offs_r[:, None] * D + offs_d[None, :],
            mask=mask_r[:, None] & mask_d[None, :],
            other=0.0,
        )
        score_2d = tl.load(
            score_ptr + base + offs_r[:, None] * D + offs_d[None, :],
            mask=mask_r[:, None] & mask_d[None, :],
            other=-float("inf"),
        )

        # Softmax over R (dim=0), per d element (dim=1)
        # model.py:342: (kv * score.softmax(dim=2)).sum(dim=2)
        scores_max = tl.max(score_2d, axis=0)           # [BLOCK_D]
        scores_max = tl.where(scores_max == -float("inf"), 0.0, scores_max)
        exp_scores = tl.exp(score_2d - scores_max[None, :])  # [R, D]
        sum_exp = tl.sum(exp_scores, axis=0)            # [BLOCK_D]
        sum_exp = tl.where(sum_exp == 0.0, 1.0, sum_exp)
        weights = exp_scores / sum_exp[None, :]         # [R, D]

        # Weighted sum: out[b, n, d] = sum_r weights[r, d] * kv[r, d]
        out_1d = tl.sum(weights * kv_2d, axis=0)        # [BLOCK_D]

        tl.store(
            out_ptr + pid_b * n * D + pid_n * D + offs_d,
            out_1d,
            mask=mask_d,
        )

    return _overlap_kernel


def _make_nonoverlap_kernel(tl):
    """Non-overlap pooling kernel: softmax over R, weighted sum over R.

    Identical math to the overlap kernel; kept separate because the tile
    config differs (R can be up to 128, requiring a larger BLOCK_R).
    """
    @tl.jit  # type: ignore[attr-defined]
    def _nonoverlap_kernel(
        kv_ptr,         # *fp32 [b, n, R, D]
        score_ptr,      # *fp32 [b, n, R, D]
        out_ptr,        # *fp32 [b, n, D]
        b, n, R, D,
        BLOCK_R: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_d = tl.program_id(2)

        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        offs_r = tl.arange(0, BLOCK_R)
        mask_d = offs_d < D
        mask_r = offs_r < R

        base = pid_b * n * R * D + pid_n * R * D

        kv_2d = tl.load(
            kv_ptr + base + offs_r[:, None] * D + offs_d[None, :],
            mask=mask_r[:, None] & mask_d[None, :],
            other=0.0,
        )
        score_2d = tl.load(
            score_ptr + base + offs_r[:, None] * D + offs_d[None, :],
            mask=mask_r[:, None] & mask_d[None, :],
            other=-float("inf"),
        )

        scores_max = tl.max(score_2d, axis=0)
        scores_max = tl.where(scores_max == -float("inf"), 0.0, scores_max)
        exp_scores = tl.exp(score_2d - scores_max[None, :])
        sum_exp = tl.sum(exp_scores, axis=0)
        sum_exp = tl.where(sum_exp == 0.0, 1.0, sum_exp)
        weights = exp_scores / sum_exp[None, :]

        out_1d = tl.sum(weights * kv_2d, axis=0)

        tl.store(
            out_ptr + pid_b * n * D + pid_n * D + offs_d,
            out_1d,
            mask=mask_d,
        )

    return _nonoverlap_kernel
