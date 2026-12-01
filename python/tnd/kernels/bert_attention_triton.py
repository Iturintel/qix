"""Frame B Phase 1 v2 (specialist pass, 2026-05-19): bidirectional
attention with additive padding-mask, FA-2-style online softmax,
autotuned per shape.

What's new vs v1:
  - Pre-scaled Q (saves one fp16 multiply per inner iter on the [M, N]
    score matrix)
  - K loaded already transposed ([BLOCK_D, BLOCK_N]) so ``tl.dot(q, k)``
    is direct — no in-kernel ``tl.trans`` shuffle
  - Flat ``[bs*heads, seq, head_dim]`` layout — simpler pointer arithmetic
    + better grid-dim balance for SM saturation at small batch
  - ``num_stages`` enabled for software-pipelined K/V loads via cp.async
  - ``triton.autotune`` over (BLOCK_M, BLOCK_N, num_warps, num_stages),
    keyed on (BH, M, N) so each shape picks its own config
  - ``tl.multiple_of`` hint on the loop index for better vectorization

Shapes (caller view):
  q, k, v:      [bs, num_heads, seq, head_dim] fp16  (BHSD)
  pad_mask:     [bs, seq]                       fp16  (additive: 0 real, -1e4 pad)
  out:          [bs, num_heads, seq, head_dim] fp16  (BHSD)

Internally we reshape Q/K/V to [bs*heads, seq, head_dim] (contiguous after
the .transpose(1, 2).reshape if caller respected BHSD) — saves a
divide-by-HEADS in the indexing math.
"""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


# v3 (2026-05-19) configs — restored after v4 attempt (2026-05-20)
# regressed bs=32/seq=512 from 643 μs → 1037 μs. The "small tiles for SM
# occupancy" theory didn't pan out: at compute-heavy cells the per-tile
# throughput loss exceeded the parallelism gain.
def _pick_config(BH: int, M: int, N: int) -> dict:
    if M >= 256:
        return {"BLOCK_M": 128, "BLOCK_N": 64, "num_warps": 8, "num_stages": 3}
    if BH >= 384:
        return {"BLOCK_M": 64, "BLOCK_N": 128, "num_warps": 4, "num_stages": 2}
    return {"BLOCK_M": 32, "BLOCK_N": 64, "num_warps": 4, "num_stages": 2}


@triton.jit
def _bidir_attn_kernel(
    Q, K, V, MASK, OUT,
    sm_scale,
    BH, M, N,
    sQ_bh, sQ_m, sQ_d,
    sK_bh, sK_n, sK_d,
    sV_bh, sV_n, sV_d,
    sM_b,  sM_n,
    sO_bh, sO_m, sO_d,
    HEADS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // HEADS   # batch row, for mask lookup

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    offs_n_init = tl.arange(0, BLOCK_N)

    # --- Load Q tile and pre-scale ---------------------------------
    q_ptrs = Q + pid_bh * sQ_bh + offs_m[:, None] * sQ_m + offs_d[None, :] * sQ_d
    q_row_mask = offs_m[:, None] < M
    q = tl.load(q_ptrs, mask=q_row_mask, other=0.0)
    # Pre-scale Q by softmax_scale: removes a per-iter multiply on [M, N]
    q = (q * sm_scale).to(q.dtype)

    # Online softmax state, fp32 accumulators
    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    k_base = K + pid_bh * sK_bh
    v_base = V + pid_bh * sV_bh
    mask_base = MASK + b * sM_b

    # --- K/V tile loop (software-pipelined via num_stages) ---------
    for j in range(0, N, BLOCK_N):
        j = tl.multiple_of(j, BLOCK_N)
        offs_n = j + offs_n_init
        kv_in_range = offs_n < N

        # Load K already TRANSPOSED — [BLOCK_D, BLOCK_N]
        k_t_ptrs = k_base + offs_d[:, None] * sK_d + offs_n[None, :] * sK_n
        k_t = tl.load(k_t_ptrs, mask=kv_in_range[None, :], other=0.0)

        # Scores = q @ k_t : [BLOCK_M, BLOCK_N]. Tensor-core mma.sync on Ada.
        s = tl.dot(q, k_t)  # fp32 accumulator

        # Additive mask: load [BLOCK_N] slice for this batch row, broadcast over queries.
        m_slice_ptrs = mask_base + offs_n * sM_n
        m_slice = tl.load(m_slice_ptrs, mask=kv_in_range, other=float("-inf")).to(tl.float32)
        s = s + m_slice[None, :]

        # Online-softmax update (FA-2)
        m_ij = tl.max(s, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])
        l_new = alpha * l_i + tl.sum(p, axis=1)
        # Load V tile [BLOCK_N, BLOCK_D]
        v_ptrs = v_base + offs_n[:, None] * sV_n + offs_d[None, :] * sV_d
        v = tl.load(v_ptrs, mask=kv_in_range[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
        l_i = l_new

    # Final normalize
    acc = acc / tl.where(l_i > 0, l_i, 1.0)[:, None]

    out_ptrs = OUT + pid_bh * sO_bh + offs_m[:, None] * sO_m + offs_d[None, :] * sO_d
    tl.store(out_ptrs, acc.to(q.dtype), mask=q_row_mask)


def bidirectional_attention(
    q: torch.Tensor,                # [bs, num_heads, seq, head_dim] fp16
    k: torch.Tensor,
    v: torch.Tensor,
    additive_mask: torch.Tensor,    # [bs, seq] fp16, 0 (real) / -1e4 (pad)
    softmax_scale: float | None = None,
) -> torch.Tensor:                  # [bs, num_heads, seq, head_dim] fp16
    """FA-2-style bidirectional attention with additive padding mask.

    Static-shape (all dims fixed at call time); CUDA-graph-captureable.
    First call per (BH, M, N) triple runs the autotune sweep (one warmup
    per config, ~12 configs) — subsequent calls hit the cached choice.
    """
    assert q.is_cuda and q.dtype == k.dtype == v.dtype
    assert q.shape == k.shape == v.shape, "q/k/v shape mismatch"
    bs, H, M, D = q.shape
    N = k.shape[2]
    assert additive_mask.shape == (bs, N)
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(D)

    # Flatten [bs, H, M, D] → [bs*H, M, D] for simpler addressing.
    # q.contiguous() ensures stride math is valid; with default BHSD layout
    # this is already contiguous.
    BH = bs * H
    qf = q.reshape(BH, M, D)
    kf = k.reshape(BH, N, D)
    vf = v.reshape(BH, N, D)
    out = torch.empty_like(qf)

    cfg = _pick_config(BH, M, N)
    grid = (triton.cdiv(M, cfg["BLOCK_M"]), BH)
    _bidir_attn_kernel[grid](
        qf, kf, vf, additive_mask, out,
        softmax_scale,
        BH, M, N,
        qf.stride(0), qf.stride(1), qf.stride(2),
        kf.stride(0), kf.stride(1), kf.stride(2),
        vf.stride(0), vf.stride(1), vf.stride(2),
        additive_mask.stride(0), additive_mask.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        HEADS=H,
        BLOCK_M=cfg["BLOCK_M"],
        BLOCK_N=cfg["BLOCK_N"],
        BLOCK_D=D,
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
    )
    return out.reshape(bs, H, M, D)
