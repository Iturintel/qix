"""Triton W8A8 int8 GEMM for the BERT FFN intermediate (Frame B Phase 5).

Math: y = (x @ W.T) * (act_scale * w_scale_per_row) + bias
where W is stored as int8 [N, K] + fp16 per-row scale [N], and the input
x is fp16 [M, K] quantized to int8 at the top of the kernel using the
calibrated per-tensor activation scale.

Accumulation is int32 (Ada Lovelace mma.sync.int8 path). Output is fp16.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _int8_gemm_kernel(
    x_ptr,       # [M, K] fp16 (input, quantized inline)
    w_int8_ptr,  # [N, K] int8 (per-row dense weight)
    w_scale_ptr, # [N] fp16 (per-output-channel weight scale)
    bias_ptr,    # [N] fp16 (or any pointer if HAS_BIAS=False)
    out_ptr,     # [M, N] fp16
    act_scale,   # scalar fp16, passed by value
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_om, stride_on,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    grid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // grid_n
    pid_n = pid % grid_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # Reciprocal act_scale so we can multiply (cheaper than divide on tensor cores).
    inv_act = 1.0 / act_scale

    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    w_ptrs = w_int8_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)

    for k in range(0, K, BLOCK_K):
        x_mask = (offs_m[:, None] < M) & ((k + offs_k)[None, :] < K)
        w_mask = (offs_n[:, None] < N) & ((k + offs_k)[None, :] < K)

        # Load + quantize x on the fly: round(x * inv_act) clamped to int8.
        # This is the activation-quantization side of W8A8 — happens at kernel
        # top, no separate quant kernel needed.
        x_fp16 = tl.load(x_ptrs, mask=x_mask, other=0.0)
        x_scaled = x_fp16 * inv_act
        x_int8 = tl.minimum(tl.maximum(x_scaled, -128.0), 127.0).to(tl.int8)

        w_int8 = tl.load(w_ptrs, mask=w_mask, other=0)

        # int8 @ int8 → int32 (mma.sync.int8 on Ada Lovelace).
        # tl.dot wants [BLOCK_M, BLOCK_K] @ [BLOCK_K, BLOCK_N]; we have w as
        # [BLOCK_N, BLOCK_K] so transpose.
        acc += tl.dot(x_int8, tl.trans(w_int8), out_dtype=tl.int32)

        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk

    # Dequantize: y = acc * (act_scale * w_scale_per_row) + bias
    w_scale = tl.load(w_scale_ptr + offs_n, mask=offs_n < N, other=1.0).to(tl.float32)
    combined = (act_scale * w_scale).to(tl.float32)             # [BLOCK_N]
    y = acc.to(tl.float32) * combined[None, :]

    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
        y = y + bias[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(out_ptrs, y.to(tl.float16), mask=out_mask)


def int8_linear(
    x: torch.Tensor,            # [..., K] fp16
    weight_int8: torch.Tensor,  # [N, K] int8
    weight_scale: torch.Tensor, # [N] fp16 (per-output-channel)
    act_scale: torch.Tensor,    # 0-D fp16
    bias: torch.Tensor | None = None,  # [N] fp16
) -> torch.Tensor:              # [..., N] fp16
    """Fused W8A8 int8 GEMM with on-the-fly activation quantization.

    Replaces ``F.linear(x, W_fp16, bias)`` when the weight has been
    pre-quantized to int8 + per-channel scale and the activation has a
    pre-calibrated per-tensor scale.
    """
    assert x.is_cuda and weight_int8.is_cuda
    assert x.dtype == torch.float16
    assert weight_int8.dtype == torch.int8
    assert weight_scale.dtype == torch.float16
    assert act_scale.dtype == torch.float16 and act_scale.numel() == 1

    orig_shape = x.shape
    x2 = x.contiguous().view(-1, orig_shape[-1])
    M, K = x2.shape
    N = weight_int8.shape[0]
    assert weight_int8.shape[1] == K
    assert weight_scale.shape == (N,)

    out = torch.empty((M, N), dtype=torch.float16, device=x.device)

    # Tile sizes tuned for L4 Tensor-Core int8 mma.sync (16×16×16 underlying).
    BLOCK_M = 32 if M >= 32 else 16
    BLOCK_N = 128
    BLOCK_K = 64
    has_bias = bias is not None
    grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)

    bias_arg = bias if has_bias else x2  # any valid ptr when HAS_BIAS=False
    _int8_gemm_kernel[grid](
        x2, weight_int8, weight_scale, bias_arg, out,
        float(act_scale.item()),  # scalar — 1× sync at first call only (act_scale is constant)
        M, N, K,
        x2.stride(0), x2.stride(1),
        weight_int8.stride(0), weight_int8.stride(1),
        out.stride(0), out.stride(1),
        HAS_BIAS=has_bias,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        num_warps=4, num_stages=2,
    )
    return out.view(*orig_shape[:-1], N)
