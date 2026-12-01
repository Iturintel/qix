"""fp8 x fp8 block-scaled GEMM for DeepSeek-V4's dense projections, and the
reference's fp8 activation rounding.

WHAT THE CHECKPOINT HOLDS. `wq_a`, `wq_b`, `wkv`, `wo_b`, the indexer's `wq_b` and
the shared expert's `w1/w2/w3` are stored as fp8 e4m3 ``[N, K]`` with one E8M0
(power-of-two) scale per 128x128 block. DeepSeek's `model.py:linear` quantises
the input to fp8 with one power-of-two scale per 128 along K (`act_quant`,
``scale_fmt="ue8m0"``) and runs `fp8_gemm_kernel`: for every 128-wide K block,
``acc += dot(a_fp8, w_fp8^T) * s_a[m] * s_w[n // 128]`` in fp32. This file is
that arithmetic in Triton, plus the activation quantiser and the fp8 round trip
the reference applies to the KV latent (block 64) before it enters the cache.

Until 2026-09-09 TND dequantised these weights to bf16 at load and ran bf16
GEMMs on bf16 activations; the parity study (session log §3b) found the
attention half exact to bf16 once the reference's rounding is switched OFF, so
this is the last systematic difference in the attention half.

THE MXFP8 ROUTE (`mxfp8_block_linear`, ``TND_V4_FP8_GEMM=mx``). The same
arithmetic on cuBLASLt's block-scaled tensor cores: `torch._scaled_mm` with one
E8M0 scale per 32 values of K on both operands (MXFP8, ``BlockWise1x32``), the
API family the MoE already uses (`v4_moe_mx4.py`). Both checkpoint grids map onto
it exactly, because every scale is a power of two:
  * the weight's 128x128 grid becomes one byte per (row, 32 columns) -- each
    block's byte copied to its 128 rows and its 4 groups of 32
    (`expand_block_scale_mx`), swizzled once (`v4_moe_mx4.blocked_scales`);
  * the activation keeps the reference's scale per 128 values (`act_quant`),
    and `act_quant_mxfp8` writes that byte into the 4 groups of 32 it covers,
    directly in the swizzled layout.
So the MX product equals `fp8_block_linear_torch` up to fp32 summation order.
"""
from __future__ import annotations

from typing import NamedTuple

import torch
from tnd.fp_bits import e8m0_to_float32, pow2_from_exponent  # 2**e without NVRTC (torch.exp2 is run-time compiled)

from tnd.kernels import pdl as _pdl

__all__ = ["HAVE_SCALED_MM_MX", "HAVE_TRITON", "MX_GROUP", "act_quant_fp8",
           "act_quant_fp8_torch", "act_quant_mxfp8", "act_quant_mxfp8_torch",
           "expand_block_scale_mx", "fp8_block_linear", "fp8_block_linear_torch",
           "fp8_round_trip", "mx_weight_scales", "mxfp8_block_linear",
           "mxfp8_block_linear_torch", "quantise_fp8_block"]

try:
    import triton
    import triton.language as tl
    from tnd.kernels.pdl import gdc_wait          # `if PDL: gdc_wait()` (phase P)
    HAVE_TRITON = True
except Exception:                                     # pragma: no cover
    triton = None
    tl = None
    HAVE_TRITON = False

FP8_MAX = 448.0
MX_GROUP = 32             # values of K per E8M0 scale byte in cuBLASLt's MX formats
# `torch._scaled_mm` reads E8M0 scales as MX block scaling when both scale tensors
# are float8_e8m0fnu (torch 2.7+, sm_100 family).
HAVE_SCALED_MM_MX = hasattr(torch, "_scaled_mm") and hasattr(torch, "float8_e8m0fnu")


# ---- activation quantiser ---------------------------------------------------

def _act_block(K: int, block: int) -> int:
    """A row narrower than one block is one block (small test models); the
    real model's 4096 / 1024 / 512 are multiples of 128."""
    if K % block == 0:
        return block
    if K < block:
        return K
    raise ValueError(f"K={K} must be a multiple of the activation block {block}, "
                     f"or narrower than it")


def act_quant_fp8_torch(x: torch.Tensor, block: int = 128):
    """``[..., K]`` -> (fp8 e4m3 ``[..., K]``, E8M0 scale bytes ``[..., K/block]``).

    Per (row, block): ``s = 2^ceil(log2(max(amax, 1e-4) / 448))``, values
    ``clamp(x / s, -448, 448)``. ``ceil(log2)`` comes from the float's bits, as
    the reference kernel's `fast_log2_ceil` does, so an exact power of two rounds
    to itself.
    """
    K = x.shape[-1]
    block = _act_block(K, block)
    lead = x.shape[:-1]
    z = x.float().reshape(-1, K // block, block)
    amax = z.abs().amax(dim=-1, keepdim=True).clamp(min=1e-4) * (1.0 / FP8_MAX)
    bits = amax.contiguous().view(torch.int32)
    e = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    s = pow2_from_exponent(e)
    q = (z / s).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q.reshape(*lead, K), (e + 127).to(torch.uint8).reshape(*lead, K // block)


def fp8_round_trip(x: torch.Tensor, block: int = 64) -> torch.Tensor:
    """``act_quant(x, block, ue8m0, inplace=True)`` of the reference: ``x`` rounded
    through fp8 e4m3 with a power-of-two scale per ``block`` along the last dim,
    back in ``x``'s dtype. Used on the non-rope dims of the KV latent and of
    every compressed entry before they enter the cache."""
    K = x.shape[-1]
    block = _act_block(K, block)
    q, s = act_quant_fp8_torch(x, block)
    sc = e8m0_to_float32(s).unsqueeze(-1)
    y = (q.float().reshape(*x.shape[:-1], K // block, block) * sc).reshape(x.shape)
    return y.to(x.dtype)


def quantise_fp8_block(w: torch.Tensor, block: int = 128):
    """A dense ``[N, K]`` weight -> (fp8 e4m3 ``[N, K]``, E8M0 bytes
    ``[ceil(N/block), ceil(K/block)]``), the checkpoint's format. For tests and
    for building an fp8 model from a bf16 one; the loader copies bytes."""
    N, K = w.shape
    nb, kb = -(-N // block), -(-K // block)
    wf = torch.zeros(nb * block, kb * block, dtype=torch.float32, device=w.device)
    wf[:N, :K] = w.float()
    blocks = wf.reshape(nb, block, kb, block).permute(0, 2, 1, 3)          # [nb, kb, b, b]
    amax = blocks.abs().amax(dim=(-1, -2)).clamp(min=1e-4) * (1.0 / FP8_MAX)
    bits = amax.contiguous().view(torch.int32)
    e = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    s = pow2_from_exponent(e)
    q = (blocks / s[..., None, None]).clamp(-FP8_MAX, FP8_MAX)
    q = q.permute(0, 2, 1, 3).reshape(nb * block, kb * block)[:N, :K]
    return q.to(torch.float8_e4m3fn).contiguous(), (e + 127).to(torch.uint8).contiguous()


def fp8_block_linear_torch(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor,
                           block: int = 128, out_dtype=None) -> torch.Tensor:
    """The twin: quantise ``x`` as the reference does, dequantise the weight,
    matmul in fp32. ``weight`` ``[N, K]`` e4m3, ``scale`` ``[nb, kb]`` E8M0 bytes."""
    N, K = weight.shape
    ab = _act_block(K, block)
    q, s = act_quant_fp8_torch(x, ab)
    xf = (q.float().reshape(-1, K // ab, ab)
          * e8m0_to_float32(s).reshape(-1, K // ab, 1)).reshape(-1, K)
    nb, kb = scale.shape
    sw = e8m0_to_float32(scale)
    wf = torch.zeros(nb * block, kb * block, dtype=torch.float32, device=weight.device)
    wf[:N, :K] = weight.float()
    wf = (wf.reshape(nb, block, kb, block) * sw[:, None, :, None]).reshape(nb * block, kb * block)[:N, :K]
    y = xf @ wf.t()
    return y.to(out_dtype or x.dtype).reshape(*x.shape[:-1], N)


# ---- the MXFP8 route: twins and scale layouts ---------------------------------

def _mx_act_block(K: int, block: int = 128) -> int:
    """The activation block of an MX operand: the reference's ``block`` (128 on
    V4-Flash, 32 on V4.1-Flash; or a whole row narrower than it), which must be a
    whole number of 32-value groups."""
    ab = _act_block(K, block)
    if ab % MX_GROUP:
        raise ValueError(f"MXFP8 needs K to be a multiple of {MX_GROUP}, got K={K}")
    return ab


def act_quant_mxfp8_torch(x: torch.Tensor, block: int = 128):
    """``[..., K]`` -> (fp8 e4m3 ``[M, K]``, E8M0 bytes ``[M, K/32]``).

    The reference's `act_quant` (`act_quant_fp8_torch`: one power-of-two scale
    per ``block`` values), with each block's byte repeated over its groups of
    32. This is the row layout of the scales `act_quant_mxfp8` writes swizzled.
    """
    K = x.shape[-1]
    ab = _mx_act_block(K, block)
    q, s = act_quant_fp8_torch(x.reshape(-1, K), ab)
    return q, s.repeat_interleave(ab // MX_GROUP, dim=1)


def expand_block_scale_mx(scale: torch.Tensor, N: int, K: int, block: int = 128) -> torch.Tensor:
    """A weight's E8M0 grid ``[ceil(N/block), ceil(K/block)]`` -> one byte per
    (row, 32 columns) ``[N, K/32]`` uint8.

    Each block's byte goes to its ``block`` rows and its ``block/32`` groups of
    32 columns. The bytes are copied, not recomputed, so the dequantised weight is
    bit-identical to the block dequantisation.
    """
    if K % MX_GROUP or block % MX_GROUP:
        raise ValueError(f"MX scales need K and the block to be multiples of {MX_GROUP}, "
                         f"got K={K}, block={block}")
    nb, kb = scale.shape
    if (nb, kb) != (-(-N // block), -(-K // block)):
        raise ValueError(f"scale grid {tuple(scale.shape)} does not cover a [{N}, {K}] "
                         f"weight in {block}x{block} blocks")
    s = scale.view(torch.uint8)
    rows = s.repeat_interleave(block, dim=0)[:N]
    return rows.repeat_interleave(block // MX_GROUP, dim=1)[:, :K // MX_GROUP].contiguous()


def mx_weight_scales(scale: torch.Tensor, N: int, K: int, block: int = 128) -> torch.Tensor:
    """The B-operand scales `mxfp8_block_linear` takes: `expand_block_scale_mx`
    swizzled into cuBLASLt's 32x4x4 layout (`v4_moe_mx4.blocked_scales`), flat
    uint8 of ``ceil(N/128)*128 * ceil(K/128)*4`` bytes. Built once per weight."""
    from tnd.kernels.v4_moe_mx4 import blocked_scales
    return blocked_scales(expand_block_scale_mx(scale, N, K, block))


def mxfp8_block_linear_torch(x: torch.Tensor, weight: torch.Tensor, scale_rows: torch.Tensor,
                             out_dtype=None, act_block: int = 128) -> torch.Tensor:
    """The twin of `mxfp8_block_linear`: quantise ``x`` (`act_quant_mxfp8_torch`),
    dequantise both operands with their per-32 scales, matmul in fp32.
    ``weight`` ``[N, K]`` e4m3; ``scale_rows`` ``[N, K/32]`` E8M0 bytes, the ROW
    layout (`expand_block_scale_mx`) -- the swizzled one is not inverted here."""
    N, K = weight.shape
    if x.shape[-1] != K:
        raise ValueError(f"x has K={x.shape[-1]}, weight is [{N}, {K}]")
    G = K // MX_GROUP
    q, s = act_quant_mxfp8_torch(x, act_block)
    xf = (q.float().reshape(-1, G, MX_GROUP)
          * e8m0_to_float32(s).unsqueeze(-1)).reshape(-1, K)
    wf = (weight.float().reshape(N, G, MX_GROUP)
          * e8m0_to_float32(scale_rows.view(torch.uint8)).unsqueeze(-1)).reshape(N, K)
    y = xf @ wf.t()
    return y.to(out_dtype or x.dtype).reshape(*x.shape[:-1], N)


if HAVE_TRITON:

    @triton.jit
    def _act_quant_kernel(x_ptr, q_ptr, s_ptr, M, K, stride_xm, stride_xk,
                          stride_qm, stride_sm,
                          BLOCK_M: tl.constexpr, BLOCK: tl.constexpr):
        pid_m = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_k = pid_k * BLOCK + tl.arange(0, BLOCK)
        mask = (offs_m < M)[:, None] & (offs_k < K)[None, :]
        x = tl.load(x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                    mask=mask, other=0.0).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-4) * (1.0 / 448.0)
        # ceil(log2(amax)) from the bits, as the reference's fast_log2_ceil
        bits = amax.to(tl.int32, bitcast=True)
        e = ((bits >> 23) & 0xFF) - 127 + tl.where((bits & 0x7FFFFF) != 0, 1, 0)
        s = tl.exp2(e.to(tl.float32))
        q = tl.minimum(tl.maximum(x / s[:, None], -448.0), 448.0)
        tl.store(q_ptr + offs_m[:, None] * stride_qm + offs_k[None, :], q.to(tl.float8e4nv), mask=mask)
        tl.store(s_ptr + offs_m * stride_sm + pid_k, (e + 127).to(tl.uint8), mask=offs_m < M)

    @triton.jit
    def _fp8_gemm_kernel(a_ptr, as_ptr, w_ptr, ws_ptr, c_ptr, M, N, K,
                         stride_am, stride_ak, stride_asm,
                         stride_wn, stride_wk, stride_wsn, stride_wsk,
                         stride_cm, stride_cn,
                         BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
        """C[M, N] = A[M, K] @ W[N, K]^T, both fp8, scaled per 128-block.

        BLOCK_K is the scale block (128) and BLOCK_N divides it, so every K step
        has ONE weight scale per program and one activation scale per row --
        exactly `fp8_gemm_kernel`'s `C_local_accum += C_local * s_a[i] * s_b`.
        """
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = offs_m < M
        mask_n = offs_n < N
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < K
            a = tl.load(a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
                        mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            w = tl.load(w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                        mask=mask_n[:, None] & mask_k[None, :], other=0.0)
            part = tl.dot(a, tl.trans(w))
            sa = tl.load(as_ptr + offs_m * stride_asm + k0 // BLOCK_K, mask=mask_m, other=127)
            sw = tl.load(ws_ptr + (pid_n * BLOCK_N) // BLOCK_K * stride_wsn + (k0 // BLOCK_K) * stride_wsk)
            scale = tl.exp2((sa.to(tl.int32) - 127).to(tl.float32)) \
                * tl.exp2((sw.to(tl.int32) - 127).to(tl.float32))
            acc += part * scale[:, None]
        tl.store(c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
                 acc.to(c_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])

    @triton.jit
    def _act_quant_mx_kernel(x_ptr, q_ptr, s_ptr, M, K, stride_xm, n_cb,
                             BLOCK_M: tl.constexpr, PDL: tl.constexpr = False):
        """One program per (BLOCK_M rows, 128 columns of K).

        The 128 columns are one activation block (or the whole row when K < 128)
        and one column of cuBLASLt's 128x4 scale tiles. So the program quantises
        its rows as `_act_quant_kernel` does and writes each row's 4 scale bytes
        (one per 32 columns, all the same byte) straight into the swizzled layout:
        tile (row // 128, column // 4), byte (row % 32) * 16 + (row % 128) // 32 * 4
        + column % 4. The grid covers the rows padded to 128; a pad row or a pad
        group gets byte 127 (2^0), as `blocked_scales` pads.
        """
        if PDL:            # before any load or store (`tnd.kernels.pdl`)
            gdc_wait()
        pid_m = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_k = pid_c * 128 + tl.arange(0, 128)
        row_ok = offs_m < M
        mask = row_ok[:, None] & (offs_k < K)[None, :]
        rows = offs_m.to(tl.int64)
        x = tl.load(x_ptr + rows[:, None] * stride_xm + offs_k[None, :],
                    mask=mask, other=0.0).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-4) * (1.0 / 448.0)
        # ceil(log2(amax)) from the bits, as the reference's fast_log2_ceil
        bits = amax.to(tl.int32, bitcast=True)
        e = ((bits >> 23) & 0xFF) - 127 + tl.where((bits & 0x7FFFFF) != 0, 1, 0)
        s = tl.exp2(e.to(tl.float32))
        q = tl.minimum(tl.maximum(x / s[:, None], -448.0), 448.0)
        tl.store(q_ptr + rows[:, None] * K + offs_k[None, :], q.to(tl.float8e4nv), mask=mask)
        g = tl.arange(0, 4)
        group_ok = (pid_c * 4 + g) < K // 32
        byte = tl.where(row_ok[:, None] & group_ok[None, :], (e + 127)[:, None], 127).to(tl.uint8)
        tile = ((offs_m // 128) * n_cb + pid_c).to(tl.int64)
        soff = (tile * 512 + (offs_m % 32) * 16 + ((offs_m % 128) // 32) * 4)[:, None] + g[None, :]
        tl.store(s_ptr + soff, byte)

    @triton.jit
    def _act_quant_mx32_kernel(x_ptr, q_ptr, s_ptr, M, K, stride_xm, n_cb,
                               BLOCK_M: tl.constexpr, PDL: tl.constexpr = False):
        """`_act_quant_mx_kernel` with one scale per 32 values (V4.1-Flash's
        ``act_quant(x, 32)``): the program's 128 columns are 4 groups, each
        quantised with its own power-of-two scale and given its own byte in the
        same swizzled position. K is a multiple of 128 (the caller checks)."""
        if PDL:            # before any load or store (`tnd.kernels.pdl`)
            gdc_wait()
        pid_m = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        row_ok = offs_m < M
        rows = offs_m.to(tl.int64)
        tile = ((offs_m // 128) * n_cb + pid_c).to(tl.int64)
        soff = tile * 512 + (offs_m % 32) * 16 + ((offs_m % 128) // 32) * 4
        for gi in tl.static_range(4):
            offs_k = pid_c * 128 + gi * 32 + tl.arange(0, 32)
            mask = row_ok[:, None] & (offs_k < K)[None, :]
            x = tl.load(x_ptr + rows[:, None] * stride_xm + offs_k[None, :],
                        mask=mask, other=0.0).to(tl.float32)
            amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-4) * (1.0 / 448.0)
            bits = amax.to(tl.int32, bitcast=True)
            e = ((bits >> 23) & 0xFF) - 127 + tl.where((bits & 0x7FFFFF) != 0, 1, 0)
            sc = tl.exp2(e.to(tl.float32))
            q = tl.minimum(tl.maximum(x / sc[:, None], -448.0), 448.0)
            tl.store(q_ptr + rows[:, None] * K + offs_k[None, :], q.to(tl.float8e4nv), mask=mask)
            byte = tl.where(row_ok, e + 127, 127).to(tl.uint8)
            tl.store(s_ptr + soff + gi, byte)


def act_quant_fp8(x: torch.Tensor, block: int = 128):
    """`act_quant_fp8_torch`, on the GPU as one kernel."""
    if not (HAVE_TRITON and x.is_cuda):
        return act_quant_fp8_torch(x, block)
    K = x.shape[-1]
    block = _act_block(K, block)
    x2 = x.reshape(-1, K)
    if x2.stride(1) != 1:
        x2 = x2.contiguous()
    M = x2.shape[0]
    q = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=x.device)
    s = torch.empty((M, K // block), dtype=torch.uint8, device=x.device)
    BLOCK_M = 32
    grid = (triton.cdiv(M, BLOCK_M), K // block)
    _act_quant_kernel[grid](x2, q, s, M, K, x2.stride(0), x2.stride(1), q.stride(0), s.stride(0),
                            BLOCK_M=BLOCK_M, BLOCK=block)
    return q.reshape(*x.shape[:-1], K), s.reshape(*x.shape[:-1], K // block)


def fp8_block_linear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor,
                     block: int = 128, out_dtype=None) -> torch.Tensor:
    """``x @ dequant(weight)^T`` with the reference's fp8 arithmetic.

    ``x`` ``[..., K]`` (bf16 in the model), ``weight`` ``[N, K]`` e4m3, ``scale``
    ``[ceil(N/128), ceil(K/128)]`` E8M0 bytes. Returns ``[..., N]`` in
    ``out_dtype`` (default ``x.dtype``).
    """
    N, K = weight.shape
    if x.shape[-1] != K:
        raise ValueError(f"x has K={x.shape[-1]}, weight is [{N}, {K}]")
    out_dtype = out_dtype or x.dtype
    if not (HAVE_TRITON and x.is_cuda):
        return fp8_block_linear_torch(x, weight, scale, block, out_dtype)
    ab = _act_block(K, block)
    q, s = act_quant_fp8(x, ab)
    q = q.reshape(-1, K)
    s = s.reshape(-1, K // ab)
    M = q.shape[0]
    c = torch.empty((M, N), dtype=out_dtype, device=x.device)
    BLOCK_M = 16 if M <= 64 else 64
    BLOCK_N = 128 if N % 128 == 0 else 64
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    _fp8_gemm_kernel[grid](q, s, weight, scale, c, M, N, K,
                           q.stride(0), q.stride(1), s.stride(0),
                           weight.stride(0), weight.stride(1), scale.stride(0), scale.stride(1),
                           c.stride(0), c.stride(1),
                           BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=block)
    return c.reshape(*x.shape[:-1], N)


class FP8Operand(NamedTuple):
    """An activation already quantised for an FP8 GEMM by the kernel that wrote it
    (`tnd.kernels.v4_decode_fused.rms_weighted_mx`): e4m3 ``q`` ``[M, K]`` with one
    power-of-two scale per 128 values, the scales in cuBLASLt's MXFP8 layout (``mx``,
    `act_quant_mxfp8`'s) and/or DeepGEMM's packed UE8M0 layout (``dg``,
    `deepgemm_ops.act_quant_fp8_dg`'s); a layout not made is None."""
    q: torch.Tensor
    mx: torch.Tensor | None
    dg: torch.Tensor | None


def act_quant_mxfp8(x: torch.Tensor, block: int = 128):
    """`act_quant_mxfp8_torch` on the GPU in one launch, with the scales already
    in cuBLASLt's layout. ``block``: 128 (one scale per 128 values, repeated over
    its 4 groups; V4-Flash) or 32 (one scale per group; V4.1-Flash).

    Returns (e4m3 ``[M, K]``, flat uint8 scales of ``ceil(M/128)*128 *
    ceil(K/128)*4`` bytes). The scale bytes equal
    ``v4_moe_mx4.blocked_scales(act_quant_mxfp8_torch(x, block)[1])``, pad bytes included.
    """
    K = x.shape[-1]
    ab = _mx_act_block(K, block)
    if ab not in (MX_GROUP, 128) or (ab == MX_GROUP and K % 128):
        raise ValueError(f"act_quant_mxfp8 runs blocks of 128, or of 32 over K a multiple of "
                         f"128; got block {ab}, K={K}")
    if not (HAVE_TRITON and x.is_cuda):
        raise ValueError("act_quant_mxfp8 is a CUDA kernel; the CPU twin is act_quant_mxfp8_torch")
    x2 = x.reshape(-1, K)
    if x2.stride(1) != 1:
        x2 = x2.contiguous()
    M = x2.shape[0]
    n_cb = -(-K // 128)
    m_pad = -(-M // 128) * 128
    q = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=x.device)
    s = torch.empty((m_pad * n_cb * 4,), dtype=torch.uint8, device=x.device)
    if M:
        BLOCK_M = 32
        kern = _act_quant_mx32_kernel if ab == MX_GROUP else _act_quant_mx_kernel
        kern[(m_pad // BLOCK_M, n_cb)](
            x2, q, s, M, K, x2.stride(0), n_cb, BLOCK_M=BLOCK_M, num_warps=4, **_pdl.kw(x.device))
    return q, s


def mxfp8_block_linear(x: torch.Tensor, weight: torch.Tensor, scale_mx: torch.Tensor,
                       out_dtype=None, act_block: int = 128, xq=None) -> torch.Tensor:
    """``x @ dequant(weight)^T`` on cuBLASLt's MXFP8 tensor cores.

    ``x`` ``[..., K]`` (bf16 in the model); ``weight`` ``[N, K]`` e4m3;
    ``scale_mx`` the weight's swizzled per-32 scales (`mx_weight_scales`).
    The activation is quantised as the reference's `act_quant` (block 128) by
    `act_quant_mxfp8`; one `torch._scaled_mm` with E8M0 scales on both operands
    does the rest in bf16; ``out_dtype`` (default ``x.dtype``) casts after.
    CUDA only (sm_100 family); the CPU twin is `mxfp8_block_linear_torch`.

    ``xq``: an `FP8Operand` of ``x`` with MXFP8 scales, made by the kernel that wrote ``x``
    (`tnd.kernels.v4_decode_fused.rms_weighted_mx`); the quantiser is not launched.
    """
    N, K = weight.shape
    if x.shape[-1] != K:
        raise ValueError(f"x has K={x.shape[-1]}, weight is [{N}, {K}]")
    if not x.is_cuda:
        raise ValueError("mxfp8_block_linear is a CUDA path; the CPU twin is "
                         "mxfp8_block_linear_torch")
    if not (HAVE_TRITON and HAVE_SCALED_MM_MX):
        raise RuntimeError(
            f"the MXFP8 linear needs Triton and torch._scaled_mm with float8_e8m0fnu scales; "
            f"this is torch {torch.__version__}, Triton {'present' if HAVE_TRITON else 'absent'}")
    if N % 16:
        raise ValueError(f"cuBLASLt's MXFP8 GEMM needs N % 16 == 0, got N={N}")
    expect = -(-N // 128) * 128 * -(-K // 128) * 4
    if scale_mx.numel() != expect:
        raise ValueError(f"scale_mx has {scale_mx.numel()} bytes; a [{N}, {K}] weight needs "
                         f"{expect} (mx_weight_scales)")
    out_dtype = out_dtype or x.dtype
    lead = x.shape[:-1]
    q, s = act_quant_mxfp8(x, act_block) if xq is None or xq.mx is None else (xq.q, xq.mx)
    if q.shape[0] == 0:
        return torch.empty(*lead, N, dtype=out_dtype, device=x.device)
    y = torch._scaled_mm(q, weight.t(), s.view(torch.float8_e8m0fnu),
                         scale_mx.view(torch.float8_e8m0fnu), out_dtype=torch.bfloat16)
    if out_dtype != torch.bfloat16:
        y = y.to(out_dtype)
    return y.reshape(*lead, N)
