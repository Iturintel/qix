"""Dense block-FP8 W8A16 linear GEMM (Triton).

WHY THIS EXISTS
---------------
TND's FP8 linear kernels quantize a bf16 weight themselves
(``fp8_quantize_rows`` + ``fp8_w8a8_linear*``). That covers a bf16
checkpoint. It does NOT cover a checkpoint that ARRIVES quantized: GLM-5.2-FP8
and DeepSeek-V3-FP8 ship block-quantized weights (``weight_block_size``
[128, 128]) — e4m3 payload plus an fp32 ``[N/128, K/128]`` scale grid — and
the linear wedge refused every such module, so on a block-FP8 checkpoint the
wedge wrapped ZERO linears. On GLM-5.2 that is every MLA projection
(``q_a_proj``, ``q_b_proj``, ``kv_a_proj_with_mqa``, ``kv_b_proj``,
``o_proj``) and the dense MLP of the non-MoE layers.

This kernel consumes the checkpoint's own bundle in place. It is the dense
twin of ``fused_moe_triton``'s ``WEIGHT_FP8`` arm: identical in-register
e4m3 decode, identical alignment discipline, an fp32 accumulator, and
activations kept in the model dtype (W8A16).

NUMERICS
--------
W8A16 — weights dequantized in-register, activations NOT quantized. Stock
SGLang's block-FP8 linear is W8A8 (it quantizes activations per 128-group),
so this is the higher-precision side of that comparison, the same
relationship the MoE wedge has.

sm_80 SAFETY
------------
Triton on sm_80 cannot compile an ``fp8e4nv`` pointer, so the payload is
passed as its ``uint8`` view and decoded by integer bit-slicing — exact
e4m3fn semantics (S|EEEE|MMM, bias 7, subnormals at exp==0,
S.1111.111 = NaN). Same idiom as the MoE arm.
"""

from __future__ import annotations

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# Defined in the triton-free sibling so non-kernel callers can read it
# without importing triton; re-exported here, where the kernel uses it.
from tnd.kernels.fp8_linear_module import FP8_BLOCK

# Largest finite e4m3fn value. The quantiser divides by (amax / E4M3_MAX), so
# a block's amax lands exactly on the format's edge.
E4M3_MAX = 448.0

__all__ = [
    "E4M3_MAX",
    "FP8_BLOCK",
    "NVFP4_GROUP",
    "assert_blockfp8_linear",
    "assert_nvfp4_linear",
    "blockfp8_linear",
    "blockfp8_linear_eligible",
    "blockfp8_quantize_weight",
    "nvfp4_linear",
    "nvfp4_linear_eligible",
]


@triton.jit
def _blockfp8_linear_kernel(
    a_ptr,          # [M, K] activations, fp16/bf16
    b_ptr,          # [N, K] e4m3 payload passed as uint8 (row-major weight)
    c_ptr,          # [M, N] out
    bias_ptr,
    s_ptr,          # [N/128, K/128] fp32 block scales
    M, N, K,
    stride_am, stride_ak,
    stride_bn, stride_bk,
    stride_cm, stride_cn,
    stride_sn, stride_sk,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    compute_type: tl.constexpr,
    FP8_BLK: tl.constexpr,
):
    """C = A @ dequant(B)^T + bias.

    One fp32 scale per [BLOCK_N, BLOCK_K] tile — exact because the launch
    gate requires ``FP8_BLK % BLOCK_N == 0`` and ``FP8_BLK % BLOCK_K == 0``,
    so a tile never straddles two scale blocks.
    """
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    # B is [N, K] row-major; the GEMM needs B^T tiles, so index [K, N].
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_rem = K - k * BLOCK_K
        a = tl.load(a_ptrs, mask=offs_k[None, :] < k_rem, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < k_rem, other=0)

        s = tl.load(s_ptr
                    + ((pid_n * BLOCK_N) // FP8_BLK) * stride_sn
                    + ((k * BLOCK_K) // FP8_BLK) * stride_sk)

        bits = b.to(tl.int32)
        sgn = (bits >> 7) & 1
        exp = (bits >> 3) & 0xF
        man = bits & 0x7
        norm = ((sgn << 31) | ((exp + 120) << 23)
                | (man << 20)).to(tl.float32, bitcast=True)
        sub = man.to(tl.float32) * 0.001953125     # man * 2^-9, exact
        sub = tl.where(sgn == 1, -sub, sub)
        val = tl.where(exp == 0, sub, norm)
        val = tl.where((exp == 15) & (man == 7), float("nan"), val)
        bf = (val * s).to(compute_type)

        acc += tl.dot(a, bf)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    if HAS_BIAS:
        acc += tl.load(bias_ptr + offs_cn,
                       mask=offs_cn < N, other=0.0).to(tl.float32)[None, :]
    c_ptrs = c_ptr + offs_cm[:, None] * stride_cm + offs_cn[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(compute_type),
             mask=(offs_cm[:, None] < M) & (offs_cn[None, :] < N))


def _config(M: int, N: int, K: int) -> dict:
    """Tile choice, fp8-eligible by construction (BN | 128, BK | 128).

    A pure function of host ints — no device reads — so the path stays
    CUDA-graph-capturable. Small M (decode) wants a short M tile and more
    N parallelism; large M (prefill) wants square tiles.
    """
    if M <= 16:
        return dict(BLOCK_M=16, BLOCK_N=64, BLOCK_K=128, GROUP_M=1,
                    num_warps=4, num_stages=4)
    if M <= 128:
        return dict(BLOCK_M=64, BLOCK_N=64, BLOCK_K=64, GROUP_M=8,
                    num_warps=4, num_stages=4)
    return dict(BLOCK_M=128, BLOCK_N=128, BLOCK_K=64, GROUP_M=8,
                num_warps=8, num_stages=3)


def blockfp8_linear_eligible(
    weight: torch.Tensor, scale: torch.Tensor | None,
) -> tuple[bool, str]:
    """Whether ``(weight, scale)`` is a bundle this kernel serves exactly.

    Mirrors ``assert_blockfp8_linear``'s predicates but returns a reason
    instead of raising — the wedge needs a named skip, not an exception.
    """
    fp8 = getattr(torch, "float8_e4m3fn", None)
    if fp8 is None:
        return False, "torch has no float8_e4m3fn"
    if weight.dtype != fp8:
        return False, f"weight dtype={weight.dtype}, not e4m3"
    if weight.dim() != 2:
        return False, f"weight is {weight.dim()}-D, expected [N, K]"
    if scale is None:
        return False, "weight_scale_inv missing (per-tensor FP8?)"
    if scale.dtype != torch.float32:
        return False, (
            f"weight_scale_inv is {scale.dtype}, not fp32 "
            "(a ue8m0/mxfp8 grid is not consumable)"
        )
    if scale.dim() != 2:
        return False, f"weight_scale_inv is {scale.dim()}-D, expected 2-D"
    n, k = weight.shape
    if n % FP8_BLOCK or k % FP8_BLOCK:
        return False, (
            f"weight [N={n}, K={k}] is not 128-aligned; the block grid "
            "requires it"
        )
    if tuple(scale.shape) != (n // FP8_BLOCK, k // FP8_BLOCK):
        return False, (
            f"weight_scale_inv shape {tuple(scale.shape)} does not match the "
            f"exact grid {(n // FP8_BLOCK, k // FP8_BLOCK)}"
        )
    return True, "eligible"


def assert_blockfp8_linear(weight: torch.Tensor,
                           scale: torch.Tensor | None) -> None:
    """Loud host gate — raises before any device work."""
    ok, reason = blockfp8_linear_eligible(weight, scale)
    if not ok:
        raise RuntimeError(f"blockfp8_linear: {reason}.")


def blockfp8_linear(
    x: torch.Tensor,              # [..., K] fp16/bf16
    weight: torch.Tensor,         # [N, K] e4m3
    weight_scale: torch.Tensor,   # [N/128, K/128] fp32
    bias: torch.Tensor | None = None,
) -> torch.Tensor:                # [..., N]
    """W8A16 dense GEMM against a block-quantized weight, in place.

    The checkpoint's own e4m3 payload and fp32 block grid are consumed
    directly — no dequant-to-bf16 materialization, no re-quantization. The
    weight stream is half the bytes of the bf16 equivalent.
    """
    assert_blockfp8_linear(weight, weight_scale)
    if x.shape[-1] != weight.shape[1]:
        raise RuntimeError(
            f"blockfp8_linear: x K={x.shape[-1]} != weight K={weight.shape[1]}."
        )
    x2 = x.reshape(-1, x.shape[-1])
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    M, K = x2.shape
    N = weight.shape[0]

    cfg = _config(M, N, K)
    compute_type = tl.float16 if x.dtype == torch.float16 else tl.bfloat16
    out = torch.empty((M, N), dtype=x.dtype, device=x.device)
    w_u8 = weight.view(torch.uint8)

    grid = (triton.cdiv(M, cfg["BLOCK_M"]) * triton.cdiv(N, cfg["BLOCK_N"]),)
    _blockfp8_linear_kernel[grid](
        x2, w_u8, out, bias, weight_scale,
        M, N, K,
        x2.stride(0), x2.stride(1),
        w_u8.stride(0), w_u8.stride(1),
        out.stride(0), out.stride(1),
        weight_scale.stride(0), weight_scale.stride(1),
        HAS_BIAS=bias is not None,
        BLOCK_M=cfg["BLOCK_M"], BLOCK_N=cfg["BLOCK_N"],
        BLOCK_K=cfg["BLOCK_K"], GROUP_M=cfg["GROUP_M"],
        compute_type=compute_type,
        FP8_BLK=FP8_BLOCK,
        num_warps=cfg["num_warps"], num_stages=cfg["num_stages"],
    )
    return out.reshape(*x.shape[:-1], N)


def blockfp8_quantize_weight(
    weight: torch.Tensor,          # [N, K] bf16/fp16/fp32
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantise a dense weight INTO the bundle ``blockfp8_linear`` consumes.

    Returns ``(payload, scale_inv)``: e4m3fn ``[N, K]`` plus fp32
    ``[N/128, K/128]`` — exactly the layout ``blockfp8_linear_eligible``
    accepts. ``scale_inv`` is the DEQUANT multiplier: per 128x128 block,
    ``dequant = payload * scale_inv[block]`` with ``scale_inv = amax / 448``.

    CONVENTION, so a future parity check has an oracle: this is the layout
    SGLang v0.5.17's ``Fp8LinearMethod`` block path stores and serves
    (``weight_scale_inv``, un-transposed ``[N/128, K/128]`` grid, no
    ``input_scale``), and the arithmetic matches DeepGEMM's
    ``per_block_cast_to_fp8`` as SGLang vendors it: per-block amax scaling
    with the amax clamped at 1e-4. An ALL-ZERO block therefore gets a small
    positive scale instead of a 0/0, and its payload stays exactly zero.

    Pure torch on purpose — no triton, no device requirement — so it runs
    once at model-load time on any host and its numerics are testable on CPU.

    Requires 128-aligned ``[N, K]``: the kernel's scale grid is exact, not
    padded. Raises otherwise, because a silently padded grid would be refused
    by the eligibility gate one call later with a worse message. An
    already-quantized dtype also raises — a checkpoint that shipped scales
    must keep them, never round-trip through a second quantisation.
    """
    fp8 = getattr(torch, "float8_e4m3fn", None)
    if fp8 is None:
        raise RuntimeError(
            "blockfp8_quantize_weight: torch has no float8_e4m3fn.")
    if weight.dim() != 2:
        raise RuntimeError(
            f"blockfp8_quantize_weight: weight is {weight.dim()}-D, "
            "expected [N, K].")
    if weight.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise RuntimeError(
            f"blockfp8_quantize_weight: weight dtype={weight.dtype}; expected "
            "a 16/32-bit float (an already-quantized weight keeps its own "
            "scales).")
    n, k = int(weight.shape[0]), int(weight.shape[1])
    if n % FP8_BLOCK or k % FP8_BLOCK:
        raise RuntimeError(
            f"blockfp8_quantize_weight: weight [N={n}, K={k}] is not "
            f"{FP8_BLOCK}-aligned; the exact scale grid requires it.")
    w = weight.detach().to(torch.float32)
    blocks = w.reshape(n // FP8_BLOCK, FP8_BLOCK, k // FP8_BLOCK, FP8_BLOCK)
    # Per-block amax, clamped: an all-zero block must yield a finite positive
    # scale (its payload stays 0), not a divide-by-zero. 1e-4 is DeepGEMM's
    # floor, kept verbatim so the convention stays parity-checkable.
    amax = blocks.abs().amax(dim=(1, 3)).clamp(min=1e-4)
    scale_inv = (amax / E4M3_MAX).to(torch.float32)
    # Dividing by the dequant scale == multiplying by 448/amax. The clamp
    # guards the fp32 rounding case where amax/scale lands a hair above 448,
    # which e4m3fn (no inf) would otherwise turn into NaN on cast.
    q = (blocks / scale_inv[:, None, :, None]).clamp(-E4M3_MAX, E4M3_MAX)
    return q.to(fp8).reshape(n, k).contiguous(), scale_inv.contiguous()


# ----------------------------------------------------------------------
# NVFP4 dense linear (W4A16).
#
# This module hosts TND's DENSE LOW-PRECISION linear kernels; the filename
# says fp8 because the ownership globs key on it (`python/tnd/kernels/fp8_*`
# -> quant), and editing the ownership block is a heavier change than the
# mild misnomer. Both kernels are the dense twins of `fused_moe_triton`'s
# WEIGHT_FP8 / WEIGHT_NVFP4 arms and share their decode and gate discipline.
# ----------------------------------------------------------------------

NVFP4_GROUP = 16


@triton.jit
def _nvfp4_linear_kernel(
    a_ptr,          # [M, K] activations, fp16/bf16
    b_ptr,          # [N, K/2] packed e2m1 (uint8; lo nibble = even k)
    c_ptr,          # [M, N] out
    bias_ptr,
    s_ptr,          # [N, K/16] e4m3 group scales, passed as uint8
    s2_ptr,         # [N] fp32 global scales (stride 0 = per-tensor)
    M, N, K,
    stride_am, stride_ak,
    stride_bn, stride_bk,     # stride_bk indexes PACKED BYTES
    stride_cm, stride_cn,
    stride_sn, stride_sk,
    stride_s2n,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_M: tl.constexpr,
    compute_type: tl.constexpr,
    GROUP_K: tl.constexpr,
):
    """C = A @ dequant_e2m1(B)^T + bias, W4A16.

    ``BLOCK_K`` is fixed to ``GROUP_K`` (16) so every K-iteration is exactly
    one scale group and the [BN] scale vector is constant across the tile's
    K rows — the same law the MoE WEIGHT_NVFP4 arm states.
    """
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = tl.arange(0, GROUP_K)
    offs_kb = tl.arange(0, GROUP_K // 2)

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, GROUP_K)):
        a = tl.load(a_ptrs)

        byte_ptrs = (b_ptr + offs_n[None, :] * stride_bn
                     + (k * (GROUP_K // 2) + offs_kb)[:, None] * stride_bk)
        raw = tl.load(byte_ptrs).to(tl.int32)
        lo = raw & 0xF
        hi = (raw >> 4) & 0xF
        lo_e = (lo >> 1) & 3
        lo_m = (lo & 1).to(tl.float32)
        lo_mag = tl.where(lo_e == 0, 0.5 * lo_m,
                          (1.0 + 0.5 * lo_m) * tl.exp2((lo_e - 1).to(tl.float32)))
        lo_v = tl.where(((lo >> 3) & 1) == 1, -lo_mag, lo_mag)
        hi_e = (hi >> 1) & 3
        hi_m = (hi & 1).to(tl.float32)
        hi_mag = tl.where(hi_e == 0, 0.5 * hi_m,
                          (1.0 + 0.5 * hi_m) * tl.exp2((hi_e - 1).to(tl.float32)))
        hi_v = tl.where(((hi >> 3) & 1) == 1, -hi_mag, hi_mag)
        # Interleave along K (axis 0); tl.interleave works on the last axis.
        b4 = tl.trans(tl.interleave(tl.trans(lo_v), tl.trans(hi_v)))

        s_raw = tl.load(s_ptr + offs_n * stride_sn + k * stride_sk).to(tl.int32)
        s_sgn = (s_raw >> 7) & 1
        s_exp = (s_raw >> 3) & 0xF
        s_man = s_raw & 0x7
        s_norm = ((s_sgn << 31) | ((s_exp + 120) << 23)
                  | (s_man << 20)).to(tl.float32, bitcast=True)
        s_sub = s_man.to(tl.float32) * 0.001953125
        s_sub = tl.where(s_sgn == 1, -s_sub, s_sub)
        s16 = tl.where(s_exp == 0, s_sub, s_norm)

        acc += tl.dot(a, (b4 * s16[None, :]).to(compute_type))
        a_ptrs += GROUP_K * stride_ak

    s2 = tl.load(s2_ptr + offs_n * stride_s2n)
    acc = acc * s2[None, :]

    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    if HAS_BIAS:
        acc += tl.load(bias_ptr + offs_cn,
                       mask=offs_cn < N, other=0.0).to(tl.float32)[None, :]
    c_ptrs = c_ptr + offs_cm[:, None] * stride_cm + offs_cn[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(compute_type),
             mask=(offs_cm[:, None] < M) & (offs_cn[None, :] < N))


def nvfp4_linear_eligible(
    weight: torch.Tensor,
    scale: torch.Tensor | None,
    scale_2: torch.Tensor | None,
) -> tuple[bool, str]:
    """Whether this bundle is TND's PLAIN NVFP4 layout.

    The plain layout is packed uint8 ``[N, K/2]`` + e4m3 ``[N, K/16]`` +
    fp32 ``[N]`` or ``[1]``. It is what the MoE export stores and what this
    kernel decodes.

    IT IS NOT WHAT EVERY HOST STORES. SGLang's NVFP4 *linear* path runs
    ``process_weights_after_loading`` -> a 128x4x32 block permute bound as
    ``weight_scale_interleaved`` (and pads the weight columns), so its scale
    grid is swizzled and this predicate refuses it BY NAME. Inverting that
    permutation is follow-up work that needs the verbatim upstream source,
    not a guess: a mis-inverted swizzle is silently wrong arithmetic.
    """
    if weight.dtype != torch.uint8 or weight.dim() != 2:
        return False, (
            f"weight is {weight.dtype} {weight.dim()}-D, expected packed "
            "uint8 [N, K/2]"
        )
    if scale is None or scale_2 is None:
        return False, "weight_scale / weight_scale_2 missing"
    fp8 = getattr(torch, "float8_e4m3fn", None)
    if fp8 is None or scale.dtype != fp8:
        return False, f"weight_scale is {scale.dtype}, not e4m3"
    if scale_2.dtype != torch.float32:
        return False, f"weight_scale_2 is {scale_2.dtype}, not fp32"
    n, kb = weight.shape
    if kb % (NVFP4_GROUP // 2):
        return False, (
            f"packed byte dim {kb} is not a multiple of {NVFP4_GROUP // 2} "
            f"(logical K must be a multiple of {NVFP4_GROUP})"
        )
    want = (n, kb // (NVFP4_GROUP // 2))
    if scale.dim() != 2 or tuple(scale.shape) != want:
        return False, (
            f"weight_scale shape {tuple(scale.shape)} is not the plain grid "
            f"{want} — a swizzled/interleaved layout "
            "(sglang's weight_scale_interleaved) is not consumable; "
            "un-swizzling is unimplemented follow-up work"
        )
    if scale_2.dim() > 1 or scale_2.numel() not in (1, n):
        return False, (
            f"weight_scale_2 has {scale_2.numel()} element(s), expected 1 "
            f"(per-tensor) or {n} (per-row)"
        )
    return True, "eligible"


def assert_nvfp4_linear(weight, scale, scale_2) -> None:
    """Loud host gate — raises before any device work."""
    ok, reason = nvfp4_linear_eligible(weight, scale, scale_2)
    if not ok:
        raise RuntimeError(f"nvfp4_linear: {reason}.")


def _nvfp4_config(M: int) -> dict:
    """Tile choice. BLOCK_K is pinned to the 16-element scale group, so only
    BLOCK_M/BLOCK_N vary; small M keeps the M tile short."""
    if M <= 16:
        return dict(BLOCK_M=16, BLOCK_N=128, GROUP_M=1, num_warps=4,
                    num_stages=4)
    if M <= 128:
        return dict(BLOCK_M=64, BLOCK_N=128, GROUP_M=8, num_warps=4,
                    num_stages=3)
    return dict(BLOCK_M=128, BLOCK_N=128, GROUP_M=8, num_warps=8,
                num_stages=3)


def nvfp4_linear(
    x: torch.Tensor,              # [..., K] fp16/bf16
    weight: torch.Tensor,         # [N, K/2] packed e2m1
    weight_scale: torch.Tensor,   # [N, K/16] e4m3
    weight_scale_2: torch.Tensor,  # [N] or [1] fp32
    bias: torch.Tensor | None = None,
) -> torch.Tensor:                # [..., N]
    """W4A16 dense GEMM against a plain-layout NVFP4 weight, in place.

    ~4.5 bits/element of weight stream (payload + scales) against W8A16's
    ~8.25 and bf16's 16 — the decode-side lever, applied to the dense
    projections rather than only the experts.
    """
    assert_nvfp4_linear(weight, weight_scale, weight_scale_2)
    K = weight.shape[1] * 2
    if x.shape[-1] != K:
        raise RuntimeError(
            f"nvfp4_linear: x K={x.shape[-1]} != weight K={K}."
        )
    x2 = x.reshape(-1, K)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    M = x2.shape[0]
    N = weight.shape[0]

    cfg = _nvfp4_config(M)
    compute_type = tl.float16 if x.dtype == torch.float16 else tl.bfloat16
    out = torch.empty((M, N), dtype=x.dtype, device=x.device)
    s_u8 = weight_scale.view(torch.uint8)
    # A per-tensor scale is a zero-stride broadcast over N — the general
    # form costs the special case nothing (the MoE arm's rule).
    s2 = weight_scale_2
    stride_s2n = 0 if s2.numel() == 1 else s2.stride(0)

    grid = (triton.cdiv(M, cfg["BLOCK_M"]) * triton.cdiv(N, cfg["BLOCK_N"]),)
    _nvfp4_linear_kernel[grid](
        x2, weight, out, bias, s_u8, s2,
        M, N, K,
        x2.stride(0), x2.stride(1),
        weight.stride(0), weight.stride(1),
        out.stride(0), out.stride(1),
        s_u8.stride(0), s_u8.stride(1),
        stride_s2n,
        HAS_BIAS=bias is not None,
        BLOCK_M=cfg["BLOCK_M"], BLOCK_N=cfg["BLOCK_N"],
        GROUP_M=cfg["GROUP_M"],
        compute_type=compute_type,
        GROUP_K=NVFP4_GROUP,
        num_warps=cfg["num_warps"], num_stages=cfg["num_stages"],
    )
    return out.reshape(*x.shape[:-1], N)
