"""Fused MXFP4 dequantise-and-GEMM: ``C = A @ dequant(W_packed)^T``.

WHY THIS KERNEL AND NOT ANOTHER. Measured on a B300, a 43-layer V4 decode step
costs 531 ms, of which:

    MoE            336.5 ms (63.3%)
      of which dequant  215.6 ms (40.6%)
    attention       87.5 ms
    mHC hc_pre      87.1 ms

and at the op level the step is LAUNCH-BOUND, not compute-bound:

    Self CPU time total: 652 ms      <- 3.6x the GPU time
    Self CUDA time total: 180 ms
    aten::copy_   9,027 calls        aten::index  2,368 calls
    aten::mm      1,288 calls, 12.6 ms CUDA but 38.8 ms of CPU

The GEMMs are 12.6 ms of GPU work inside a 531 ms step. The cost is the ~10
tensor ops the torch dequant needs per weight -- shift, mask, two table GATHERS,
stack, reshape, two repeat_interleaves, multiply, cast -- times 6 experts x 3
weights x 43 layers, each materialising a 16 MB temporary that is written and
immediately re-read.

One kernel replaces all of that: the packed bytes are read once, unpacked in
registers, scaled, and accumulated straight into the dot product. Nothing of
weight size is ever written to memory.

E2M1 IS DECODED ARITHMETICALLY, not looked up. For code ``c``:

    sign = c >> 3        e = (c >> 1) & 3        m = c & 1
    value = m * 0.5                  if e == 0   (subnormal)
            (1 + m*0.5) * 2**(e-1)   if e > 0

verified against the 16-entry table for every code. A lookup would be a gather,
and ``aten::index`` was 34 ms/step of exactly that.

THE SCALE IS E8M0: an exponent, value ``2**(byte-127)``, one per 32 input
elements. Byte 0 means zero, not ``2**-127``.

Falls back to the torch path when Triton is unavailable, so correctness never
depends on the kernel being present.
"""
from __future__ import annotations

import torch

__all__ = ["HAVE_TRITON", "mxfp4_gemm", "mxfp4_gemm_torch"]

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:                                     # pragma: no cover
    triton = None
    tl = None
    HAVE_TRITON = False


def mxfp4_gemm_torch(a: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor,
                     block: int = 32) -> torch.Tensor:
    """Reference: dequantise then matmul. The oracle the kernel must match."""
    from tnd.models.deepseek_v4_quant import dequant_mxfp4
    w = dequant_mxfp4(packed, scale, block, a.dtype)
    return a @ w.T


if HAVE_TRITON:

    @triton.jit
    def _mxfp4_gemm_kernel(
        a_ptr, w_ptr, s_ptr, c_ptr,
        M, N, K,
        stride_am, stride_ak,
        stride_wn, stride_wk,          # over PACKED bytes: K//2 wide
        stride_sn, stride_sk,          # over the scale grid: K//MX wide
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_B: tl.constexpr,
        MX: tl.constexpr,
    ):
        """One BLOCK_M x BLOCK_N output tile. BLOCK_B counts PACKED BYTES.

        NO INTERLEAVE. Logical element 2j is byte j's LOW nibble and 2j+1 its
        HIGH nibble, so rather than reassembling the weight in logical order we
        split A instead: A's even elements multiply the low nibbles and its odd
        elements the high nibbles, and the two dots accumulate into the same
        tile. That removes a shuffle from the inner loop and makes the nibble
        order explicit in the addressing.

        Both nibbles of a byte always share ONE scale. The MX block is 32 logical
        elements, which is even, so 2j and 2j+1 never straddle a block boundary:
        scale index = (2j) // MX = j // (MX // 2).
        """
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        n_bytes = K // 2
        for b0 in range(0, n_bytes, BLOCK_B):
            offs_b = b0 + tl.arange(0, BLOCK_B)
            bmask = offs_b < n_bytes
            wp = tl.load(
                w_ptr + offs_n[:, None] * stride_wn + offs_b[None, :] * stride_wk,
                mask=(offs_n[:, None] < N) & bmask[None, :], other=0,
            ).to(tl.int32)

            lo = wp & 0xF
            hi = (wp >> 4) & 0xF

            # e2m1 decoded arithmetically: sign=c>>3, e=(c>>1)&3, m=c&1,
            # value = m*0.5 if e==0 else (1+m*0.5) * 2**(e-1).
            s_lo = tl.where((lo >> 3) != 0, -1.0, 1.0)
            e_lo = (lo >> 1) & 3
            m_lo = (lo & 1).to(tl.float32)
            v_lo = s_lo * tl.where(e_lo == 0, m_lo * 0.5,
                                   (1.0 + m_lo * 0.5) * tl.exp2((e_lo - 1).to(tl.float32)))
            s_hi = tl.where((hi >> 3) != 0, -1.0, 1.0)
            e_hi = (hi >> 1) & 3
            m_hi = (hi & 1).to(tl.float32)
            v_hi = s_hi * tl.where(e_hi == 0, m_hi * 0.5,
                                   (1.0 + m_hi * 0.5) * tl.exp2((e_hi - 1).to(tl.float32)))

            # E8M0: value 2**(byte-127); byte 0 encodes zero, not 2**-127.
            offs_s = offs_b // (MX // 2)
            sb = tl.load(
                s_ptr + offs_n[:, None] * stride_sn + offs_s[None, :] * stride_sk,
                mask=(offs_n[:, None] < N) & bmask[None, :], other=0,
            ).to(tl.int32)
            sc = tl.where(sb == 0, 0.0, tl.exp2((sb - 127).to(tl.float32)))
            v_lo = v_lo * sc
            v_hi = v_hi * sc

            k_even = offs_b * 2
            k_odd = k_even + 1
            a_even = tl.load(
                a_ptr + offs_m[:, None] * stride_am + k_even[None, :] * stride_ak,
                mask=(offs_m[:, None] < M) & (k_even[None, :] < K), other=0.0,
            ).to(tl.float32)
            a_odd = tl.load(
                a_ptr + offs_m[:, None] * stride_am + k_odd[None, :] * stride_ak,
                mask=(offs_m[:, None] < M) & (k_odd[None, :] < K), other=0.0,
            ).to(tl.float32)
            acc += tl.dot(a_even, tl.trans(v_lo), allow_tf32=False)
            acc += tl.dot(a_odd, tl.trans(v_hi), allow_tf32=False)

        tl.store(
            c_ptr + offs_m[:, None] * N + offs_n[None, :], acc,
            mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
        )


def mxfp4_gemm(a: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor,
               block: int = 32, out_dtype=None) -> torch.Tensor:
    """``a @ dequant(packed, scale)^T`` without materialising the weight.

    Args:
        a: ``[M, K]``
        packed: ``[N, K//2]`` uint8, two e2m1 per byte, low nibble first
        scale: ``[N, K//block]`` uint8 E8M0
    """
    if a.dim() != 2:
        raise ValueError(f"a must be [M, K], got {tuple(a.shape)}")
    N, Kh = packed.shape
    K = Kh * 2
    if a.shape[1] != K:
        raise ValueError(
            f"K mismatch: a has {a.shape[1]}, packed implies {K} "
            f"(packed is HALF width -- two values per byte)")
    out_dtype = out_dtype or a.dtype
    if not (HAVE_TRITON and a.is_cuda):
        return mxfp4_gemm_torch(a, packed, scale, block).to(out_dtype)

    M = a.shape[0]
    c = torch.empty((M, N), device=a.device, dtype=torch.float32)
    BLOCK_M = 16 if M <= 16 else 64
    BLOCK_N, BLOCK_B = 64, 32          # BLOCK_B counts BYTES (= 64 logical)
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    af = a.to(torch.float32) if a.dtype not in (torch.float32,) else a
    _mxfp4_gemm_kernel[grid](
        af, packed, scale, c, M, N, K,
        af.stride(0), af.stride(1),
        packed.stride(0), packed.stride(1),
        scale.stride(0), scale.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_B=BLOCK_B, MX=block,
    )
    return c.to(out_dtype)
