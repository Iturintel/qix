"""Tiled grouped MXFP4 GEMM: tensor cores, weights read once per TILE of tokens.

WHY. `v4_grouped_moe.grouped_mxfp4_gemm` runs one program per (token, slot)
pair -- a GEMV that walks the expert's whole ``K/2`` bytes for ONE token and
dequantises them on the way. That made the MoE cost per token what it should
cost per tile: a prefill token costs ~7.2 ms flat from 256 to 2,048 tokens and
a decode row at batch 32 ~8.9 ms (B300, 2026-09-09,
`benchmarks/bench_v4_prefill_batch.py`, `bench_v4_prefill_profile.py`).

HOW. The pairs are sorted by expert and each expert's run padded to
``BLOCK_M`` (`fused_moe_triton.moe_align_block_size_padded`, the aligner TND's
V2/GLM MoE already uses). One program owns a ``[BLOCK_M, BLOCK_N]`` tile of
the output: it gathers ``BLOCK_M`` token rows, and for every ``BLOCK_K`` step
loads ONE ``[BLOCK_N, BLOCK_K/2]`` tile of packed nibbles plus its E8M0 scale
bytes and hands both to `tl.dot_scaled` -- Blackwell's block-scaled MMA takes
the e2m1 nibbles and the per-32 scales as they are; nothing is dequantised in
software. The weights are read once per tile of tokens instead of once per
token.

TWO ACTIVATION FORMATS.
  * ``bf16``: `dot_scaled(a_bf16, w_e2m1 x 2^s)`; the products are exact and
    only the fp32 summation order differs from the per-pair kernel.
  * ``fp8``: DeepSeek's own numerics for the experts (`kernel.py:fp4_gemm_kernel`).
    Activations are quantised to fp8 e4m3 with one power-of-two scale per 128
    along K (`act_quant`, ``scale_fmt="ue8m0"``) and the MMA scales each
    32-wide K block's product by ``s_a * s_w`` -- the reference kernel's
    arithmetic. Exact to the reference's torch transcription; measured 2-4x
    SLOWER than the bf16 form in this kernel (B300, 2026-09-09), so it is the
    parity option, not the default.
    The reference disagrees with itself by as much as it disagrees with TND
    when this rounding is switched off (parity plan §3), so matching it takes
    the MoE half onto the reference's numerics.

Out-of-range expert ids contribute ZERO, as in the per-pair kernel and the
per-expert loop: they are folded onto the aligner's sentinel and their output
rows are never written (the output starts zeroed).
"""
from __future__ import annotations

import torch
from tnd.fp_bits import e8m0_to_float32, pow2_from_exponent  # 2**e without NVRTC (torch.exp2 is run-time compiled)

__all__ = ["HAVE_TRITON", "grouped_mxfp4_gemm_tiled", "grouped_mxfp4_gemv_decode",
           "act_quant_ue8m0", "act_quant_ue8m0_torch"]

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:                                     # pragma: no cover
    triton = None
    tl = None
    HAVE_TRITON = False

FP8_MAX = 448.0


def act_quant_ue8m0_torch(x: torch.Tensor, block: int = 128):
    """``[T, K]`` -> (fp8 e4m3 ``[T, K]``, E8M0 scale bytes ``[T, K/block]``).

    DeepSeek's `act_quant(..., scale_fmt="ue8m0")`: per (row, block) the scale
    is the power of two ``2^ceil(log2(amax / 448))`` with ``amax`` floored at
    1e-4, and the values are ``clamp(x / s, -448, 448)`` in e4m3. ``ceil(log2)``
    is taken from the float's bits, as the reference kernel does, so an exact
    power of two rounds to itself.
    """
    T, K = x.shape
    if K % block:
        if block % K or K % 32:
            raise ValueError(f"K={K} is not a multiple of the activation block {block}")
        block = K
    z = x.float().reshape(T, K // block, block)
    amax = z.abs().amax(dim=-1, keepdim=True).clamp(min=1e-4) * (1.0 / FP8_MAX)
    bits = amax.contiguous().view(torch.int32)
    e = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    s = pow2_from_exponent(e)
    q = (z / s).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).reshape(T, K)
    return q, (e + 127).to(torch.uint8).reshape(T, K // block)


act_quant_ue8m0 = act_quant_ue8m0_torch


def grouped_mxfp4_gemm_tiled_torch(x, packed, scale, expert_ids, block: int = 32,
                                   a_fp8: bool = False, act_block: int = 128):
    """The oracle: dequantise, (quantise activations), matmul per pair."""
    from tnd.models.deepseek_v4_quant import dequant_mxfp4
    T, S = expert_ids.shape
    E, N, Kh = packed.shape
    K = Kh * 2
    if a_fp8:
        if K % act_block:
            act_block = K
        q, sa = act_quant_ue8m0_torch(x, act_block)
        xf = (q.float().reshape(T, K // act_block, act_block)
              * e8m0_to_float32(sa).reshape(T, K // act_block, 1)).reshape(T, K)
    else:
        xf = x.to(torch.bfloat16).float()
    out = torch.zeros(T, S, N, dtype=torch.float32, device=x.device)
    for t in range(T):
        for s in range(S):
            e = int(expert_ids[t, s])
            if 0 <= e < E:
                w = dequant_mxfp4(packed[e], scale[e], block, torch.float32)
                out[t, s] = xf[t] @ w.t()
    return out


if HAVE_TRITON:

    @triton.jit
    def _tiled_kernel(
        x_ptr, xs_ptr, w_ptr, s_ptr, o_ptr,
        sorted_ptr, blk_e_ptr, n_post_ptr,
        P, S, N, K,
        stride_xt, stride_xk, stride_xst,
        stride_we, stride_wn, stride_wk,
        stride_se, stride_sn, stride_sk,
        stride_op, stride_on,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
        A_FP8: tl.constexpr, ACT_BLOCK: tl.constexpr, SPLIT_K: tl.constexpr = 1,
    ):
        """One program per (block of BLOCK_M aligned pairs, N tile, K split).

        SPLIT_K > 1 is the DECODE regime: with one or two rows per active expert
        the work is a weight stream, and at batch 1-8 there are too few
        (expert, N-tile) programs to keep the card's memory system busy. Each
        split streams its K range and adds its fp32 partial into the (zeroed)
        output with an atomic add; the output is complete when every split has
        landed, which is at kernel end.

        A block's pairs all point at the same expert (`blk_e`); pairs past the
        expert's real count carry the sentinel ``P`` and are masked. ``P`` is
        the pair count ``T * S``; pair ``p`` is token ``p // S``.

        THE WEIGHTS ARE NEVER DEQUANTISED IN SOFTWARE. `tl.dot_scaled` takes the
        packed e2m1 nibbles (``[K/2, N]`` after a transpose of the loaded
        ``[N, K/2]`` tile) and the E8M0 scale bytes (one per 32 along K) as
        they sit in the checkpoint, and the tensor core applies the scales --
        Blackwell's block-scaled MMA. Measured against the same kernel with an
        in-register nibble unpack: bit-identical output, 2-3x faster
        (`results/v4_moe_tiled_2026-09-09_b300.json`, session log §3m).
        """
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_k = tl.program_id(2)
        if pid_m * BLOCK_M >= tl.load(n_post_ptr):
            return
        e = tl.load(blk_e_ptr + pid_m).to(tl.int64)
        offs_p = tl.load(sorted_ptr + pid_m * BLOCK_M + tl.arange(0, BLOCK_M))
        mask_m = offs_p < P
        t = tl.where(mask_m, offs_p // S, 0).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        wbase = w_ptr + e * stride_we
        sbase = s_ptr + e * stride_se
        HALF: tl.constexpr = BLOCK_K // 2
        NSC: tl.constexpr = BLOCK_K // 32           # weight-scale columns per K step

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        K_SPLIT: tl.constexpr = K // SPLIT_K
        for k0 in range(pid_k * K_SPLIT, (pid_k + 1) * K_SPLIT, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            offs_b = k0 // 2 + tl.arange(0, HALF)
            offs_s = k0 // 32 + tl.arange(0, NSC)
            # K is masked too: BLOCK_K stays 128 when K < 128 (a toy's K = 64), and the
            # unmasked loads read the next row / past the tensor (NaN from a stray
            # E8M0 0xFF byte: the ragged-forward GPU test's non-finite logits)
            wp = tl.load(wbase + offs_n[:, None] * stride_wn + offs_b[None, :] * stride_wk,
                         mask=mask_n[:, None] & (offs_b[None, :] < K // 2), other=0)   # [N, K/2] nibbles
            ws = tl.load(sbase + offs_n[:, None] * stride_sn + offs_s[None, :] * stride_sk,
                         mask=mask_n[:, None] & (offs_s[None, :] < K // 32), other=127)  # [N, K/32] E8M0
            a = tl.load(x_ptr + t[:, None] * stride_xt + offs_k[None, :] * stride_xk,
                        mask=mask_m[:, None] & (offs_k[None, :] < K), other=0.0)
            if A_FP8:
                # the activation scale is one per ACT_BLOCK (128) along K; the
                # MMA wants one per 32, so the same byte is read for each of
                # the four 32-blocks it covers -- the reference's arithmetic
                # (fp8 x fp4 per 32-block, scaled by s_a * s_w), by the hardware
                sae = tl.load(xs_ptr + t[:, None] * stride_xst
                              + (offs_s // (ACT_BLOCK // 32))[None, :],
                              mask=mask_m[:, None] & (offs_s[None, :] < K // 32),
                              other=127)                                   # [M, K/32] E8M0
                acc = tl.dot_scaled(a, sae, "e4m3", tl.trans(wp), ws, "e2m1", acc)
            else:
                acc = tl.dot_scaled(a.to(tl.bfloat16), None, "bf16",
                                    tl.trans(wp), ws, "e2m1", acc)

        optr = o_ptr + offs_p.to(tl.int64)[:, None] * stride_op + offs_n[None, :] * stride_on
        if SPLIT_K == 1:
            tl.store(optr, acc, mask=mask_m[:, None] & mask_n[None, :])
        else:
            tl.atomic_add(optr, acc, mask=mask_m[:, None] & mask_n[None, :])


if HAVE_TRITON:

    @triton.jit
    def _e2m1_val(code):
        sign = tl.where((code >> 3) != 0, -1.0, 1.0)
        ex = (code >> 1) & 3
        man = (code & 1).to(tl.float32)
        return sign * tl.where(ex == 0, man * 0.5,
                               (1.0 + man * 0.5) * tl.exp2((ex - 1).to(tl.float32)))

    @triton.jit
    def _decode_gemv_kernel(
        x_ptr, w_ptr, s_ptr, o_ptr,
        sorted_ptr, blk_e_ptr, n_post_ptr,
        P, S, N, K,
        stride_xt, stride_xk,
        stride_we, stride_wn, stride_wk,
        stride_se, stride_sn, stride_sk,
        stride_op, stride_on,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, KB: tl.constexpr,
        SPLIT_K: tl.constexpr,
    ):
        """The DECODE regime: one or two rows per active expert, so the work is
        a weight STREAM. One program per (block of <= BLOCK_M aligned pairs of
        one expert, BLOCK_N weight rows, K split). It reads its rows as ``KB``
        contiguous bytes per row per step (512 B = 1,024 weights), dequantises
        in registers and reduces against each pair's activation row with FMAs
        -- no MMA, no transpose, no shared-memory staging. Partials are added
        into the zeroed fp32 output atomically when SPLIT_K > 1.

        Why not the tile: at batch 32 the `dot_scaled` tile streams the same
        bytes at 1.1-1.6 TB/s whatever its shape (sweeps 1 and 2 of
        ); its per-step cost is the packed
        operand's layout conversion and re-reading 16 activation rows per N
        tile, not DRAM.
        """
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_k = tl.program_id(2)
        if pid_m * BLOCK_M >= tl.load(n_post_ptr):
            return
        e = tl.load(blk_e_ptr + pid_m).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        wbase = w_ptr + e * stride_we + offs_n[:, None] * stride_wn
        sbase = s_ptr + e * stride_se + offs_n[:, None] * stride_sn
        n_bytes = K // 2
        KB_SPLIT: tl.constexpr = (K // 2) // SPLIT_K
        b_lo = pid_k * KB_SPLIT
        offs_bb = tl.arange(0, KB)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for b0 in range(b_lo, b_lo + KB_SPLIT, KB):
            offs_b = b0 + offs_bb
            bmask = offs_b < n_bytes
            wp = tl.load(wbase + offs_b[None, :] * stride_wk,
                         mask=mask_n[:, None] & bmask[None, :], other=0).to(tl.int32)
            sb = tl.load(sbase + (offs_b // 16)[None, :] * stride_sk,
                         mask=mask_n[:, None] & bmask[None, :], other=0).to(tl.int32)
            sc = tl.where(sb == 0, 0.0, tl.exp2((sb - 127).to(tl.float32)))
            vlo = _e2m1_val(wp & 0xF) * sc                          # weight at k = 2b
            vhi = _e2m1_val((wp >> 4) & 0xF) * sc                   # weight at k = 2b + 1
            k_even = offs_b * 2
            for r in tl.static_range(BLOCK_M):
                pr = tl.load(sorted_ptr + pid_m * BLOCK_M + r)
                valid = pr < P
                t = tl.where(valid, pr // S, 0).to(tl.int64)
                a_lo = tl.load(x_ptr + t * stride_xt + k_even * stride_xk,
                               mask=bmask & valid, other=0.0).to(tl.float32)
                a_hi = tl.load(x_ptr + t * stride_xt + (k_even + 1) * stride_xk,
                               mask=bmask & valid, other=0.0).to(tl.float32)
                part = tl.sum(vlo * a_lo[None, :] + vhi * a_hi[None, :], axis=1)   # [BLOCK_N]
                acc += tl.where(tl.arange(0, BLOCK_M)[:, None] == r, part[None, :], 0.0)
        offs_p = tl.load(sorted_ptr + pid_m * BLOCK_M + tl.arange(0, BLOCK_M))
        mask_m = offs_p < P
        optr = o_ptr + offs_p.to(tl.int64)[:, None] * stride_op + offs_n[None, :] * stride_on
        if SPLIT_K == 1:
            tl.store(optr, acc, mask=mask_m[:, None] & mask_n[None, :])
        else:
            tl.atomic_add(optr, acc, mask=mask_m[:, None] & mask_n[None, :])


def grouped_mxfp4_gemv_decode(x, packed, scale, expert_ids, block: int = 32,
                              out_dtype=None, block_m: int = 8, block_n: int = 8,
                              kb: int = 512, split_k: int = 1,
                              num_warps: int = 4, num_stages: int = 3):
    """`grouped_mxfp4_gemm_tiled` for the decode regime, as a weight stream
    (`_decode_gemv_kernel`). Same contract: ``[T, S, N]``, ids outside
    ``[0, E)`` contribute zero. bf16 activations (rounded from x)."""
    T, K = x.shape
    E, N, Kh = packed.shape
    if Kh * 2 != K:
        raise ValueError(f"K mismatch: x has {K}, packed implies {Kh * 2}")
    out_dtype = out_dtype or x.dtype
    if not (HAVE_TRITON and x.is_cuda):
        return grouped_mxfp4_gemm_tiled_torch(x, packed, scale, expert_ids, block).to(out_dtype)
    from tnd.kernels.fused_moe_triton import moe_align_block_size_padded
    S = expert_ids.shape[1]
    P = T * S
    ids = expert_ids.reshape(-1).to(torch.int32)
    ids = torch.where((ids >= 0) & (ids < E), ids, torch.full_like(ids, E)).contiguous()
    if (K // 2) % (kb * split_k):
        split_k = 1
        kb = min(kb, K // 2)
    sorted_ids, blk_e, n_post = moe_align_block_size_padded(ids, block_m, E)
    o = torch.zeros((P, N), device=x.device, dtype=torch.float32)
    xa = (x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)).contiguous()
    grid = (triton.cdiv(P + E * (block_m - 1), block_m), triton.cdiv(N, block_n), split_k)
    _decode_gemv_kernel[grid](
        xa, packed, scale, o, sorted_ids, blk_e, n_post, P, S, N, K,
        xa.stride(0), xa.stride(1),
        packed.stride(0), packed.stride(1), packed.stride(2),
        scale.stride(0), scale.stride(1), scale.stride(2),
        o.stride(0), o.stride(1),
        BLOCK_M=block_m, BLOCK_N=block_n, KB=kb, SPLIT_K=split_k,
        num_warps=num_warps, num_stages=num_stages,
    )
    return o.view(T, S, N).to(out_dtype)


def grouped_mxfp4_gemm_tiled(x, packed, scale, expert_ids, block: int = 32,
                             out_dtype=None, a_fp8: bool = False,
                             block_m: int | None = None, block_n: int | None = None,
                             act_block: int = 128, block_k: int | None = None,
                             split_k: int | None = None, num_warps: int | None = None,
                             num_stages: int | None = None):
    """``out[t, s] = x[t] @ dequant(packed[expert_ids[t, s]])^T``, tiled.

    Args:
        x: ``[T, K]`` (bf16 in the model; other dtypes are rounded to bf16 for
            the bf16 path, or quantised to fp8 for ``a_fp8``).
        packed: ``[E, N, K//2]`` uint8, scale ``[E, N, K//block]`` E8M0 bytes.
        expert_ids: ``[T, S]``; ids outside ``[0, E)`` contribute zero.
        a_fp8: quantise activations to fp8 e4m3 with a power-of-two scale per
            ``act_block`` along K and multiply as the reference does.
        block_m: tile rows; default 16 for small pair counts (decode), 64 past
            512 pairs (prefill), where each expert holds tens of pairs.
    Returns ``[T, S, N]``.
    """
    if x.dim() != 2:
        raise ValueError(f"x must be [T, K], got {tuple(x.shape)}")
    if packed.dim() != 3:
        raise ValueError(f"packed must be STACKED [E, N, K//2], got {tuple(packed.shape)}")
    T, K = x.shape
    E, N, Kh = packed.shape
    if Kh * 2 != K:
        raise ValueError(f"K mismatch: x has {K}, packed implies {Kh * 2}")
    if K % block:
        raise ValueError(f"K={K} must be a multiple of the MX block {block}")
    if a_fp8 and K % act_block:
        # a row narrower than one activation block (small test models) is one
        # block; the real model's 4096 / 2048 are multiples of 128
        if act_block % K or K % 32:
            raise ValueError(f"K={K} must be a multiple of 32 and divide or be a "
                             f"multiple of the activation block {act_block}")
        act_block = K
    out_dtype = out_dtype or x.dtype
    if not (HAVE_TRITON and x.is_cuda):
        return grouped_mxfp4_gemm_tiled_torch(x, packed, scale, expert_ids, block,
                                              a_fp8=a_fp8, act_block=act_block).to(out_dtype)
    from tnd.kernels.fused_moe_triton import moe_align_block_size_padded
    S = expert_ids.shape[1]
    P = T * S
    ids = expert_ids.reshape(-1).to(torch.int32)
    ids = torch.where((ids >= 0) & (ids < E), ids, torch.full_like(ids, E)).contiguous()
    cfg = _config(P, K, a_fp8)
    BLOCK_M = block_m or cfg["block_m"]
    BLOCK_N = block_n or cfg["block_n"]
    BLOCK_K = block_k or cfg["block_k"]
    SPLIT_K = split_k or cfg["split_k"]
    if K % (BLOCK_K * SPLIT_K):
        SPLIT_K, BLOCK_K = 1, 128
    sorted_ids, blk_e, n_post = moe_align_block_size_padded(ids, BLOCK_M, E)
    o = torch.zeros((P, N), device=x.device, dtype=torch.float32)
    if a_fp8:
        xa, xs = act_quant_ue8m0(x, act_block)
        xa = xa.contiguous(); xs = xs.contiguous()
    else:
        xa = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
        xa = xa.contiguous()
        xs = torch.zeros(1, dtype=torch.uint8, device=x.device)
    grid = (triton.cdiv(P + E * (BLOCK_M - 1), BLOCK_M), triton.cdiv(N, BLOCK_N), SPLIT_K)
    _tiled_kernel[grid](
        xa, xs, packed, scale, o, sorted_ids, blk_e, n_post,
        P, S, N, K,
        xa.stride(0), xa.stride(1), xs.stride(0) if a_fp8 else 0,
        packed.stride(0), packed.stride(1), packed.stride(2),
        scale.stride(0), scale.stride(1), scale.stride(2),
        o.stride(0), o.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        A_FP8=a_fp8, ACT_BLOCK=act_block, SPLIT_K=SPLIT_K,
        num_warps=num_warps or cfg["num_warps"], num_stages=num_stages or cfg["num_stages"],
    )
    return o.view(T, S, N).to(out_dtype)


def _config(P: int, K: int, a_fp8: bool) -> dict:
    """Tile shape by regime. The prefill regime (many rows per expert) is the
    v85 tile; the decode regimes come from `bench_v4_moe_decode_sweep.py`
    (numbers in ``)."""
    if P > 512:
        return dict(block_m=64, block_n=64, block_k=128, split_k=1, num_warps=4, num_stages=3)
    return dict(block_m=16, block_n=64, block_k=128, split_k=1, num_warps=4, num_stages=3)
