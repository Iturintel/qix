"""The V4 MoE on cuBLASLt's block-scaled tensor-core path: `torch._scaled_grouped_mm_v2`
with MXFP4 weights straight from the checkpoint and MXFP4 activations.

WHY. Triton 3.6 never emits the block-scaled MMA on sm_103a: its `dot_scaled`
upcasts the e2m1 nibbles to bf16 in software (`tcgen05.mma ... kind::f16` plus
`cvt`s, 0 `kind::mxf8f6f4` in 1,144 compiled kernels), so both Triton kernels
stream the expert weights at 1.1-1.6 TB/s against the 6.2 TB/s the memory system
gives (plan-2026-10 decode-moe, steps 1-2). cuBLASLt's grouped MX matmul takes
the packed bytes and E8M0 scales natively: at batch 32 it reads the ~1.3 GB of
active w13 weights in 0.204 ms, 5.7 TB/s (`bench_v4_moe_scaled_mm.py`).

THE PRICE, AND HOW IT IS PAID. The op wants BOTH operands in the same MX format,
so the activations must be MXFP4 too -- e2m1 has one mantissa bit, a 25% step
at the top of a block, where the reference feeds the experts fp8 (`act_quant`,
~6%). `terms=2` closes that: the activation is written as q1 + q2 with q2 the
MXFP4 of the residual x - deq(q1), and both go into the SAME grouped call as
extra rows (each pair contributes two rows; the outputs are summed). The
weights are read once either way; the residual's error is ~e2m1 step squared,
fp8-class. `terms=1` is the raw MXFP4 activation. Which one the model
tolerates is a GSM8K question, answered in the plan.

THE FULL STACK IS THE B OPERAND. Groups are the 256 experts in id order; the
pairs are sorted by expert (`moe_align_block_size_padded`, 16-row blocks) and
`offs` marks each expert's end -- an inactive expert is an empty group. No
gather of the active experts (a 1.2 GB copy per call at batch 32), and every
shape is a host constant of (T, S, E), so a CUDA graph can capture it.
"""
from __future__ import annotations

import math

import os
from typing import NamedTuple

import torch
import torch.nn.functional as F

from tnd.fp_bits import pow2_from_exponent  # 2**e without NVRTC (torch.exp2 is run-time compiled)

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:                                     # pragma: no cover
    triton = None
    tl = None
    HAVE_TRITON = False

__all__ = ["HAVE_SCALED_GROUPED_MM", "blocked_scales", "quant_mxfp4", "grouped_mx4",
           "grouped_mx4_torch", "unpack_mxfp4_rows"]

# Every symbol `grouped_mx4_y` calls, not a proxy for them: `F.scaled_grouped_mm`
# is torch 2.10+, and the deb is built against torch 2.8.0.
HAVE_SCALED_GROUPED_MM = (hasattr(torch, "_scaled_grouped_mm_v2")
                          and all(hasattr(F, n) for n in ("scaled_grouped_mm", "ScalingType", "SwizzleType"))
                          and hasattr(torch, "float4_e2m1fn_x2") and hasattr(torch, "float8_e8m0fnu"))
FP4_MAX = 6.0
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def blocked_scales(scale_rows: torch.Tensor) -> torch.Tensor:
    """cuBLASLt's 32x4x4 swizzled layout for a ``[rows, cols]`` E8M0 (uint8) scale
    matrix, flattened. `torchao.to_blocked`. rows pad to 128, cols to 4."""
    rows, cols = scale_rows.shape
    rb, cb = -(-rows // 128), -(-cols // 4)
    p = F.pad(scale_rows.view(torch.uint8), (0, cb * 4 - cols, 0, rb * 128 - rows), value=127)
    blocks = p.view(rb, 128, cb, 4).permute(0, 2, 1, 3)
    return blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16).flatten().contiguous()


def blocked_scales_stack(scale: torch.Tensor) -> torch.Tensor:
    """``[E, N, K/32]`` E8M0 -> ``[E, numel]`` blocked, one row per expert."""
    return torch.stack([blocked_scales(scale[e]) for e in range(scale.shape[0])])


def quant_mxfp4(x: torch.Tensor):
    """``[M, K]`` float -> (e2m1 codes packed two per byte ``[M, K/2]`` uint8 --
    low nibble = even k, as the checkpoint packs -- , E8M0 scale bytes ``[M, K/32]``,
    and the dequantised value ``[M, K]`` fp32 for a residual pass).

    The reference's `fp4_act_quant`: power-of-two scale ``2^ceil(log2(amax / 6))``
    per 32, nearest e2m1 value."""
    M, K = x.shape
    xf = x.float().reshape(M, K // 32, 32)
    amax = xf.abs().amax(-1, keepdim=True).clamp(min=FP4_MAX * 2.0 ** -126)
    e = torch.ceil(torch.log2(amax / FP4_MAX))
    s = pow2_from_exponent(e)
    v = torch.clamp(xf / s, -FP4_MAX, FP4_MAX)
    from tnd.models.deepseek_v4_quant import round_to_e2m1          # nearest, ties to the even code
    q = round_to_e2m1(v)
    table = torch.tensor(_E2M1, device=x.device, dtype=torch.float32)
    code = (q.abs().unsqueeze(-1) == table).to(torch.uint8).argmax(-1)          # exact lookup
    codes = (code.to(torch.uint8) | ((v < 0).to(torch.uint8) << 3)).reshape(M, K)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
    deq = (q * s).reshape(M, K)
    return packed, (e.reshape(M, K // 32) + 127).to(torch.uint8), deq


def unpack_mxfp4_rows(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Inverse of `quant_mxfp4` for tests: ``[M, K/2]`` bytes + ``[M, K/32]`` -> fp32."""
    from tnd.models.deepseek_v4_quant import dequant_mxfp4
    return dequant_mxfp4(packed, scale, 32, torch.float32)


GROUP_ROWS = 128          # a group must start on the swizzled scale tile's 128-row boundary


if HAVE_TRITON:

    @triton.jit
    def _mx4_rows_kernel(x_ptr, row_of_ptr, a_ptr, s_ptr, P, S, K, R,
                         stride_xt, stride_ak, n_cb,
                         TERMS: tl.constexpr, BLOCK_K: tl.constexpr):
        """One program per (REAL pair p, BLOCK_K columns) -- never per padded
        row: with 128-row groups the padded rows outnumber the real ones 100:1
        and a program per row cost 24 ms flat. `row_of[p]` is the pair's row
        among the padded groups. Gathers the pair's activation row, quantises
        it to MXFP4 per 32 (the reference's `fp4_act_quant`: scale
        2^ceil(log2(amax/6)), nearest e2m1, ties to the even code), and for
        TERMS == 2 the residual too. Writes the packed nibbles (low = even k,
        as the checkpoint) to rows row*TERMS + t of `a_ptr` and the E8M0
        scale bytes straight into cuBLASLt's 32x4x4 swizzled layout in `s_ptr`.
        Padding rows are left as the caller zero-filled them (codes 0, scale
        byte 127)."""
        p = tl.program_id(0)
        kb = tl.program_id(1)
        r = tl.load(row_of_ptr + p)
        valid = (r >= 0) & (r < R)
        t = (p // S).to(tl.int64)
        offs_k = kb * BLOCK_K + tl.arange(0, BLOCK_K)
        x = tl.load(x_ptr + t * stride_xt + offs_k, mask=(offs_k < K) & valid, other=0.0).to(tl.float32)
        NSC: tl.constexpr = BLOCK_K // 32
        x2 = tl.reshape(x, (NSC, 32))
        resid = x2
        for term in tl.static_range(TERMS):
            amax = tl.maximum(tl.max(tl.abs(resid), axis=1), 6.0 * 1.1754943508222875e-38)   # [NSC]
            # e = ceil(log2(amax / 6)) from the float bits
            a6 = amax * (1.0 / 6.0)
            bits = a6.to(tl.int32, bitcast=True)
            e = ((bits >> 23) & 0xFF) - 127 + tl.where((bits & 0x7FFFFF) != 0, 1, 0)
            sc = tl.exp2(e.to(tl.float32))
            v = tl.minimum(tl.maximum(resid / sc[:, None], -6.0), 6.0)
            mag = tl.abs(v)
            # nearest e2m1 magnitude {0,.5,1,1.5,2,3,4,6}; midpoints .25,.75,1.25,1.75,2.5,3.5,5;
            # a tie goes to the EVEN code (the reference's `round_to_e2m1`): up at .75, 1.75, 3.5
            code = (tl.where(mag > 0.25, 1, 0) + tl.where(mag >= 0.75, 1, 0) + tl.where(mag > 1.25, 1, 0)
                    + tl.where(mag >= 1.75, 1, 0) + tl.where(mag > 2.5, 1, 0) + tl.where(mag >= 3.5, 1, 0)
                    + tl.where(mag > 5.0, 1, 0))
            qmag = tl.where(code == 0, 0.0, tl.where(code == 1, 0.5, tl.where(code == 2, 1.0, tl.where(
                code == 3, 1.5, tl.where(code == 4, 2.0, tl.where(code == 5, 3.0, tl.where(code == 6, 4.0, 6.0)))))))
            q = tl.where(v < 0, -qmag, qmag)
            nib = (code + tl.where(v < 0, 8, 0)).to(tl.int32)                  # [NSC, 32]
            nibf = tl.reshape(nib, (BLOCK_K,))
            # pack: byte b = k=2b (low) | k=2b+1 (high)
            nib2 = tl.reshape(nibf, (BLOCK_K // 2, 2))
            lo = tl.sum(nib2 * tl.reshape(tl.where(tl.arange(0, 2) == 0, 1, 0), (1, 2)), axis=1)
            hi = tl.sum(nib2 * tl.reshape(tl.where(tl.arange(0, 2) == 1, 1, 0), (1, 2)), axis=1)
            byte = (lo | (hi << 4)).to(tl.uint8)
            row = tl.where(valid, r, 0) * TERMS + term
            offs_b = kb * (BLOCK_K // 2) + tl.arange(0, BLOCK_K // 2)
            tl.store(a_ptr + row.to(tl.int64) * stride_ak + offs_b, byte, mask=(offs_b < K // 2) & valid)
            # scale bytes in the blocked layout: block (row//128, c//4), inner (row%32)*16 + ((row%128)//32)*4 + c%4
            c = kb * NSC + tl.arange(0, NSC)
            sbyte = tl.where(valid, e + 127, 127).to(tl.uint8)
            soff = ((row // 128) * n_cb + c // 4) * 512 + (row % 32) * 16 + ((row % 128) // 32) * 4 + (c % 4)
            tl.store(s_ptr + soff.to(tl.int64), sbyte, mask=(c < K // 32) & valid)
            resid = resid - q * sc[:, None]


def mx4_rows(x: torch.Tensor, row_of: torch.Tensor, R: int, S: int, terms: int):
    """The activation operand for `grouped_mx4`: the P real pairs' rows quantised
    to MXFP4 in `terms` residual terms, placed at rows `row_of[p]` (their place
    among the expert groups, each padded to GROUP_ROWS). Returns (packed
    ``[R*terms, K/2]`` uint8, blocked scales ``[round_up(R*terms, 128),
    round_up(K/32, 4)]`` uint8). Every other row is zero with scale byte 127
    (2^0): it contributes nothing and stays finite."""
    T, K = x.shape
    P = row_of.numel()
    rows = R * terms
    n_cb = -(-(K // 32) // 4)
    rb = -(-rows // 128)
    # No memset: the quantiser writes every byte of every REAL row (data and all
    # K/32 scale bytes when K % 128 == 0), and a pad row's output is never read
    # back -- the epilogues gather by `row_of`. Whatever a pad row holds only
    # changes that row of the GEMM's output. (Two memsets per grouped GEMM were
    # 4 launches per layer.)
    a = torch.empty((rows, K // 2), dtype=torch.uint8, device=x.device)
    if K % 128 == 0:
        sblk = torch.empty((rb * 128 * n_cb * 4,), dtype=torch.uint8, device=x.device)
    else:
        sblk = torch.full((rb * 128 * n_cb * 4,), 127, dtype=torch.uint8, device=x.device)
    BLOCK_K = 256 if K % 256 == 0 else 128
    grid = (P, triton.cdiv(K, BLOCK_K))
    _mx4_rows_kernel[grid](x, row_of, a, sblk, P, S, K, R, x.stride(0), a.stride(0), n_cb,
                           TERMS=terms, BLOCK_K=BLOCK_K, num_warps=4)
    return a, sblk.view(rb * 128, n_cb * 4)


class Mx4Plan(NamedTuple):
    """Where each (token, slot) pair's row sits among the expert groups.
    ``R`` rows in all (host constant), ``offs`` the group ends (int32, [E]), ``offs_t``
    the same times the activation terms, ``row_of`` [P] int32 (-1 for an invalid id),
    ``sorted_ids`` only on the torch path (the kernel path never needs the inverse)."""
    R: int
    offs: torch.Tensor
    P: int
    row_of: torch.Tensor
    offs_t: torch.Tensor
    sorted_ids: torch.Tensor | None = None


def _plan_torch(expert_ids: torch.Tensor, E: int, block: int = GROUP_ROWS, terms: int = 2) -> Mx4Plan:
    """Pairs sorted by expert, padded per expert to `block` rows (128: cuBLASLt's
    grouped MX kernel addresses each group's scales from the 128-row swizzle tile,
    so a group starting mid-tile reads the wrong scales -- measured, not assumed:
    16- and 32-row groups gave wrong or non-finite rows, 128 is exact); group ends.
    No host read. ~12 launches; the twin of `_plan_kernel`."""
    from tnd.kernels.fused_moe_triton import moe_align_block_size_padded
    T, S = expert_ids.shape
    P = T * S
    ids = expert_ids.reshape(-1).to(torch.int32)
    ids = torch.where((ids >= 0) & (ids < E), ids, torch.full_like(ids, E)).contiguous()
    sorted_ids, _blk_e, _n_post = moe_align_block_size_padded(ids, block, E)      # [P + E*(block-1)]
    # pairs per expert WITHOUT `bincount`, which reads the max on the host (a
    # device->host copy a CUDA graph capture forbids); the sentinel E lands in
    # slot E and is dropped
    counts = torch.zeros(E + 1, dtype=torch.int64, device=ids.device).scatter_add_(
        0, ids.long(), torch.ones_like(ids, dtype=torch.int64))[:E]
    blocks = (counts + block - 1) // block
    offs = (torch.cumsum(blocks, 0) * block).to(torch.int32)                       # [E] group ends
    # Rows the groups can occupy: every expert padded to a multiple of `block`,
    # so P + E * (block - 1) -- the aligner's own length, a host constant of
    # (T, S, E), which is what a CUDA graph needs. (A bound of min(P, E) *
    # block assumed one group per expert and overran the buffers as soon as a
    # batched prefill put more than 128 pairs in one expert.)
    R = sorted_ids.numel()
    # pair -> its row (inverse of sorted_ids); the sentinel slot P collects the pads
    row_of = torch.full((P + 1,), -1, dtype=torch.int32, device=ids.device)
    row_of.scatter_(0, sorted_ids.clamp(max=P).long(),
                    torch.arange(R, dtype=torch.int32, device=ids.device))
    return Mx4Plan(R, offs, P, row_of[:P], offs * terms, sorted_ids)


if HAVE_TRITON:

    @triton.jit
    def _plan_kernel(ids_ptr, offs_ptr, offs_t_ptr, row_ptr, base_ptr, P, TERMS,
                     E: tl.constexpr, E_P2: tl.constexpr, P_P2: tl.constexpr,
                     BLOCK: tl.constexpr):
        """One program: the whole plan. Pairs are keyed (expert, pair) and sorted;
        expert e's group starts at 128 * (blocks before e); pair p's row is that
        start plus p's rank among e's pairs (its position in the sorted order minus
        the pairs before e). Invalid ids (outside [0, E)) get expert E and row -1."""
        i = tl.arange(0, P_P2)
        real = i < P
        e = tl.load(ids_ptr + i, mask=real, other=E).to(tl.int32)
        e = tl.where((e >= 0) & (e < E), e, E)
        # counts per expert; the sentinel E is bin E and is dropped from the groups
        counts = tl.histogram(e, E_P2)                                   # [E_P2]
        eb = tl.arange(0, E_P2)
        is_e = eb < E
        counts_e = tl.where(is_e, counts, 0)
        blocks = (counts_e + BLOCK - 1) // BLOCK
        cum_blocks = tl.cumsum(blocks, axis=0)                           # inclusive
        cum_counts = tl.cumsum(counts, axis=0)
        # base[e] = group start - pairs before e, so row = base[e] + sorted position
        base = (cum_blocks - blocks) * BLOCK - (cum_counts - counts)
        tl.store(base_ptr + eb, base)
        tl.store(offs_ptr + eb, (cum_blocks * BLOCK).to(tl.int32), mask=is_e)
        tl.store(offs_t_ptr + eb, (cum_blocks * BLOCK * TERMS).to(tl.int32), mask=is_e)
        tl.debug_barrier()
        # sort (expert, pair) keys; pads sort last (expert E, pair >= P)
        key = e * P_P2 + i
        skey = tl.sort(key, dim=0)
        se = skey // P_P2
        sp = skey % P_P2
        pos = tl.arange(0, P_P2)
        row = tl.load(base_ptr + se) + pos
        valid = (se < E) & (sp < P)
        tl.store(row_ptr + sp, tl.where(valid, row, -1).to(tl.int32), mask=sp < P)


_PLAN_KERNEL_MAX_PAIRS = 4096


def _plan(expert_ids: torch.Tensor, E: int, block: int = GROUP_ROWS, terms: int = 2) -> Mx4Plan:
    """The plan in ONE launch when Triton is present (`_plan_kernel`), else the
    torch twin. Both give the same group ends and the same rows-per-expert; the
    order of pairs inside a group may differ (the GEMM does not care)."""
    if not (HAVE_TRITON and expert_ids.is_cuda) or os.environ.get("TND_V4_MX4_PLAN") == "torch":
        return _plan_torch(expert_ids, E, block, terms)
    T, S = expert_ids.shape
    P = T * S
    if P > _PLAN_KERNEL_MAX_PAIRS:
        # One program sorts up to 4,096 (expert, pair) keys in registers. Prefill
        # width (49k pairs at 8,192 tokens) takes the torch twin: ~12 launches,
        # which next to the two grouped GEMMs of a wide call is nothing.
        return _plan_torch(expert_ids, E, block, terms)
    E_P2 = triton.next_power_of_2(E + 1)
    P_P2 = max(16, triton.next_power_of_2(P))
    dev = expert_ids.device
    ids = expert_ids.reshape(-1)
    if not ids.is_contiguous():
        ids = ids.contiguous()
    offs = torch.empty(E, dtype=torch.int32, device=dev)
    offs_t = torch.empty(E, dtype=torch.int32, device=dev)
    row_of = torch.empty(P, dtype=torch.int32, device=dev)
    base = torch.empty(E_P2, dtype=torch.int32, device=dev)
    _plan_kernel[(1,)](ids, offs, offs_t, row_of, base, P, terms,
                       E=E, E_P2=E_P2, P_P2=P_P2, BLOCK=block, num_warps=8)
    return Mx4Plan(P + E * (block - 1), offs, P, row_of, offs_t, None)


def grouped_mx4(x: torch.Tensor, packed: torch.Tensor, scale_blk: torch.Tensor,
                expert_ids: torch.Tensor, terms: int = 2, out_dtype=None) -> torch.Tensor:
    """``out[t, s] = x[t] @ dequant(packed[expert_ids[t, s]])^T`` on the block-scaled
    tensor cores, with MXFP4 activations (``terms`` residual terms).

    Args:
        x: ``[T, K]`` (bf16 in the model).
        packed: ``[E, N, K//2]`` uint8 -- the checkpoint's bytes.
        scale_blk: ``[E, numel]`` uint8 -- `blocked_scales_stack` of the checkpoint's scales.
        expert_ids: ``[T, S]``; ids outside ``[0, E)`` contribute zero.
    Returns ``[T, S, N]``.
    """
    T, K = x.shape
    E, N, Kh = packed.shape
    if Kh * 2 != K:
        raise ValueError(f"K mismatch: x has {K}, packed implies {Kh * 2}")
    if K % 32 or N % 16:
        raise ValueError(f"MX needs K % 32 == 0 and N % 16 == 0, got K={K}, N={N}")
    out_dtype = out_dtype or x.dtype
    if not (HAVE_SCALED_GROUPED_MM and x.is_cuda):
        return grouped_mx4_torch(x, packed, scale_blk, expert_ids, terms, out_dtype)
    S = expert_ids.shape[1]
    plan = _plan(expert_ids, E, terms=terms)
    y = grouped_mx4_y(x, packed, scale_blk, plan, S, terms)
    R, P, row_of = plan.R, plan.P, plan.row_of
    N = packed.shape[1]
    # GATHER the P real pairs' rows; never index_put over the padded rows (an
    # accumulate onto one clamped index took the sorted path: 16.8 ms at batch 32).
    idx = row_of.clamp(min=0).long()
    if terms == 1:
        sel = y[idx].float()
    else:
        sel = y.view(R, terms, N)[idx].float().sum(1)
    sel = torch.where((row_of >= 0)[:, None], sel, torch.zeros_like(sel))
    return sel.view(T, S, N).to(out_dtype)


def grouped_mx4_y(x: torch.Tensor, packed: torch.Tensor, scale_blk: torch.Tensor,
                  plan, S: int, terms: int = 2) -> torch.Tensor:
    """The grouped GEMM's raw output ``[R*terms, N]`` bf16 for a `_plan` -- the
    pairs' rows sit at ``row_of[p] * terms + t``; everything else is a pad row.
    Reused by the fused epilogues (`v4_decode_fused.mx4_gather_*`), and the plan
    is shared by the w1|w3 and w2 GEMMs of one layer (it depends only on the ids).
    ``S``: slots per token in ``x``'s indexing (pair p reads ``x[p // S]``)."""
    if not HAVE_SCALED_GROUPED_MM:
        raise RuntimeError(
            f"the mx4 route needs torch.nn.functional.scaled_grouped_mm (torch 2.10+); "
            f"this is torch {torch.__version__}. `_moe_gemm` routes to the tile instead.")
    T, K = x.shape
    E, N, Kh = packed.shape
    R, offs, P, row_of, offs_t, sorted_ids = plan
    if HAVE_TRITON:
        A4, sa_blk = mx4_rows(x.contiguous(), row_of, R, S, terms)
        sa_blk = sa_blk.view(torch.float8_e8m0fnu)
    else:
        valid = sorted_ids < P
        tok = torch.where(valid, sorted_ids // S, 0)
        A = torch.where(valid[:, None], x[tok], torch.zeros_like(x[tok]))        # [R, K]
        parts, scales = [], []
        resid = A.float()
        for _ in range(terms):
            pk, sc, deq = quant_mxfp4(resid)
            parts.append(pk); scales.append(sc)
            resid = resid - deq
        A4 = torch.stack(parts, 1).reshape(R * terms, K // 2)
        sa = torch.stack(scales, 1).reshape(R * terms, K // 32)
        rows = R * terms
        rb, cb = -(-rows // 128), -(-(K // 32) // 4)
        sa_blk = blocked_scales(sa).view(rb * 128, cb * 4).view(torch.float8_e8m0fnu)
    return _grouped_mm(A4, sa_blk, packed, scale_blk, offs_t)


def _grouped_mm(A4: torch.Tensor, sa_blk: torch.Tensor, packed: torch.Tensor,
                scale_blk: torch.Tensor, offs_t: torch.Tensor) -> torch.Tensor:
    """`scaled_grouped_mm` over an MXFP4 activation operand: ``A4`` ``[rows, K/2]``
    uint8 nibbles, ``sa_blk`` its blocked E8M0 scales already viewed as
    ``float8_e8m0fnu``, ``offs_t`` the group ends times the activation terms."""
    return F.scaled_grouped_mm(
        A4.view(torch.float4_e2m1fn_x2),
        packed.view(torch.float4_e2m1fn_x2).transpose(1, 2),                      # [E, K/2, N], no copy
        sa_blk, F.ScalingType.BlockWise1x32,
        scale_blk.view(torch.float8_e8m0fnu), F.ScalingType.BlockWise1x32,
        F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.SWIZZLE_32_4_4,
        offs=offs_t, output_dtype=torch.bfloat16)                                  # [rows, N]


def grouped_mx4_y_act(a4: torch.Tensor, sa_blk: torch.Tensor, packed: torch.Tensor,
                      scale_blk: torch.Tensor, plan) -> torch.Tensor:
    """`grouped_mx4_y` for an activation operand that is ALREADY quantised: the pair
    `v4_decode_fused.mx4_gather_swiglu_quant` returns (fusion 1/5) -- packed nibbles
    ``[R*terms, K/2]`` uint8 and the blocked E8M0 scales
    ``[round_up(R*terms, 128), round_up(K/32, 4)]`` uint8. The act-quant launch is
    skipped, so the w2 GEMM reads the epilogue's own bytes."""
    if not HAVE_SCALED_GROUPED_MM:
        raise RuntimeError(
            f"the mx4 route needs torch.nn.functional.scaled_grouped_mm (torch 2.10+); "
            f"this is torch {torch.__version__}. `_moe_gemm` routes to the tile instead.")
    return _grouped_mm(a4, sa_blk.view(torch.float8_e8m0fnu), packed, scale_blk, plan.offs_t)


def grouped_mx4_torch(x, packed, scale_blk, expert_ids, terms: int = 2, out_dtype=None,
                      scale_rows: torch.Tensor | None = None):
    """The twin: the same MXFP4 activation terms, dequantised weights, fp32 matmul.
    Needs the ROW-layout scales (``[E, N, K/32]``) since the blocked layout is not
    inverted here; pass ``scale_rows``."""
    from tnd.models.deepseek_v4_quant import dequant_mxfp4
    if scale_rows is None:
        raise ValueError("grouped_mx4_torch needs scale_rows=[E, N, K/32]")
    T, K = x.shape
    E, N, _ = packed.shape
    S = expert_ids.shape[1]
    resid = x.float(); deq_total = torch.zeros_like(resid)
    for _ in range(terms):
        _, _, deq = quant_mxfp4(resid)
        deq_total = deq_total + deq
        resid = resid - deq
    out = torch.zeros(T, S, N, dtype=torch.float32, device=x.device)
    for t in range(T):
        for s in range(S):
            e = int(expert_ids[t, s])
            if 0 <= e < E:
                out[t, s] = deq_total[t] @ dequant_mxfp4(packed[e], scale_rows[e], 32, torch.float32).t()
    return out.to(out_dtype or x.dtype)
