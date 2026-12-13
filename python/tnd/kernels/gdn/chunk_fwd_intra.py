# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
#
# Vendored by TND from fla-org/flash-linear-attention at commit
# fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5, file fla/ops/gated_delta_rule/chunk_fwd_intra.py,
# plus `forward_substitution_16x16` and `recursive_doubling_16x16` from fla/ops/utils/solve_tril.py.
# Kept: the chunk_size=64 path (two kernels: the 16x16 diagonal solves, then the inter-block merge
# fused with the w/u computation). Dropped: the chunk_size 16/32 fallback through
# `chunk_scaled_dot_kkt_fwd` + `solve_tril` + `chunk_gated_delta_rule_fwd_wy`, the Intel and Ascend
# branches, and the FLA_TRIL_PRECISION environment override. Modified: `fla_cache_autotune` is
# replaced by fixed configs from `configs.py`.

import torch
import triton
import triton.language as tl

from tnd.kernels.gdn import configs
from tnd.kernels.gdn._utils import IS_TF32_SUPPORTED, TRITON_ABOVE_3_6_0
from tnd.kernels.gdn.index import prepare_chunk_indices
from tnd.kernels.gdn.op import exp2, unflatten_program_id

# Upstream's default precision rule, without the environment override. Triton 3.4.0 (torch 2.8.0's
# pin) takes the second branch: IEEE diagonal solves by forward substitution, TF32 off-diagonal
# products. The interpreter has no TF32 and takes IEEE everywhere.
if TRITON_ABOVE_3_6_0 and IS_TF32_SUPPORTED:
    SOLVE_TRIL_DIAG_PRECISION = tl.constexpr('tf32x3')
    SOLVE_TRIL_DOT_PRECISION = tl.constexpr('bf16x3')
else:
    SOLVE_TRIL_DIAG_PRECISION = tl.constexpr('ieee')
    SOLVE_TRIL_DOT_PRECISION = tl.constexpr('tf32' if IS_TF32_SUPPORTED else 'ieee')
USE_RECURSIVE_DOUBLING = tl.constexpr(SOLVE_TRIL_DIAG_PRECISION.value != 'ieee')


@triton.jit
def forward_substitution_16x16(
    A,
    b_A,
    row_base,
    T,
    H: tl.constexpr,
    BT: tl.constexpr,
    BLOCK_OFFSET: tl.constexpr = 0,
    col_offset=0,
    MASK_ROW: tl.constexpr = True,
):
    """Compute the strictly lower part ``L = (I - b_A)^{-1} - I`` on a ``[16, 16]`` tile via forward substitution.

    Maintains ``L = M - I`` in ``b_A`` (initialized to ``N = -tril(A, -1)``) and sweeps
    ``i = BLOCK_OFFSET + 2, ..., min(BLOCK_OFFSET + 16, T - row_base) - 1`` (local rows 0 and 1 are
    already exact since ``M_{0,:} = e_0`` and ``M_{1,0} = -A_{1,0}``)::

          c: 0 1 2 3 4 5 6 7 ... f
        r=0: . . . . . . . .     .   init (rows 0, 1 already exact)
        r=1: L . . . . . . .     .
        r=2: L L . . . . . .     .   solved strictly lower rows L_{:i, :i}
        r=3: L L L . . . . .     .
        r=4: L L L L . . . .     .
        r=5: a a a a a . . .     .   <- step i: a <- a + a @ L_{:i, :i} = a @ M_{:i, :i}
        r=6: N N N N N N . .     .   unsolved rows (initial N; swept i = 2..f)
        r=7: N N N N N N N .     .
        ...: N N N N N N N N ... .

    Because ``b_A`` stores ``L = M - I`` (zero diagonal), ``b_a + b_a @ L = b_a @ (I + L) = b_a @ M``;
    the caller adds ``I`` once after all diagonal blocks finish.
    """
    o_i = tl.arange(0, 16)
    for i in range(BLOCK_OFFSET + 2, min(BLOCK_OFFSET + 16, T - row_base)):
        # [16]
        if A is None:
            b_a = tl.sum(tl.where((o_i == i - BLOCK_OFFSET)[:, None], b_A, 0.), 0)
        else:
            b_a = -tl.load(A + (row_base + i) * H * BT + o_i + BLOCK_OFFSET + col_offset)
            if MASK_ROW:
                b_a = tl.where(o_i < i - BLOCK_OFFSET, b_a, 0.)
        b_a += tl.sum(b_a[:, None] * b_A, 0)
        b_A = tl.where((o_i == i - BLOCK_OFFSET)[:, None], b_a, b_A)
    return b_A


@triton.jit
def recursive_doubling_16x16(
    b_A,
    DOT_PRECISION: tl.constexpr,
):
    """Invert ``(I - b_A)`` on a strictly lower-triangular ``[16, 16]`` tile via recursive block doubling.

    Given ``N = b_A`` with ``N[r, c] = 0`` for ``r <= c``, partition ``N`` into disjoint bottom-left
    sub-blocks ``N_0 (0), N_1 (1), N_2 (2), N_3 (3)`` at block sizes ``2, 4, 8, 16`` (``I`` = diagonal 1)::

          c: 0 1 2 3 4 5 6 7  8 ... f
        r=0: I . . . . . . .  .     .
        r=1: 0 I . . . . . .  .     .
        r=2: 1 1 I . . . . .  .     .
        r=3: 1 1 0 I . . . .  .     .
        r=4: 2 2 2 2 I . . .  .     .
        r=5: 2 2 2 2 0 I . .  .     .
        r=6: 2 2 2 2 1 1 I .  .     .
        r=7: 2 2 2 2 1 1 0 I  .     .
        ...: 3 3 3 3 3 3 3 3  (same 8x8)

    Double the exact block-diagonal inverse across levels::

        M_1     = I + N_0                         (2x2 blocks)
        M_{k+1} = M_k + (M_k @ N_k) @ M_k         (k = 1, 2, 3 -> 4x4, 8x8, 16x16)

    Each step applies the exact block lower-triangular Schur inverse
    ``[[L_1, 0], [-N_k, L_2]]^{-1} = [[L_1^{-1}, 0], [L_2^{-1} N_k L_1^{-1}, L_2^{-1}]]``,
    so every intermediate ``M_k`` stays bounded as the exact ``2^k x 2^k`` block-diagonal inverse.
    Out-of-bounds tail rows zeroed in ``b_A`` form identity rows and do not affect valid rows.
    """
    o = tl.arange(0, 16)
    r = o[:, None]
    c = o[None, :]
    m_I = r == c

    # 1 -> 2: bottom-left 1x1 of each 2x2 diagonal block (same 2x2 block index, r > c)
    m1 = ((r >> 1) == (c >> 1)) & (r > c)
    b_M = tl.where(m_I, 1.0, tl.where(m1, b_A, 0.0))

    # 2 -> 4: bottom-left 2x2 of each 4x4 block (same 4x4 block, lower half of rows & left half of cols)
    m2 = ((r >> 2) == (c >> 2)) & (((r >> 1) & 1) == 1) & (((c >> 1) & 1) == 0)
    b_M = tl.dot(tl.dot(b_M, tl.where(m2, b_A, 0.0), input_precision=DOT_PRECISION), b_M, b_M, input_precision=DOT_PRECISION)

    # 4 -> 8: bottom-left 4x4 of each 8x8 block (same 8x8 block, lower half of rows & left half of cols)
    m4 = ((r >> 3) == (c >> 3)) & (((r >> 2) & 1) == 1) & (((c >> 2) & 1) == 0)
    b_M = tl.dot(tl.dot(b_M, tl.where(m4, b_A, 0.0), input_precision=DOT_PRECISION), b_M, b_M, input_precision=DOT_PRECISION)

    # 8 -> 16: bottom-left 8x8 of the 16x16 block
    m8 = (r >= 8) & (c < 8)
    b_M = tl.dot(tl.dot(b_M, tl.where(m8, b_A, 0.0), input_precision=DOT_PRECISION), b_M, b_M, input_precision=DOT_PRECISION)
    return b_M


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.jit(do_not_specialize=['B', 'T'])
def chunk_gated_delta_rule_fwd_kernel_intra_sub_chunk(
    k,
    g,
    beta,
    A,
    Ai,
    cu_seqlens,
    chunk_indices,
    B,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    USE_G: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    """Compute each ``2*BC x 2*BC`` diagonal sub-chunk of ``(I + A)^{-1}``.

    For ``BT == 2*BC`` this completes the solve in one launch; for ``BT == 4*BC`` it also writes
    FP32 diagonal inverses to ``Ai`` and zeros the upper-right quadrant of ``A`` for
    ``chunk_gated_delta_rule_fwd_kernel_inter_solve``.
    """
    i_bh, i_i, i_t = unflatten_program_id(B * HV, BT // (2 * BC))
    i_b, i_hv = i_bh // HV, i_bh % HV
    i_h = i_hv // (HV // H)

    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            return
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    i_tc0 = i_t * BT + i_i * 2 * BC
    if i_tc0 >= T:
        return
    i_tc1 = i_tc0 + BC

    k += (bos * H + i_h) * K
    beta += bos * HV + i_hv
    A += (bos * HV + i_hv) * BT
    if USE_G:
        g += bos * HV + i_hv
    if BT > 2 * BC:
        Ai += (bos * HV + i_hv) * (2 * BC)

    o_i = tl.arange(0, BC)
    o_c0 = i_tc0 + o_i
    o_c1 = i_tc1 + o_i
    m_tc0 = o_c0 < T
    m_tc1 = o_c1 < T

    m_d = o_i[:, None] > o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]

    b_A00 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A11 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A10 = tl.zeros([BC, BC], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m_ck0 = m_tc0[:, None] & m_k[None, :]
        p_k0 = k + o_c0[:, None] * (H * K) + o_k[None, :]
        b_k0 = tl.load(p_k0, mask=m_ck0, other=0.0)
        b_kt0 = tl.trans(b_k0)
        b_A00 = tl.dot(b_k0, b_kt0, b_A00)

        if i_tc1 < T:
            m_ck1 = m_tc1[:, None] & m_k[None, :]
            p_k1 = k + o_c1[:, None] * (H * K) + o_k[None, :]
            b_k1 = tl.load(p_k1, mask=m_ck1, other=0.0)
            b_A11 = tl.dot(b_k1, tl.trans(b_k1), b_A11)
            b_A10 = tl.dot(b_k1, b_kt0, b_A10)

    b_b0 = tl.load(beta + o_c0 * HV, mask=m_tc0, other=0.0).to(tl.float32)
    if USE_G:
        b_g0 = tl.load(g + o_c0 * HV, mask=m_tc0, other=0.0).to(tl.float32)
        b_A00 *= tl.where(m_d & m_tc0[:, None] & m_tc0[None, :], exp2(b_g0[:, None] - b_g0[None, :]), 0.0)
    else:
        b_A00 = tl.where(m_d & m_tc0[:, None] & m_tc0[None, :], b_A00, 0.0)
    b_Ai00 = -b_A00 * b_b0[:, None]
    if USE_RECURSIVE_DOUBLING:
        b_Ai00 = recursive_doubling_16x16(b_Ai00, SOLVE_TRIL_DIAG_PRECISION)
    else:
        b_Ai00 = forward_substitution_16x16(None, b_Ai00, i_tc0, T, HV, BC) + m_I

    p_A00 = A + o_c0[:, None] * (HV * BT) + (i_i * 2 * BC + o_i)[None, :]
    p_A01 = A + o_c0[:, None] * (HV * BT) + (i_i * 2 * BC + BC + o_i)[None, :]
    tl.store(p_A00, b_Ai00.to(A.dtype.element_ty), mask=m_tc0[:, None])
    tl.store(p_A01, tl.zeros([BC, BC], dtype=A.dtype.element_ty), mask=m_tc0[:, None])
    if BT > 2 * BC:
        p_Ai00 = Ai + o_c0[:, None] * (HV * 2 * BC) + o_i[None, :]
        p_Ai01 = Ai + o_c0[:, None] * (HV * 2 * BC) + (BC + o_i)[None, :]
        tl.store(p_Ai00, b_Ai00, mask=m_tc0[:, None])
        tl.store(p_Ai01, tl.zeros([BC, BC], dtype=tl.float32), mask=m_tc0[:, None])

    if i_tc1 < T:
        b_b1 = tl.load(beta + o_c1 * HV, mask=m_tc1, other=0.0).to(tl.float32)
        if USE_G:
            b_g1 = tl.load(g + o_c1 * HV, mask=m_tc1, other=0.0).to(tl.float32)
            b_A10 *= tl.where(m_tc1[:, None] & m_tc0[None, :], exp2(b_g1[:, None] - b_g0[None, :]), 0.0)
            b_A11 *= tl.where(m_d & m_tc1[:, None] & m_tc1[None, :], exp2(b_g1[:, None] - b_g1[None, :]), 0.0)
        else:
            b_A10 = tl.where(m_tc1[:, None] & m_tc0[None, :], b_A10, 0.0)
            b_A11 = tl.where(m_d & m_tc1[:, None] & m_tc1[None, :], b_A11, 0.0)
        b_A10 = b_A10 * b_b1[:, None]
        # absorb b_Ai00 before inverting b_Ai11 so the two 16x16 inverses do not overlap in registers
        b_A10 = tl.dot(b_A10, b_Ai00, input_precision=SOLVE_TRIL_DOT_PRECISION)

        b_Ai11 = -b_A11 * b_b1[:, None]
        if USE_RECURSIVE_DOUBLING:
            b_Ai11 = recursive_doubling_16x16(b_Ai11, SOLVE_TRIL_DIAG_PRECISION)
        else:
            b_Ai11 = forward_substitution_16x16(None, b_Ai11, i_tc1, T, HV, BC) + m_I
        b_Ai10 = -tl.dot(b_Ai11, b_A10, input_precision=SOLVE_TRIL_DOT_PRECISION)

        p_A10 = A + o_c1[:, None] * (HV * BT) + (i_i * 2 * BC + o_i)[None, :]
        p_A11 = A + o_c1[:, None] * (HV * BT) + (i_i * 2 * BC + BC + o_i)[None, :]
        tl.store(p_A10, b_Ai10.to(A.dtype.element_ty), mask=m_tc1[:, None])
        tl.store(p_A11, b_Ai11.to(A.dtype.element_ty), mask=m_tc1[:, None])
        if BT > 2 * BC:
            p_Ai10 = Ai + o_c1[:, None] * (HV * 2 * BC) + o_i[None, :]
            p_Ai11 = Ai + o_c1[:, None] * (HV * 2 * BC) + (BC + o_i)[None, :]
            tl.store(p_Ai10, b_Ai10, mask=m_tc1[:, None])
            tl.store(p_Ai11, b_Ai11, mask=m_tc1[:, None])

    if BT > 2 * BC and i_i == 0:
        o_j = tl.arange(0, 2 * BC)
        o_c = i_tc0 + o_j
        p_A = A + o_c[:, None] * (HV * BT) + (2 * BC + o_j)[None, :]
        tl.store(p_A, tl.zeros([2 * BC, 2 * BC], dtype=A.dtype.element_ty), mask=(o_c < T)[:, None])


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.jit(do_not_specialize=['B', 'T'])
def chunk_gated_delta_rule_fwd_kernel_inter_solve(
    k,
    v,
    g,
    beta,
    A,
    Ai,
    w,
    u,
    cu_seqlens,
    chunk_indices,
    B,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    """Merge the bottom-left ``(BT/2) x (BT/2)`` block of ``(I + A)^{-1}`` and compute ``w`` and ``u``.

    Using the block structure ``A = [[Ai01, 0], [Ai20, Ai23]]`` directly in registers avoids
    re-reading ``A`` from HBM and skips multiplying the zero upper-right quadrant.
    """
    i_bh, i_t = unflatten_program_id(B * HV)
    i_b, i_hv = i_bh // HV, i_bh % HV
    i_h = i_hv // (HV // H)

    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            return
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    BC: tl.constexpr = BT // 2
    i_tc0 = i_t * BT
    if i_tc0 >= T:
        return
    i_tc2 = i_tc0 + BC

    k += (bos * H + i_h) * K
    v += (bos * HV + i_hv) * V
    beta += bos * HV + i_hv
    A += (bos * HV + i_hv) * BT
    Ai += (bos * HV + i_hv) * BC
    w += (bos * HV + i_hv) * K
    u += (bos * HV + i_hv) * V
    if USE_G:
        g += bos * HV + i_hv

    o_i = tl.arange(0, BC)
    o_c01 = i_tc0 + o_i
    o_c23 = i_tc2 + o_i
    m_tc01 = o_c01 < T
    m_tc23 = o_c23 < T

    b_b01 = tl.load(beta + o_c01 * HV, mask=m_tc01, other=0.0)
    p_Ai01 = Ai + o_c01[:, None] * (HV * BC) + o_i[None, :]
    b_Ai01 = tl.load(p_Ai01, mask=m_tc01[:, None], other=0.0)
    if USE_G:
        b_g01 = tl.load(g + o_c01 * HV, mask=m_tc01, other=0.0)

    if i_tc2 >= T:
        b_A01 = b_Ai01.to(k.dtype.element_ty)
        if USE_G:
            b_g01_exp = exp2(b_g01)
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_ck01 = m_tc01[:, None] & (o_k[None, :] < K)
            p_k01 = k + o_c01[:, None] * (H * K) + o_k[None, :]
            p_w01 = w + o_c01[:, None] * (HV * K) + o_k[None, :]
            b_k01 = tl.load(p_k01, mask=m_ck01, other=0.0)
            b_kb01 = b_k01 * b_b01[:, None]
            if USE_G:
                b_kb01 *= b_g01_exp[:, None]
            b_w01 = tl.dot(b_A01, b_kb01.to(b_k01.dtype))
            tl.store(p_w01, b_w01.to(p_w01.dtype.element_ty), mask=m_ck01)
        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_cv01 = m_tc01[:, None] & (o_v[None, :] < V)
            p_v01 = v + o_c01[:, None] * (HV * V) + o_v[None, :]
            p_u01 = u + o_c01[:, None] * (HV * V) + o_v[None, :]
            b_v01 = tl.load(p_v01, mask=m_cv01, other=0.0)
            b_u01 = tl.dot(b_A01, (b_v01 * b_b01[:, None]).to(b_v01.dtype), allow_tf32=False)
            tl.store(p_u01, b_u01.to(p_u01.dtype.element_ty), mask=m_cv01)
        return

    b_b23 = tl.load(beta + o_c23 * HV, mask=m_tc23, other=0.0)
    if USE_G:
        b_g23 = tl.load(g + o_c23 * HV, mask=m_tc23, other=0.0)

    if K <= BK:
        o_k = tl.arange(0, BK)
        m_k = o_k < K
        m_ck01 = m_tc01[:, None] & m_k[None, :]
        m_ck23 = m_tc23[:, None] & m_k[None, :]
        p_k01 = k + o_c01[:, None] * (H * K) + o_k[None, :]
        p_k23 = k + o_c23[:, None] * (H * K) + o_k[None, :]
        b_k01 = tl.load(p_k01, mask=m_ck01, other=0.0)
        b_k23 = tl.load(p_k23, mask=m_ck23, other=0.0)
        b_A20 = tl.dot(b_k23, tl.trans(b_k01))
    else:
        b_A20 = tl.zeros([BC, BC], dtype=tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            m_ck01 = m_tc01[:, None] & m_k[None, :]
            m_ck23 = m_tc23[:, None] & m_k[None, :]
            p_k01 = k + o_c01[:, None] * (H * K) + o_k[None, :]
            p_k23 = k + o_c23[:, None] * (H * K) + o_k[None, :]
            b_k01 = tl.load(p_k01, mask=m_ck01, other=0.0)
            b_k23 = tl.load(p_k23, mask=m_ck23, other=0.0)
            b_A20 = tl.dot(b_k23, tl.trans(b_k01), b_A20)

    if USE_G:
        b_A20 *= tl.where(
            m_tc23[:, None] & m_tc01[None, :],
            exp2(b_g23.to(tl.float32)[:, None] - b_g01.to(tl.float32)[None, :]),
            0.0,
        )
    else:
        b_A20 = tl.where(m_tc23[:, None] & m_tc01[None, :], b_A20, 0.0)
    b_A20 = b_A20 * b_b23.to(tl.float32)[:, None]

    p_Ai23 = Ai + o_c23[:, None] * (HV * BC) + o_i[None, :]
    b_Ai23 = tl.load(p_Ai23, mask=m_tc23[:, None], other=0.0)
    b_A20 = tl.dot(b_Ai23, b_A20, input_precision=SOLVE_TRIL_DOT_PRECISION)
    b_Ai20 = -tl.dot(b_A20, b_Ai01, input_precision=SOLVE_TRIL_DOT_PRECISION)
    p_A20 = A + o_c23[:, None] * (HV * BT) + o_i[None, :]
    tl.store(p_A20, b_Ai20.to(p_A20.dtype.element_ty), mask=m_tc23[:, None])

    b_A01 = b_Ai01.to(k.dtype.element_ty)
    b_A23 = b_Ai23.to(k.dtype.element_ty)
    b_A20 = b_Ai20.to(k.dtype.element_ty)
    if USE_G:
        b_g01_exp = exp2(b_g01)
        b_g23_exp = exp2(b_g23)

    if K <= BK:
        p_w01 = w + o_c01[:, None] * (HV * K) + o_k[None, :]
        p_w23 = w + o_c23[:, None] * (HV * K) + o_k[None, :]
        b_kb01 = b_k01 * b_b01[:, None]
        b_kb23 = b_k23 * b_b23[:, None]
        if USE_G:
            b_kb01 *= b_g01_exp[:, None]
            b_kb23 *= b_g23_exp[:, None]
        b_kb01 = b_kb01.to(b_k01.dtype)
        b_kb23 = b_kb23.to(b_k23.dtype)
        b_w01 = tl.dot(b_A01, b_kb01)
        b_w23 = tl.dot(b_A23, b_kb23, tl.dot(b_A20, b_kb01))
        tl.store(p_w01, b_w01.to(p_w01.dtype.element_ty), mask=m_ck01)
        tl.store(p_w23, b_w23.to(p_w23.dtype.element_ty), mask=m_ck23)
    else:
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            m_ck01 = m_tc01[:, None] & m_k[None, :]
            m_ck23 = m_tc23[:, None] & m_k[None, :]
            p_k01 = k + o_c01[:, None] * (H * K) + o_k[None, :]
            p_k23 = k + o_c23[:, None] * (H * K) + o_k[None, :]
            p_w01 = w + o_c01[:, None] * (HV * K) + o_k[None, :]
            p_w23 = w + o_c23[:, None] * (HV * K) + o_k[None, :]
            b_k01 = tl.load(p_k01, mask=m_ck01, other=0.0)
            b_k23 = tl.load(p_k23, mask=m_ck23, other=0.0)
            b_kb01 = b_k01 * b_b01[:, None]
            b_kb23 = b_k23 * b_b23[:, None]
            if USE_G:
                b_kb01 *= b_g01_exp[:, None]
                b_kb23 *= b_g23_exp[:, None]
            b_kb01 = b_kb01.to(b_k01.dtype)
            b_kb23 = b_kb23.to(b_k23.dtype)
            b_w01 = tl.dot(b_A01, b_kb01)
            b_w23 = tl.dot(b_A23, b_kb23, tl.dot(b_A20, b_kb01))
            tl.store(p_w01, b_w01.to(p_w01.dtype.element_ty), mask=m_ck01)
            tl.store(p_w23, b_w23.to(p_w23.dtype.element_ty), mask=m_ck23)

    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        m_cv01 = m_tc01[:, None] & m_v[None, :]
        m_cv23 = m_tc23[:, None] & m_v[None, :]
        p_v01 = v + o_c01[:, None] * (HV * V) + o_v[None, :]
        p_v23 = v + o_c23[:, None] * (HV * V) + o_v[None, :]
        p_u01 = u + o_c01[:, None] * (HV * V) + o_v[None, :]
        p_u23 = u + o_c23[:, None] * (HV * V) + o_v[None, :]
        b_v01 = tl.load(p_v01, mask=m_cv01, other=0.0)
        b_v23 = tl.load(p_v23, mask=m_cv23, other=0.0)
        b_vb01 = (b_v01 * b_b01[:, None]).to(b_v01.dtype)
        b_vb23 = (b_v23 * b_b23[:, None]).to(b_v23.dtype)
        b_u01 = tl.dot(b_A01, b_vb01, allow_tf32=False)
        b_u23 = tl.dot(b_A23, b_vb23, tl.dot(b_A20, b_vb01, allow_tf32=False), allow_tf32=False)
        tl.store(p_u01, b_u01.to(p_u01.dtype.element_ty), mask=m_cv01)
        tl.store(p_u23, b_u23.to(p_u23.dtype.element_ty), mask=m_cv23)


def chunk_gated_delta_rule_fwd_intra(
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    use_graph: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""
    GDN intra-chunk forward for ``chunk_size == 64``: a two-stage hierarchical solve of
    ``(I + A)^{-1}`` with the w/u computation fused into the inter-block merge.

    Args:
        k (torch.Tensor):
            The key tensor of shape `[B, T, H, K]`.
        v (torch.Tensor):
            The value tensor of shape `[B, T, HV, V]`.
        g (torch.Tensor):
            The cumulative sum of the gate tensor of shape `[B, T, HV]` (log2 space). Default: `None`.
        beta (torch.Tensor):
            The beta tensor of shape `[B, T, HV]`.
        cu_seqlens (torch.LongTensor):
            The cumulative sequence lengths. Default: `None`.
        chunk_size (int):
            The chunk size. Only 64 is vendored.
        chunk_indices (torch.LongTensor):
            Precomputed chunk indices. Default: `None`.
        use_graph (bool, Optional):
            Whether `chunk_indices` is a fixed-shape table whose sentinel rows the kernels skip. Default: `False`.

    Returns:
        w (torch.Tensor): shape `[B, T, HV, K]`
        u (torch.Tensor): shape `[B, T, HV, V]`
        A (torch.Tensor): shape `[B, T, HV, BT]`, the solved (I+A)^{-1} matrix
    """
    if chunk_size != 64:
        raise ValueError(f'only chunk_size=64 is vendored, got {chunk_size}.')

    B, T, H, K, HV, V = *k.shape, v.shape[2], v.shape[-1]
    BT = chunk_size

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)

    BC = 16
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    NC = BT // (2 * BC)
    A = torch.empty(B, T, HV, BT, device=k.device, dtype=k.dtype)
    Ai = torch.empty(B, T, HV, 2 * BC, device=k.device, dtype=torch.float32)
    w = k.new_empty(B, T, HV, K)
    u = torch.empty_like(v)
    if NT == 0:
        return w, u, A
    chunk_gated_delta_rule_fwd_kernel_intra_sub_chunk[(B * HV * NC * NT,)](
        k=k,
        g=g,
        beta=beta,
        A=A,
        Ai=Ai,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        B=B,
        T=T,
        H=H,
        HV=HV,
        K=K,
        BT=BT,
        BC=BC,
        USE_GRAPH=use_graph,
        **configs.intra_sub_chunk(k.device),
    )
    chunk_gated_delta_rule_fwd_kernel_inter_solve[(B * HV * NT,)](
        k=k,
        v=v,
        g=g,
        beta=beta,
        A=A,
        Ai=Ai,
        w=w,
        u=u,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        B=B,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        USE_GRAPH=use_graph,
        **configs.inter_solve(k.device, K, V),
    )
    return w, u, A
