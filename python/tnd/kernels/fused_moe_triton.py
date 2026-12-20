"""Graph-capturable Triton fused MoE for TND DeepSeek.

This module vendors and re-fuses two open-source Apache-2.0 kernels into TND's
DeepSeek MoE path. It replaces the naive per-expert Python loop in
``DeepseekMoE._forward_naive`` with a single grouped-GEMM expert kernel plus a
pure-Triton token-alignment pass (no CUDA custom op → the whole thing is
CUDA-graph-capturable).

Vendored sources
----------------
1. ``fused_moe_kernel`` / ``invoke_fused_moe_kernel`` / ``get_default_config``:
   vLLM v0.10.1.1, Apache-2.0,
   ``vllm/model_executor/layers/fused_moe/fused_moe.py``.
   All quantization paths (fp8_w8a8 / int8 / per-channel / block-wise group_n /
   group_k / a_scale / b_scale / HAS_BIAS / b_bias) have been STRIPPED — only the
   non-quant fp16/bf16 GEMM path is kept. The tile lookup (``get_default_config``,
   ``get_fp8_config``) tries the exact device's tuned table, then a same-
   compute-capability device's table, then ``_default_rule_config``, which is
   vLLM v0.30.0's default tile rule (Apache-2.0).

   P0 of ```` re-introduces ONE
   block-scaled B path as the constexpr ``WEIGHT_FP8`` arm of the same kernel
   (weights-only, the GLM-5.2 128x128 e4m3 + fp32-scale layout): ``tl.load``
   the e4m3 tile, dequant in registers (fp32 product x the per-tile scalar
   scale, rounded once to the compute type), then the unchanged bf16
   ``tl.dot`` with the fp32 accumulator. ``WEIGHT_FP8=False`` specializes the
   arm away — the bf16 path's generated code is untouched. The drivers are
   ``fused_experts_fp8`` / ``fused_experts_slots_fp8`` beside their bf16 twins.

2. ``moe_align_block_size_stage1..4`` / ``moe_align_block_size_triton``:
   SGLang v0.4.6, Apache-2.0,
   ``python/sglang/srt/layers/moe/fused_moe_triton/fused_moe.py``.
   Vendored verbatim (pure ``tl.load`` / ``tl.store``); the pure-Triton aligner
   avoids SGLang/vLLM's CUDA ``moe_align_block_size`` op so the alignment is also
   graph-capturable.

Both upstream projects are licensed under the Apache License, Version 2.0.

Correctness invariants (from the TND design):
  - ``topk_ids`` is int32.
  - The SAME ``BLOCK_SIZE_M`` is used for both GEMMs and for ``moe_align``.
  - GEMM1 runs with ``mul_routed_weight=False`` and ``top_k=top_k``.
  - GEMM2 runs with ``mul_routed_weight=True`` and ``top_k=1``.
  - ``w1`` is ``[E, 2I, K]`` (gate|up concatenated, matching TND), ``w2`` is
    ``[E, K, I]`` — both stored as the kernel's B tensor ``[E, N, K]`` with NO
    transpose (TND ``nn.Linear.weight`` is already ``[out, in]``).

EP Phase 0 adds ``fused_experts_slots``: the same two GEMMs over PRE-EXPANDED
packet slots (``top_k=1`` both GEMMs, no final reduce) fed by the
``EpDispatcher``; padding slots carry the sentinel ``E_loc`` and are skipped by
the sentinel-tolerant aligner stages (``*_padded``).

EPIC-16 gives ``fused_experts`` and its fp8 twin the same drop arm, behind the
new ``drop_out_of_slice`` flag (default False). Under expert parallelism a rank
loads only E of the model's experts while the router keeps naming slots that
live on other ranks. Computing those anyway is ``T * top_k`` slot-GEMMs where
only about ``T * top_k / ep_size`` belong to this rank -- roughly 8x the
expert-GEMM FLOPs at ``--ep-size 8``. With ``drop_out_of_slice=True`` every id
outside ``[0, E)`` is folded onto the ``E`` sentinel, the padded aligner gives
those slots no block, and the caches are allocated zeroed so a row no kernel
writes still reduces to nothing. With ``drop_out_of_slice=False`` -- every
caller that existed before EPIC-16 -- the function runs the same statements it
ran before: the vendored aligner and ``torch.empty`` caches.

EPIC-20 adds ``max_valid_rows`` to the two slots drivers (default None). The
DeepEP low-latency masked buffer is capacity-sized: ``C = E_loc * max_recv``
slots, of which at most ``num_ranks * num_max_dispatch_tokens_per_rank *
top_k`` can ever hold a real row (each source rank sends at most its token
budget, and each token lands on at most ``top_k`` of this rank's experts). At
GLM-5.2 decode shapes (``E_loc=32``, ``max_recv=1024``) that is 32,768 slots
for at most 8,192 real rows, and the launch grid was sized from the slots:
17.0x more blocks launched than do work, at every decode batch size 32..256.
``max_valid_rows`` is that transport bound as a host int; the launcher shrinks
the M-grid to ``max_valid_rows + E_loc * (BM - 1)`` rows, which provably
covers every block the aligner can make live. No device value is read -- the
cap is a pure function of capacity knobs, so it is CUDA-graph-capturable and
the result is bit-identical (the removed blocks only ever executed the
``pid_m * BM >= num_post`` early return). Default None launches exactly
yesterday's grid.
"""
from __future__ import annotations

import functools
import glob
import json
import logging
import os
from collections.abc import Iterable
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from tnd.kernels.fp8_moe_quant import (
    FP8_MOE_BLOCK,
    assert_fp8_launch,
    check_fp8_operands,
    fp8_config_eligible,
)

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# Vendored from vLLM v0.10.1.1 (Apache-2.0):
#   vllm/model_executor/layers/fused_moe/fused_moe.py :: fused_moe_kernel
# Quant paths stripped — only the fp16/bf16 non-quant GEMM remains.
# ----------------------------------------------------------------------
@triton.jit
def fused_moe_kernel(
    # Pointers to matrices
    a_ptr,
    b_ptr,
    c_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    b_scale_ptr,
    # Matrix dimensions
    N,
    K,
    EM,
    num_valid_tokens,
    # The stride variables represent how much to increase the ptr by when
    # moving by 1 element in a particular dimension. E.g. `stride_am` is
    # how much to increase `a_ptr` by to get the element one row down
    # (A has M rows).
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_bse,
    stride_bsn,
    stride_bsk,
    a_scale_ptr,
    stride_asm,
    stride_asg,
    b_scale2_ptr,
    stride_b2e,
    stride_b2n,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    WEIGHT_FP8: tl.constexpr,
    FP8_BLOCK: tl.constexpr,
    ACT_FP8: tl.constexpr,
    WEIGHT_NVFP4: tl.constexpr,
    WEIGHT_INT4: tl.constexpr,
    INT4_GROUP: tl.constexpr,
):
    """
    Implements the fused computation for a Mixture of Experts (MOE) using
    token and expert matrices.

    Key Parameters:
    - A: The input tensor representing tokens with shape (*, K), where '*' can
        be any shape representing batches and K is the feature dimension of
        each token.
    - B: The stacked MOE weight tensor with shape (E, N, K), where E is
        the number of experts, K is the input feature dimension, and N is
        the output feature dimension.
    - C: The output cache tensor with shape (M, topk, N), where M is the
        total number of tokens post padding, topk is the number of times
        each token is repeated, and N is the output feature dimension.
    - sorted_token_ids: A tensor containing the sorted indices of tokens,
        repeated topk times and arranged by the expert index they are
        assigned to.
    - expert_ids: A tensor containing the indices of the expert for each
        block. It determines which expert matrix from B should be used for
        each block in A.
    This kernel performs the multiplication of a token by its corresponding
    expert matrix as determined by `expert_ids`. The sorting of
    `sorted_token_ids` by expert index and padding ensures divisibility by
    BLOCK_SIZE_M, which is necessary to maintain consistency in block matrix
    multiplication across different blocks processed by the same expert.
    """
    # -----------------------------------------------------------
    # Map program ids `pid` to the block of C it should compute.
    # This is done in a grouped ordering to promote L2 data reuse.
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # ----------------------------------------------------------
    # Create pointers for the first blocks of A and B.
    # We will advance this pointer as we move in the K direction
    # and accumulate
    # `a_ptrs` is a block of [BLOCK_SIZE_M, BLOCK_SIZE_K] pointers
    # `b_ptrs` is a block of [BLOCK_SIZE_K, BLOCK_SIZE_N] pointers
    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return
    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(
        tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id)
    token_mask = offs_token < num_valid_tokens

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)

    offs_bn = (pid_n * BLOCK_SIZE_N +
               tl.arange(0, BLOCK_SIZE_N).to(tl.int64)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (offs_token[:, None] // top_k * stride_am +
                      offs_k[None, :] * stride_ak)

    b_ptrs = b_ptr + off_experts * stride_be + (offs_k[:, None] * stride_bk +
                                                offs_bn[None, :] * stride_bn)
    # -----------------------------------------------------------
    # Iterate to compute a block of the C matrix.
    # We accumulate into a `[BLOCK_SIZE_M, BLOCK_SIZE_N]` block
    # of fp32 values for higher accuracy.
    # `accumulator` will be converted back to fp16 after the loop.
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        # Load the next block of A and B, generate a mask by checking the
        # K dimension.
        a = tl.load(a_ptrs,
                    mask=token_mask[:, None] &
                    (offs_k[None, :] < K - k * BLOCK_SIZE_K),
                    other=0.0)
        if WEIGHT_INT4:
            # W4A16 arm for compressed-tensors pack-quantized checkpoints:
            # B is [E, N, K/8] int32 holding eight TWO'S-COMPLEMENT nibbles
            # per word along K, low nibble first, with one scale per
            # INT4_GROUP K-elements in [E, N, K/INT4_GROUP].
            #
            # The checkpoint's own encoding is biased (`q + 8`);
            # tnd.quant.compressed_tensors.to_tnd_nibbles converted it once at
            # load, so this decode is the same two's-complement one
            # csrc/quant/w4a16_gemm.cu writes. Reading a biased stack here
            # would produce fluent, wrong tokens.
            #
            # Launch gates pin BLOCK_SIZE_K == INT4_GROUP and
            # K % INT4_GROUP == 0, so each iteration sits inside exactly one
            # scale group and the [BN] scale vector is constant across the
            # tile's K rows -- the same property the NVFP4 arm gets from
            # BLOCK_SIZE_K == 16.
            #
            # Each of the BLOCK_SIZE_K rows names its own word and shift, so
            # the decode is a plain [BK, BN] load and needs no 3-D reshape.
            # A word is fetched once per nibble it carries (8x) and those
            # repeats hit L1 -- a cheaper trade than a reshape the compiler
            # may refuse to lower.
            k_word = offs_k // 8
            k_shift = (offs_k % 8) * 4
            w_ptrs = (b_ptr + off_experts * stride_be
                      + (k * (BLOCK_SIZE_K // 8)
                         + k_word)[:, None] * stride_bk
                      + offs_bn[None, :] * stride_bn)
            raw_w = tl.load(w_ptrs).to(tl.int32)
            nib = (raw_w >> k_shift[:, None]) & 0xF
            qv = tl.where(nib >= 8, nib - 16, nib).to(tl.float32)
            s_g = tl.load(b_scale_ptr + off_experts * stride_bse
                          + offs_bn * stride_bsn
                          + k * stride_bsk).to(tl.float32)
            b = (qv * s_g[None, :]).to(compute_type)
            accumulator += tl.dot(a, b)
        elif WEIGHT_NVFP4:
            # W4A16 arm: B is the packed e2m1 payload [E, N, K/2] uint8 (two
            # nibbles per byte; lo = even k, hi = odd k) with one e4m3 scale
            # per 16 K-elements [E, N, K/16] and one fp32 scale per expert.
            # Launch gates pin BLOCK_SIZE_K == 16 and K % 16 == 0, so each
            # iteration is exactly one scale group and the [BN] scale vector
            # is constant across the tile's K rows.
            offs_kb = tl.arange(0, BLOCK_SIZE_K // 2).to(tl.int64)
            byte_ptrs = (b_ptr + off_experts * stride_be
                         + (k * (BLOCK_SIZE_K // 2)
                            + offs_kb)[:, None] * stride_bk
                         + offs_bn[None, :] * stride_bn)
            raw = tl.load(byte_ptrs).to(tl.int32)
            lo = raw & 0xF
            hi = (raw >> 4) & 0xF
            # e2m1 decode: S|EE|M — mag = 0.5*m at e==0, else (1+0.5m)*2^(e-1)
            lo_e = (lo >> 1) & 3
            lo_m = (lo & 1).to(tl.float32)
            lo_mag = tl.where(
                lo_e == 0, 0.5 * lo_m,
                (1.0 + 0.5 * lo_m) * tl.exp2((lo_e - 1).to(tl.float32)))
            lo_v = tl.where(((lo >> 3) & 1) == 1, -lo_mag, lo_mag)
            hi_e = (hi >> 1) & 3
            hi_m = (hi & 1).to(tl.float32)
            hi_mag = tl.where(
                hi_e == 0, 0.5 * hi_m,
                (1.0 + 0.5 * hi_m) * tl.exp2((hi_e - 1).to(tl.float32)))
            hi_v = tl.where(((hi >> 3) & 1) == 1, -hi_mag, hi_mag)
            # Interleave along K (axis 0): tl.interleave works on the LAST
            # axis, so transpose around it.
            b4 = tl.trans(tl.interleave(tl.trans(lo_v), tl.trans(hi_v)))
            # Per-16 e4m3 group scale as a [BN] vector, bit-sliced exactly
            # like the WEIGHT_FP8 arm (uint8 view; no fp8 pointer on sm80).
            s_raw = tl.load(b_scale_ptr + off_experts * stride_bse
                            + offs_bn * stride_bsn
                            + k * stride_bsk).to(tl.int32)
            s_sgn = (s_raw >> 7) & 1
            s_exp = (s_raw >> 3) & 0xF
            s_man = s_raw & 0x7
            s_norm = ((s_sgn << 31) | ((s_exp + 120) << 23)
                      | (s_man << 20)).to(tl.float32, bitcast=True)
            s_sub = s_man.to(tl.float32) * 0.001953125
            s_sub = tl.where(s_sgn == 1, -s_sub, s_sub)
            s16 = tl.where(s_exp == 0, s_sub, s_norm)
            b = (b4 * s16[None, :]).to(compute_type)
            accumulator += tl.dot(a, b)
        else:
            b = tl.load(b_ptrs,
                        mask=offs_k[:, None] < K - k * BLOCK_SIZE_K,
                        other=0.0)
        if ACT_FP8:
            # W8A8 arm (sm_89+ native fp8 MMA): A and B are BOTH e4m3
            # payloads — no in-register decode; tl.dot(e4m3, e4m3) hits the
            # fp8 tensor cores with an fp32 accumulator. The block-quant
            # rescale happens per K-group: launch gates require BK | 128 and
            # K % 128 == 0, so each iteration sits inside exactly one
            # activation scale group and one weight scale block, and the
            # per-iteration product a_s (per row) x b_s (per tile) is exact.
            a_s = tl.load(
                a_scale_ptr + (offs_token // top_k) * stride_asm
                + ((k * BLOCK_SIZE_K) // FP8_BLOCK) * stride_asg,
                mask=token_mask, other=0.0)
            b_s = tl.load(
                b_scale_ptr + off_experts * stride_bse
                + (pid_n * BLOCK_SIZE_N // FP8_BLOCK) * stride_bsn
                + (k * BLOCK_SIZE_K // FP8_BLOCK) * stride_bsk)
            accumulator += tl.dot(a, b) * (a_s[:, None] * b_s)
        elif WEIGHT_FP8:
            # Dequant-in-register (the sm80 path by construction — the plan's
            # kernel-route decision): one fp32 scale per [BK, BN] tile, exact
            # because BK | FP8_BLOCK and BN | FP8_BLOCK keep the tile inside
            # one 128x128 scale block (gated at launch). fp32 product rounded
            # once to the compute type — the loader's _dequant_fp8_block
            # semantics, so the MMA operand matches dequant-on-load bitwise.
            #
            # sm80 has no Triton fp8e4nv support, so the launcher passes the
            # payload as a uint8 VIEW of the e4m3 tensor and the decode is
            # integer bit-slicing (exact e4m3fn semantics: S|EEEE|MMM, bias 7,
            # subnormals at exp==0, S.1111.111 = NaN). Normal lanes map into
            # the fp32 exponent bits directly ((exp+120)<<23 | man<<20);
            # subnormal lanes are man * 2^-9 (both exact in fp32).
            b_scale = tl.load(
                b_scale_ptr + off_experts * stride_bse
                + (pid_n * BLOCK_SIZE_N // FP8_BLOCK) * stride_bsn
                + (k * BLOCK_SIZE_K // FP8_BLOCK) * stride_bsk)
            b_bits = b.to(tl.int32)
            b_sgn = (b_bits >> 7) & 1
            b_exp = (b_bits >> 3) & 0xF
            b_man = b_bits & 0x7
            b_norm = ((b_sgn << 31) | ((b_exp + 120) << 23)
                      | (b_man << 20)).to(tl.float32, bitcast=True)
            b_sub = b_man.to(tl.float32) * 0.001953125  # man * 2^-9, exact
            b_sub = tl.where(b_sgn == 1, -b_sub, b_sub)
            b_val = tl.where(b_exp == 0, b_sub, b_norm)
            b_val = tl.where((b_exp == 15) & (b_man == 7), float("nan"), b_val)
            b = (b_val * b_scale).to(compute_type)
        # We accumulate along the K dimension (the ACT_FP8, WEIGHT_NVFP4 and
        # WEIGHT_INT4 arms accumulated inside their branches; this is the
        # bf16 / W8A16 accumulate).
        if not ACT_FP8 and not WEIGHT_NVFP4 and not WEIGHT_INT4:
            accumulator += tl.dot(a, b)
        # Advance the ptrs to the next K block. (For WEIGHT_NVFP4 the b_ptrs
        # advance is dead pointer arithmetic — that arm indexes its packed
        # bytes from k directly and never dereferences b_ptrs.)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk
    if WEIGHT_NVFP4:
        # The global scale (fp32) on the epilogue, not per element in the
        # loop. Addressed per (expert, N-row) so one kernel serves both
        # conventions: TND's per-expert scalar rides stride_b2n == 0
        # (broadcast); ModelOpt's gated w13 exports one scale PER HALF
        # ([E, 2] -> expanded [E, N] host-side), which a per-expert scalar
        # could not represent without re-quantizing the e4m3 grid.
        s2 = tl.load(b_scale2_ptr + off_experts * stride_b2e
                     + offs_bn * stride_b2n)
        accumulator = accumulator * s2[None, :]
    if MUL_ROUTED_WEIGHT:
        moe_weight = tl.load(topk_weights_ptr + offs_token,
                             mask=token_mask,
                             other=0)
        accumulator = accumulator * moe_weight[:, None]
    accumulator = accumulator.to(compute_type)

    # -----------------------------------------------------------
    # Write back the block of the output
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[
        None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)


@triton.jit
def fused_moe_gemm1_silu_kernel(
    a_ptr,
    b_ptr,          # w13 [E, 2I, K] — gate rows [0, I), up rows [I, 2I)
    c_ptr,          # [EM-rows, I] — the GEMM2 input cache, written DIRECTLY
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    b_scale_ptr,
    I_dim,
    K,
    EM,
    num_valid_tokens,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_bse,
    stride_bsn,
    stride_bsk,
    a_scale_ptr,
    stride_asm,
    stride_asg,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    WEIGHT_FP8: tl.constexpr,
    FP8_BLOCK: tl.constexpr,
    ACT_FP8: tl.constexpr,
):
    """GEMM1 with the SiLU-mul fused into the epilogue.

    One program computes a [BM, BN] tile of silu(x @ w_gate) * (x @ w_up) and
    writes it straight into the GEMM2 input cache. The unfused pipeline
    materialises cache1 [rows, 2I] in HBM between GEMM1 and the activation —
    at a 32K-token prefill chunk that intermediate is written and re-read in
    full per MoE layer; this kernel never allocates it. A is also loaded once
    per output tile instead of twice (the gate and up column blocks of the
    unfused GEMM each load the same A tile).

    BIT-IDENTICAL to the unfused pipeline by construction: both accumulators
    are rounded to ``compute_type`` BEFORE the fp32 SiLU-mul — reproducing the
    unfused path's store-to-cache1/load-from-cache1 rounding — and the store
    casts f32 exactly as ``_silu_and_mul_split_kernel``'s does. Same dequant,
    same dot, same rounding sites, one fewer HBM round-trip.
    """
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(I_dim, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return
    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(
        tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id)
    token_mask = offs_token < num_valid_tokens

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)

    offs_in = (pid_n * BLOCK_SIZE_N +
               tl.arange(0, BLOCK_SIZE_N).to(tl.int64)) % I_dim
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (offs_token[:, None] // top_k * stride_am +
                      offs_k[None, :] * stride_ak)
    bg_ptrs = b_ptr + off_experts * stride_be + (
        offs_k[:, None] * stride_bk + offs_in[None, :] * stride_bn)
    bu_ptrs = b_ptr + off_experts * stride_be + (
        offs_k[:, None] * stride_bk + (offs_in[None, :] + I_dim) * stride_bn)

    acc_g = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.load(a_ptrs,
                    mask=token_mask[:, None] &
                    (offs_k[None, :] < K - k * BLOCK_SIZE_K),
                    other=0.0)
        k_mask = offs_k[:, None] < K - k * BLOCK_SIZE_K
        bg = tl.load(bg_ptrs, mask=k_mask, other=0.0)
        bu = tl.load(bu_ptrs, mask=k_mask, other=0.0)
        if ACT_FP8:
            # W8A8: native fp8 MMA for both halves, per-K-group rescale as in
            # fused_moe_kernel's ACT_FP8 arm; the up half's scale row is
            # (n + I)/128, exact under the shared I % 128 gate.
            a_s = tl.load(
                a_scale_ptr + (offs_token // top_k) * stride_asm
                + ((k * BLOCK_SIZE_K) // FP8_BLOCK) * stride_asg,
                mask=token_mask, other=0.0)
            sg8 = tl.load(
                b_scale_ptr + off_experts * stride_bse
                + ((pid_n * BLOCK_SIZE_N) // FP8_BLOCK) * stride_bsn
                + (k * BLOCK_SIZE_K // FP8_BLOCK) * stride_bsk)
            su8 = tl.load(
                b_scale_ptr + off_experts * stride_bse
                + ((pid_n * BLOCK_SIZE_N + I_dim) // FP8_BLOCK) * stride_bsn
                + (k * BLOCK_SIZE_K // FP8_BLOCK) * stride_bsk)
            acc_g += tl.dot(a, bg) * (a_s[:, None] * sg8)
            acc_u += tl.dot(a, bu) * (a_s[:, None] * su8)
        elif WEIGHT_FP8:
            # Same in-register e4m3 decode as fused_moe_kernel's WEIGHT_FP8
            # arm (bit-slice, exact), with TWO scale loads: the gate rows sit
            # in scale block (pid_n*BN)//128, the up rows in
            # (pid_n*BN + I)//128 — exact because the launcher requires
            # I % FP8_BLOCK == 0 in addition to the shared BN | 128 gate.
            sg = tl.load(
                b_scale_ptr + off_experts * stride_bse
                + ((pid_n * BLOCK_SIZE_N) // FP8_BLOCK) * stride_bsn
                + (k * BLOCK_SIZE_K // FP8_BLOCK) * stride_bsk)
            su = tl.load(
                b_scale_ptr + off_experts * stride_bse
                + ((pid_n * BLOCK_SIZE_N + I_dim) // FP8_BLOCK) * stride_bsn
                + (k * BLOCK_SIZE_K // FP8_BLOCK) * stride_bsk)
            g_bits = bg.to(tl.int32)
            g_sgn = (g_bits >> 7) & 1
            g_exp = (g_bits >> 3) & 0xF
            g_man = g_bits & 0x7
            g_norm = ((g_sgn << 31) | ((g_exp + 120) << 23)
                      | (g_man << 20)).to(tl.float32, bitcast=True)
            g_sub = g_man.to(tl.float32) * 0.001953125
            g_sub = tl.where(g_sgn == 1, -g_sub, g_sub)
            g_val = tl.where(g_exp == 0, g_sub, g_norm)
            g_val = tl.where((g_exp == 15) & (g_man == 7), float("nan"), g_val)
            bg = (g_val * sg).to(compute_type)
            u_bits = bu.to(tl.int32)
            u_sgn = (u_bits >> 7) & 1
            u_exp = (u_bits >> 3) & 0xF
            u_man = u_bits & 0x7
            u_norm = ((u_sgn << 31) | ((u_exp + 120) << 23)
                      | (u_man << 20)).to(tl.float32, bitcast=True)
            u_sub = u_man.to(tl.float32) * 0.001953125
            u_sub = tl.where(u_sgn == 1, -u_sub, u_sub)
            u_val = tl.where(u_exp == 0, u_sub, u_norm)
            u_val = tl.where((u_exp == 15) & (u_man == 7), float("nan"), u_val)
            bu = (u_val * su).to(compute_type)
        if not ACT_FP8:
            acc_g += tl.dot(a, bg)
            acc_u += tl.dot(a, bu)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        bg_ptrs += BLOCK_SIZE_K * stride_bk
        bu_ptrs += BLOCK_SIZE_K * stride_bk

    # Round to the compute dtype FIRST — the unfused pipeline's cache1
    # store/load rounding — then SiLU-mul in fp32, exactly as
    # _silu_and_mul_split_kernel computes it.
    g = acc_g.to(compute_type).to(tl.float32)
    u = acc_u.to(compute_type).to(tl.float32)
    s = g / (1.0 + tl.exp(-g))
    out = s * u

    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[
        None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < I_dim)
    # tl.store casts f32 -> compute dtype, the same final rounding site as
    # the standalone activation kernel's store.
    tl.store(c_ptrs, out, mask=c_mask)


# ----------------------------------------------------------------------
# Vendored VERBATIM from SGLang v0.4.6 (Apache-2.0):
#   python/sglang/srt/layers/moe/fused_moe_triton/fused_moe.py
# Pure-Triton block-alignment (avoids the CUDA moe_align_block_size op).
# ----------------------------------------------------------------------
@triton.jit
def moe_align_block_size_stage1(
    topk_ids_ptr,
    tokens_cnts_ptr,
    num_experts: tl.constexpr,
    numel: tl.constexpr,
    tokens_per_thread: tl.constexpr,
):
    pid = tl.program_id(0)

    start_idx = pid * tokens_per_thread

    off_c = (pid + 1) * num_experts

    for i in range(tokens_per_thread):
        if start_idx + i < numel:
            idx = tl.load(topk_ids_ptr + start_idx + i)
            token_cnt = tl.load(tokens_cnts_ptr + off_c + idx)
            tl.store(tokens_cnts_ptr + off_c + idx, token_cnt + 1)


@triton.jit
def moe_align_block_size_stage2(
    tokens_cnts_ptr,
    num_experts: tl.constexpr,
):
    pid = tl.program_id(0)

    last_cnt = 0
    for i in range(1, num_experts + 1):
        token_cnt = tl.load(tokens_cnts_ptr + i * num_experts + pid)
        last_cnt = last_cnt + token_cnt
        tl.store(tokens_cnts_ptr + i * num_experts + pid, last_cnt)


@triton.jit
def moe_align_block_size_stage3(
    total_tokens_post_pad_ptr,
    tokens_cnts_ptr,
    cumsum_ptr,
    num_experts: tl.constexpr,
    block_size: tl.constexpr,
):
    last_cumsum = 0
    off_cnt = num_experts * num_experts
    for i in range(1, num_experts + 1):
        token_cnt = tl.load(tokens_cnts_ptr + off_cnt + i - 1)
        last_cumsum = last_cumsum + tl.cdiv(token_cnt, block_size) * block_size
        tl.store(cumsum_ptr + i, last_cumsum)
    tl.store(total_tokens_post_pad_ptr, last_cumsum)


@triton.jit
def moe_align_block_size_stage4(
    topk_ids_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    tokens_cnts_ptr,
    cumsum_ptr,
    num_experts: tl.constexpr,
    block_size: tl.constexpr,
    numel: tl.constexpr,
    tokens_per_thread: tl.constexpr,
):
    pid = tl.program_id(0)
    start_idx = tl.load(cumsum_ptr + pid)
    end_idx = tl.load(cumsum_ptr + pid + 1)

    for i in range(start_idx, end_idx, block_size):
        tl.store(expert_ids_ptr + i // block_size, pid)

    start_idx = pid * tokens_per_thread
    off_t = pid * num_experts

    for i in range(start_idx, tl.minimum(start_idx + tokens_per_thread, numel)):
        expert_id = tl.load(topk_ids_ptr + i)
        token_cnt = tl.load(tokens_cnts_ptr + off_t + expert_id)
        rank_post_pad = token_cnt + tl.load(cumsum_ptr + expert_id)
        tl.store(sorted_token_ids_ptr + rank_post_pad, i)
        tl.store(tokens_cnts_ptr + off_t + expert_id, token_cnt + 1)


def moe_align_block_size_triton(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
) -> None:
    numel = topk_ids.numel()
    grid = (num_experts,)
    tokens_cnts = torch.zeros(
        (num_experts + 1, num_experts), dtype=torch.int32, device=topk_ids.device
    )
    cumsum = torch.zeros((num_experts + 1,), dtype=torch.int32, device=topk_ids.device)
    tokens_per_thread = triton.cdiv(numel, num_experts)
    stage1, stage4 = _align_stage_pair(False, _align_runtime_numel())
    stage1[grid](
        topk_ids,
        tokens_cnts,
        num_experts,
        numel,
        tokens_per_thread,
    )
    moe_align_block_size_stage2[grid](
        tokens_cnts,
        num_experts,
    )
    moe_align_block_size_stage3[(1,)](
        num_tokens_post_pad,
        tokens_cnts,
        cumsum,
        num_experts,
        block_size,
    )
    stage4[grid](
        topk_ids,
        sorted_token_ids,
        expert_ids,
        tokens_cnts,
        cumsum,
        num_experts,
        block_size,
        numel,
        tokens_per_thread,
    )


# ----------------------------------------------------------------------
# TND driver glue.
# ----------------------------------------------------------------------
def moe_align_block_size(topk_ids: torch.Tensor, block_size: int, num_experts: int):
    """Sort/pad token->expert assignments into BLOCK_SIZE_M-aligned blocks.
    Returns ``(sorted_token_ids, expert_ids, num_tokens_post_padded)``.
    Up to ``_align_fused_max_slots`` slots: ONE fused kernel or none (``_moe_align_fused``);
    above it and under ``TND_MOE_ALIGN_LEGACY=1``: the four vendored stages. Unwritten
    ``sorted_token_ids`` entries hold the sentinel ``topk_ids.numel()`` (==
    ``num_valid_tokens``), so they fail the GEMM's ``offs_token <
    num_valid_tokens`` mask and are skipped."""
    if _use_fused_aligner(topk_ids.numel(), num_experts):
        return _moe_align_fused(topk_ids, block_size, num_experts, naive_ok=True)
    num_valid_tokens = topk_ids.numel()
    max_num_tokens_padded = num_valid_tokens + num_experts * (block_size - 1)
    sorted_ids = torch.empty(
        (max_num_tokens_padded,), dtype=torch.int32, device=topk_ids.device
    )
    sorted_ids.fill_(num_valid_tokens)  # sentinel == num_valid_tokens
    max_num_m_blocks = triton.cdiv(max_num_tokens_padded, block_size)
    expert_ids = torch.empty(
        (max_num_m_blocks,), dtype=torch.int32, device=topk_ids.device
    )
    num_post = torch.empty((1,), dtype=torch.int32, device=topk_ids.device)
    moe_align_block_size_triton(
        topk_ids, num_experts, block_size, sorted_ids, expert_ids, num_post
    )
    return sorted_ids, expert_ids, num_post


# ----------------------------------------------------------------------
# EP Phase 0 (plan-ep-phase0-dispatcher T4): sentinel-tolerant aligner stages
# for PRE-EXPANDED, capacity-fixed slot arrays. Same math as the vendored
# stage1/stage4 above plus ONE guard: a slot whose expert id is the sentinel
# (== num_experts, i.e. E_loc — the EpDispatcher's padding mark) is SKIPPED, so
# a [C] packet with a device-resident real-slot count aligns without any D2H.
# ``moe_align_block_size_padded`` drives them for ``fused_experts_slots`` and,
# since EPIC-16, for the ``drop_out_of_slice`` arm of ``fused_experts`` /
# ``fused_experts_fp8``. The vendored stages stay untouched and still serve
# every call that has nothing to drop.
# ----------------------------------------------------------------------
@triton.jit
def moe_align_block_size_stage1_padded(
    topk_ids_ptr,
    tokens_cnts_ptr,
    num_experts: tl.constexpr,
    numel: tl.constexpr,
    tokens_per_thread: tl.constexpr,
):
    pid = tl.program_id(0)

    start_idx = pid * tokens_per_thread

    off_c = (pid + 1) * num_experts

    for i in range(tokens_per_thread):
        if start_idx + i < numel:
            idx = tl.load(topk_ids_ptr + start_idx + i)
            if idx < num_experts:  # skip sentinel-padded slots (== num_experts)
                token_cnt = tl.load(tokens_cnts_ptr + off_c + idx)
                tl.store(tokens_cnts_ptr + off_c + idx, token_cnt + 1)


@triton.jit
def moe_align_block_size_stage4_padded(
    topk_ids_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    tokens_cnts_ptr,
    cumsum_ptr,
    num_experts: tl.constexpr,
    block_size: tl.constexpr,
    numel: tl.constexpr,
    tokens_per_thread: tl.constexpr,
):
    pid = tl.program_id(0)
    start_idx = tl.load(cumsum_ptr + pid)
    end_idx = tl.load(cumsum_ptr + pid + 1)

    for i in range(start_idx, end_idx, block_size):
        tl.store(expert_ids_ptr + i // block_size, pid)

    start_idx = pid * tokens_per_thread
    off_t = pid * num_experts

    for i in range(start_idx, tl.minimum(start_idx + tokens_per_thread, numel)):
        expert_id = tl.load(topk_ids_ptr + i)
        if expert_id < num_experts:  # skip sentinel-padded slots (== num_experts)
            token_cnt = tl.load(tokens_cnts_ptr + off_t + expert_id)
            rank_post_pad = token_cnt + tl.load(cumsum_ptr + expert_id)
            tl.store(sorted_token_ids_ptr + rank_post_pad, i)
            tl.store(tokens_cnts_ptr + off_t + expert_id, token_cnt + 1)


def moe_align_block_size_padded(
    slot_expert_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
):
    """Sentinel-tolerant ``moe_align_block_size`` for pre-expanded EP packets.

    ``slot_expert_ids`` is the capacity-fixed [C] int32 LOCAL-expert map of a
    received packet (``recv_local_ids`` from ``ep_dispatch``); padding slots
    carry the sentinel ``num_experts`` (E_loc) and are skipped by the padded
    stage1/stage4, so the align never needs the real slot count on the host.

    Base contract otherwise: unwritten ``sorted_token_ids`` entries hold the
    sentinel ``C`` (== numel) and fail the GEMM mask, as in ``moe_align_block_size``
    (fused up to ``_align_fused_max_slots`` slots; the stages below above it and under ``TND_MOE_ALIGN_LEGACY=1``)."""
    if _use_fused_aligner(slot_expert_ids.numel(), num_experts):
        return _moe_align_fused(slot_expert_ids, block_size, num_experts, naive_ok=False)
    C = slot_expert_ids.numel()
    max_num_tokens_padded = C + num_experts * (block_size - 1)
    sorted_ids = torch.empty(
        (max_num_tokens_padded,), dtype=torch.int32, device=slot_expert_ids.device
    )
    sorted_ids.fill_(C)  # sentinel == num_valid_tokens == C
    max_num_m_blocks = triton.cdiv(max_num_tokens_padded, block_size)
    expert_ids = torch.empty(
        (max_num_m_blocks,), dtype=torch.int32, device=slot_expert_ids.device
    )
    num_post = torch.empty((1,), dtype=torch.int32, device=slot_expert_ids.device)

    numel = C
    grid = (num_experts,)
    tokens_cnts = torch.zeros(
        (num_experts + 1, num_experts), dtype=torch.int32, device=slot_expert_ids.device
    )
    cumsum = torch.zeros((num_experts + 1,), dtype=torch.int32, device=slot_expert_ids.device)
    tokens_per_thread = triton.cdiv(numel, num_experts)
    stage1, stage4 = _align_stage_pair(True, _align_runtime_numel())
    stage1[grid](
        slot_expert_ids,
        tokens_cnts,
        num_experts,
        numel,
        tokens_per_thread,
    )
    moe_align_block_size_stage2[grid](
        tokens_cnts,
        num_experts,
    )
    moe_align_block_size_stage3[(1,)](
        num_post,
        tokens_cnts,
        cumsum,
        num_experts,
        block_size,
    )
    stage4[grid](
        slot_expert_ids,
        sorted_ids,
        expert_ids,
        tokens_cnts,
        cumsum,
        num_experts,
        block_size,
        numel,
        tokens_per_thread,
    )
    return sorted_ids, expert_ids, num_post


def _sentinel_out_of_slice(topk_ids: torch.Tensor, num_experts: int):
    """Fold every expert id this rank does not own onto the drop sentinel.

    Under expert parallelism ``w1``/``w2`` hold ``num_experts`` experts, indexed
    ``0..num_experts-1``, and the router still names slots that live elsewhere.
    Two ways an id says "not here":

      * ``-1`` -- SGLang's ``StandardDispatcher`` writes it for an expert on
        another rank, and ``mask_dp_pad_moe_topk_ids`` writes it for
        dp-attention pad rows;
      * ``>= num_experts`` -- past the end of the loaded slice.

    ``moe_align_block_size_padded`` skips exactly the ids EQUAL to
    ``num_experts``. A raw ``-1`` would pass its ``idx < num_experts`` test and
    then index ``tokens_cnts[off - 1]``, an out-of-bounds write, so both cases
    are folded onto that one sentinel here.

    Returns a NEW tensor. The caller's ``topk_ids`` is live downstream (the
    SGLang wedge hands the dispatcher's own tensor straight through) and is
    never mutated. Cost is one mask plus one copy over ``[T, top_k]`` int32 --
    ``T * top_k`` elements against the ``T * top_k * 6 * I * K`` FLOPs the drop
    removes.
    """
    in_slice = (topk_ids >= 0) & (topk_ids < num_experts)
    return topk_ids.masked_fill(~in_slice, num_experts)


def _require_host_int(name: str, value) -> int:
    """Refuse anything that is not a plain non-negative Python int.

    The grid cap must be a host value. A device tensor here would be coerced
    with ``.item()`` inside the launch path -- one D2H sync per MoE layer per
    step, the exact cost class the masked layout exists to avoid (the repo
    measured per-step host syncs at ~8x on spec-decode). So a tensor is a
    TypeError, not a convenience. ``bool`` is excluded because ``True`` is a
    Python int and a flag passed by mistake would silently cap the grid at
    one row.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"{name} must be a host int (a capacity bound such as "
            "num_ranks * num_max_dispatch_tokens_per_rank * top_k), got "
            f"{type(value).__name__}; a tensor here would force a device "
            "sync inside the launch path")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def _default_rule_config(M: int, E: int) -> dict:
    """Tile config from vLLM's default rule, whose tiles grow with ``M``. It is
    the last stop of the lookup in ``get_default_config`` / ``get_fp8_config``:
    no tuned table for this device, and none for another device of the same
    compute capability.

    Provenance: vLLM tag v0.30.0, ``get_default_config``, the final ``else``
    branch ("General defaults for bf16/fp16 and fp8 per-tensor"),
    https://raw.githubusercontent.com/vllm-project/vllm/v0.30.0/vllm/model_executor/layers/fused_moe/fused_moe.py
    (Apache-2.0, Copyright contributors to the vLLM project). Dropped from the
    port: the ``VLLM_BATCH_INVARIANT`` early return, the ROCm ``num_stages``,
    the ``fp8_w8a8`` block-wise and int4/int8 ``wna16`` branches, ``SPLIT_K``
    (``fused_moe_kernel`` has no such parameter) and ``block_k = 128`` for
    ``dtype == "fp8_w8a8"`` (TND's FP8 arm is ``fp8_w8a16``).

    It replaces the old two-branch fallback (vLLM v0.10.1.1: ``M <= E`` gave
    BM16/BN32/BK64, larger ``M`` gave BM64/BN64/BK32, both at Triton's 4 warps
    and 3 stages). At ``M > 512`` this rule gives BM128/BN128/BK64, 8 warps,
    3 stages. Every tile has BK and BN in {64, 128}, so every row is
    ``fp8_config_eligible``. The rule is pure host arithmetic on ``M`` and
    ``E``: it applies to every input, so no further fallback exists, and it
    stays CUDA-graph-capturable.

    UNMEASURED on every TND GPU: the gate is expert GEMM time against vLLM at
    M = 32, 256, 4,160 and 8,192.
    """
    if M <= 32:
        block_m = 16
    elif M <= 96:
        block_m = 32
    elif M <= 512:
        block_m = 64
    else:
        block_m = 128
    block_n = 64 if M <= 64 else 128
    # Small batches are memory-bound and favour a deep K tile.
    block_k = 128 if M <= 64 else 64
    # Grouping adjacent M-blocks shares weight tiles in L2, and only helps when
    # an expert sees enough rows for several M-blocks.
    group_m = 16 if M // max(E, 1) > 128 else 1
    return {
        "BLOCK_SIZE_M": block_m,
        "BLOCK_SIZE_N": block_n,
        "BLOCK_SIZE_K": block_k,
        "GROUP_SIZE_M": group_m,
        "num_warps": 4 if M <= 128 else 8,
        "num_stages": 4 if M <= 32 else 3,
    }


_CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs")


def _device_name() -> str | None:
    """``torch.cuda.get_device_name`` with spaces → underscores (the SGLang/vLLM
    config-filename convention), or ``None`` off-GPU."""
    try:
        return torch.cuda.get_device_name(0).replace(" ", "_")
    except Exception:  # noqa: BLE001 — CPU / no device → default tile rule
        return None


# Compute capability (major, minor) of every device that has a tuned table
# under ``configs/``. These are NVIDIA's published values, not measurements.
# A new table for a new device name needs its row here, or the table is used
# only on that exact device. Keep the keys equal to the ``device_name=`` part of
# the file names in ``configs/triton_*/``.
_DEVICE_CAPABILITY: dict[str, tuple[int, int]] = {
    "NVIDIA_A100-SXM4-40GB": (8, 0),
    "NVIDIA_H100": (9, 0),
    "NVIDIA_H100_80GB_HBM3": (9, 0),
    "NVIDIA_H200": (9, 0),
}


def _device_capability() -> tuple[int, int] | None:
    """``torch.cuda.get_device_capability`` as ``(major, minor)``, or ``None``
    off-GPU."""
    try:
        major, minor = torch.cuda.get_device_capability(0)
    except Exception:  # noqa: BLE001 — CPU / no device → no same-capability table
        return None
    return int(major), int(minor)


def _same_capability_devices(device_name: str,
                             capability: tuple[int, int] | None) -> list[str]:
    """Devices other than ``device_name`` with a tuned table and the same
    compute capability, in name order so the pick is deterministic."""
    if capability is None:
        return []
    return sorted(name for name, cap in _DEVICE_CAPABILITY.items()
                  if cap == capability and name != device_name)


# Weight dtype tag of the tuned tables for the WEIGHT_FP8 arm: e4m3 expert
# weights with 128x128 block scales, bf16/fp16 activations. The W8A8 opt-in
# (TND_MOE_ACT_FP8=1) reads the same table.
FP8_CONFIG_DTYPE = "fp8_w8a16"


def _config_filename(E: int, N: int, device_name: str,
                     dtype: str | None = None) -> str:
    """Tuned-table filename for one (E, N, device, weight dtype).

    ``dtype=None`` is bf16/fp16 weights: no ``,dtype=`` segment, so every
    shipped table keeps its name (SGLang ``get_config_dtype_str`` = None).
    Any other tag appends ``,dtype=<tag>``, so an FP8 lookup can never open a
    bf16 table.
    """
    if dtype is None:
        return f"E={E},N={N},device_name={device_name}.json"
    return f"E={E},N={N},device_name={device_name},dtype={dtype}.json"


@functools.lru_cache(maxsize=32)
def _load_tuned_configs(E: int, N: int, device_name: str,
                        dtype: str | None = None) -> dict | None:
    """Load the tuned ``{int(M): config}`` table for this (E, N, device,
    weight dtype), or ``None`` if no file is present. Searches the
    Triton-version dir first, then any ``triton_*`` dir, mirroring SGLang's
    layout (``configs/triton_X_Y_Z/``). Cached so the JSON is read at most
    once per shape.
    """
    fname = _config_filename(E, N, device_name, dtype)
    ver = triton.__version__.replace(".", "_")
    candidates = [
        os.path.join(_CONFIG_DIR, f"triton_{ver}", fname),
        os.path.join(_CONFIG_DIR, fname),
    ]
    candidates += sorted(glob.glob(os.path.join(_CONFIG_DIR, "triton_*", fname)))
    for path in candidates:
        if os.path.isfile(path):
            with open(path) as f:
                raw = json.load(f)
            return {int(k): v for k, v in raw.items()}
    return None


def get_default_config(M: int, E: int, N: int, K: int, topk: int) -> dict:
    """Tile config for the fused-MoE GEMM.

    Lookup order, first hit wins:

    1. the autotuned ``configs/.../E={E},N={N},device_name={dev}.json`` table of
       this exact device (``N`` = the per-expert intermediate ``I`` =
       ``w2.shape[2]``, matching SGLang/vLLM);
    2. the table of another device with the same compute capability
       (``_DEVICE_CAPABILITY``);
    3. vLLM's default rule (``_default_rule_config``), whose tiles grow with ``M``.

    A table snaps ``M`` to the nearest tuned key by ``abs`` distance — exactly
    SGLang's ``try_get_optimal_moe_config`` rule. ``_resolve_tile_table`` logs
    the source once per (E, N, dtype). The choice is a pure function of the host
    int ``M`` (no device reads / ``.item()``), so the path stays
    CUDA-graph-capturable.
    """
    dev = _device_name()
    if dev is not None and os.environ.get("TND_DISABLE_TUNED_MOE", "0") != "1":
        tuned = _resolve_tile_table(E, N, dev, False)
        if tuned:
            key = min(tuned.keys(), key=lambda x: abs(x - M))
            return tuned[key]
    return _default_rule_config(M, E)


@functools.lru_cache(maxsize=32)
def _filtered_tuned_configs_fp8(E: int, N: int, device_name: str) -> dict | None:
    """The FP8 tuned table (``,dtype=fp8_w8a16``) restricted to fp8-eligible
    tiles (BK | 128, BN | 128, so every [BK, BN] B-tile lies inside one
    128x128 scale block), with one loud line per shape for the dropped rows —
    the 256-tile conflict of plan T0c. An FP8 table wins when one exists.
    Without one, the bf16 table's eligible rows are used, as before E1: they
    were timed on a 2-byte B operand, but no shipped FP8 table exists yet, and
    the default tile rule is slower on the shapes that have a bf16 table
    (UNMEASURED by how much). ``None`` when neither table exists or no row
    survives (the caller then tries another device of the same compute
    capability, then the default rule, whose tiles are always eligible).
    This function reads ``device_name``'s own tables only; the same-capability
    step is ``_resolve_tile_table``."""
    tuned = _load_tuned_configs(E, N, device_name, FP8_CONFIG_DTYPE)
    if not tuned:
        tuned = _load_tuned_configs(E, N, device_name)
        if tuned:
            logger.info(
                "FP8 MoE config (E=%d, N=%d): no FP8 table for %s; using the "
                "fp8-eligible rows of the bf16 table", E, N, device_name)
    if not tuned:
        return None
    keep = {m: c for m, c in tuned.items() if fp8_config_eligible(c)}
    dropped = sorted(set(tuned) - set(keep))
    if dropped:
        logger.warning(
            "FP8 MoE config filter (E=%d, N=%d): dropped tuned rows M=%s — "
            "BLOCK_SIZE_N/K does not divide 128, so the tile straddles two "
            "128x128 scale blocks; %d eligible row(s) remain",
            E, N, dropped, len(keep),
        )
    return keep or None


@functools.lru_cache(maxsize=64)
def _resolve_tile_table(E: int, N: int, device_name: str,
                        fp8: bool) -> dict | None:
    """The tuned ``{M: config}`` table for one (E, N) on this device, or
    ``None`` when ``_default_rule_config`` applies. Order, first hit wins:

    1. this exact device's table (for ``fp8``: ``_filtered_tuned_configs_fp8``,
       which already prefers an FP8 table over the bf16 one and drops
       ineligible rows);
    2. the same read for each other device of the same compute capability, in
       name order;
    3. ``None``.

    The ``lru_cache`` makes this log exactly once per (E, N, dtype), and keeps
    the per-call cost of ``get_default_config`` at one dict lookup. The
    capability read lives here, not in the callers, for the same reason: the
    callers run once per layer per step.

    A same-capability or default pick is UNMEASURED on this GPU. The gate is
    expert GEMM time against vLLM at M = 32, 256, 4,160 and 8,192.
    """
    read = _filtered_tuned_configs_fp8 if fp8 else _load_tuned_configs
    dtype = FP8_CONFIG_DTYPE if fp8 else "bf16/fp16"
    exact = read(E, N, device_name)
    if exact:
        logger.info("MoE tiles (E=%d, N=%d, %s): tuned table for %s",
                    E, N, dtype, device_name)
        return exact
    capability = _device_capability()
    for other in _same_capability_devices(device_name, capability):
        family = read(E, N, other)
        if family:
            logger.warning(
                "MoE tiles (E=%d, N=%d, %s): no tuned table for %s; using the "
                "table of %s (same compute capability %d.%d). UNMEASURED on "
                "this GPU", E, N, dtype, device_name, other, *capability)
            return family
    logger.warning(
        "MoE tiles (E=%d, N=%d, %s): no tuned table for %s or any device of "
        "the same compute capability; using vLLM v0.30.0's default tile rule "
        "(tiles grow with M). UNMEASURED on this GPU", E, N, dtype, device_name)
    return None


def get_fp8_config(M: int, E: int, N: int, K: int, topk: int) -> dict:
    """Tile config for the WEIGHT_FP8 arm: the FP8 tuned table
    (``benchmarks/tune_moe.py --weight-dtype fp8``) restricted to fp8-eligible
    tiles (the 128x128 scale-grid alignment), same lookup order and M-snapping
    rule as ``get_default_config`` (exact device, same compute capability,
    vLLM's default rule; every default-rule tile is eligible). Pure
    function of the host int ``M`` — CUDA-graph-capturable like the bf16 path.
    """
    dev = _device_name()
    if dev is not None and os.environ.get("TND_DISABLE_TUNED_MOE", "0") != "1":
        tuned = _resolve_tile_table(E, N, dev, True)
        if tuned:
            key = min(tuned.keys(), key=lambda x: abs(x - M))
            return tuned[key]
    return _default_rule_config(M, E)


class MoeTileClass(NamedTuple):
    """One tile config the lookup returns, and the ``M`` values to run so that
    every Triton variant a served step can launch with it is compiled.

    ``ms`` is ascending. It is empty when the caller passed ``ran_ms`` that
    already cover every variant of this config."""
    config: dict
    ms: tuple


def _int_arg_class(n: int) -> int:
    """Triton's specialisation class of an int launch argument. ``fused_moe_kernel``
    has no ``do_not_specialize``, so ``EM`` and ``num_valid_tokens`` each compile one
    variant per class: ``1`` folds into the kernel as a constant, a multiple of 16
    is assumed 16-divisible, and every other value is generic."""
    if n == 1:
        return 1
    return 16 if n % 16 == 0 else 0


def _moe_launch_variant(M: int, E: int, top_k: int, block_m: int) -> tuple:
    """What, beyond the tile config, picks the Triton variants that ``fused_experts``
    launches for ``M`` tokens: the aligner arm (``moe_align_block_size`` runs no
    kernel on the naive arm, the fused kernel up to ``_align_fused_max_slots``, and
    the four stages above it; each aligner arm compiles per ``block_m``), and the
    specialisation class of the two int arguments that move with ``M``
    (``num_valid_tokens = M * top_k``, and ``EM`` = that plus ``E * (block_m - 1)``)."""
    numel = M * top_k
    padded = numel + E * (block_m - 1)
    if not _use_fused_aligner(numel, E):
        arm = "stages"
    elif _naive_block_assignment_ok(numel, top_k, block_m, E, padded):
        arm = "naive"
    else:
        arm = "fused"
    return arm, _int_arg_class(numel), _int_arg_class(padded)


def moe_tile_classes(E: int, N: int, K: int, top_k: int, m_max: int, *,
                     fp8: bool = False,
                     ran_ms: Iterable[int] = ()) -> list[MoeTileClass]:
    """The distinct tile configs ``get_default_config`` (``fp8=False``) or
    ``get_fp8_config`` (``fp8=True``) returns for ``M`` in ``[1, m_max]``, in the
    order of their smallest ``M``, each with the smallest ``M`` for every launch
    variant it has (``_moe_launch_variant``). Running ``fused_experts`` once per
    listed ``M`` compiles every MoE kernel a step of up to ``m_max`` tokens can
    launch, so no served step compiles one.

    ``ran_ms`` are token counts a load-time step already ran through the same
    entry (the decode graph buckets). A variant one of them reaches is left out,
    so ``ms`` holds only what is still to run. A config whose every variant ran
    stays in the list with an empty ``ms``. A value below 1 is ignored.

    It reads the lookup itself for each ``M``, so a tuned table, a same-capability
    table and the default rule are all covered whatever their ``M`` keys are. The
    work is one lookup per ``M`` on the host: no device read, no kernel."""
    lookup = get_fp8_config if fp8 else get_default_config
    configs: dict = {}
    first_ms: dict = {}
    for M in range(1, int(m_max) + 1):
        cfg = lookup(M, E, N, K, top_k)
        ckey = tuple(sorted(cfg.items()))
        configs.setdefault(ckey, dict(cfg))
        first_ms.setdefault(ckey, {}).setdefault(
            _moe_launch_variant(M, E, top_k, cfg["BLOCK_SIZE_M"]), M)
    ran = set()
    for M in ran_ms:
        if int(M) >= 1:
            cfg = lookup(int(M), E, N, K, top_k)
            ran.add((tuple(sorted(cfg.items())),
                     _moe_launch_variant(int(M), E, top_k, cfg["BLOCK_SIZE_M"])))
    return [
        MoeTileClass(configs[ckey], tuple(sorted(
            m for variant, m in variants.items() if (ckey, variant) not in ran)))
        for ckey, variants in first_ms.items()
    ]


def invoke_fused_moe_kernel(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    topk_weights: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    num_valid_tokens: int,
    mul_routed_weight: bool,
    top_k: int,
    config: dict,
    compute_type,
    b_scale: torch.Tensor | None = None,
    a_scale: torch.Tensor | None = None,
    b_scale2: torch.Tensor | None = None,
    max_num_post: int | None = None,
    int4_group: int | None = None,
) -> None:
    """Launch ``fused_moe_kernel`` for one grouped-GEMM expert pass.

    Adapted from vLLM v0.10.1.1 ``invoke_fused_moe_kernel`` (Apache-2.0), final
    non-quant ``else`` branch only.

    ``A`` is 2D ``[num_valid_rows, K]``; ``C`` is a 2D ``[EM-rows, N]`` view.
    ``num_valid_tokens`` is ``topk_ids.numel() == T * top_k`` (the sentinel
    value stored in ``sorted_token_ids`` padding slots).

    ``b_scale=None`` (the default) keeps the bf16/fp16 path byte-identical.
    Passing the fp32 ``[E, N/128, K/128]`` block-scale grid of an e4m3 ``B``
    selects the ``WEIGHT_FP8`` arm, gated loudly by ``assert_fp8_launch``.
    Additionally passing ``a_scale`` (with an e4m3 ``A`` payload) selects the
    ``ACT_FP8`` (W8A8) arm — native fp8 MMA, sm_89+, gated by
    ``assert_act_fp8_launch``.

    ``max_num_post`` (default None) is a host-int upper bound on the device
    value in ``num_tokens_post_padded``, promised by the CALLER's transport
    (EPIC-20). When given, the M-grid is sized from
    ``min(sorted_token_ids.shape[0], max_num_post)`` instead of the full
    ``sorted_token_ids`` length. Every block this removes satisfied
    ``pid_m * BLOCK_SIZE_M >= num_tokens_post_padded`` and exited without a
    load of ``sorted_token_ids``, so the output is bit-identical; the kernel's
    own ``EM`` argument is capped consistently so its ``num_pid_m`` matches
    the launch. A bound below the true ``num_tokens_post_padded`` is a silent
    wrong answer (live tiles never launched) — set ``TND_MOE_CHECK_GRID_CAP=1``
    to verify the promise with a D2H sync (debug only, breaks graph capture).
    ``None`` sizes the grid exactly as before EPIC-20.
    """
    use_int4 = int4_group is not None
    use_nvfp4 = b_scale2 is not None and not use_int4
    use_fp8 = b_scale is not None and not use_nvfp4 and not use_int4
    use_act_fp8 = a_scale is not None
    if use_int4:
        assert_int4_launch(config, B, b_scale, int4_group)
    if use_fp8:
        assert_fp8_launch(config, B, b_scale)
    if use_act_fp8:
        assert_act_fp8_launch(A, a_scale, b_scale)
    if use_nvfp4:
        assert_nvfp4_launch(config, B, b_scale, b_scale2)
    # NVFP4 packs two K-elements per byte: the logical K is twice the stored
    # byte dim, and the kernel indexes packed bytes from k directly.
    # NVFP4 packs two K-elements per byte and pack-quantized int4 packs
    # eight per int32 word: in both cases the logical K is larger than the
    # stored dim and the kernel indexes the payload from k directly.
    if use_nvfp4:
        K_logical = B.shape[2] * 2
    elif use_int4:
        K_logical = B.shape[2] * 8
    else:
        K_logical = B.shape[2]
    EM = sorted_token_ids.shape[0]
    if max_num_post is not None:
        _require_host_int("max_num_post", max_num_post)
        if os.environ.get("TND_MOE_CHECK_GRID_CAP", "0") == "1":
            # Debug-only verification of the caller's promise. int() on a
            # device scalar is a D2H sync and breaks graph capture — that is
            # why it lives behind an env flag and not on the hot path.
            actual = int(num_tokens_post_padded.reshape(-1)[0])
            if actual > max_num_post:
                raise AssertionError(
                    f"max_num_post={max_num_post} is below the aligner's "
                    f"num_tokens_post_padded={actual}; live tiles would not "
                    "be launched. The caller's transport bound is wrong.")
        # Floor at one M-block: cuLaunchKernel rejects a zero-block grid, and
        # one always-exiting block costs a scalar load. Never exceeds the
        # uncapped EM — sorted_token_ids is at least BLOCK_SIZE_M long for
        # any non-empty input (numel + E*(BM-1) >= BM).
        EM = max(min(EM, max_num_post), config["BLOCK_SIZE_M"])
    grid = (
        triton.cdiv(EM, config["BLOCK_SIZE_M"])
        * triton.cdiv(B.shape[1], config["BLOCK_SIZE_N"]),
    )
    fused_moe_kernel[grid](
        A,
        # sm80 Triton cannot compile an fp8e4nv pointer — the W8A16 arm takes
        # the payload as its uint8 view (same shape/strides, 1-byte elements)
        # and bit-slices the e4m3fn decode in registers. The ACT_FP8 arm runs
        # sm_89+ only, where the native fp8e4nv pointer is what tl.dot wants.
        # The NVFP4 payload is already uint8.
        # The int4 payload is int32 and needs no view; tl.dot never sees it
        # raw, only the decoded fp32 product.
        B if (use_act_fp8 or use_nvfp4 or use_int4)
        else (B.view(torch.uint8) if use_fp8 else B),
        C,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        # The NVFP4 group-scale grid is e4m3 — passed as its uint8 view for
        # the same sm80-pointer reason as the W8A16 payload.
        b_scale.view(torch.uint8) if use_nvfp4 else b_scale,
        B.shape[1],          # N
        K_logical,           # K (logical elements, not stored bytes)
        EM,
        num_valid_tokens,
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(2),   # stride_bk = K-dim stride of B[E, N, K]
        B.stride(1),   # stride_bn = N-dim stride of B[E, N, K]
        C.stride(0),
        C.stride(1),
        b_scale.stride(0) if (use_fp8 or use_nvfp4 or use_int4) else 0,
        b_scale.stride(1) if (use_fp8 or use_nvfp4 or use_int4) else 0,
        b_scale.stride(2) if (use_fp8 or use_nvfp4 or use_int4) else 0,
        a_scale,
        a_scale.stride(0) if use_act_fp8 else 0,
        a_scale.stride(1) if use_act_fp8 else 0,
        b_scale2,
        b_scale2.stride(0) if use_nvfp4 else 0,
        # dim-1 [E]: per-expert broadcast (stride 0); dim-2 [E, N]: per-row.
        (b_scale2.stride(1) if b_scale2.dim() == 2 else 0) if use_nvfp4 else 0,
        BLOCK_SIZE_M=config["BLOCK_SIZE_M"],
        BLOCK_SIZE_N=config["BLOCK_SIZE_N"],
        BLOCK_SIZE_K=config["BLOCK_SIZE_K"],
        GROUP_SIZE_M=config["GROUP_SIZE_M"],
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        top_k=top_k,
        compute_type=compute_type,
        WEIGHT_FP8=use_fp8,
        FP8_BLOCK=128,
        ACT_FP8=use_act_fp8,
        WEIGHT_NVFP4=use_nvfp4,
        WEIGHT_INT4=use_int4,
        INT4_GROUP=int4_group if use_int4 else 0,
        num_warps=config.get("num_warps", 4),
        num_stages=config.get("num_stages", 3),
    )


@triton.jit
def _quant_act_e4m3_group_kernel(
    x_ptr,        # [M, K] fp16/bf16 in, row-major contiguous
    q_ptr,        # [M, K] e4m3 out
    s_ptr,        # [M, K/GROUP] fp32 out
    K,
    n_groups,
    GROUP: tl.constexpr,
):
    """Per-(row, 128-group) e4m3 quantization of an activation tensor.

    Same convention as the weight side (`quantize_expert_tensor`):
    ``s = amax / 448`` (an all-zero group stores ``s = 1`` and zeros),
    ``q = cast_e4m3(clamp(x / s, ±448))``. One program per (row, group).
    """
    row = tl.program_id(0)
    grp = tl.program_id(1)
    offs = tl.arange(0, GROUP)
    base = row * K + grp * GROUP
    x = tl.load(x_ptr + base + offs).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=0)
    s = tl.where(amax > 0, amax / 448.0, 1.0)
    q = tl.minimum(tl.maximum(x / s, -448.0), 448.0)
    tl.store(q_ptr + base + offs, q)   # implicit cast to e4m3 (satfinite)
    tl.store(s_ptr + row * n_groups + grp, s)


def quant_act_e4m3_group128(x: torch.Tensor):
    """[M, K] fp16/bf16 -> ([M, K] e4m3 payload, [M, K/128] fp32 scales).

    Host gate mirrors the launch contract: contiguous 2-D input with
    K % 128 == 0 (the ACT_FP8 K-group). Loud abort otherwise — the caller
    decides fallback policy, this function does not guess.
    """
    if x.dim() != 2 or not x.is_contiguous():
        raise RuntimeError(
            f"quant_act_e4m3_group128: need a contiguous 2-D activation, got "
            f"{x.dim()}-D contiguous={x.is_contiguous()}."
        )
    M, K = x.shape
    if K % FP8_MOE_BLOCK:
        raise RuntimeError(
            f"quant_act_e4m3_group128: K={K} is not a multiple of "
            f"{FP8_MOE_BLOCK}; the caller must use the W8A16 path."
        )
    n_groups = K // FP8_MOE_BLOCK
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    s = torch.empty((M, n_groups), dtype=torch.float32, device=x.device)
    _quant_act_e4m3_group_kernel[(M, n_groups)](
        x, q, s, K, n_groups, GROUP=FP8_MOE_BLOCK,
    )
    return q, s


def assert_act_fp8_launch(
    A: torch.Tensor, a_scale: torch.Tensor, b_scale: torch.Tensor | None,
) -> None:
    """Loud host-side gate for the ACT_FP8 (W8A8) arm, before device work."""
    if b_scale is None:
        raise RuntimeError(
            "ACT_FP8: activation scales given without weight scales — W8A8 "
            "requires the fp8-resident weight bundle (there is no "
            "fp8-activation × bf16-weight arm)."
        )
    if A.dtype != torch.float8_e4m3fn:
        raise RuntimeError(
            f"ACT_FP8: A must be the e4m3 payload, got {A.dtype}."
        )
    if a_scale.dtype != torch.float32 or a_scale.dim() != 2:
        raise RuntimeError(
            f"ACT_FP8: a_scale must be fp32 [M, K/128], got {a_scale.dtype} "
            f"{a_scale.dim()}-D."
        )
    M, K = A.shape
    if K % FP8_MOE_BLOCK:
        raise RuntimeError(
            f"ACT_FP8: K={K} is not a multiple of {FP8_MOE_BLOCK}."
        )
    if tuple(a_scale.shape) != (M, K // FP8_MOE_BLOCK):
        raise RuntimeError(
            f"ACT_FP8: a_scale shape {tuple(a_scale.shape)} does not match "
            f"[M={M}, K/128={K // FP8_MOE_BLOCK}]."
        )
    if not _act_fp8_device_ok():
        raise RuntimeError(
            "ACT_FP8: native fp8 MMA requires sm_89+ (Ada/Hopper); this "
            "device does not qualify. Caller must route W8A16 instead."
        )


def assert_int4_launch(
    config: dict, B: torch.Tensor, scale: torch.Tensor, group_size: int,
) -> None:
    """Loud host-side gate for the WEIGHT_INT4 arm.

    The bundle is a compressed-tensors ``pack-quantized`` stack already
    transcoded to TND nibble order by the loader: ``[E, N, K/8]`` int32, eight
    two's-complement values per word along K, and one scale per
    ``group_size`` K-elements. ``BLOCK_SIZE_K == group_size`` is required so
    every K-iteration is exactly one scale group -- otherwise the [BN] scale
    vector is not constant across the tile and the decode is silently wrong
    rather than loudly broken.
    """
    if group_size % 8:
        raise RuntimeError(
            f"WEIGHT_INT4: group_size {group_size} is not a multiple of the "
            "8-value int32 word, so a scale boundary falls inside a packed "
            "word."
        )
    if config.get("BLOCK_SIZE_K") != group_size:
        raise RuntimeError(
            f"WEIGHT_INT4: BLOCK_SIZE_K must equal group_size "
            f"({group_size}), got {config.get('BLOCK_SIZE_K')}. Remedy: the "
            "w4a16 driver forces it; do not hand this arm a tuned bf16 tile."
        )
    if B.dtype != torch.int32 or B.dim() != 3:
        raise RuntimeError(
            f"WEIGHT_INT4: B must be the packed [E, N, K/8] int32 payload, "
            f"got {B.dtype} {B.dim()}-D."
        )
    e, n, kw = B.shape
    k_logical = kw * 8
    if k_logical % group_size:
        raise RuntimeError(
            f"WEIGHT_INT4: logical K {k_logical} is not a multiple of "
            f"group_size {group_size}; the last group would be ragged."
        )
    want = (e, n, k_logical // group_size)
    if tuple(scale.shape) != want:
        raise RuntimeError(
            f"WEIGHT_INT4: scale must be [E={e}, N={n}, "
            f"K/{group_size}={want[2]}], got {tuple(scale.shape)}."
        )
    if scale.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise RuntimeError(
            f"WEIGHT_INT4: scale must be a float dtype, got {scale.dtype}."
        )


def assert_nvfp4_launch(
    config: dict, B: torch.Tensor, s16: torch.Tensor, s2: torch.Tensor,
) -> None:
    """Loud host-side gate for the WEIGHT_NVFP4 (W4A16) arm.

    The packed bundle is TND's NVFP4 storage: e2m1 nibbles two-per-byte
    (lo = even k, hi = odd k), one e4m3 scale per 16 K-elements, one fp32
    scale per expert. ``BLOCK_SIZE_K == 16`` is required so every K-iteration
    is exactly one scale group.
    """
    if config.get("BLOCK_SIZE_K") != 16:
        raise RuntimeError(
            f"WEIGHT_NVFP4: BLOCK_SIZE_K must be 16 (one e2m1 scale group "
            f"per iteration), got {config.get('BLOCK_SIZE_K')}. Remedy: the "
            "nvfp4 driver forces it; do not hand this arm a tuned bf16 tile."
        )
    if B.dtype != torch.uint8 or B.dim() != 3:
        raise RuntimeError(
            f"WEIGHT_NVFP4: B must be the packed [E, N, K/2] uint8 payload, "
            f"got {B.dtype} {B.dim()}-D."
        )
    e, n, kb = B.shape
    if kb % 8:
        raise RuntimeError(
            f"WEIGHT_NVFP4: packed byte dim {kb} not a multiple of 8 "
            "(logical K must be a multiple of 16)."
        )
    if s16.dtype != torch.float8_e4m3fn or tuple(s16.shape) != (e, n, kb // 8):
        raise RuntimeError(
            f"WEIGHT_NVFP4: s16 must be e4m3 [E={e}, N={n}, K/16={kb // 8}], "
            f"got {s16.dtype} {tuple(s16.shape)}."
        )
    if s2.dtype != torch.float32 or tuple(s2.shape) not in ((e,), (e, n)):
        raise RuntimeError(
            f"WEIGHT_NVFP4: s2 must be fp32 [E={e}] (per-expert) or "
            f"[E={e}, N={n}] (per-row, the expanded ModelOpt per-half "
            f"convention), got {s2.dtype} {tuple(s2.shape)}."
        )


# The eight non-negative e2m1 magnitudes, code 0b000..0b111.
_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# Nearest-value decision boundaries (midpoints) for snapping.
_E2M1_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def quantize_expert_tensor_nvfp4(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """[N, K] or [E, N, K] bf16/fp16/fp32 -> TND's NVFP4 bundle.

    Per expert matrix: ``s2 = amax / (6 * 448)`` (the ModelOpt two-level
    convention: nibble magnitudes reach 6, e4m3 group scales reach 448).
    Per 16-element K-group: ``s16 = cast_e4m3(group_amax / (6 * s2))`` (an
    all-zero group stores 1). Payload: ``q = snap_e2m1(w / (s16 * s2))``
    packed two nibbles per byte, lo = even k, hi = odd k.

    Returns ``(packed uint8 [..., K/2], s16 e4m3 [..., K/16], s2 fp32 [E])``
    (2-D input gets ``s2`` as a 1-element tensor). Loud abort on unaligned K.
    """
    if weight.dim() == 2:
        p, s, g = quantize_expert_tensor_nvfp4(weight[None])
        return p[0], s[0], g
    if weight.dim() != 3:
        raise RuntimeError(
            f"quantize_expert_tensor_nvfp4: expected [N, K] or [E, N, K], "
            f"got {weight.dim()}-D."
        )
    E, N, K = weight.shape
    if K % 16:
        raise RuntimeError(
            f"quantize_expert_tensor_nvfp4: K={K} is not a multiple of 16 "
            "(the e2m1 scale-group size)."
        )
    w = weight.float()
    amax = w.abs().amax(dim=(1, 2))                              # [E]
    s2 = torch.where(amax > 0, amax / (6.0 * 448.0),
                     torch.ones_like(amax))                      # [E] fp32
    groups = w.view(E, N, K // 16, 16)
    gmax = groups.abs().amax(dim=3)                              # [E, N, K/16]
    s16f = torch.where(gmax > 0, gmax / (6.0 * s2[:, None, None]),
                       torch.ones_like(gmax))
    s16 = s16f.clamp(max=448.0).to(torch.float8_e4m3fn)
    s_eff = s16.float() * s2[:, None, None]                      # [E, N, K/16]
    q = groups / s_eff[..., None]                                # ±6 nominal
    # Snap |q| to the e2m1 grid by midpoint boundaries; keep the sign bit.
    bounds = torch.tensor(_E2M1_MIDPOINTS, device=w.device)
    code = torch.bucketize(q.abs().contiguous(), bounds).to(torch.uint8)
    code = code | ((q < 0).to(torch.uint8) << 3)
    flat = code.view(E, N, K)
    packed = (flat[..., 0::2] | (flat[..., 1::2] << 4)).contiguous()
    return packed, s16.contiguous(), s2.contiguous()


def dequant_nvfp4_reference(
    packed: torch.Tensor, s16: torch.Tensor, s2: torch.Tensor,
) -> torch.Tensor:
    """The pure-torch oracle for the WEIGHT_NVFP4 arm (tests only; never the
    serve path). Accepts the 3-D bundle; returns fp32 [E, N, K]."""
    E, N, Kb = packed.shape
    lo = packed & 0xF
    hi = packed >> 4
    codes = torch.stack((lo, hi), dim=-1).view(E, N, Kb * 2).long()
    values = torch.tensor(_E2M1_VALUES, device=packed.device)
    mag = values[codes & 0x7]
    val = torch.where((codes >> 3) == 1, -mag, mag)
    s_eff = s16.float() * s2[:, None, None]
    return val * s_eff.repeat_interleave(16, dim=2)


def map_modelopt_nvfp4_bundle(
    weight: torch.Tensor,          # [E, N, K/2] uint8 (packed e2m1)
    weight_scale: torch.Tensor,    # [E, N, K/16] e4m3
    weight_scale_2: torch.Tensor,  # [E] or [E, 2] fp32
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """SGLang/ModelOpt NVFP4 expert tensors -> TND's NVFP4 bundle.

    Verified against SGLang v0.5.17 ``ModelOptNvFp4FusedMoEMethod``: the
    payload (uint8, two e2m1 nibbles per byte, LOW nibble first) and the
    per-16 e4m3 grid are BYTE-IDENTICAL to TND's storage, and the dequant
    convention is multiplicative (``alpha = input_scale_2 * weight_scale_2``)
    — so the mapping is an identity for payload and grid, plus a shape
    normalization for the global scale:

      * ``[E]``    — per-expert (w2, ungated): passed through.
      * ``[E, 2]`` — gated w13 exports one fp32 scale PER HALF (gate rows
        get column 0, up rows column 1). Expanded to the per-row ``[E, N]``
        form the kernel addresses via ``stride_b2n`` — folding it into the
        e4m3 grid instead would be a re-quantization, which this adapter
        exists to avoid.

    ``input_scale`` tensors are deliberately NOT consumed: TND's arm is
    W4A16 (activations stay in the model dtype), so the activation-side
    scale of stock's W4A8 path has no counterpart here.
    """
    if weight.dtype != torch.uint8 or weight.dim() != 3:
        raise RuntimeError(
            f"map_modelopt_nvfp4_bundle: weight must be packed uint8 "
            f"[E, N, K/2], got {weight.dtype} {weight.dim()}-D."
        )
    e, n, kb = weight.shape
    if weight_scale.dtype != torch.float8_e4m3fn or kb % 8 or \
            tuple(weight_scale.shape) != (e, n, kb // 8):
        raise RuntimeError(
            f"map_modelopt_nvfp4_bundle: weight_scale must be e4m3 "
            f"[E={e}, N={n}, K/16={kb // 8 if kb % 8 == 0 else '?'}], got "
            f"{weight_scale.dtype} {tuple(weight_scale.shape)}."
        )
    if weight_scale_2.dtype != torch.float32:
        raise RuntimeError(
            f"map_modelopt_nvfp4_bundle: weight_scale_2 must be fp32, got "
            f"{weight_scale_2.dtype}."
        )
    if tuple(weight_scale_2.shape) == (e,):
        s2 = weight_scale_2.contiguous()
    elif tuple(weight_scale_2.shape) == (e, 2):
        if n % 2:
            raise RuntimeError(
                f"map_modelopt_nvfp4_bundle: per-half scale_2 with odd "
                f"N={n} — a gated w13 must split evenly as gate|up."
            )
        s2 = weight_scale_2.repeat_interleave(n // 2, dim=1).contiguous()
    else:
        raise RuntimeError(
            f"map_modelopt_nvfp4_bundle: weight_scale_2 shape "
            f"{tuple(weight_scale_2.shape)} is neither [E] nor [E, 2]."
        )
    return weight.contiguous(), weight_scale.contiguous(), s2


def fused_experts_nvfp4(
    hidden_states: torch.Tensor,   # [T, K] bf16/fp16
    w1_packed: torch.Tensor,       # [E, 2I, K/2] uint8 (gate|up)
    w1_s16: torch.Tensor,          # [E, 2I, K/16] e4m3
    w1_s2: torch.Tensor,           # [E] fp32
    w2_packed: torch.Tensor,       # [E, K, I/2] uint8 (down)
    w2_s16: torch.Tensor,          # [E, K, I/16] e4m3
    w2_s2: torch.Tensor,           # [E] fp32
    topk_weights: torch.Tensor,    # [T, top_k]
    topk_ids: torch.Tensor,        # [T, top_k] int32
) -> torch.Tensor:                 # [T, K]
    """W4A16 twin of ``fused_experts`` (Phase 5 groundwork).

    Same pipeline with the B operands carried as packed e2m1 + two-level
    scales, decoded in-register by the ``WEIGHT_NVFP4`` arm: the expert
    weight stream is 4.5 bits/element (payload + scales) against W8A16's
    ~8.25 — the decode-ceiling lever for NVFP4 checkpoints. Uses the unfused
    GEMM1 -> SiLU -> GEMM2 pipeline (the fused epilogue follows once this arm
    has a hardware parity reading). Pure Triton + torch ops →
    CUDA-graph-capturable.
    """
    T, K = hidden_states.shape
    E, two_I, _ = w1_packed.shape
    I = two_I // 2
    top_k = topk_ids.shape[1]

    compute_type = tl.float16 if hidden_states.dtype == torch.float16 else tl.bfloat16

    config = dict(get_default_config(T, E, I, K, top_k))
    config["BLOCK_SIZE_K"] = 16   # one e2m1 scale group per K-iteration
    BM = config["BLOCK_SIZE_M"]

    sorted_ids, expert_ids, num_post = moe_align_block_size(topk_ids, BM, E)
    num_valid_tokens = topk_ids.numel()

    cache1 = torch.empty(
        (T, top_k, two_I), dtype=hidden_states.dtype, device=hidden_states.device
    )
    cache2 = torch.empty(
        (T * top_k, I), dtype=hidden_states.dtype, device=hidden_states.device
    )
    cache3 = torch.empty(
        (T, top_k, K), dtype=hidden_states.dtype, device=hidden_states.device
    )

    invoke_fused_moe_kernel(
        hidden_states, w1_packed, cache1.view(T * top_k, two_I),
        topk_weights, sorted_ids, expert_ids, num_post, num_valid_tokens,
        mul_routed_weight=False, top_k=top_k, config=config,
        compute_type=compute_type, b_scale=w1_s16, b_scale2=w1_s2,
    )

    from tnd.kernels.triton_kernels import silu_and_mul_into
    silu_and_mul_into(cache2, cache1.view(-1, two_I), I)

    invoke_fused_moe_kernel(
        cache2, w2_packed, cache3.view(T * top_k, K),
        topk_weights, sorted_ids, expert_ids, num_post, num_valid_tokens,
        mul_routed_weight=True, top_k=1, config=config,
        compute_type=compute_type, b_scale=w2_s16, b_scale2=w2_s2,
    )

    out = torch.empty((T, K), dtype=hidden_states.dtype, device=hidden_states.device)
    torch.sum(cache3, dim=1, out=out)
    return out


def fused_experts_w4a16(
    hidden_states: torch.Tensor,   # [T, K] bf16/fp16
    w1_packed: torch.Tensor,       # [E, 2I, K/8] int32 (gate|up)
    w1_scale: torch.Tensor,        # [E, 2I, K/G]
    w2_packed: torch.Tensor,       # [E, K, I/8] int32 (down)
    w2_scale: torch.Tensor,        # [E, K, I/G]
    topk_weights: torch.Tensor,    # [T, top_k]
    topk_ids: torch.Tensor,        # [T, top_k] int32
    group_size: int = 32,
) -> torch.Tensor:                 # [T, K]
    """W4A16 twin of ``fused_experts`` for pack-quantized checkpoints.

    Same pipeline as ``fused_experts``/``fused_experts_nvfp4`` with the B
    operands carried as packed signed int4 plus one scale per ``group_size``
    K-elements, decoded in-register by the ``WEIGHT_INT4`` arm. The expert
    weight stream is 4.5 bits/element at group 32 (4 payload + 16/32 scale)
    against bf16's 16.

    This is not an optimization. Kimi-K2.7-Code's routed experts are 1.0147 T
    parameters: 472 GiB packed and 1.89 TiB dequantized, against 1.13 TiB on
    8xH200 and 1.44 TiB on 8xB200. Decoding in-register is the only way the
    model is resident at all.

    ``BLOCK_SIZE_K`` is forced to ``group_size`` so each K-iteration is
    exactly one scale group; ``assert_int4_launch`` refuses anything else.
    Pure Triton + torch ops -> CUDA-graph-capturable.
    """
    T, K = hidden_states.shape
    E, two_I, _ = w1_packed.shape
    I = two_I // 2
    top_k = topk_ids.shape[1]

    compute_type = tl.float16 if hidden_states.dtype == torch.float16 else tl.bfloat16

    config = dict(get_default_config(T, E, I, K, top_k))
    config["BLOCK_SIZE_K"] = group_size   # one int4 scale group per iteration
    BM = config["BLOCK_SIZE_M"]

    sorted_ids, expert_ids, num_post = moe_align_block_size(topk_ids, BM, E)
    num_valid_tokens = topk_ids.numel()

    cache1 = torch.empty(
        (T, top_k, two_I), dtype=hidden_states.dtype, device=hidden_states.device
    )
    cache2 = torch.empty(
        (T * top_k, I), dtype=hidden_states.dtype, device=hidden_states.device
    )
    cache3 = torch.empty(
        (T, top_k, K), dtype=hidden_states.dtype, device=hidden_states.device
    )

    invoke_fused_moe_kernel(
        hidden_states, w1_packed, cache1.view(T * top_k, two_I),
        topk_weights, sorted_ids, expert_ids, num_post, num_valid_tokens,
        mul_routed_weight=False, top_k=top_k, config=config,
        compute_type=compute_type, b_scale=w1_scale, int4_group=group_size,
    )

    from tnd.kernels.triton_kernels import silu_and_mul_into
    silu_and_mul_into(cache2, cache1.view(-1, two_I), I)

    invoke_fused_moe_kernel(
        cache2, w2_packed, cache3.view(T * top_k, K),
        topk_weights, sorted_ids, expert_ids, num_post, num_valid_tokens,
        mul_routed_weight=True, top_k=1, config=config,
        compute_type=compute_type, b_scale=w2_scale, int4_group=group_size,
    )

    out = torch.empty((T, K), dtype=hidden_states.dtype, device=hidden_states.device)
    torch.sum(cache3, dim=1, out=out)
    return out


def act_fp8_enabled() -> bool:
    """W8A8 opt-in (`TND_MOE_ACT_FP8=1`). Default OFF.

    Unlike the GEMM1+SiLU fusion this CHANGES NUMERICS — activations are
    quantized to e4m3 per 128-group, which is what stock SGLang/vLLM
    block-FP8 MoE does (W8A8), where TND's default is W8A16. The default may
    flip only after the accuracy eval and the sibling-parity read, per the
    campaign plan's measurement-first rule.
    """
    return os.environ.get("TND_MOE_ACT_FP8", "0") == "1"


@functools.lru_cache(maxsize=1)
def _act_fp8_device_ok() -> bool:
    """Native fp8 MMA needs sm_89+ (Ada/Hopper). Cached once per process."""
    try:
        if not torch.cuda.is_available():
            return False
        major, minor = torch.cuda.get_device_capability()
        return (major, minor) >= (8, 9)
    except Exception:
        return False


@functools.lru_cache(maxsize=None)
def _warn_act_fp8_unavailable(reason: str) -> None:
    logger.warning(
        "TND_MOE_ACT_FP8=1 but the W8A8 arm is unavailable: %s. "
        "Running W8A16 (weight-only FP8) instead.", reason)


@functools.lru_cache(maxsize=None)
def _warn_fp8_fused_gemm1_shape(inter: int) -> None:
    """Once per shape, not per layer per step."""
    logger.warning(
        "fused GEMM1+SiLU disabled for this shape: I=%d is not a multiple "
        "of %d (fp8 up-half scale row would straddle blocks); using the "
        "unfused pipeline.", inter, FP8_MOE_BLOCK,
    )


def gemm1_silu_fused_enabled() -> bool:
    """Whether GEMM1 runs with the SiLU-mul fused into its epilogue.

    Default ON — the fused kernel is bit-identical to the unfused pipeline
    (same dequant, same dot, same rounding sites) and strictly removes one
    HBM round-trip of the [rows, 2I] intermediate plus a kernel launch.
    ``TND_MOE_FUSED_GEMM1=0`` restores the unfused pipeline for an A/B.
    """
    return os.environ.get("TND_MOE_FUSED_GEMM1", "1") == "1"


@functools.lru_cache(maxsize=8)
def _smem_per_block(device_index: int) -> int:
    """Largest dynamic shared memory one program may ask for on this GPU
    (``shared_memory_per_block_optin``: 232,448 B on H100/H200), or 0 off-GPU."""
    try:
        return int(torch.cuda.get_device_properties(device_index).shared_memory_per_block_optin)
    except Exception:  # noqa: BLE001 -- CPU / no device: no bound to apply
        return 0


def fit_gemm1_silu_config(config: dict, a_bytes: int, b_bytes: int, limit: int) -> dict:
    """``config`` with ``BLOCK_SIZE_N`` halved until the fused GEMM1+SiLU kernel's
    pipelined tiles fit ``limit`` bytes of shared memory.

    A tuned table (vLLM/SGLang ``E=..,N=..`` files) is tuned for a kernel that
    loads ONE weight tile per stage. ``fused_moe_gemm1_silu_kernel`` loads two
    (gate and up), so a row such as SGLang's H200 E=128,N=768 M=64 entry
    (BM 16, BN 256, BK 128, 2 stages) needs 2 x (16x128x2 + 2x128x256x2) =
    270,336 B, over the 232,448 B an H100/H200 program can have, and the launch
    fails. ``BLOCK_SIZE_M`` is never changed: the routing was aligned to it.
    ``limit`` 0 (no device) returns ``config`` unchanged."""
    if limit <= 0:
        return config
    bm, bk = int(config["BLOCK_SIZE_M"]), int(config["BLOCK_SIZE_K"])
    bn, stages = int(config["BLOCK_SIZE_N"]), int(config.get("num_stages", 3))

    def need(n):
        return stages * (bm * bk * a_bytes + 2 * bk * n * b_bytes)

    while bn > 16 and need(bn) > limit:
        bn //= 2
    return config if bn == int(config["BLOCK_SIZE_N"]) else {**config, "BLOCK_SIZE_N": bn}


def invoke_fused_moe_gemm1_silu(
    A: torch.Tensor,
    B: torch.Tensor,               # w13 [E, 2I, K]
    C: torch.Tensor,               # [EM-rows, I] 2D view of the GEMM2 input
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    num_valid_tokens: int,
    top_k: int,
    config: dict,
    compute_type,
    b_scale: torch.Tensor | None = None,
    a_scale: torch.Tensor | None = None,
) -> None:
    """Launch ``fused_moe_gemm1_silu_kernel`` (GEMM1 + activation, one pass).

    The grid ranges over the I dim (C's width), not 2I: each program computes
    matching gate/up tiles and writes silu(gate)*up directly. On the fp8 path
    the up half's scale row is ``(n + I) // 128``, exact only when
    ``I % FP8_BLOCK == 0`` — gated here IN ADDITION to ``assert_fp8_launch``'s
    shared tile/operand contract; callers fall back to the unfused pipeline
    when the gate refuses (see ``fused_experts_fp8``).
    """
    E, two_I, K = B.shape
    I_dim = two_I // 2
    use_fp8 = b_scale is not None
    use_act_fp8 = a_scale is not None
    if use_fp8:
        assert_fp8_launch(config, B, b_scale)
        if I_dim % FP8_MOE_BLOCK:
            raise RuntimeError(
                f"fused GEMM1+SiLU (WEIGHT_FP8): I={I_dim} is not a multiple "
                f"of {FP8_MOE_BLOCK}; the up half's scale row (n + I)/128 "
                "would straddle scale blocks. Caller must use the unfused "
                "pipeline for this shape."
            )
    if use_act_fp8:
        assert_act_fp8_launch(A, a_scale, b_scale)
    # Two weight tiles per stage: fit the (single-tile) tuned row to this GPU's
    # shared memory before the grid is sized from BLOCK_SIZE_N.
    config = fit_gemm1_silu_config(
        config, 1 if use_act_fp8 else A.element_size(), 1 if use_fp8 else B.element_size(),
        _smem_per_block(A.device.index or 0) if A.is_cuda else 0)
    EM = sorted_token_ids.shape[0]
    grid = (
        triton.cdiv(EM, config["BLOCK_SIZE_M"])
        * triton.cdiv(I_dim, config["BLOCK_SIZE_N"]),
    )
    fused_moe_gemm1_silu_kernel[grid](
        A,
        B if use_act_fp8 else (B.view(torch.uint8) if use_fp8 else B),
        C,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        b_scale,
        I_dim,
        K,
        EM,
        num_valid_tokens,
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(2),   # stride_bk = K-dim stride of B[E, 2I, K]
        B.stride(1),   # stride_bn = row stride within the 2I dim
        C.stride(0),
        C.stride(1),
        b_scale.stride(0) if use_fp8 else 0,
        b_scale.stride(1) if use_fp8 else 0,
        b_scale.stride(2) if use_fp8 else 0,
        a_scale,
        a_scale.stride(0) if use_act_fp8 else 0,
        a_scale.stride(1) if use_act_fp8 else 0,
        BLOCK_SIZE_M=config["BLOCK_SIZE_M"],
        BLOCK_SIZE_N=config["BLOCK_SIZE_N"],
        BLOCK_SIZE_K=config["BLOCK_SIZE_K"],
        GROUP_SIZE_M=config["GROUP_SIZE_M"],
        top_k=top_k,
        compute_type=compute_type,
        WEIGHT_FP8=use_fp8,
        FP8_BLOCK=128,
        ACT_FP8=use_act_fp8,
        num_warps=config.get("num_warps", 4),
        num_stages=config.get("num_stages", 3),
    )


def fused_experts(
    hidden_states: torch.Tensor,   # [T, K]
    w1: torch.Tensor,              # [E, 2I, K]  (gate|up, NO transpose)
    w2: torch.Tensor,              # [E, K, I]   (down,     NO transpose)
    topk_weights: torch.Tensor,    # [T, top_k]
    topk_ids: torch.Tensor,        # [T, top_k] int32
    scales: tuple[torch.Tensor, torch.Tensor] | None = None,
    drop_out_of_slice: bool = False,
) -> torch.Tensor:                 # [T, K]
    """Two grouped-GEMM passes with a fused SiLU-mul in between.

    Mirrors vLLM v0.10.1.1 ``fused_experts_impl`` ordering:
      - GEMM1:  C1[T*top_k, 2I] = silu_in @ w1[expert]  (mul=False, top_k=top_k)
      - act:    C2[T*top_k, I]  = silu(C1[:, :I]) * C1[:, I:]
      - GEMM2:  C3[T*top_k, K]  = C2 @ w2[expert]        (mul=True,  top_k=1)
      - reduce: out[T, K]       = sum over the top_k axis of C3.

    The whole path is pure Triton + torch ops (no CUDA custom op) so it is
    CUDA-graph-capturable.

    ``scales=None`` (the default) is the bf16/fp16 path, byte-identical.
    Passing ``scales=(w1_scale, w2_scale)`` — the fp32 128x128 block-scale
    grids of e4m3 w1/w2 — dispatches to the FP8-resident twin
    ``fused_experts_fp8`` (plan-fp8-resident-moe-gemm P0; the DeepseekMoE
    forward passes them through when the loader built the fp8 shard).

    ``drop_out_of_slice=False`` (the default) computes all ``T * top_k`` slots,
    which is what every caller before EPIC-16 asked for and is the right answer
    when ``topk_ids`` only ever names experts this rank holds.

    ``drop_out_of_slice=True`` is the expert-parallel arm. ``w1``/``w2`` then
    hold only E of the model's experts, and any ``topk_ids`` entry outside
    ``[0, E)`` — SGLang's ``-1`` for "that expert is on another rank" and for
    dp-attention pad rows, or any id past the loaded slice — names a slot this
    rank must not compute. Those slots get no block from the aligner, so the
    kernel never multiplies them, and they contribute exactly zero to the top_k
    reduce. Expert-GEMM work falls from ``T * top_k`` slot-GEMMs to the
    ``~T * top_k / ep_size`` this rank owns. The router weight is untouched: a
    dropped slot's weight is simply never read. Both flag values are legal on
    the same input — with no out-of-slice ids the two produce the same tensor.
    See ````.
    """
    if scales is not None:
        return fused_experts_fp8(
            hidden_states, w1, w2, topk_weights, topk_ids, scales[0], scales[1],
            drop_out_of_slice=drop_out_of_slice)
    T, K = hidden_states.shape
    E, two_I, _ = w1.shape
    I = two_I // 2
    top_k = topk_ids.shape[1]

    compute_type = tl.float16 if hidden_states.dtype == torch.float16 else tl.bfloat16

    # Key the tuned-config lookup on N = the per-expert intermediate I
    # (= w2.shape[2]), matching SGLang/vLLM's filename convention, NOT two_I.
    config = get_default_config(T, E, I, K, top_k)
    BM = config["BLOCK_SIZE_M"]

    # Block-align token->expert routing (same BM for both GEMMs + align).
    # The drop arm swaps in the sentinel-tolerant aligner: a slot this rank does
    # not own is counted into no expert bucket, so it lands in no block and the
    # GEMM never reaches it. sorted_ids / expert_ids / num_post keep the same
    # shapes and the same "unwritten entry == num_valid_tokens" convention, so
    # EM and the launch grid are unchanged — only the number of blocks that do
    # work goes down.
    if drop_out_of_slice:
        sorted_ids, expert_ids, num_post = moe_align_block_size_padded(
            _sentinel_out_of_slice(topk_ids, E), BM, E)
    else:
        sorted_ids, expert_ids, num_post = moe_align_block_size(topk_ids, BM, E)

    num_valid_tokens = topk_ids.numel()  # == T * top_k

    # A dropped slot's cache rows are written by nobody. cache3 is reduced over
    # the top_k axis IN FULL, so an untouched ``torch.empty`` row is not a
    # skipped row — it is whatever the allocator handed back, summed into the
    # answer. On the drop arm every cache is therefore allocated zeroed.
    # cache1 and cache2 are included on purpose: their dropped rows are not
    # read through the GEMM's token mask today, but ``silu_and_mul_into`` and
    # ``quant_act_e4m3_group128`` walk them end to end, and resting on a mask
    # that lives in another function is how a silent wrong answer gets in.
    # At drop_out_of_slice=False this binds to ``torch.empty`` and the
    # allocations are exactly the ones this file has always made.
    _new_cache = torch.zeros if drop_out_of_slice else torch.empty

    cache2 = _new_cache(
        (T * top_k, I), dtype=hidden_states.dtype, device=hidden_states.device
    )
    cache3 = _new_cache(
        (T, top_k, K), dtype=hidden_states.dtype, device=hidden_states.device
    )

    if gemm1_silu_fused_enabled():
        # ---- GEMM1 + SiLU-mul in one pass -> [T*top_k, I] ----
        # cache1 [T*top_k, 2I] is never allocated: the activation runs in the
        # GEMM1 epilogue and the tile lands directly in the GEMM2 input.
        # Bit-identical to the unfused pipeline (rounding sites preserved).
        invoke_fused_moe_gemm1_silu(
            hidden_states,
            w1,
            cache2,
            sorted_ids,
            expert_ids,
            num_post,
            num_valid_tokens,
            top_k=top_k,
            config=config,
            compute_type=compute_type,
        )
    else:
        cache1 = _new_cache(
            (T, top_k, two_I), dtype=hidden_states.dtype,
            device=hidden_states.device
        )

        # ---- GEMM1: hidden @ w1 -> [T*top_k, 2I]  (mul=False) ----
        invoke_fused_moe_kernel(
            hidden_states,
            w1,
            cache1.view(T * top_k, two_I),
            topk_weights,
            sorted_ids,
            expert_ids,
            num_post,
            num_valid_tokens,
            mul_routed_weight=False,
            top_k=top_k,
            config=config,
            compute_type=compute_type,
        )

        # ---- SiLU-and-mul: silu(gate) * up -> [T*top_k, I] ----
        from tnd.kernels.triton_kernels import silu_and_mul_into
        silu_and_mul_into(cache2, cache1.view(-1, two_I), I)

    # ---- GEMM2: cache2 @ w2 -> [T*top_k, K]  (mul=True, top_k=1) ----
    invoke_fused_moe_kernel(
        cache2,
        w2,
        cache3.view(T * top_k, K),
        topk_weights,
        sorted_ids,
        expert_ids,
        num_post,
        num_valid_tokens,
        mul_routed_weight=True,
        top_k=1,
        config=config,
        compute_type=compute_type,
    )

    # ---- Reduce over the top_k axis ----
    out = torch.empty((T, K), dtype=hidden_states.dtype, device=hidden_states.device)
    torch.sum(cache3, dim=1, out=out)
    return out


def fused_experts_fp8(
    hidden_states: torch.Tensor,   # [T, K]
    w1: torch.Tensor,              # [E, 2I, K]  e4m3 (gate|up, NO transpose)
    w2: torch.Tensor,              # [E, K, I]   e4m3 (down,     NO transpose)
    topk_weights: torch.Tensor,    # [T, top_k]
    topk_ids: torch.Tensor,        # [T, top_k] int32
    w1_scale: torch.Tensor,        # [E, 2I/128, K/128] fp32 block scales
    w2_scale: torch.Tensor,        # [E, K/128, I/128]   fp32 block scales
    drop_out_of_slice: bool = False,
) -> torch.Tensor:                 # [T, K]
    """FP8-resident twin of ``fused_experts`` (plan-fp8-resident-moe-gemm P0).

    Identical pipeline (aligner, caches, SiLU-mul, top_k reduce) with the B
    operands carried as e4m3 payloads + fp32 128x128 block scales and
    dequantized in-register by the ``WEIGHT_FP8`` arm — the weight stream's
    footprint and HBM read bytes halve while compute stays in the activation
    dtype with an fp32 accumulator. Pure Triton + torch ops →
    CUDA-graph-capturable, gated loudly on the operand/scale contract before
    any device work (composition rule 3 — no silent fallback).

    ``TND_MOE_ACT_FP8=1`` (opt-in, sm_89+) additionally quantizes the
    activations per 128-group and runs both GEMMs on the native fp8 MMA
    (W8A8 — stock SGLang/vLLM block-FP8 numerics, double MMA throughput).
    Every gate miss degrades to W8A16 with a named reason.

    ``drop_out_of_slice`` carries the same meaning as on ``fused_experts``, and
    ``fused_experts`` forwards its own flag here: ids outside ``[0, E)`` are
    dropped rather than computed. Forwarding is not optional. The sentinel this
    arm needs is ``E``, and ``moe_align_block_size`` — the aligner used when the
    flag is False — writes ``tokens_cnts[E * E + E]`` for it, one element past
    a buffer of ``E * (E + 1)``. Ignoring the flag here would corrupt memory,
    not just run slow.
    """
    check_fp8_operands(w1, w1_scale, w2, w2_scale)
    T, K = hidden_states.shape
    E, two_I, _ = w1.shape
    inter = two_I // 2
    top_k = topk_ids.shape[1]

    # TND_MOE_CHECK_IDS=1 -- validate the ROUTER'S OUTPUT, not our own
    # arithmetic. This is the function the guard was written for: GLM-5.2-FP8
    # on 8xB300 takes an illegal memory access in this kernel above ~7k input
    # tokens (docs/audits/2026-09-01-fused-moe-fp8-long-context-ima.md). Two
    # facts say the kernel is not the culprit:
    #   * compute-sanitizer memcheck on this exact geometry (E=256, top_k=8,
    #     K=6144, I_local=256) at 6,749 AND 16,384 tokens with valid ids:
    #     0 errors.
    #   * the fault tracks SEQUENCE LENGTH, not tokens-per-call -- the passing
    #     ~7k cell and the failing 16k cell hand this kernel the same maximum M.
    # So the remaining reading is that `topk_ids` arrives out of range and the
    # kernel faults indexing a weight that is not there.
    #
    # Off by default: `int()` on a device scalar is a D2H sync and breaks graph
    # capture -- the same reason TND_MOE_CHECK_GRID_CAP is opt-in. Which is also
    # why nothing on the hot path would ever have noticed.
    if os.environ.get("TND_MOE_CHECK_IDS", "0") == "1":
        _lo = int(topk_ids.min())
        _hi = int(topk_ids.max())
        if _lo < 0 or _hi >= E:
            raise AssertionError(
                f"fused_experts_fp8: topk_ids out of range [{_lo}, {_hi}] for "
                f"E={E} (T={T}, top_k={top_k}). The ROUTER produced an "
                "invalid expert index; the kernel would fault indexing a "
                "weight that is not there. This is upstream of the MoE."
            )
        if not torch.isfinite(topk_weights).all():
            raise AssertionError(
                f"fused_experts_fp8: topk_weights contains non-finite values "
                f"(T={T}). The router's softmax/scaling produced NaN or Inf."
            )

    compute_type = tl.float16 if hidden_states.dtype == torch.float16 else tl.bfloat16

    # fp8-eligible config (BK | 128, BN | 128), keyed on N = I like the bf16
    # path; ineligible tuned rows are dropped with a loud log line.
    config = get_fp8_config(T, E, inter, K, top_k)
    BM = config["BLOCK_SIZE_M"]

    # Drop arm — same contract and same reasoning as fused_experts.
    if drop_out_of_slice:
        sorted_ids, expert_ids, num_post = moe_align_block_size_padded(
            _sentinel_out_of_slice(topk_ids, E), BM, E)
    else:
        sorted_ids, expert_ids, num_post = moe_align_block_size(topk_ids, BM, E)

    num_valid_tokens = topk_ids.numel()  # == T * top_k

    # Zeroed caches on the drop arm; ``torch.empty`` otherwise. See the same
    # block in fused_experts for why cache1 and cache2 are included. The W8A8
    # path makes cache2 load-bearing here: ``quant_act_e4m3_group128`` takes an
    # amax over every row of it, dropped rows included.
    _new_cache = torch.zeros if drop_out_of_slice else torch.empty

    cache2 = _new_cache(
        (T * top_k, inter), dtype=hidden_states.dtype, device=hidden_states.device
    )
    cache3 = _new_cache(
        (T, top_k, K), dtype=hidden_states.dtype, device=hidden_states.device
    )

    # The fused epilogue additionally needs I % 128 == 0 (the up half's scale
    # row is (n + I)/128). The operand gate above only guarantees 2I % 128.
    # GLM-5.2 (1536), DeepSeek-V3 (2048) and V2-Lite (1408) all satisfy it;
    # a shape that does not falls back to the unfused pipeline, loudly once.
    use_fused_gemm1 = gemm1_silu_fused_enabled() and inter % FP8_MOE_BLOCK == 0
    if gemm1_silu_fused_enabled() and not use_fused_gemm1:
        _warn_fp8_fused_gemm1_shape(inter)

    # W8A8 (opt-in): quantize the activations per 128-group and run both
    # GEMMs on the native fp8 MMA. Every gate miss degrades to W8A16 with a
    # named reason — never an exception on the hot path.
    use_act_fp8 = False
    if act_fp8_enabled():
        if not _act_fp8_device_ok():
            _warn_act_fp8_unavailable("device below sm_89")
        elif K % FP8_MOE_BLOCK or inter % FP8_MOE_BLOCK:
            _warn_act_fp8_unavailable(
                f"K={K} / I={inter} not {FP8_MOE_BLOCK}-aligned")
        elif not use_fused_gemm1:
            _warn_act_fp8_unavailable(
                "the fused GEMM1+SiLU path is off (W8A8 rides it)")
        elif not hidden_states.is_contiguous():
            _warn_act_fp8_unavailable("non-contiguous activations")
        else:
            use_act_fp8 = True

    if use_fused_gemm1:
        # ---- GEMM1 + SiLU-mul in one pass -> [T*top_k, I] ----
        if use_act_fp8:
            a_q, a_s = quant_act_e4m3_group128(hidden_states)
            invoke_fused_moe_gemm1_silu(
                a_q,
                w1,
                cache2,
                sorted_ids,
                expert_ids,
                num_post,
                num_valid_tokens,
                top_k=top_k,
                config=config,
                compute_type=compute_type,
                b_scale=w1_scale,
                a_scale=a_s,
            )
        else:
            invoke_fused_moe_gemm1_silu(
                hidden_states,
                w1,
                cache2,
                sorted_ids,
                expert_ids,
                num_post,
                num_valid_tokens,
                top_k=top_k,
                config=config,
                compute_type=compute_type,
                b_scale=w1_scale,
            )
    else:
        cache1 = _new_cache(
            (T, top_k, two_I), dtype=hidden_states.dtype,
            device=hidden_states.device
        )

        # ---- GEMM1: hidden @ w1 -> [T*top_k, 2I]  (mul=False) ----
        invoke_fused_moe_kernel(
            hidden_states,
            w1,
            cache1.view(T * top_k, two_I),
            topk_weights,
            sorted_ids,
            expert_ids,
            num_post,
            num_valid_tokens,
            mul_routed_weight=False,
            top_k=top_k,
            config=config,
            compute_type=compute_type,
            b_scale=w1_scale,
        )

        # ---- SiLU-and-mul: silu(gate) * up -> [T*top_k, I] ----
        from tnd.kernels.triton_kernels import silu_and_mul_into
        silu_and_mul_into(cache2, cache1.view(-1, two_I), inter)

    # ---- GEMM2: cache2 @ w2 -> [T*top_k, K]  (mul=True, top_k=1) ----
    if use_act_fp8:
        # cache2's K-dim is I, gated 128-aligned above; the buffer is our own
        # torch.empty, contiguous by construction.
        c2_q, c2_s = quant_act_e4m3_group128(cache2)
        invoke_fused_moe_kernel(
            c2_q,
            w2,
            cache3.view(T * top_k, K),
            topk_weights,
            sorted_ids,
            expert_ids,
            num_post,
            num_valid_tokens,
            mul_routed_weight=True,
            top_k=1,
            config=config,
            compute_type=compute_type,
            b_scale=w2_scale,
            a_scale=c2_s,
        )
    else:
        invoke_fused_moe_kernel(
            cache2,
            w2,
            cache3.view(T * top_k, K),
            topk_weights,
            sorted_ids,
            expert_ids,
            num_post,
            num_valid_tokens,
            mul_routed_weight=True,
            top_k=1,
            config=config,
            compute_type=compute_type,
            b_scale=w2_scale,
        )

    # ---- Reduce over the top_k axis ----
    out = torch.empty((T, K), dtype=hidden_states.dtype, device=hidden_states.device)
    torch.sum(cache3, dim=1, out=out)
    return out


def fused_experts_slots(
    hidden_states: torch.Tensor,      # [C, K] packet slots (capacity-fixed)
    w1: torch.Tensor,                 # [E_loc, 2I, K]  (gate|up, NO transpose)
    w2: torch.Tensor,                 # [E_loc, K, I]   (down,     NO transpose)
    wts: torch.Tensor,                # [C] fp32 — per-slot routed weight
    slot_expert_ids: torch.Tensor,    # [C] int32 — LOCAL expert id per slot;
                                      # padding slots carry the sentinel E_loc
    scales: tuple[torch.Tensor, torch.Tensor] | None = None,
    max_valid_rows: int | None = None,
) -> torch.Tensor:                    # [C, K] — one output row per packet slot
    """EP Phase 0 slot variant of ``fused_experts`` (plan-ep-phase0-dispatcher T4).

    Same two grouped-GEMM passes with the fused SiLU-mul in between, but the
    routing is PRE-EXPANDED by the ``EpDispatcher``: each of the C packet slots
    is one (token, slot) pair already assigned to a LOCAL expert of this rank's
    shard, so both GEMMs run with ``top_k=1`` and there is **no final top_k
    reduce** — the [C, K] output packet is what ``ep_combine`` scatters back
    (applying the router weight there exactly once — see the NOTE below).

    Padding slots (sentinel ``E_loc`` in ``slot_expert_ids``) are skipped by
    the sentinel-tolerant aligner, so the device-resident real-slot count never
    crosses to the host; their cache3 rows are never read by ``ep_combine``.
    The whole path stays pure Triton + torch ops → CUDA-graph-capturable.

    NOTE: GEMM2 does NOT apply ``MUL_ROUTED_WEIGHT`` here — the router weight
    is applied once by ``ep_combine``'s weighted scatter-add (the loopback
    contract). Applying it in both places would square the weights. ``wts``
    is accepted for signature symmetry but intentionally unused by the GEMMs.

    ``scales=None`` (the default) is the bf16/fp16 path, byte-identical;
    ``scales=(w1_scale, w2_scale)`` dispatches to the FP8-resident twin
    ``fused_experts_slots_fp8``.

    ``max_valid_rows`` (default None, EPIC-20) is the transport's host-int
    upper bound on how many of the C slots can EVER hold a real row — for a
    DeepEP low-latency packet, ``num_ranks * num_max_dispatch_tokens_per_rank
    * min(top_k, E_loc)``. The capacity C overprovisions that by a factor of
    ``E_loc / top_k`` (each local expert reserves a worst-case band while the
    senders can fill at most ``top_k`` bands' worth in total), and the launch
    grid was sized from C. With the bound, the M-grid is capped at
    ``max_valid_rows + E_loc * (BM - 1)`` rows: ``num_post`` is
    ``sum_e ceil(m_e/BM) * BM <= sum_e m_e + E_loc*(BM-1)``, so every block
    the aligner can make live is still launched and the output is
    bit-identical. Pure host arithmetic on capacity knobs — no device read,
    CUDA-graph-capturable, and the bound must be a capacity guarantee, never
    a per-step measurement. ``None`` keeps yesterday's grid exactly.
    """
    if scales is not None:
        return fused_experts_slots_fp8(
            hidden_states, w1, w2, wts, slot_expert_ids, scales[0], scales[1],
            max_valid_rows=max_valid_rows)
    C, K = hidden_states.shape
    E_loc, two_I, _ = w1.shape
    I = two_I // 2

    # TND_MOE_CHECK_IDS=1 -- validate the DISPATCHER'S OUTPUT, not our own
    # arithmetic. Twin of the guard in fused_experts_fp8 (which is where the
    # GLM-5.2-FP8 8xB300 IMA hunt lives -- see the comment there and
    # docs/audits/2026-09-01-fused-moe-fp8-long-context-ima.md); on this EP
    # path the ids come from the EpDispatcher rather than straight from the
    # router, and an out-of-range id would fault the aligner the same way.
    #
    # Off by default: `int()` on a device scalar is a D2H sync and breaks graph
    # capture -- the same reason TND_MOE_CHECK_GRID_CAP is opt-in. Which is also
    # why nothing on the hot path would ever have noticed.
    if os.environ.get("TND_MOE_CHECK_IDS", "0") == "1":
        # Slots contract: valid ids are [0, E_loc] INCLUSIVE — E_loc itself is
        # the padding sentinel the aligner tolerates (see the docstring).
        _lo = int(slot_expert_ids.min())
        _hi = int(slot_expert_ids.max())
        if _lo < 0 or _hi > E_loc:
            raise AssertionError(
                f"fused_experts_slots: slot_expert_ids out of range "
                f"[{_lo}, {_hi}] for E_loc={E_loc} (C={C}; {E_loc} is the "
                "padding sentinel, anything above it is invalid). The "
                "DISPATCHER produced an invalid local expert index; the "
                "kernel would fault indexing a weight that is not there. "
                "This is upstream of the MoE."
            )
        if not torch.isfinite(wts).all():
            raise AssertionError(
                f"fused_experts_slots: wts contains non-finite values "
                f"(C={C}). The router's softmax/scaling produced NaN or Inf."
            )

    compute_type = tl.float16 if hidden_states.dtype == torch.float16 else tl.bfloat16

    # Same config source as fused_experts, keyed on the host-known capacity C
    # (the real slot count is device-resident by design).
    config = get_default_config(C, E_loc, I, K, 1)
    BM = config["BLOCK_SIZE_M"]

    # Block-align slot->local-expert routing (same BM for both GEMMs + align).
    sorted_ids, expert_ids, num_post = moe_align_block_size_padded(
        slot_expert_ids, BM, E_loc,
    )

    # EPIC-20 grid cap. Passed only when the caller gave a bound, so a call
    # without one is signature-identical to before (the _drop_kw house
    # pattern). num_post <= sum_e m_e + E_loc*(BM-1) <= the cap, proof in the
    # docstring.
    if max_valid_rows is None:
        _cap_kw = {}
    else:
        _require_host_int("max_valid_rows", max_valid_rows)
        _cap_kw = {"max_num_post": max_valid_rows + E_loc * (BM - 1)}

    num_valid_tokens = C  # == the sorted_ids fill sentinel (base contract)

    cache1 = torch.empty(
        (C, two_I), dtype=hidden_states.dtype, device=hidden_states.device
    )
    cache2 = torch.empty(
        (C, I), dtype=hidden_states.dtype, device=hidden_states.device
    )
    cache3 = torch.empty(
        (C, K), dtype=hidden_states.dtype, device=hidden_states.device
    )

    # ---- GEMM1: slots @ w1 -> [C, 2I]  (mul=False, top_k=1 pre-expanded) ----
    invoke_fused_moe_kernel(
        hidden_states,
        w1,
        cache1,
        wts,
        sorted_ids,
        expert_ids,
        num_post,
        num_valid_tokens,
        mul_routed_weight=False,
        top_k=1,
        config=config,
        compute_type=compute_type,
        **_cap_kw,
    )

    # ---- SiLU-and-mul: silu(gate) * up -> [C, I] ----
    from tnd.kernels.triton_kernels import silu_and_mul_into
    silu_and_mul_into(cache2, cache1, I)

    # ---- GEMM2: cache2 @ w2 -> [C, K]  (mul=False — weight lives in ep_combine) ----
    invoke_fused_moe_kernel(
        cache2,
        w2,
        cache3,
        wts,
        sorted_ids,
        expert_ids,
        num_post,
        num_valid_tokens,
        mul_routed_weight=False,
        top_k=1,
        config=config,
        compute_type=compute_type,
        **_cap_kw,
    )

    # NO reduce over a top_k axis — slots stay pre-expanded for ep_combine.
    return cache3


def fused_experts_slots_fp8(
    hidden_states: torch.Tensor,      # [C, K] packet slots (capacity-fixed)
    w1: torch.Tensor,                 # [E_loc, 2I, K]  e4m3 (gate|up, NO transpose)
    w2: torch.Tensor,                 # [E_loc, K, I]   e4m3 (down,     NO transpose)
    wts: torch.Tensor,                # [C] fp32 — per-slot routed weight
    slot_expert_ids: torch.Tensor,    # [C] int32 — LOCAL expert id per slot;
                                      # padding slots carry the sentinel E_loc
    w1_scale: torch.Tensor,           # [E_loc, 2I/128, K/128] fp32 block scales
    w2_scale: torch.Tensor,           # [E_loc, K/128, I/128]   fp32 block scales
    max_valid_rows: int | None = None,
) -> torch.Tensor:                    # [C, K] — one output row per packet slot
    """FP8-resident twin of ``fused_experts_slots`` (the EP path of
    plan-fp8-resident-moe-gemm P0).

    Same pre-expanded slot contract (``top_k=1`` both GEMMs, no final reduce,
    sentinel-tolerant aligner, router weight applied once by ``ep_combine`` —
    ``wts`` is again accepted for signature symmetry and intentionally
    unused); the B operands are the fp8 SoA shard dequantized in-register by
    the ``WEIGHT_FP8`` arm. Pure Triton + torch ops → CUDA-graph-capturable.

    ``max_valid_rows`` carries the same EPIC-20 contract as on
    ``fused_experts_slots``: a host-int capacity bound on the real rows,
    capping the M-grid at ``max_valid_rows + E_loc * (BM - 1)`` rows.
    Bit-identical output; None keeps yesterday's grid.
    """
    check_fp8_operands(w1, w1_scale, w2, w2_scale)
    C, K = hidden_states.shape
    E_loc, two_I, _ = w1.shape
    inter = two_I // 2

    compute_type = tl.float16 if hidden_states.dtype == torch.float16 else tl.bfloat16

    # Same fp8-eligible config source as fused_experts_fp8, keyed on the
    # host-known capacity C (the real slot count is device-resident by design).
    config = get_fp8_config(C, E_loc, inter, K, 1)
    BM = config["BLOCK_SIZE_M"]

    # Block-align slot->local-expert routing (same BM for both GEMMs + align).
    sorted_ids, expert_ids, num_post = moe_align_block_size_padded(
        slot_expert_ids, BM, E_loc,
    )

    # EPIC-20 grid cap — same derivation and same conditional-kwarg gating as
    # the bf16 twin.
    if max_valid_rows is None:
        _cap_kw = {}
    else:
        _require_host_int("max_valid_rows", max_valid_rows)
        _cap_kw = {"max_num_post": max_valid_rows + E_loc * (BM - 1)}

    num_valid_tokens = C  # == the sorted_ids fill sentinel (base contract)

    cache1 = torch.empty(
        (C, two_I), dtype=hidden_states.dtype, device=hidden_states.device
    )
    cache2 = torch.empty(
        (C, inter), dtype=hidden_states.dtype, device=hidden_states.device
    )
    cache3 = torch.empty(
        (C, K), dtype=hidden_states.dtype, device=hidden_states.device
    )

    # ---- GEMM1: slots @ w1 -> [C, 2I]  (mul=False, top_k=1 pre-expanded) ----
    invoke_fused_moe_kernel(
        hidden_states,
        w1,
        cache1,
        wts,
        sorted_ids,
        expert_ids,
        num_post,
        num_valid_tokens,
        mul_routed_weight=False,
        top_k=1,
        config=config,
        compute_type=compute_type,
        b_scale=w1_scale,
        **_cap_kw,
    )

    # ---- SiLU-and-mul: silu(gate) * up -> [C, I] ----
    from tnd.kernels.triton_kernels import silu_and_mul_into
    silu_and_mul_into(cache2, cache1, inter)

    # ---- GEMM2: cache2 @ w2 -> [C, K]  (mul=False — weight lives in ep_combine) ----
    invoke_fused_moe_kernel(
        cache2,
        w2,
        cache3,
        wts,
        sorted_ids,
        expert_ids,
        num_post,
        num_valid_tokens,
        mul_routed_weight=False,
        top_k=1,
        config=config,
        compute_type=compute_type,
        b_scale=w2_scale,
        **_cap_kw,
    )

    # NO reduce over a top_k axis — slots stay pre-expanded for ep_combine.
    return cache3


# ----------------------------------------------------------------------
# TEMPORARY switch TND_MOE_ALIGN_RUNTIME_NUMEL (default off).
# Since 2026-11-22 it decides only the legacy A/B arm (TND_MOE_ALIGN_LEGACY=1); the fused
# aligner and the size dispatch's 4-stage arm (end of file) take numel at run time anyway.
#
# The four stage-1 / stage-4 kernels above take ``numel`` and
# ``tokens_per_thread`` as ``tl.constexpr``. Both change with the step's token
# count, so every new routed-slot count compiles two kernels while serving
# (83-102 ms per step on an RTX 5090, 157 such compiles in ten short passes on
# 2026-11-19;).
#
# The four ``*_rt`` functions below are the same kernel bodies with the two
# arguments as plain runtime ints. They are jitted on first use with
# ``do_not_specialize=["numel", "tokens_per_thread"]``: without it Triton
# still compiles one variant per "== 1" / "divisible by 16" class. Outputs
# are bit-equal to the constexpr kernels (tests/test_moe_align_runtime_numel.py).
#
# They are separate functions, not an edit of the four constexpr kernels, so
# the switch off keeps the exact source text, and so the exact Triton cache
# keys, that every node has compiled today. This block sits at the end of the
# file for the same reason: Triton puts a kernel's starting line number into
# its cache key, so no line may be added above any @triton.jit kernel in this
# file (the two drivers' kernel choice replaced a blank line each).
# They are jitted lazily so a module import
# under a stubbed ``triton.jit`` (tests/test_moe_align_sentinel.py) never
# calls ``triton.jit(do_not_specialize=...)``.
#
# CLAUDE.md § Direction track 3: the fastest configuration must not depend on
# a hand-set flag. Once the fix is measured on the production GPU generations
# ("Measurements owed"), the
# default flips to on, the four constexpr kernels above and this switch are
# deleted, and the ``*_rt`` bodies become the only aligner stages.
# ----------------------------------------------------------------------
_ALIGN_RUNTIME_ARGS = ["numel", "tokens_per_thread"]


def _moe_align_runtime_numel_from_env() -> bool:
    """``TND_MOE_ALIGN_RUNTIME_NUMEL``: ``1`` on; unset, empty or ``0`` off.
    Anything else raises."""
    v = os.environ.get("TND_MOE_ALIGN_RUNTIME_NUMEL", "").strip()
    if v not in ("", "0", "1"):
        raise ValueError(
            f"TND_MOE_ALIGN_RUNTIME_NUMEL={v!r}: expected '1' (on) or '0' / unset (off)")
    return v == "1"


# Read once at import. The two aligner drivers read this module global at
# call time, so a test can set it to True / False without reloading.
_MOE_ALIGN_RUNTIME_NUMEL = _moe_align_runtime_numel_from_env()


def moe_align_block_size_stage1_rt(
    topk_ids_ptr,
    tokens_cnts_ptr,
    num_experts: tl.constexpr,
    numel,
    tokens_per_thread,
):
    pid = tl.program_id(0)

    start_idx = pid * tokens_per_thread

    off_c = (pid + 1) * num_experts

    for i in range(tokens_per_thread):
        if start_idx + i < numel:
            idx = tl.load(topk_ids_ptr + start_idx + i)
            token_cnt = tl.load(tokens_cnts_ptr + off_c + idx)
            tl.store(tokens_cnts_ptr + off_c + idx, token_cnt + 1)


def moe_align_block_size_stage4_rt(
    topk_ids_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    tokens_cnts_ptr,
    cumsum_ptr,
    num_experts: tl.constexpr,
    block_size: tl.constexpr,
    numel,
    tokens_per_thread,
):
    pid = tl.program_id(0)
    start_idx = tl.load(cumsum_ptr + pid)
    end_idx = tl.load(cumsum_ptr + pid + 1)

    for i in range(start_idx, end_idx, block_size):
        tl.store(expert_ids_ptr + i // block_size, pid)

    start_idx = pid * tokens_per_thread
    off_t = pid * num_experts

    for i in range(start_idx, tl.minimum(start_idx + tokens_per_thread, numel)):
        expert_id = tl.load(topk_ids_ptr + i)
        token_cnt = tl.load(tokens_cnts_ptr + off_t + expert_id)
        rank_post_pad = token_cnt + tl.load(cumsum_ptr + expert_id)
        tl.store(sorted_token_ids_ptr + rank_post_pad, i)
        tl.store(tokens_cnts_ptr + off_t + expert_id, token_cnt + 1)


def moe_align_block_size_stage1_padded_rt(
    topk_ids_ptr,
    tokens_cnts_ptr,
    num_experts: tl.constexpr,
    numel,
    tokens_per_thread,
):
    pid = tl.program_id(0)

    start_idx = pid * tokens_per_thread

    off_c = (pid + 1) * num_experts

    for i in range(tokens_per_thread):
        if start_idx + i < numel:
            idx = tl.load(topk_ids_ptr + start_idx + i)
            if idx < num_experts:  # skip sentinel-padded slots (== num_experts)
                token_cnt = tl.load(tokens_cnts_ptr + off_c + idx)
                tl.store(tokens_cnts_ptr + off_c + idx, token_cnt + 1)


def moe_align_block_size_stage4_padded_rt(
    topk_ids_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    tokens_cnts_ptr,
    cumsum_ptr,
    num_experts: tl.constexpr,
    block_size: tl.constexpr,
    numel,
    tokens_per_thread,
):
    pid = tl.program_id(0)
    start_idx = tl.load(cumsum_ptr + pid)
    end_idx = tl.load(cumsum_ptr + pid + 1)

    for i in range(start_idx, end_idx, block_size):
        tl.store(expert_ids_ptr + i // block_size, pid)

    start_idx = pid * tokens_per_thread
    off_t = pid * num_experts

    for i in range(start_idx, tl.minimum(start_idx + tokens_per_thread, numel)):
        expert_id = tl.load(topk_ids_ptr + i)
        if expert_id < num_experts:  # skip sentinel-padded slots (== num_experts)
            token_cnt = tl.load(tokens_cnts_ptr + off_t + expert_id)
            rank_post_pad = token_cnt + tl.load(cumsum_ptr + expert_id)
            tl.store(sorted_token_ids_ptr + rank_post_pad, i)
            tl.store(tokens_cnts_ptr + off_t + expert_id, token_cnt + 1)


@functools.lru_cache(maxsize=None)
def _log_active_aligner(runtime_numel: bool) -> None:
    if runtime_numel:
        logger.info("MoE aligner: runtime-numel stages (size-dispatch arm, or "
                    "TND_MOE_ALIGN_RUNTIME_NUMEL=1); no compile per new routed-slot count")
    else:
        logger.info("MoE aligner: constexpr-numel stages (default); each new routed-slot "
                    "count compiles a stage-1/stage-4 pair. TND_MOE_ALIGN_RUNTIME_NUMEL=1 "
                    "switches")


@functools.lru_cache(maxsize=None)
def _align_stage_pair(padded: bool, runtime_numel: bool):
    """The (stage 1, stage 4) kernels the aligner drivers launch.

    Off: the four constexpr kernels, the same objects as before the
    switch existed. On: the ``*_rt`` twins, jitted once here. Cached, so a
    driver call pays one dict lookup."""
    _log_active_aligner(runtime_numel)
    if not runtime_numel:
        if padded:
            return moe_align_block_size_stage1_padded, moe_align_block_size_stage4_padded
        return moe_align_block_size_stage1, moe_align_block_size_stage4
    jit = triton.jit(do_not_specialize=_ALIGN_RUNTIME_ARGS)
    if padded:
        return (jit(moe_align_block_size_stage1_padded_rt),
                jit(moe_align_block_size_stage4_padded_rt))
    return jit(moe_align_block_size_stage1_rt), jit(moe_align_block_size_stage4_rt)


# ----------------------------------------------------------------------
# The fused aligner: ONE kernel, or none (default; TND_MOE_ALIGN_LEGACY=1 off).
#
# The vendored path above costs 7 launches per MoE layer: ``fill_`` on
# sorted_ids, two ``torch.zeros`` (tokens_cnts, cumsum) and four Triton stages.
# Stage 2 runs a num_experts-step serial loop in each of num_experts programs;
# stage 3 runs one in a single program. Qwen3-30B-A3B decode on 1x H200 pays a
# fixed per-step cost of 9.0 ms with ~50 kernels per layer against ~17 in vLLM
# 0.30.0 (server_tnd.log:196).
#
# ``moe_align_fused_kernel`` does the whole job in one program, with every
# per-expert quantity held as an [E_POW2] register vector:
#
#   1. histogram: tile the routed slots [TILE_S], compare each tile against
#      arange(E_POW2) and sum the one-hot matrix down axis 0;
#   2. padded counts, inclusive/exclusive prefix sums (``tl.cumsum``), total
#      -> ``num_post``;
#   3. ``expert_ids[b]`` = number of experts whose padded segment ends at or
#      before row ``b * block_size`` (zero-count experts own no block);
#   4. the sentinel ``numel`` into each expert's padding rows (an
#      [E_POW2, BS_POW2] tile, one store) and into the tail [total, max_padded);
#   5. scatter: each slot's rank inside its expert is the exclusive cumsum of
#      the tile's one-hot matrix down axis 0 plus a running per-expert offset,
#      so slots stay in ascending order inside an expert, bit-equal to the
#      vendored stages.
#
# Steps 3-5 write disjoint rows of sorted_ids (segment rows < count, padding
# rows, tail rows), so no barrier and no pre-fill are needed. Nothing is
# allocated besides the three outputs (``torch.empty`` launches nothing), so
# the call is one launch and CUDA-graph capturable: no host read, no D2H.
#
# Why Triton and not vLLM's CUDA ``moe_align_block_size`` op
# (csrc/moe/moe_align_sum_kernels.cu, Apache-2): vLLM's op is two kernels with
# a shared-memory atomic histogram and an atomic scatter, so the order of slots
# inside an expert is not deterministic; it would also need a torch-op
# registration and a build target in every DEB variant. One Triton kernel
# keeps one launch, a deterministic order that is bit-equal to the vendored
# path, and runs under TRITON_INTERPRET=1 on a CPU
# (tests/test_fused_moe_triton_align.py).
#
# Runtime numel: ``numel``, ``max_padded`` and ``max_blocks`` are runtime ints
# with ``do_not_specialize``; the tile sizes depend only on num_experts and
# block_size. So the kernel compiles once per (num_experts, block_size) and
# never per routed-slot count: the defect TND_MOE_ALIGN_RUNTIME_NUMEL was
# written for (review-2026-11-19-moe-align-constexpr-compile-stall.md) is gone
# by construction on the default path. TND_MOE_ALIGN_RUNTIME_NUMEL now only
# chooses the stage variant of the legacy path.
#
# Small M: when there are so few routed slots that giving each its own block
# costs (in expectation) no extra GEMM block, ``_moe_align_fused`` launches
# nothing: block b holds slot b, ``expert_ids`` is ``topk_ids`` itself, and the
# sorted_ids / num_post constants are cached per (numel, block_size,
# max_padded, device). See ``_naive_block_assignment_ok``.
# ----------------------------------------------------------------------
_ALIGN_FUSED_RUNTIME_ARGS = ["numel", "max_padded", "max_blocks"]

# Register budget of the one program. UNMEASURED: 8 warps x 64 int32 elements
# per thread = 16,384 elements per [TILE, E_POW2] tile (TILE_S = 128 at E = 128).
# Gate: an H200 microbench of align(topk_ids[32, 8], 16, 128) against vLLM's
# op, then a sweep of these two values at numel 256 and 65,536.
_ALIGN_FUSED_NUM_WARPS = 8
_ALIGN_FUSED_ELEMS_PER_THREAD = 64


def _moe_align_legacy_from_env() -> bool:
    """``TND_MOE_ALIGN_LEGACY``: ``1`` runs the vendored 4-stage aligner (the
    A/B arm); unset, empty or ``0`` runs the fused one. Anything else raises."""
    v = os.environ.get("TND_MOE_ALIGN_LEGACY", "").strip()
    if v not in ("", "0", "1"):
        raise ValueError(
            f"TND_MOE_ALIGN_LEGACY={v!r}: expected '1' (legacy) or '0' / unset (fused)")
    return v == "1"


# Read once at import; the drivers read the module global at call time, so a
# test can flip it without a reload.
_MOE_ALIGN_LEGACY = _moe_align_legacy_from_env()


def moe_align_fused_kernel(
    topk_ids_ptr,
    sorted_ids_ptr,
    expert_ids_ptr,
    num_post_ptr,
    numel,
    max_padded,
    max_blocks,
    num_experts: tl.constexpr,
    block_size: tl.constexpr,
    E_POW2: tl.constexpr,
    BS_POW2: tl.constexpr,
    TILE_S: tl.constexpr,
    TILE_F: tl.constexpr,
):
    e_offs = tl.arange(0, E_POW2)
    e_live = e_offs < num_experts

    # 1. Histogram. Ids outside [0, num_experts) -- the EP sentinel
    # num_experts, or anything else -- match no live expert and are dropped.
    counts = tl.zeros([E_POW2], dtype=tl.int32)
    for start in range(0, numel, TILE_S):
        s = start + tl.arange(0, TILE_S)
        ids = tl.load(topk_ids_ptr + s, mask=s < numel, other=-1).to(tl.int32)
        hit = (ids[:, None] == e_offs[None, :]) & e_live[None, :]
        counts += tl.sum(hit.to(tl.int32), axis=0)

    # 2. Padded segment per expert and its prefix sums.
    padded = (counts + (block_size - 1)) // block_size * block_size
    incl = tl.cumsum(padded, axis=0)
    excl = incl - padded
    total = tl.sum(padded, axis=0)
    tl.store(num_post_ptr, total)

    # 3. expert_ids for the live blocks [0, total / block_size).
    for bstart in range(0, max_blocks, TILE_S):
        b = bstart + tl.arange(0, TILE_S)
        row = b * block_size
        ends = (incl[None, :] <= row[:, None]) & e_live[None, :]
        eid = tl.sum(ends.to(tl.int32), axis=1)
        tl.store(expert_ids_ptr + b, eid, mask=row < total)

    # 4a. Sentinel into each expert's padding rows [excl + count, incl).
    j = tl.arange(0, BS_POW2)
    pad_rows = (excl + counts)[:, None] + j[None, :]
    pad_mask = j[None, :] < (padded - counts)[:, None]
    pad_val = tl.zeros([E_POW2, BS_POW2], dtype=tl.int32) + numel
    tl.store(sorted_ids_ptr + pad_rows, pad_val, mask=pad_mask)

    # 4b. Sentinel into the tail [total, max_padded).
    for fstart in range(0, max_padded, TILE_F):
        p = fstart + tl.arange(0, TILE_F)
        tail_val = tl.zeros([TILE_F], dtype=tl.int32) + numel
        tl.store(sorted_ids_ptr + p, tail_val, mask=(p >= total) & (p < max_padded))

    # 5. Scatter, stable: rank inside the expert = earlier hits in this tile
    # (exclusive cumsum down axis 0) + hits in earlier tiles (running).
    running = excl
    for start in range(0, numel, TILE_S):
        s = start + tl.arange(0, TILE_S)
        ids = tl.load(topk_ids_ptr + s, mask=s < numel, other=-1).to(tl.int32)
        hit = ((ids[:, None] == e_offs[None, :]) & e_live[None, :]).to(tl.int32)
        rank = tl.cumsum(hit, axis=0) - hit
        dest = tl.sum((rank + running[None, :]) * hit, axis=1)
        tl.store(sorted_ids_ptr + dest, s, mask=tl.sum(hit, axis=1) > 0)
        running += tl.sum(hit, axis=0)


@functools.lru_cache(maxsize=None)
def _align_fused_jit():
    """``moe_align_fused_kernel`` jitted once, lazily, so a module import under
    a stubbed ``triton.jit`` (tests/test_moe_align_sentinel.py) never calls
    ``triton.jit(do_not_specialize=...)``."""
    logger.info("MoE aligner: fused single kernel (default); "
                "TND_MOE_ALIGN_LEGACY=1 runs the vendored 4-stage path")
    return triton.jit(do_not_specialize=_ALIGN_FUSED_RUNTIME_ARGS)(moe_align_fused_kernel)


def _naive_block_assignment_ok(numel: int, top_k: int, block_size: int,
                               num_experts: int, max_padded: int) -> bool:
    """Whether one block per routed slot costs no extra GEMM block (expected).

    Two conditions, both from the call's own shape:

    * fit: ``numel * block_size <= max_padded`` (= numel + E*(block_size-1)),
      so the contract-sized sorted_ids holds one block per slot; for
      block_size > 1 this is ``numel <= E``;
    * no extra block: a GEMM block reads one expert's weight tile whatever
      its row count, so naive assignment costs one extra block exactly when
      two slots share an expert. Slots of one token never share (top-k picks
      distinct experts); a pair of slots from different tokens shares with
      probability 1/E under uniform routing. The expected number of shared
      pairs is ``numel * (numel - top_k) / (2E)``; naive runs while it stays
      below one block.

    At E = 128, top_k = 8 that is M <= 2 tokens. vLLM 0.30.0 uses
    ``M * top_k * 4 <= E`` (M <= 4). UNMEASURED: uniform routing is an
    assumption, and neither threshold has a GPU microbench behind it here.
    """
    if numel * block_size > max_padded:
        return False
    return numel * max(numel - top_k, 0) < 2 * num_experts


_NAIVE_ALIGN_CACHE: dict = {}


def _naive_align_constants(numel: int, block_size: int, max_padded: int,
                           device: torch.device):
    """(sorted_ids, num_post) of the naive assignment: row b*block_size holds
    slot b, every other row the sentinel numel. Pure functions of the shape,
    built once per key on the host and copied once. Returns None during
    stream capture on a miss (no H2D copy inside a graph)."""
    key = (numel, block_size, max_padded, str(device))
    hit = _NAIVE_ALIGN_CACHE.get(key)
    if hit is not None:
        return hit
    if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        return None
    sorted_ids = torch.full((max_padded,), numel, dtype=torch.int32)
    sorted_ids[: numel * block_size: block_size] = torch.arange(numel, dtype=torch.int32)
    num_post = torch.tensor([numel * block_size], dtype=torch.int32)
    hit = (sorted_ids.to(device), num_post.to(device))
    _NAIVE_ALIGN_CACHE[key] = hit
    return hit


def _align_fused_tile_shape(num_experts: int):
    """``(E_POW2, TILE_S, budget)`` of the fused kernel's ``[TILE_S, E_POW2]`` tile.
    ``TILE_S * E_POW2`` is ``budget`` elements at every ``num_experts``."""
    e_pow2 = triton.next_power_of_2(num_experts)
    budget = 32 * _ALIGN_FUSED_NUM_WARPS * _ALIGN_FUSED_ELEMS_PER_THREAD
    return e_pow2, max(1, budget // e_pow2), budget


def _moe_align_fused(topk_ids: torch.Tensor, block_size: int, num_experts: int,
                     naive_ok: bool):
    """The default aligner behind ``moe_align_block_size`` (``naive_ok=True``)
    and ``moe_align_block_size_padded`` (``naive_ok=False``).

    Output contract, the same as the vendored path: ``sorted_ids`` is
    ``[numel + E*(block_size-1)]`` int32, ``num_post`` is ``[1]`` int32, the
    first ``num_post / block_size`` entries of ``expert_ids`` are defined, and
    every ``sorted_ids`` row that is not a routed slot holds ``numel``. Ids
    outside ``[0, num_experts)`` get no block (the EP sentinel ``num_experts``
    and the drop arm's folded ids).

    The naive small-M case returns ``expert_ids = topk_ids.reshape(-1)`` (length
    ``numel``, not ``cdiv(max_padded, block_size)``): every entry the GEMM reads
    (blocks below ``num_post / block_size == numel``) exists. It is taken only
    for the base driver, whose ids are all in ``[0, num_experts)``."""
    numel = topk_ids.numel()
    device = topk_ids.device
    max_padded = numel + num_experts * (block_size - 1)
    if naive_ok:
        top_k = topk_ids.shape[-1] if topk_ids.dim() == 2 else 1
        if _naive_block_assignment_ok(numel, top_k, block_size, num_experts, max_padded):
            consts = _naive_align_constants(numel, block_size, max_padded, device)
            if consts is not None:
                expert_ids = topk_ids.reshape(-1)
                if expert_ids.dtype != torch.int32:
                    expert_ids = expert_ids.to(torch.int32)
                return consts[0], expert_ids, consts[1]
    max_blocks = triton.cdiv(max_padded, block_size)
    sorted_ids = torch.empty((max_padded,), dtype=torch.int32, device=device)
    expert_ids = torch.empty((max_blocks,), dtype=torch.int32, device=device)
    num_post = torch.empty((1,), dtype=torch.int32, device=device)
    e_pow2, tile_s, budget = _align_fused_tile_shape(num_experts)
    _align_fused_jit()[(1,)](
        topk_ids.reshape(-1),
        sorted_ids,
        expert_ids,
        num_post,
        numel,
        max_padded,
        max_blocks,
        num_experts=num_experts,
        block_size=block_size,
        E_POW2=e_pow2,
        BS_POW2=triton.next_power_of_2(block_size),
        TILE_S=tile_s,
        TILE_F=budget,
        num_warps=_ALIGN_FUSED_NUM_WARPS,
    )
    return sorted_ids, expert_ids, num_post


# ----------------------------------------------------------------------
# Size dispatch: the fused kernel for few routed slots, the 4-stage path above.
#
# The fused kernel is ONE program on ONE SM. It walks the routed slots twice
# (histogram, scatter) in tiles of TILE_S slots, so its time grows with
# ``tiles = cdiv(numel, TILE_S)``. TILE_S * E_POW2 is ``_ALIGN_FUSED_NUM_WARPS *
# 32 * _ALIGN_FUSED_ELEMS_PER_THREAD`` = 16,384 elements at every num_experts, so
# one tile costs the same at any E. The 4-stage path pays a fixed cost in numel
# (7 launches, and stage 2 and stage 3 each walk num_experts steps serially) and
# only a small one per slot (stages 1 and 4 run num_experts programs, each
# walking cdiv(numel, E) slots). So the fused kernel wins up to a tile count
# and loses above it, and that break-even tile count grows with num_experts.
#
# Measured, Qwen3-30B-A3B on 1x H200 (E = 128, top_k = 8, 48 MoE layers, TILE_S
# = 128): (fused aligner, with three other decode
# fixes) against (4-stage aligner). Planner D per recording
# (server_tnd.log), step time in ms:
#
#   rows  numel  tiles   D before  D after   change
#      1      8      1      8.17     4.99    -3.18
#     32    256      2      9.97     6.97    -3.00
#    128  1,024      8     13.03    11.63    -1.40
#    665  5,320     42     25.2     33.9     +8.70
#
# Above 8 tiles the change grows by 0.297 ms per tile per step (10.10 ms over
# 34 tiles), 6.2 us per tile per layer, and crosses zero at 8 + 1.40 / 0.297 =
# 12.7 tiles (about 1,630 slots, 200 rows). The other three fixes (q/k-norm +
# RoPE, router) cut the step by a constant at every size, so the fused aligner
# alone crosses zero below 12.7 tiles: that is an upper bound. Only D is used
# here. The prompt step (1,024 tokens = 8,192 slots = 64 tiles) is NOT: its
# ``bridge_model_gpu`` ramps inside a cell in both runs, and the plateaus (last
# 60 % of windows) did not move beyond the decode contention the fixes removed
# (c64 80.4 -> 79.9 ms), so the profile does not separate the aligner's cost.
#
# The rule: fused while ``numel <= tiles_max * TILE_S``, with
#
#     tiles_max = max(1, num_experts // _ALIGN_FUSED_EXPERTS_PER_TILE)
#
# At E = 128 it is 8 tiles = 1,024 slots, the largest size the pair measured as
# a net win. The scaling with E follows from the two cost terms above: the tile
# cost is constant in E, the 4-stage fixed cost is linear in E. UNMEASURED: the
# crossover between 8 and 42 tiles (the pair has no point there), the
# aligner-alone crossover (the pair mixes four fixes: split it with the A/B
# arms below), and every E other than 128. The constant 16 is the one number
# fitted: 128 experts / 8 tiles. Gate, next Qwen run: the planner's D(665) back
# at or below 25.2 ms with F kept at <= 5.6 ms (it was 5.532 ms), and the
# plateau (windows after the first 40 % of a cell) of
# ``bridge_model_gpu_own_prompt`` against the same run's arm with
# TND_MOE_ALIGN_LEGACY=1.
#
# An engine-side calibration (time both arms per (E, block_size) at start) is
# NOT done: block_size comes from the per-M config, so the (E, block_size) set
# is not known before the first calls; two EP ranks that time the arms apart
# would capture different graphs; and it cannot be checked without a GPU.
#
# Above the threshold the 4-stage path takes ``numel`` as a run-time argument
# (``_align_runtime_numel``): the constexpr stages compile one pair per new
# routed-slot count (83-102 ms each on an RTX 5090, review-2026-11-19), and a
# prompt step has a new count almost every time. Outputs are bit-equal to the
# constexpr stages (tests/test_moe_align_runtime_numel.py). UNMEASURED: its GPU
# time against the constexpr stages at 8,192 slots; A/B with
# TND_MOE_ALIGN_FUSED_MAX_SLOTS=0 against TND_MOE_ALIGN_LEGACY=1.
#
# TND_MOE_ALIGN_FUSED_MAX_SLOTS=N overrides the threshold for A/B runs (0 sends
# every call to the 4-stage path). Nothing requires it.
# ----------------------------------------------------------------------
_ALIGN_FUSED_EXPERTS_PER_TILE = 16


def _moe_align_fused_max_slots_from_env():
    """``TND_MOE_ALIGN_FUSED_MAX_SLOTS``: unset or empty -> ``None`` (derive the
    threshold); a non-negative integer -> that many slots. Anything else raises."""
    v = os.environ.get("TND_MOE_ALIGN_FUSED_MAX_SLOTS", "").strip()
    if v == "":
        return None
    if not (v.isascii() and v.isdigit()):
        raise ValueError(
            f"TND_MOE_ALIGN_FUSED_MAX_SLOTS={v!r}: expected a non-negative integer or unset")
    return int(v)


# Read once at import; the dispatch reads the module global at call time.
_MOE_ALIGN_FUSED_MAX_SLOTS = _moe_align_fused_max_slots_from_env()


@functools.lru_cache(maxsize=None)
def _align_fused_max_slots(num_experts: int, forced) -> int:
    """Largest routed-slot count the fused kernel serves for ``num_experts``
    (``forced``: the A/B override, or ``None``). Cached: one INFO line per value."""
    if forced is not None:
        logger.info("MoE aligner size dispatch: E=%d, fused up to %d slots "
                    "(TND_MOE_ALIGN_FUSED_MAX_SLOTS), 4-stage above", num_experts, forced)
        return forced
    _, tile_s, _ = _align_fused_tile_shape(num_experts)
    tiles = max(1, num_experts // _ALIGN_FUSED_EXPERTS_PER_TILE)
    logger.info("MoE aligner size dispatch: E=%d, fused up to %d slots (%d tiles of %d), "
                "4-stage with run-time numel above", num_experts, tiles * tile_s, tiles, tile_s)
    return tiles * tile_s


def _use_fused_aligner(numel: int, num_experts: int) -> bool:
    """Whether a call of ``numel`` routed slots takes the fused kernel (or the
    no-kernel small-M path inside it) rather than the 4-stage path."""
    return (not _MOE_ALIGN_LEGACY
            and numel <= _align_fused_max_slots(num_experts, _MOE_ALIGN_FUSED_MAX_SLOTS))


def _align_runtime_numel() -> bool:
    """Stage variant of the 4-stage path. Under ``TND_MOE_ALIGN_LEGACY=1`` (the A/B
    arm) ``TND_MOE_ALIGN_RUNTIME_NUMEL`` decides, as before the fused kernel. Without
    it the path is the size dispatch's large arm: run-time numel."""
    return _MOE_ALIGN_RUNTIME_NUMEL or not _MOE_ALIGN_LEGACY
