# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
#
# Vendored by TND from fla-org/flash-linear-attention at commit
# fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5, file fla/ops/common/gate.py. Kept: the beta-sigmoid
# forward and the scalar (`[B, T, H]`) fused gate + chunk-local cumsum forward. Dropped: the
# vector variant, every backward kernel and the autograd wrappers. Modified: `fla_cache_autotune`
# is replaced by a fixed config from `configs.py`.

import torch
import triton
import triton.language as tl

from tnd.kernels.gdn import configs
from tnd.kernels.gdn.cumsum import chunk_local_cumsum
from tnd.kernels.gdn.index import prepare_chunk_indices
from tnd.kernels.gdn.op import exp, unflatten_program_id
from tnd.kernels.gdn.softplus import softplus


@triton.jit
def fused_beta_sigmoid_fwd_kernel(
    x,
    y,
    scale,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    mask = offs < n_elements
    b_x = tl.load(x + offs, mask=mask, other=0).to(tl.float32)
    b_y = scale * tl.sigmoid(b_x)
    tl.store(y + offs, b_y.to(y.dtype.element_ty), mask=mask)


# Upstream's fixed launch values; this kernel is not autotuned upstream.
_BETA_SIGMOID_BLOCK_SIZE = 2048
_BETA_SIGMOID_NUM_WARPS = 8


def fused_beta_sigmoid_fwd(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """``scale * sigmoid(x)`` in fp32."""
    x = x.contiguous()
    y = torch.empty_like(x, dtype=torch.float32)
    n_elements = x.numel()
    if n_elements == 0:
        return y
    grid = (triton.cdiv(n_elements, _BETA_SIGMOID_BLOCK_SIZE),)
    fused_beta_sigmoid_fwd_kernel[grid](
        x,
        y,
        scale,
        n_elements,
        BLOCK_SIZE=_BETA_SIGMOID_BLOCK_SIZE,
        num_warps=_BETA_SIGMOID_NUM_WARPS,
    )
    return y


@triton.heuristics({
    'USE_A': lambda args: args['A_log'] is not None,
    'USE_BIAS': lambda args: args['dt_bias'] is not None,
    'USE_SCALE': lambda args: args['scale'] is not None,
    'USE_LOWER_BOUND': lambda args: args['lower_bound'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.jit(do_not_specialize=['T'])
def chunk_gate_cumsum_fwd_scalar_kernel(
    g,
    A_log,
    dt_bias,
    o,
    scale,
    cu_seqlens,
    chunk_indices,
    lower_bound,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    BT: tl.constexpr,
    REVERSE: tl.constexpr,
    USE_A: tl.constexpr,
    USE_BIAS: tl.constexpr,
    USE_SCALE: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GRAPH: tl.constexpr = False,
):
    i_bh, i_t = unflatten_program_id(B * H)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        if USE_GRAPH and i_n < 0:
            return
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    # reverse load/store indices so reverse cumsum reuses the faster forward tl.cumsum path
    if REVERSE:
        o_t = i_t * BT + (BT - 1 - tl.arange(0, BT))
    else:
        o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    p_g = g + bos * H + i_h + o_t * H
    p_o = o + bos * H + i_h + o_t * H

    # [BT]
    b_g = tl.load(p_g, mask=m_t, other=0.0).to(tl.float32)
    if USE_BIAS:
        b_g = b_g + tl.load(dt_bias + i_h).to(tl.float32)
    if USE_A:
        b_A = exp(tl.load(A_log + i_h).to(tl.float32))
    else:
        b_A = 1.0
    if not USE_LOWER_BOUND:
        b_gate = -b_A * softplus(b_g)
    else:
        b_gate = lower_bound * tl.sigmoid(b_A * b_g)
    if REVERSE:
        b_gate = tl.where(m_t, b_gate, 0.0)

    b_o = tl.cumsum(b_gate, axis=0)
    if USE_SCALE:
        b_o *= scale
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_t)


def chunk_gate_cumsum_fwd(
    g: torch.Tensor,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    chunk_size: int = 64,
    scale: float | None = None,
    lower_bound: float | None = None,
    reverse: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    output_dtype: torch.dtype | None = torch.float,
    use_gate: bool = True,
    use_graph: bool = False,
) -> torch.Tensor:
    r"""
    Fused gate activation and chunk-local cumulative sum for `[B, T, H]` inputs.
    Delegates to `chunk_local_cumsum` when `use_gate=False`.

    With `use_gate=True` the gate is ``-exp(A_log) * softplus(g + dt_bias)`` per head.
    """
    if not use_gate:
        return chunk_local_cumsum(
            g=g,
            chunk_size=chunk_size,
            reverse=reverse,
            scale=scale,
            cu_seqlens=cu_seqlens,
            output_dtype=output_dtype,
            chunk_indices=chunk_indices,
            use_graph=use_graph,
        )
    if cu_seqlens is not None:
        assert g.shape[0] == 1, "Only batch size 1 is supported when cu_seqlens are provided"
    assert chunk_size == 2 ** (chunk_size.bit_length() - 1), "chunk_size must be a power of 2"
    if g.ndim != 3:
        raise ValueError(f"Unsupported input shape {tuple(g.shape)}, expected (B, T, H)")

    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    B, T, H = g.shape[:3]
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    o = (torch.zeros_like if use_graph else torch.empty_like)(g, dtype=output_dtype or g.dtype)
    if NT == 0:
        return o

    chunk_gate_cumsum_fwd_scalar_kernel[(B * H * NT,)](
        g=g,
        A_log=A_log,
        dt_bias=dt_bias,
        o=o,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        lower_bound=lower_bound,
        T=T,
        B=B,
        H=H,
        BT=BT,
        REVERSE=reverse,
        USE_GRAPH=use_graph,
        **configs.cumsum_scalar(g.device),
    )
    return o
