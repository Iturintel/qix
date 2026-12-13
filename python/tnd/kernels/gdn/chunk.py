# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
#
# Vendored by TND from fla-org/flash-linear-attention at commit
# fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5, files fla/ops/gated_delta_rule/chunk.py and
# fla/ops/gated_delta_rule/chunk_fwd.py. Forward only: `ChunkGatedDeltaRuleFunction` (autograd),
# its backward, context parallelism (`cp_context`), `disable_recompute`, the Ascend branch and
# the deprecated `transpose_state_layout` / `head_first` arguments are dropped. The public
# function calls the forward pipeline directly, so it never records an autograd graph.

import torch
import triton

from tnd.kernels.gdn._utils import input_guard
from tnd.kernels.gdn.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from tnd.kernels.gdn.chunk_fwd_intra import chunk_gated_delta_rule_fwd_intra
from tnd.kernels.gdn.chunk_o import chunk_fwd_o
from tnd.kernels.gdn.gate import chunk_gate_cumsum_fwd, fused_beta_sigmoid_fwd
from tnd.kernels.gdn.index import prepare_chunk_indices, prepare_chunk_indices_static
from tnd.kernels.gdn.l2norm import l2norm_fwd

# Approximate value of 1/ln(2), used for log/exp base conversion (fla/ops/utils/constant.py).
# Best FP32 approximation: 1.4426950216 (hex 0x3FB8AA3B)
RCP_LN2 = 1.4426950216


def chunk_gated_delta_rule_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_offsets: torch.LongTensor | None = None,
    use_gate_in_kernel: bool = False,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    chunk_size: int = 64,
    use_graph: bool = False,
):
    """The forward pipeline: gate cumsum, intra-chunk solve, state recurrence, output.

    Returns ``(o, final_state, h)``; ``h [B, NT, HV, K, V]`` is the state entering each chunk.
    """
    g = chunk_gate_cumsum_fwd(
        g=g,
        A_log=A_log,
        dt_bias=dt_bias,
        chunk_size=chunk_size,
        scale=RCP_LN2,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        use_gate=use_gate_in_kernel,
        use_graph=use_graph,
    )
    w, u, _ = chunk_gated_delta_rule_fwd_intra(
        k=k,
        v=v,
        g=g,
        beta=beta,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
        use_graph=use_graph,
    )
    h, v_new, final_state = chunk_gated_delta_rule_fwd_h(
        k=k,
        w=w,
        u=u,
        g=g,
        initial_state=initial_state,
        output_final_state=output_final_state,
        chunk_size=chunk_size,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
    )
    o = chunk_fwd_o(
        q=q,
        k=k,
        v=v_new,
        h=h,
        g=g,
        scale=scale,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
        use_graph=use_graph,
    )
    return o, final_state, h


@input_guard
def _chunk_gated_delta_rule_forward(
    q, k, v, g, beta, scale, initial_state, output_final_state, state_v_first, cu_seqlens,
    cu_seqlens_cpu, chunk_indices, use_qk_l2norm_in_kernel, use_gate_in_kernel, A_log, dt_bias,
    use_beta_sigmoid_in_kernel, allow_neg_eigval, chunk_size, return_intermediate_states, use_graph,
):
    if use_qk_l2norm_in_kernel:
        q, _ = l2norm_fwd(q)
        k, _ = l2norm_fwd(k)

    if use_beta_sigmoid_in_kernel:
        beta = fused_beta_sigmoid_fwd(x=beta, scale=2.0 if allow_neg_eigval else 1.0)

    chunk_offsets = None
    if cu_seqlens is not None and use_graph:
        nt_max = triton.cdiv(q.shape[1], chunk_size) + len(cu_seqlens) - 2
        chunk_indices, chunk_offsets = prepare_chunk_indices_static(
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            nt_max=nt_max,
        )
    elif cu_seqlens is not None and chunk_indices is None:
        chunk_indices = prepare_chunk_indices(cu_seqlens=cu_seqlens, chunk_size=chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
    o, final_state, h = chunk_gated_delta_rule_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        use_gate_in_kernel=use_gate_in_kernel,
        A_log=A_log,
        dt_bias=dt_bias,
        chunk_size=chunk_size,
        use_graph=use_graph and cu_seqlens is not None,
    )
    if return_intermediate_states:
        return o.to(q.dtype), final_state, h
    return o.to(q.dtype), final_state


@torch.no_grad()
def chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    return_intermediate_states: bool = False,
    use_graph: bool = False,
    max_num_seqs: int | None = None,
    use_gate_in_kernel: bool = False,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    chunk_size: int = 64,
):
    r"""
    Args:
        q (torch.Tensor):
            queries of shape `[B, T, H, K]`.
        k (torch.Tensor):
            keys of shape `[B, T, H, K]`.
        v (torch.Tensor):
            values of shape `[B, T, HV, V]`.
            GVA (Grouped Value Attention) is applied if `HV > H`, where `HV` must be divisible by `H`.
        g (torch.Tensor):
            (forget) gating tensor of shape `[B, T, HV]`.
            When `use_gate_in_kernel=False` (default), `g` should be in log space (pre-computed decay).
            When `use_gate_in_kernel=True`, `g` is the raw input before gate activation;
            the kernel fuses `-exp(A_log) * softplus(g + dt_bias)` + chunk cumsum internally.
        beta (torch.Tensor):
            betas of shape `[B, T, HV]`.
        scale (float, Optional):
            Scale factor for the RetNet attention scores.
            If not provided, it will default to `1 / sqrt(K)`. Default: `None`.
        initial_state (torch.Tensor, Optional):
            Initial state of shape `[N, HV, K, V]` for `N` input sequences.
            For equal-length input sequences, `N` equals the batch size `B`.
            Default: `None`.
        output_final_state (bool, Optional):
            Whether to output the final state of shape `[N, HV, K, V]` (fp32). Default: `False`.
        use_qk_l2norm_in_kernel (bool, Optional):
            Whether to apply L2norm to the q/k tensor internally. Default: `False`.
        use_beta_sigmoid_in_kernel (bool, Optional):
            Whether to apply `sigmoid(beta)` before launching the chunk kernel. Default: `False`.
        allow_neg_eigval (bool, Optional):
            Scale `beta` to `[0, 2)`; requires `use_beta_sigmoid_in_kernel=True`. Default: `False`.
        state_v_first (bool, Optional):
            Store the recurrent state in V-first ``[V, K]`` layout instead of the default ``[K, V]``. Default: ``False``.
        cu_seqlens (torch.LongTensor, Optional):
            Cumulative sequence lengths of shape `[N+1]`, consistent with the FlashAttention API.
        cu_seqlens_cpu (torch.LongTensor, Optional):
            A host copy of `cu_seqlens`; building the chunk index from it avoids a device sync.
        chunk_indices (torch.LongTensor, Optional):
            Pre-computed chunk indices for variable-length inputs. Default: `None`.
        return_intermediate_states (bool, Optional):
            Return the recurrent state entering each chunk as a third output. Default: `False`.
        use_graph (bool, Optional):
            Build a fixed-shape varlen chunk list on-device for graph capture.
            Pad `cu_seqlens` with zero-length tail sequences to `max_num_seqs + 1` entries and shape
            `initial_state` as `[max_num_seqs, ...]`; output rows past `cu_seqlens[-1]` are undefined.
            Not with `chunk_indices`. Default: `False`.
        max_num_seqs (int, Optional):
            Static upper bound of the sequence count used together with `use_graph`.
        use_gate_in_kernel (bool, Optional):
            Compute the log-space GDN decay inside the cumsum kernel; needs `A_log`. Default: `False`.
        A_log (torch.Tensor, Optional):
            Decay parameter of shape `[HV]`. Required when `use_gate_in_kernel=True`.
        dt_bias (torch.Tensor, Optional):
            Bias added to `g` before activation, of shape `[HV]`. Only used with `use_gate_in_kernel=True`.
        chunk_size (int, Optional):
            Only 64 is vendored. Default: 64.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, T, HV, V]`, in `q`'s dtype.
        final_state (torch.Tensor):
            Final state of shape `[N, HV, K, V]` if `output_final_state=True` else `None`.
    """
    if beta.shape != v.shape[:3]:
        raise ValueError(f"beta must have shape [B, T, HV]={list(v.shape[:3])}, got {list(beta.shape)}.")
    if q.shape[2] != k.shape[2]:
        raise ValueError(
            f"q and k must have the same number of heads, "
            f"but got q.shape[2]={q.shape[2]} and k.shape[2]={k.shape[2]}"
        )
    H, HV = q.shape[2], v.shape[2]
    if HV % H != 0:
        raise ValueError(
            f"For GVA, num_v_heads (HV={HV}) must be evenly divisible by "
            f"num_heads (H={H}), but got HV % H = {HV % H}"
        )
    if chunk_size != 64:
        raise ValueError(f"only chunk_size=64 is vendored, got {chunk_size}.")
    if use_graph and chunk_indices is not None:
        raise NotImplementedError('GDN graph mode does not take precomputed chunk_indices.')
    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`."
                f"Please flatten variable-length inputs before processing.",
            )
        if initial_state is not None and initial_state.shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                f"The number of initial states is expected to be equal to the number of input sequences, "
                f"i.e., {len(cu_seqlens) - 1} rather than {initial_state.shape[0]}.",
            )
        if use_graph and max_num_seqs is not None and len(cu_seqlens) - 1 != max_num_seqs:
            raise ValueError(
                f"cu_seqlens must be padded with zero-length tail sequences to max_num_seqs + 1 entries, "
                f"got {len(cu_seqlens) - 1} sequences with max_num_seqs={max_num_seqs}.",
            )
    if use_gate_in_kernel and A_log is None:
        raise ValueError('A_log must be provided when use_gate_in_kernel=True.')
    if not use_gate_in_kernel:
        A_log, dt_bias = None, None
    if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
        raise ValueError('`allow_neg_eigval=True` requires `use_beta_sigmoid_in_kernel=True`.')

    if scale is None:
        scale = k.shape[-1] ** -0.5
    return _chunk_gated_delta_rule_forward(
        q, k, v, g, beta, scale, initial_state, output_final_state, state_v_first, cu_seqlens,
        cu_seqlens_cpu, chunk_indices, use_qk_l2norm_in_kernel, use_gate_in_kernel, A_log, dt_bias,
        use_beta_sigmoid_in_kernel, allow_neg_eigval, chunk_size, return_intermediate_states, use_graph,
    )


chunk_gdn = chunk_gated_delta_rule
