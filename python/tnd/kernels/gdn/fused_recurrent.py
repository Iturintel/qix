# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

#
# Vendored by TND from fla-org/flash-linear-attention at commit
# fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5, file fla/ops/gated_delta_rule/fused_recurrent.py.
# Forward only: the autograd function (its backward raised NotImplementedError) is dropped and
# the public function calls the forward launcher directly. Upstream does not autotune this
# kernel; its BV rule moved to `configs.fused_recurrent` unchanged.
# Added by TND: `state_read_indices`, `state_write_indices` and `state_keep` (see the docstring of
# `fused_recurrent_gated_delta_rule`). They make each row read its state from, and write it back
# to, a slot of a state pool in place, as vLLM's `ssm_state_indices` does, so the decode path needs
# no gather and no scatter of the state. Also `row_frozen` (2026-12-17): a row whose flag is
# nonzero keeps its state (decay 0, beta 0) and only reads its output, for a decode step that is
# run again after its state was already advanced (`tnd.kernels.gdn.conv_decode`).

import warnings

import torch
import triton
import triton.language as tl

from tnd.kernels.gdn import configs
from tnd.kernels.gdn._utils import assert_inference_only, input_guard
from tnd.kernels.gdn.op import exp
from tnd.kernels.gdn.softplus import softplus


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'USE_GK': lambda args: args['gk'] is not None,
    'USE_GV': lambda args: args['gv'] is not None,
    'USE_INITIAL_STATE': lambda args: args['h0'] is not None,
    'STORE_FINAL_STATE': lambda args: args['ht'] is not None,
    'USE_STATE_INDICES': lambda args: args['state_read_indices'] is not None,
    'USE_STATE_KEEP': lambda args: args['state_keep'] is not None,
    'USE_ROW_FROZEN': lambda args: args['row_frozen'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
    'USE_GATE_IN_KERNEL': lambda args: args['A_log'] is not None,
    'HAS_DT_BIAS': lambda args: args['dt_bias'] is not None,
})
@triton.jit(do_not_specialize=['T'])
def fused_recurrent_gated_delta_rule_fwd_kernel(
    q,
    k,
    v,
    g,
    gk,
    gv,
    beta,
    A_log,
    dt_bias,
    o,
    h0,
    ht,
    cu_seqlens,
    state_read_indices,
    state_write_indices,
    state_keep,
    row_frozen,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_GV: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    IS_BETA_HEADWISE: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    USE_STATE_INDICES: tl.constexpr,
    USE_STATE_KEEP: tl.constexpr,
    USE_ROW_FROZEN: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GATE_IN_KERNEL: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    APPLY_BETA_SIGMOID: tl.constexpr,
    ALLOW_NEG_EIGVAL: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    NV = tl.cdiv(V, BV)
    i_v, i_nh = pid % NV, (pid // NV).to(tl.int64)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)

    # Element offset of this program's [K, V] state inside `h0` (read) and `ht` (written). Without
    # indices, row `i_n` owns row `i_n` of both. With indices, it reads slot `state_read_indices[i_n]`
    # and writes slot `state_write_indices[i_n]` of a pool `[slots, HV, K, V]`. A negative index marks
    # a padded row: the program returns before any load or store, so `o` stays unwritten for it.
    if USE_STATE_INDICES:
        i_slot_r = tl.load(state_read_indices + i_n).to(tl.int64)
        i_slot_w = tl.load(state_write_indices + i_n).to(tl.int64)
        if i_slot_r < 0:
            return
        if i_slot_w < 0:
            return
        base_h0 = (i_slot_r * HV + i_hv) * K*V
        base_ht = (i_slot_w * HV + i_hv) * K*V
    else:
        base_h0 = i_nh * K*V
        base_ht = base_h0

    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_n * T, i_n * T + T
    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)

    p_q = q + (bos * H + i_h) * K + o_k
    p_k = k + (bos * H + i_h) * K + o_k
    p_v = v + (bos * HV + i_hv) * V + o_v
    if USE_G:
        p_g = g + bos * HV + i_hv
    if USE_GK:
        p_gk = gk + (bos * HV + i_hv) * K + o_k
    if USE_GV:
        p_gv = gv + (bos * HV + i_hv) * V + o_v
    if IS_BETA_HEADWISE:
        p_beta = beta + bos * HV + i_hv
    else:
        p_beta = beta + (bos * HV + i_hv) * V + o_v

    p_o = o + (bos * HV + i_hv) * V + o_v

    mask_k = o_k < K
    mask_v = o_v < V
    if STATE_V_FIRST:
        mask_h = mask_v[:, None] & mask_k[None, :]
    else:
        mask_h = mask_k[:, None] & mask_v[None, :]

    if STATE_V_FIRST:
        b_h = tl.zeros([BV, BK], dtype=tl.float32)
    else:
        b_h = tl.zeros([BK, BV], dtype=tl.float32)
    if USE_INITIAL_STATE:
        if STATE_V_FIRST:
            p_h0 = h0 + base_h0 + o_v[:, None] * K + o_k[None, :]
        else:
            p_h0 = h0 + base_h0 + o_k[:, None] * V + o_v[None, :]
        if USE_STATE_KEEP:
            # `state_keep[i_n] == 0`: the row starts from a zero state. The slot is not read, so
            # whatever it holds (a recycled slot, the trash slot) cannot reach the row. A scalar
            # branch, not `mask_h & (b_keep != 0)`: the Triton interpreter refuses `&` between a
            # block mask and a scalar compare (kernel pre-flight, 2026-12-16), and the branch is
            # uniform across the program on a GPU.
            b_keep = tl.load(state_keep + i_n).to(tl.float32)
            if b_keep != 0:
                b_h += b_keep * tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)
        else:
            b_h += tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    if USE_ROW_FROZEN:
        b_frozen = tl.load(row_frozen + i_n) != 0
    for _ in tl.range(0, T):
        b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32)
        b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
        if USE_QK_L2NORM_IN_KERNEL:
            b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
            b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
        b_q = b_q * scale
        if IS_BETA_HEADWISE:
            b_beta = tl.load(p_beta).to(tl.float32)
        else:
            b_beta = tl.load(p_beta, mask=mask_v, other=0).to(tl.float32)
        if APPLY_BETA_SIGMOID:
            b_beta = tl.sigmoid(b_beta)
            if ALLOW_NEG_EIGVAL:
                b_beta = b_beta * 2

        if USE_G:
            b_g = tl.load(p_g).to(tl.float32)
            if USE_GATE_IN_KERNEL:
                b_A = tl.load(A_log + i_hv).to(tl.float32)
                if HAS_DT_BIAS:
                    b_g = b_g + tl.load(dt_bias + i_hv).to(tl.float32)
                b_g = -exp(b_A) * softplus(b_g)
            if USE_ROW_FROZEN:
                b_g = tl.where(b_frozen, 0.0, b_g)
            b_h *= exp(b_g)

        if USE_GK:
            b_gk = tl.load(p_gk, mask=mask_k, other=0).to(tl.float32)
            if STATE_V_FIRST:
                b_h *= exp(b_gk[None, :])
            else:
                b_h *= exp(b_gk[:, None])

        if USE_GV:
            b_gv = tl.load(p_gv, mask=mask_v, other=0).to(tl.float32)
            if STATE_V_FIRST:
                b_h *= exp(b_gv[:, None])
            else:
                b_h *= exp(b_gv[None, :])

        if USE_ROW_FROZEN:
            b_beta = tl.where(b_frozen, 0.0, b_beta)
        if STATE_V_FIRST:
            b_v = b_beta * (b_v - tl.sum(b_h * b_k[None, :], 1))
            b_h += b_v[:, None] * b_k[None, :]
            b_o = tl.sum(b_h * b_q[None, :], 1)
        else:
            b_v = b_beta * (b_v - tl.sum(b_h * b_k[:, None], 0))
            b_h += b_k[:, None] * b_v
            b_o = tl.sum(b_h * b_q[:, None], 0)
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

        p_q += H*K
        p_k += H*K
        p_v += HV*V
        if USE_G:
            p_g += HV
        if USE_GK:
            p_gk += HV*K
        if USE_GV:
            p_gv += HV*V
        p_beta += HV * (1 if IS_BETA_HEADWISE else V)
        p_o += HV*V

    if STORE_FINAL_STATE:
        if STATE_V_FIRST:
            p_ht = ht + base_ht + o_v[:, None] * K + o_k[None, :]
        else:
            p_ht = ht + base_ht + o_k[:, None] * V + o_v[None, :]
        tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)


@input_guard
def fused_recurrent_gated_delta_rule_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    gv: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    scale: float = None,
    initial_state: torch.Tensor = None,
    output_final_state: bool = False,
    inplace_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    out: torch.Tensor | None = None,
    state_read_indices: torch.Tensor | None = None,
    state_write_indices: torch.Tensor | None = None,
    state_keep: torch.Tensor | None = None,
    row_frozen: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, H, K, V = *k.shape, v.shape[-1]
    HV = v.shape[2]
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    indexed = state_read_indices is not None
    if indexed != (state_write_indices is not None):
        raise ValueError('`state_read_indices` and `state_write_indices` must be passed together.')
    if indexed:
        if initial_state is None or not inplace_final_state:
            raise ValueError('`state_read_indices` needs `initial_state` (the state pool) and '
                             '`inplace_final_state=True`.')
        state_shape = (HV, V, K) if state_v_first else (HV, K, V)
        if tuple(initial_state.shape[1:]) != state_shape:
            raise ValueError(f'The state pool must be `[slots, {HV}, {state_shape[1]}, {state_shape[2]}]`, '
                             f'got {tuple(initial_state.shape)}.')
        for name, t in (('state_read_indices', state_read_indices),
                        ('state_write_indices', state_write_indices)):
            if t.dtype not in (torch.int32, torch.int64) or tuple(t.shape) != (N,):
                raise ValueError(f'`{name}` must be an int32 or int64 tensor of shape [{N}], '
                                 f'got {t.dtype} {tuple(t.shape)}.')
    if state_keep is not None and (not indexed or tuple(state_keep.shape) != (N,)):
        raise ValueError(f'`state_keep` goes with the state indices and has shape [{N}].')
    if row_frozen is not None and tuple(row_frozen.shape) != (N,):
        raise ValueError(f'`row_frozen` has shape [{N}], got {tuple(row_frozen.shape)}.')
    BK = triton.next_power_of_2(K)
    cfg = configs.fused_recurrent(q.device, K, V, state_v_first, gk is not None, gv is not None)
    BV = cfg.pop('BV')
    NV = triton.cdiv(V, BV)

    if out is None:
        o = torch.empty_like(v)
    else:
        assert_inference_only(q, k, v, g, gk, beta, initial_state)
        assert out.shape == v.shape
        assert out.is_contiguous()
        o = out
    if inplace_final_state:
        assert_inference_only(q, k, v, g, gk, beta, initial_state)
        assert initial_state is not None, 'inplace_final_state=True requires an initial_state'
        assert initial_state.is_contiguous()
        # Each program loads its slice of h0 before storing the same slice of ht, so they can alias.
        # With state indices a program stores slot `write[i]`, which another program may still
        # read as its `read[j]`: the caller must keep every `write[i]` out of every `read[j]`, `j != i`.
        final_state = initial_state
    elif output_final_state:
        if state_v_first:
            final_state = q.new_empty(N, HV, V, K, dtype=torch.float32)
        else:
            final_state = q.new_empty(N, HV, K, V, dtype=torch.float32)
    else:
        final_state = None

    grid = (NV * N * HV,)
    if T == 0 or N == 0:
        return o, final_state
    fused_recurrent_gated_delta_rule_fwd_kernel[grid](
        q=q,
        k=k,
        v=v,
        g=g,
        gk=gk,
        gv=gv,
        beta=beta,
        A_log=A_log,
        dt_bias=dt_bias,
        o=o,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        state_read_indices=state_read_indices,
        state_write_indices=state_write_indices,
        state_keep=state_keep,
        row_frozen=row_frozen,
        scale=scale,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        IS_BETA_HEADWISE=beta.ndim != v.ndim,
        STATE_V_FIRST=state_v_first,
        APPLY_BETA_SIGMOID=use_beta_sigmoid_in_kernel,
        ALLOW_NEG_EIGVAL=allow_neg_eigval,
        **cfg,
    )
    return o, final_state


def fused_recurrent_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    gv: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    scale: float = None,
    initial_state: torch.Tensor = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    inplace_final_state: bool = False,
    out: torch.Tensor | None = None,
    state_read_indices: torch.Tensor | None = None,
    state_write_indices: torch.Tensor | None = None,
    state_keep: torch.Tensor | None = None,
    row_frozen: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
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
            g (decays) of shape `[B, T, HV]`. Default: `None`.
            When `use_gate_in_kernel=False` (default), `g` must be in log space (pre-computed decay).
            When `use_gate_in_kernel=True`, `g` is the raw pre-activation input; the kernel fuses
            `-exp(A_log) * softplus(g + dt_bias)` internally per step.
        gk (torch.Tensor):
            gk (decays) of shape `[B, T, HV, K]`. Default: `None`.
        gv (torch.Tensor):
            gv (decays) of shape `[B, T, HV, V]`. Default: `None`.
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
            Whether to output the final state of shape `[N, HV, K, V]`. Default: `False`.
        use_qk_l2norm_in_kernel (bool, Optional):
            Whether to use L2 normalization in the kernel. Default: `False`.
        use_gate_in_kernel (bool):
            Whether to compute the log-space GDN decay internally.
            When `True`, `g` is the raw input and `A_log` must be provided; the kernel fuses
            gate activation into the recurrence. Default: `False`.
        A_log (torch.Tensor, Optional):
            Decay parameter of shape `[HV]`. Required when `use_gate_in_kernel=True`.
        dt_bias (torch.Tensor, Optional):
            Bias added to `g` before activation, of shape `[HV]`.
            Only used when `use_gate_in_kernel=True`.
        use_beta_sigmoid_in_kernel (bool, Optional):
            Whether to apply `torch.sigmoid(beta)` inside the kernel.
            - If `True`, the passed `beta` acts as the raw beta logits.
            - If `False`, `beta` is expected to already be in post-sigmoid space.
            Default: `False`.
        allow_neg_eigval (bool, Optional):
            Whether to allow negative eigenvalues by scaling `beta` to `[0, 2)`.
            Only takes effect together with `use_beta_sigmoid_in_kernel=True`, in which case
            the kernel computes `2 * sigmoid(beta)` instead of `sigmoid(beta)`. Default: `False`.
        state_v_first (bool, Optional):
            Store the recurrent state in V-first ``[V, K]`` layout instead of the default ``[K, V]``. Default: ``False``.
        cu_seqlens (torch.LongTensor):
            Cumulative sequence lengths of shape `[N+1]` used for variable-length training,
            consistent with the FlashAttention API.
        inplace_final_state (bool, Optional):
            Write the final state over `initial_state` (inference only). Default: `False`.
        out (torch.Tensor, Optional):
            Preallocated contiguous output of shape `[B, T, HV, V]` (inference only). Default: `None`.
        state_read_indices (torch.Tensor, Optional):
            TND addition. Int32 or int64 tensor of shape `[N]`: sequence `i` starts from slot
            `state_read_indices[i]` of `initial_state`, which is then a contiguous pool of shape
            `[slots, HV, K, V]` and not one state per sequence. Needs `inplace_final_state=True` and
            `state_write_indices`. A negative index marks a padded sequence: the kernel skips it and
            leaves its `o` unwritten. An index at or past `slots` is not checked (that needs a device
            sync); the caller keeps every index in range. Default: `None` (sequence `i` uses row `i`).
        state_write_indices (torch.Tensor, Optional):
            TND addition. Int32 or int64 tensor of shape `[N]`: sequence `i` stores its final state to
            slot `state_write_indices[i]` of `initial_state`. It can differ from the read slot. Two
            sequences can share a write slot only when that slot's content does not matter (TND's
            trash slot). The kernel reads and writes in place with no ordering between programs, so
            no write slot of one sequence may be the read slot of another: the gather-then-scatter
            path reads every state before any store, this one does not.
        state_keep (torch.Tensor, Optional):
            TND addition. Tensor of shape `[N]`, float or int, used with the state indices. The slot
            state is multiplied by `state_keep[i]` as it is loaded. `0` starts the sequence from a zero
            state and the slot is not read at all, so a recycled slot's content (NaN included) cannot
            reach it. Default: `None` (every sequence keeps its slot state).
        row_frozen (torch.Tensor, Optional):
            TND addition. Tensor of shape `[N]`: a nonzero entry runs that sequence with decay 0 and
            beta 0, so its state is stored back unchanged and its output reads the stored state. For
            a decode step run again after the state already holds it. Default: `None`.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, T, HV, V]`.
        final_state (torch.Tensor):
            Final state of shape `[N, HV, K, V]` if `output_final_state=True` else `None`.

    Examples::
        >>> import torch
        >>> import torch.nn.functional as F
        >>> from einops import rearrange
        >>> from tnd.kernels.gdn import fused_recurrent_gated_delta_rule
        # inputs with equal lengths
        >>> B, T, H, HV, K, V = 4, 2048, 4, 8, 512, 512
        >>> q = torch.randn(B, T, H, K, device='cuda')
        >>> k = F.normalize(torch.randn(B, T, H, K, device='cuda'), p=2, dim=-1)
        >>> v = torch.randn(B, T, HV, V, device='cuda')
        >>> g = F.logsigmoid(torch.rand(B, T, HV, device='cuda'))
        >>> beta = torch.rand(B, T, HV, device='cuda').sigmoid()
        >>> h0 = torch.randn(B, HV, K, V, device='cuda')
        >>> o, ht = fused_recurrent_gated_delta_rule(
            q=q, k=k, v=v, g=g, beta=beta,
            initial_state=h0,
            output_final_state=True
        )
        # for variable-length inputs, the batch size `B` is expected to be 1 and `cu_seqlens` is required
        >>> q, k, v, g, beta = map(lambda x: rearrange(x, 'b t ... -> 1 (b t) ...'), (q, k, v, g, beta))
        # for a batch with 4 sequences, `cu_seqlens` with 5 start/end positions are expected
        >>> cu_seqlens = q.new_tensor([0, 2048, 4096, 6144, 8192], dtype=torch.long)
        >>> o, ht = fused_recurrent_gated_delta_rule(
            q=q, k=k, v=v, g=g, beta=beta,
            initial_state=h0,
            output_final_state=True,
            cu_seqlens=cu_seqlens
        )
    """
    if 'transpose_state_layout' in kwargs:
        if state_v_first:
            raise ValueError('Cannot pass both `state_v_first` and the deprecated `transpose_state_layout`.')
        warnings.warn(
            '`transpose_state_layout` is deprecated and renamed to `state_v_first`.',
            DeprecationWarning,
            stacklevel=2,
        )
        state_v_first = kwargs.pop('transpose_state_layout')
    if kwargs:
        raise TypeError(f"Unexpected keyword argument(s): {', '.join(sorted(kwargs))}")

    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`."
                f"Please flatten variable-length inputs before processing.",
            )
        if (initial_state is not None and state_read_indices is None
                and initial_state.shape[0] != len(cu_seqlens) - 1):
            raise ValueError(
                f"The number of initial states is expected to be equal to the number of input sequences, "
                f"i.e., {len(cu_seqlens) - 1} rather than {initial_state.shape[0]}.",
            )
    H, HV = k.shape[2], v.shape[2]
    if HV % H != 0:
        raise ValueError(
            f"For GVA, num_v_heads (HV={HV}) must be evenly divisible by "
            f"num_heads (H={H}), but got HV % H = {HV % H}"
        )
    if state_read_indices is not None and initial_state is not None and not initial_state.is_contiguous():
        # The launcher's `input_guard` would copy a non-contiguous pool and the kernel would write
        # the copy, so every slot update would be lost without an error.
        raise ValueError('With state indices `initial_state` is written in place and must be contiguous.')
    if scale is None:
        scale = k.shape[-1] ** -0.5
    if beta is None:
        beta = torch.ones_like(v[..., 0])
    if use_gate_in_kernel:
        if A_log is None:
            raise ValueError('`A_log` must be provided when `use_gate_in_kernel=True`.')
        if g is None:
            raise ValueError('`g` (raw pre-activation) must be provided when `use_gate_in_kernel=True`.')
    else:
        A_log = None
        dt_bias = None
    if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
        raise ValueError('`allow_neg_eigval=True` requires `use_beta_sigmoid_in_kernel=True`.')

    o, final_state = fused_recurrent_gated_delta_rule_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        gk=gk,
        gv=gv,
        beta=beta,
        A_log=A_log,
        dt_bias=dt_bias,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        inplace_final_state=inplace_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        out=out,
        state_read_indices=state_read_indices,
        state_write_indices=state_write_indices,
        state_keep=state_keep,
        row_frozen=row_frozen,
    )
    return o, final_state


fused_recurrent_gdn = fused_recurrent_gated_delta_rule
