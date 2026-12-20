# TND kernel (not vendored). The second of the two launches a Gated DeltaNet layer needs on a
# decode-only step of `Qwen3XGatedDeltaNet.forward` (`python/tnd/models/qwen3_x_moe.py`). The first
# is `conv_decode.conv_decode_update` (the causal conv window update). This one takes the conv
# output and runs the rest of the layer's core:
#
#   gates from the raw b and a columns -> state decay -> delta-rule update -> output
#   -> cast to the model dtype -> gated RMSNorm -> `applied` mark
#
# It replaces four launches of the earlier decode path: `fused_recurrent_gated_delta_rule` (with
# `use_gate_in_kernel`), the `applied` `index_copy_`, `core.to(dtype)` and `rmsnorm_gated`. It reads z,
# b and a in place from the merged input projection, so the split of that projection costs no copy
# and no launch.
#
# The kernel is the T = 1 case of `fused_recurrent.fused_recurrent_gated_delta_rule_fwd_kernel`
# (fla-org/flash-linear-attention, MIT) with its indexed-state, `state_keep` and frozen-row
# semantics, plus the norm epilogue. SGLang's `fused_sigmoid_gating_delta_rule_update`
# (`python/sglang/kernels/ops/attention/linear/fused_sigmoid_gating_recurrent.py`, Apache-2.0) fuses
# the same gates into the recurrence but leaves the norm to a separate kernel.
#
# One program owns one (row, value head) and the whole value dimension (``BV = next_pow2(V)``): the
# gated norm reduces over V, so the program must hold the full output vector. The recurrent kernel it
# replaces splits V into blocks of 8 or 16 and has V / BV times as many programs.

import torch
import triton
import triton.language as tl

from tnd.kernels.gdn.op import exp
from tnd.kernels.gdn.softplus import softplus


@triton.jit(do_not_specialize=['n'])
def _fused_gdn_decode_kernel(
    qkv,            # `conv_decode_update`'s output: q [n, KEY_DIM], then k [n, KEY_DIM], then v [n, VALUE_DIM]
    proj,           # [>= n, stride_proj] merged projection; z, b and a are read in place at Z_OFF, B_OFF, A_OFF
    state,          # [slots, HV, K, V] the layer's recurrent state pool, updated in place
    read_idx,       # [n] slot each row reads
    write_idx,      # [n] slot each row writes
    fresh,          # [n] 0: the row starts a sequence (zero state, the slot is not read)
    applied,        # [slots] last position folded into each slot; set to `pos` for each written slot
    pos,            # [n] position of each row's token, int32 or int64
    done,           # [n] int32, from `conv_decode_update`: 1 when the slot already holds `pos`
    A_log,          # [HV]
    dt_bias,        # [HV]
    norm_w,         # [V] gated RMSNorm weight
    out,            # [n, VALUE_DIM] the input of out_proj, in the model dtype
    n,
    stride_proj,
    scale,
    eps,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    Z_OFF: tl.constexpr,
    B_OFF: tl.constexpr,
    A_OFF: tl.constexpr,
):
    KEY_DIM = H * K
    VALUE_DIM = HV * V
    pid = tl.program_id(0).to(tl.int64)
    i_n, i_hv = pid // HV, pid % HV
    i_h = i_hv // (HV // H)

    slot_r = tl.load(read_idx + i_n).to(tl.int64)
    slot_w = tl.load(write_idx + i_n).to(tl.int64)
    b_keep = tl.load(fresh + i_n).to(tl.float32)
    # `done` comes from the conv launch. Reading `applied[slot_r]` here would race with the
    # `applied[slot_w]` store of the row's other programs.
    b_frozen = tl.load(done + i_n) != 0

    o_k = tl.arange(0, BK)
    o_v = tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]

    # The state starts from the slot, scaled by `fresh`. `fresh == 0` must not read the slot at all
    # (a recycled slot can hold NaN), so this is a scalar branch, not a mask (the Triton
    # interpreter refuses `&` between a block mask and a scalar compare).
    b_h = tl.zeros([BK, BV], dtype=tl.float32)
    if b_keep != 0:
        p_h0 = state + (slot_r * HV + i_hv) * K * V + o_k[:, None] * V + o_v[None, :]
        b_h += b_keep * tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    b_q = tl.load(qkv + i_n * KEY_DIM + i_h * K + o_k, mask=mask_k, other=0).to(tl.float32)
    b_k = tl.load(qkv + n * KEY_DIM + i_n * KEY_DIM + i_h * K + o_k, mask=mask_k, other=0).to(tl.float32)
    b_v = tl.load(qkv + 2 * n * KEY_DIM + i_n * VALUE_DIM + i_hv * V + o_v, mask=mask_v, other=0).to(tl.float32)
    b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
    b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
    b_q = b_q * scale

    # The gates. A frozen row (`done`: the step is run again) gets decay exp(0) = 1 and write
    # strength 0, so its state is stored back unchanged and its output reads the stored state.
    p_row = proj + i_n * stride_proj
    b_beta = tl.sigmoid(tl.load(p_row + B_OFF + i_hv).to(tl.float32))
    b_g = tl.load(p_row + A_OFF + i_hv).to(tl.float32) + tl.load(dt_bias + i_hv).to(tl.float32)
    b_g = -exp(tl.load(A_log + i_hv).to(tl.float32)) * softplus(b_g)
    b_g = tl.where(b_frozen, 0.0, b_g)
    b_beta = tl.where(b_frozen, 0.0, b_beta)

    b_h *= exp(b_g)
    b_v = b_beta * (b_v - tl.sum(b_h * b_k[:, None], 0))
    b_h += b_k[:, None] * b_v[None, :]
    b_o = tl.sum(b_h * b_q[:, None], 0)

    # Every program has read its slice of the state before it stores the same slice, and no row's
    # write slot is another row's read slot (the caller's rule, as for `conv_decode_update`).
    p_ht = state + (slot_w * HV + i_hv) * K * V + o_k[:, None] * V + o_v[None, :]
    tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)

    # Gated RMSNorm, `rmsnorm(x) * w * silu(z)`. The unfused path rounds the delta-rule output to the
    # model dtype (`core.to(dtype)`) before the norm reads it in float32; this does the same.
    x = b_o.to(out.dtype.element_ty).to(tl.float32)
    b_rstd = 1 / tl.sqrt(tl.sum(tl.where(mask_v, x * x, 0.0), axis=0) / V + eps)
    b_w = tl.load(norm_w + o_v, mask=mask_v, other=0).to(tl.float32)
    b_z = tl.load(p_row + Z_OFF + i_hv * V + o_v, mask=mask_v, other=0).to(tl.float32)
    b_y = x * b_rstd * b_w
    b_y *= b_z * tl.sigmoid(b_z)
    tl.store(out + i_n * VALUE_DIM + i_hv * V + o_v, b_y.to(out.dtype.element_ty), mask=mask_v)

    if i_hv == 0:
        tl.store(applied + slot_w, tl.load(pos + i_n).to(applied.dtype.element_ty))


def launch_config(K: int, V: int) -> dict:
    """``num_warps`` of `fused_gdn_decode`. UNMEASURED: it aims at 64 fp32 state registers a thread
    (the program holds a ``[next_pow2(K), next_pow2(V)]`` fp32 tile, 16,384 values at Qwen3.6's
    128 x 128, so 8 warps), capped at 8. Candidates to measure on sm_90, sm_100/103 and sm_120:
    num_warps in {4, 8, 16} at K = V = 128, against the same shape in `fused_recurrent` plus
    `rmsnorm_gated`. No `num_stages`: the kernel has no loop."""
    tile = triton.next_power_of_2(K) * triton.next_power_of_2(V)
    return {'num_warps': max(1, min(8, triton.next_power_of_2(max(1, tile // (32 * 64)))))}


def fused_gdn_decode(qkv: torch.Tensor, proj: torch.Tensor, state: torch.Tensor,
                     read_idx: torch.Tensor, write_idx: torch.Tensor, fresh: torch.Tensor,
                     applied: torch.Tensor, pos: torch.Tensor, done: torch.Tensor,
                     A_log: torch.Tensor, dt_bias: torch.Tensor, norm_weight: torch.Tensor,
                     out: torch.Tensor, *, n: int, num_k_heads: int, z_offset: int,
                     b_offset: int, a_offset: int, scale: float, eps: float) -> None:
    """One decode step of a Gated DeltaNet layer after its conv, for ``n`` rows of one token.

    ``qkv`` and ``done`` are `conv_decode_update`'s outputs. ``proj`` is the layer's merged input
    projection ``[T >= n, W]`` (last stride 1): row ``i`` holds z (``HV * V`` values) at column
    ``z_offset``, then b and a (``HV`` each) at ``b_offset`` and ``a_offset``. ``state`` is the
    layer's pool ``[slots, HV, K, V]``, read at ``read_idx`` and written in place at ``write_idx``;
    ``applied`` ``[slots]`` gets ``pos`` at each written slot. ``out`` ``[n, HV * V]`` receives
    the gated RMSNorm of ``core`` (below), with ``core`` rounded to ``out``'s dtype first.

    Per row and value head, with ``fresh == 0`` starting from a zero state without reading the slot
    and a ``done`` row frozen (``g = 0``, ``beta = 0``)::

        q, k = l2norm(q) * scale, l2norm(k)          # the key head's q and k, shared by its value heads
        g    = -exp(A_log) * softplus(a + dt_bias);  beta = sigmoid(b)
        S    = fresh * S_read * exp(g)
        S    = S + outer(k, beta * (v - S^T k))
        core = S^T q
        out  = core / sqrt(mean(core^2) + eps) * norm_weight * silu(z)

    Nothing here reads the device or allocates, so a CUDA graph captures it. ``state`` is written in
    place, so it must be contiguous, and no row's write slot may be another row's read slot (rows
    that write the same slot, as dead rows do on the trash slot, must not care about its content)."""
    HV, K, V = int(state.shape[1]), int(state.shape[2]), int(state.shape[3])
    H = int(num_k_heads)
    if H <= 0 or HV % H:
        raise ValueError(f"value heads {HV} must be a multiple of key heads {H}")
    if not state.is_contiguous():
        raise ValueError("state must be contiguous: the pool is written in place")
    if proj.stride(-1) != 1 or proj.shape[0] < n:
        raise ValueError(f"proj must be [>= {n}, W] with unit last stride, got "
                         f"{tuple(proj.shape)} strides {tuple(proj.stride())}")
    if max(z_offset + HV * V, b_offset + HV, a_offset + HV) > proj.shape[1]:
        raise ValueError(f"z, b and a spans end past proj's {proj.shape[1]} columns")
    if qkv.numel() != n * (2 * H * K + HV * V):
        raise ValueError(f"qkv must hold {n} rows of q, k, v ({n * (2 * H * K + HV * V)} values), "
                         f"got {qkv.numel()}")
    if tuple(out.shape) != (n, HV * V) or not out.is_contiguous():
        raise ValueError(f"out must be contiguous [{n}, {HV * V}], got {tuple(out.shape)}")
    for name, t in (("read_idx", read_idx), ("write_idx", write_idx), ("fresh", fresh),
                    ("pos", pos), ("done", done)):
        if tuple(t.shape) != (n,):
            raise ValueError(f"{name} must have shape [{n}], got {tuple(t.shape)}")
    if n == 0:
        return
    _fused_gdn_decode_kernel[(n * HV,)](
        qkv, proj, state, read_idx, write_idx, fresh, applied, pos, done, A_log, dt_bias,
        norm_weight, out, n, proj.stride(0), scale, eps,
        H=H, HV=HV, K=K, V=V, BK=triton.next_power_of_2(K), BV=triton.next_power_of_2(V),
        Z_OFF=z_offset, B_OFF=b_offset, A_OFF=a_offset, **launch_config(K, V))
