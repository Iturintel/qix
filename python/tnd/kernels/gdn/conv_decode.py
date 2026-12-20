# TND kernel (not vendored). The decode step of a Gated DeltaNet layer's short causal conv, written
# for `Qwen3XGatedDeltaNet.forward` (`python/tnd/models/qwen3_x_moe.py`). It replaces about ten torch
# ops per layer per decode step (gather of the stored window, `* fresh`, shift, `where`, multiply,
# sum, SiLU, cast, scatter of the window) and the three copies the recurrent kernel's input guard
# made of the strided q, k and v slices. vLLM runs the same update as `causal_conv1d_update`
# (`vllm/model_executor/layers/mamba/ops/causal_conv1d.py`); this one also reads the layer's
# `applied` mark, so a step that is run again leaves the window as it was.

import torch
import triton
import triton.language as tl


@triton.jit
def _conv_decode_kernel(
    mixed,          # [T, C] this step's projected qkv; the first `n` rows are the decode rows
    conv_state,     # [slots, C, K] the layer's window pool, written in place
    weight,         # [C, K] depthwise conv weight
    read_idx,       # [n] slot each row reads
    write_idx,      # [n] slot each row writes
    fresh,          # [n] 0: the row starts a sequence (zero window, slot not read)
    applied,        # [slots] last position folded into each slot
    pos,            # [n] position of each row's token
    out,            # [n * C] q, then k, then v, each contiguous over the rows
    done_out,       # [n] int32: 1 when the slot already holds `pos` (a step run again)
    n,
    stride_mixed,
    C: tl.constexpr,
    K: tl.constexpr,
    KEY_DIM: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    i_n = tl.program_id(0).to(tl.int64)
    i_c = tl.program_id(1)
    slot_r = tl.load(read_idx + i_n).to(tl.int64)
    slot_w = tl.load(write_idx + i_n).to(tl.int64)
    keep = tl.load(fresh + i_n).to(tl.float32)
    done = (tl.load(applied + slot_r) == tl.load(pos + i_n)) & (keep != 0)

    o_c = i_c * BLOCK_C + tl.arange(0, BLOCK_C)
    o_k = tl.arange(0, BLOCK_K)
    m_c = o_c < C
    m_ck = m_c[:, None] & (o_k[None, :] < K)
    m_next = m_c[:, None] & (o_k[None, :] + 1 < K)

    base_r = conv_state + slot_r * C * K + o_c[:, None] * K
    stored = tl.zeros([BLOCK_C, BLOCK_K], dtype=tl.float32)
    shifted = tl.zeros([BLOCK_C, BLOCK_K], dtype=tl.float32)
    # A scalar branch, not a block mask: `keep == 0` must not read the slot at all (a recycled
    # slot can hold NaN), and the Triton interpreter refuses `&` between a block mask and a scalar.
    if keep != 0:
        stored = tl.load(base_r + o_k[None, :], mask=m_ck, other=0).to(tl.float32) * keep
        shifted = tl.load(base_r + o_k[None, :] + 1, mask=m_next, other=0).to(tl.float32) * keep
    new = tl.load(mixed + i_n * stride_mixed + o_c, mask=m_c, other=0)
    new = new.to(conv_state.dtype.element_ty).to(tl.float32)
    shifted = tl.where(o_k[None, :] == K - 1, new[:, None], shifted)
    win = tl.where(done, stored, shifted)
    # The torch path's rounding: the window in the pool's dtype, then the weight's, then fp32.
    win = win.to(conv_state.dtype.element_ty)

    w = tl.load(weight + o_c[:, None] * K + o_k[None, :], mask=m_ck, other=0)
    acc = tl.sum(win.to(weight.dtype.element_ty).to(tl.float32) * w.to(tl.float32), axis=1)
    x = acc * tl.sigmoid(acc)

    # q, k and v land in three contiguous blocks, so the recurrent kernel reads them with no copy.
    dst = tl.where(o_c < KEY_DIM, i_n * KEY_DIM + o_c,
                   tl.where(o_c < 2 * KEY_DIM, n * KEY_DIM + i_n * KEY_DIM + (o_c - KEY_DIM),
                            2 * n * KEY_DIM + i_n * (C - 2 * KEY_DIM) + (o_c - 2 * KEY_DIM)))
    tl.store(out + dst, x.to(out.dtype.element_ty), mask=m_c)
    # Every program has read its slice of the slot before it stores the same slice, and no row's
    # write slot is another row's read slot (the caller's rule, as for the recurrent kernel).
    tl.store(conv_state + slot_w * C * K + o_c[:, None] * K + o_k[None, :], win, mask=m_ck)
    if i_c == 0:
        tl.store(done_out + i_n, done.to(tl.int32))


def conv_decode_update(mixed: torch.Tensor, n: int, conv_state: torch.Tensor,
                       weight: torch.Tensor, read_idx: torch.Tensor, write_idx: torch.Tensor,
                       fresh: torch.Tensor, applied: torch.Tensor, pos: torch.Tensor,
                       key_dim: int, out_dtype: torch.dtype):
    """One decode step of the depthwise causal conv for the first ``n`` rows of ``mixed``.

    For each row: the window is the slot's stored window shifted by one column with this step's
    column appended (a ``fresh == 0`` row starts from zeros and does not read its slot), or the
    stored window unchanged when ``applied[read] == pos`` (the step is run again). The output is
    ``silu(sum(window * weight))``; the window is written to slot ``write_idx``.

    Returns ``(qkv, done)``: ``qkv`` is ``[n * C]`` in ``out_dtype``, laid out as q ``[n,
    key_dim]``, k ``[n, key_dim]``, then v ``[n, C - 2 * key_dim]``; ``done`` is ``[n]`` int32."""
    C, K = int(conv_state.shape[1]), int(conv_state.shape[2])
    if tuple(weight.shape) != (C, K):
        raise ValueError(f"conv weight must be [{C}, {K}], got {tuple(weight.shape)}")
    if mixed.shape[-1] != C or mixed.stride(-1) != 1:
        raise ValueError(f"mixed must be [T, {C}] with unit last stride, got {tuple(mixed.shape)}")
    if not conv_state.is_contiguous() or not weight.is_contiguous():
        raise ValueError("conv_state and weight must be contiguous: the window is written in place")
    out = torch.empty(n * C, dtype=out_dtype, device=mixed.device)
    done = torch.empty(n, dtype=torch.int32, device=mixed.device)
    if n == 0:
        return out, done
    BLOCK_C = min(256, triton.next_power_of_2(C))
    grid = (n, triton.cdiv(C, BLOCK_C))
    _conv_decode_kernel[grid](
        mixed, conv_state, weight, read_idx, write_idx, fresh, applied, pos, out, done,
        n, mixed.stride(0), C=C, K=K, KEY_DIM=key_dim, BLOCK_C=BLOCK_C,
        BLOCK_K=triton.next_power_of_2(K))
    return out, done
