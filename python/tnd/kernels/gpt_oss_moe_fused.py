"""gpt-oss's MoE epilogues in two Triton launches: one after each grouped expert GEMM.

WHY. `GptOssMxFp4Experts.forward` (`tnd/models/gpt_oss.py`) ran the work around its two grouped
MXFP4 GEMMs as about 18 eager torch kernels per MoE layer: an index_select for the sorted expert
ids, the gate_up bias gather and add, seven ops for the clamped SwiGLU, then the down bias gather
and add, the router-weight gather, an fp32 upcast of `[4T, H]`, a multiply, a zeroed fp32 `[T, H]`
buffer, an atomic `index_add_` and a cast back. Each reads and writes the whole `[4T, 2I]` or
`[4T, H]` tensor (gpt-oss-120b: 2I = 5760, H = 2880). These two kernels read each GEMM output once
and write their result once.

WHAT.

* `bias_clamped_swiglu` (after GEMM1). Grid `(R, cdiv(I, BLOCK))`, R = 4T sorted rows. A program
  finds its row's expert as `flat_expert[order[row]]`, adds that expert's gate and up bias, and
  writes `gate * sigmoid(alpha * gate) * (up + 1)` with `gate` clamped above at `limit` and `up`
  clamped to `[-limit, limit]`, in fp32, rounded once to the output dtype. The halves are gate then
  up (the loader de-interleaves the checkpoint). The clamps keep a NaN, as `torch.clamp` does, so a
  broken GEMM output is not hidden. The column-0 program of each row also writes
  `pair_to_row[order[row]] = row`: the inverse permutation kernel 2 reads.
* `bias_scale_gather` (after GEMM2). Grid `(T, cdiv(H, BLOCK))`. A program owns one token and sums
  its `top_k` rows: `sum_j (y[pair_to_row[t*k+j]] + down_bias[e_j]) * w_j`, in fp32, then writes the
  output dtype. Gather, not scatter: every token has exactly `top_k` rows, so the token can pull its
  own rows through the inverse permutation. That needs no atomics, no zeroed fp32 buffer and no
  cast launch, and the sum order is fixed (slot 0 first), so the result is deterministic where
  `index_add_` on CUDA is not.

`y` is the down GEMM's output as `moe_gemm.grouped_gemm_w4a16_sm90` returns it: a `[R, H]` view of a
`[R, pad128(H)]` buffer. Both kernels address rows by stride, never by shape.

No host synchronisation, no autotune and no argument that depends on the token count, so both
kernels capture in a CUDA graph and a new batch size does not recompile them. The tile width is
UNMEASURED: `BLOCK = 512` keeps a 2880-wide row at 6 programs (94 % of lanes used).

The torch ops these replace stay in `GptOssMxFp4Experts.forward` as the path for a CPU without
Triton; `tests/test_gpt_oss_moe_fused.py` compares the two.
"""
from __future__ import annotations

import os

import torch

try:
    import triton
    import triton.language as tl
    _HAVE_TRITON = True
except Exception:  # noqa: BLE001 -- no Triton wheel (macOS): the torch ops serve
    _HAVE_TRITON = False

__all__ = ["BLOCK", "bias_clamped_swiglu", "bias_scale_gather", "fused_ok"]

#: Columns per program, both kernels. UNMEASURED (see the module docstring).
BLOCK = 512
_INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"


def fused_ok(x: torch.Tensor) -> bool:
    """True when the two kernels can run on `x`'s device: Triton is installed and `x` is on CUDA,
    or Triton's CPU interpreter is on (`TRITON_INTERPRET=1`, tests only)."""
    return _HAVE_TRITON and (x.is_cuda or _INTERPRET)


if _HAVE_TRITON:

    @triton.jit
    def _bias_clamped_swiglu_kernel(h_ptr, h_stride, bias_ptr, bias_stride, order_ptr, expert_ptr,
                                    out_ptr, out_stride, pair_to_row_ptr, I, alpha, limit,
                                    BLOCK: tl.constexpr):
        r = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1)
        pair = tl.load(order_ptr + r).to(tl.int64)
        e = tl.load(expert_ptr + pair).to(tl.int64)
        if c == 0:
            tl.store(pair_to_row_ptr + pair, r)
        cols = c * BLOCK + tl.arange(0, BLOCK)
        m = cols < I
        h_row = h_ptr + r * h_stride
        b_row = bias_ptr + e * bias_stride
        gate = (tl.load(h_row + cols, mask=m, other=0.0).to(tl.float32)
                + tl.load(b_row + cols, mask=m, other=0.0).to(tl.float32))
        up = (tl.load(h_row + I + cols, mask=m, other=0.0).to(tl.float32)
              + tl.load(b_row + I + cols, mask=m, other=0.0).to(tl.float32))
        # torch.clamp semantics: a NaN stays NaN (tl.minimum would drop it on the GPU).
        gate = tl.where(gate > limit, limit, gate)
        up = tl.where(up > limit, limit, tl.where(up < -limit, -limit, up))
        y = gate * tl.sigmoid(gate * alpha) * (up + 1.0)
        tl.store(out_ptr + r * out_stride + cols, y.to(out_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _bias_scale_gather_kernel(y_ptr, y_stride, bias_ptr, bias_stride, pair_to_row_ptr,
                                  expert_ptr, weight_ptr, out_ptr, out_stride, H,
                                  K: tl.constexpr, BLOCK: tl.constexpr):
        t = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1)
        cols = c * BLOCK + tl.arange(0, BLOCK)
        m = cols < H
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for j in tl.static_range(K):
            p = t * K + j
            row = tl.load(pair_to_row_ptr + p).to(tl.int64)
            e = tl.load(expert_ptr + p).to(tl.int64)
            w = tl.load(weight_ptr + p).to(tl.float32)
            v = (tl.load(y_ptr + row * y_stride + cols, mask=m, other=0.0).to(tl.float32)
                 + tl.load(bias_ptr + e * bias_stride + cols, mask=m, other=0.0).to(tl.float32))
            acc += v * w
        tl.store(out_ptr + t * out_stride + cols, acc.to(out_ptr.dtype.element_ty), mask=m)


def _check_rows(name: str, t: torch.Tensor, width: int) -> None:
    if t.dim() != 2 or t.shape[1] != width or t.stride(1) != 1:
        raise ValueError(f"{name}: expected [rows, {width}] with unit column stride, got shape "
                         f"{tuple(t.shape)} stride {t.stride()}")


def bias_clamped_swiglu(gate_up: torch.Tensor, bias: torch.Tensor, order: torch.Tensor,
                        flat_expert: torch.Tensor, alpha: float, limit: float,
                        out_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """One launch: GEMM1's `gate_up [R, 2I]` -> `(hidden [R, I] out_dtype, pair_to_row [R] int64)`.

    `order [R]` is the stable argsort of `flat_expert [R]` (row -> (token, slot) pair, pair =
    token * top_k + slot); `bias [E, 2I]` is gate then up. `pair_to_row` is the inverse of `order`,
    for :func:`bias_scale_gather`. Raises when :func:`fused_ok` is False for `gate_up`.
    """
    if not fused_ok(gate_up):
        raise RuntimeError("bias_clamped_swiglu needs Triton on CUDA (or TRITON_INTERPRET=1)")
    rows, two_i = gate_up.shape
    if two_i % 2:
        raise ValueError(f"gate_up's width {two_i} is odd; expected gate then up halves")
    inter = two_i // 2
    _check_rows("gate_up", gate_up, two_i)
    _check_rows("bias", bias, two_i)
    if order.shape != (rows,) or flat_expert.shape != (rows,):
        raise ValueError(f"order {tuple(order.shape)} and flat_expert {tuple(flat_expert.shape)} "
                         f"must both be [{rows}]")
    hidden = torch.empty(rows, inter, dtype=out_dtype, device=gate_up.device)
    pair_to_row = torch.empty(rows, dtype=torch.int64, device=gate_up.device)
    if rows == 0:
        return hidden, pair_to_row
    grid = (rows, triton.cdiv(inter, BLOCK))
    _bias_clamped_swiglu_kernel[grid](
        gate_up, gate_up.stride(0), bias, bias.stride(0), order.contiguous(),
        flat_expert.contiguous(), hidden, hidden.stride(0), pair_to_row, inter,
        float(alpha), float(limit), BLOCK=BLOCK, num_warps=4)
    return hidden, pair_to_row


def bias_scale_gather(y: torch.Tensor, bias: torch.Tensor, pair_to_row: torch.Tensor,
                      flat_expert: torch.Tensor, flat_weight: torch.Tensor, top_k: int,
                      out_dtype: torch.dtype) -> torch.Tensor:
    """One launch: GEMM2's `y [R, H]` (any row stride) -> `out [T, H]` out_dtype, T = R / top_k.

    `out[t] = sum_j (y[pair_to_row[t*k+j]] + bias[flat_expert[t*k+j]]) * flat_weight[t*k+j]`, in
    fp32. `flat_expert` and `flat_weight` are the router's `[T, k]` ids and weights, flattened in
    pair order (not sorted). Raises when :func:`fused_ok` is False for `y`.
    """
    if not fused_ok(y):
        raise RuntimeError("bias_scale_gather needs Triton on CUDA (or TRITON_INTERPRET=1)")
    rows, hidden = y.shape
    if top_k <= 0 or rows % top_k:
        raise ValueError(f"{rows} rows do not split into tokens of top_k = {top_k}")
    _check_rows("y", y, hidden)
    _check_rows("bias", bias, hidden)
    for name, t in (("pair_to_row", pair_to_row), ("flat_expert", flat_expert),
                    ("flat_weight", flat_weight)):
        if t.shape != (rows,):
            raise ValueError(f"{name}: expected [{rows}], got {tuple(t.shape)}")
    tokens = rows // top_k
    out = torch.empty(tokens, hidden, dtype=out_dtype, device=y.device)
    if tokens == 0:
        return out
    grid = (tokens, triton.cdiv(hidden, BLOCK))
    _bias_scale_gather_kernel[grid](
        y, y.stride(0), bias, bias.stride(0), pair_to_row.contiguous(), flat_expert.contiguous(),
        flat_weight.contiguous(), out, out.stride(0), hidden, K=int(top_k), BLOCK=BLOCK,
        num_warps=4)
    return out
