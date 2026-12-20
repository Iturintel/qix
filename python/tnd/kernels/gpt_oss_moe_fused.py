"""gpt-oss's MoE routing and epilogues in Triton: `route_permute` before the grouped expert GEMMs,
and one launch after each GEMM.

WHY. `GptOssMxFp4Experts.forward` (`tnd/models/gpt_oss.py`) ran the work around its two grouped
MXFP4 GEMMs as about 18 eager torch kernels per MoE layer: an index_select for the sorted expert
ids, the gate_up bias gather and add, seven ops for the clamped SwiGLU, then the down bias gather
and add, the router-weight gather, an fp32 upcast of `[4T, H]`, a multiply, a zeroed fp32 `[T, H]`
buffer, an atomic `index_add_` and a cast back. Each reads and writes the whole `[4T, 2I]` or
`[4T, H]` tensor (gpt-oss-120b: 2I = 5760, H = 2880). These two kernels read each GEMM output once
and write their result once.

Before GEMM1 the forward ran about 9 more torch launches for the routing: a stable `argsort` of the
expert ids, a floor-divide for the row-to-token map, `scatter_add_` / `cumsum` for the per-expert
row offsets (via `zeros`, `ones`, `scatter_add_`, `zeros`, `cumsum`, a slice copy), and an
`index_select` of `x`. `route_permute` replaces them with four Triton launches (below).

WHAT.

* `route_permute` (before GEMM1). A stable counting sort by expert: no radix sort. Four launches,
  in this order, with no host synchronisation:
  1. count: grid `(cdiv(R, ROUTE_BLOCK_R),)`, R = T * top_k slots. A program histograms its
     `ROUTE_BLOCK_R` slots per expert and writes the row `counts[block, :]`.
  2. scan: grid `(E_PAD / 32,)`. A program owns 32 experts. It loads their whole column of
     `counts` as one `[NB_PAD, 32]` tile, takes an exclusive `tl.cumsum` down the blocks, turning
     `counts[block, e]` into the number of slots of expert `e` in earlier blocks, and writes the
     expert's total. No loop: the Triton interpreter cannot loop over a runtime count, and a
     cumsum is one parallel step on the GPU. `NB_PAD` is the next power of two of the block
     count, so the kernel compiles once per power of two (UNMEASURED: tile size at large prefill).
  3. scatter: grid `(cdiv(R, ROUTE_BLOCK_R),)`. A slot's sorted row is
     `expert_start[e] + (slots of e in earlier blocks) + (slots of e earlier in its own block)`.
     The last term is a pairwise compare of the block's ids, `j < i and id_j == id_i`. A slot is
     counted behind every earlier slot of its expert, which is what makes the sort stable. The
     program writes `order[row] = slot` and `token_of_row[row] = slot // top_k`; block 0 also writes
     `offsets`.
  4. gather: grid `(R, cdiv(H, BLOCK))`. `x_sorted[row] = x[token_of_row[row]]`.
  One launch cannot do it: the scatter needs every block's counts, and a Triton program has no
  grid-wide barrier. The outputs are the dtype, shape and values of the torch ops they replace
  (`order`, `token_of_row`, `offsets` int64; `x_sorted` in `x`'s dtype). The ids MUST lie in
  `[0, num_experts)`: checking would cost a host synchronisation, and the router guarantees it.
  The design follows the counting-sort idea of qvac-grid's `route_permute_prepare.cuh` (Apache-2.0),
  without its one-CTA limit of 4096 slots: a prefill step has more.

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

No host synchronisation and no autotune, so every kernel here captures in a CUDA graph. The two
epilogue kernels take no argument that depends on the token count, so a new batch size does not
recompile them. The routing kernels take the slot count R and the block count as runtime
arguments; Triton specialises an integer argument only on "divisible by 16" and "equals 1", so a
new batch size recompiles them at most for those cases.

Two tile sizes are UNMEASURED (on the list of values to measure): `BLOCK = 512` keeps a 2880-wide
row at 6 programs (94 % of lanes used), and `ROUTE_BLOCK_R = 128` slots per routing program.

The torch ops these replace stay in `GptOssMxFp4Experts.forward` as the path for a CPU without
Triton; `_route_permute_torch` here holds the same ops, as the reference `route_permute` is compared
with. `tests/test_gpt_oss_moe_fused.py` compares the two.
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

__all__ = ["BLOCK", "ROUTE_BLOCK_R", "bias_clamped_swiglu", "bias_scale_gather", "fused_ok",
           "route_permute"]

#: Columns per program, the epilogue kernels and the `x` gather. UNMEASURED (see the module
#: docstring).
BLOCK = 512
#: Slots per program in the routing count and scatter kernels. UNMEASURED.
ROUTE_BLOCK_R = 128
#: Experts per program in the routing scan kernel.
_SCAN_EXPERTS = 32
_INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"


def fused_ok(x: torch.Tensor) -> bool:
    """True when these kernels can run on `x`'s device: Triton is installed and `x` is on CUDA,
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

    @triton.jit
    def _route_count_kernel(ids_ptr, counts_ptr, R, E_PAD: tl.constexpr, BLOCK_R: tl.constexpr):
        """Launch 1: `counts[block, e]` = slots of expert `e` among this block's `BLOCK_R` slots."""
        blk = tl.program_id(0)
        offs = blk * BLOCK_R + tl.arange(0, BLOCK_R)
        # A slot past R reads -1, which matches no expert lane.
        ids = tl.load(ids_ptr + offs, mask=offs < R, other=-1).to(tl.int32)
        lanes = tl.arange(0, E_PAD)
        onehot = (ids[:, None] == lanes[None, :]).to(tl.int32)
        tl.store(counts_ptr + blk * E_PAD + lanes, tl.sum(onehot, axis=0))

    @triton.jit
    def _route_scan_kernel(counts_ptr, totals_ptr, num_blocks, E_PAD: tl.constexpr,
                           EB: tl.constexpr, NB_PAD: tl.constexpr):
        """Launch 2: in place, `counts[block, e]` becomes the slots of `e` in earlier blocks;
        `totals[e]` is the slots of `e` in all blocks. A program owns `EB` experts and scans
        their `[NB_PAD, EB]` tile of counts with one exclusive cumsum, so the prefix is the same
        on every run."""
        lanes = tl.program_id(0) * EB + tl.arange(0, EB)
        blocks = tl.arange(0, NB_PAD)
        live = (blocks < num_blocks)[:, None]
        ptrs = counts_ptr + blocks[:, None] * E_PAD + lanes[None, :]
        c = tl.load(ptrs, mask=live, other=0)
        tl.store(ptrs, tl.cumsum(c, axis=0) - c, mask=live)
        tl.store(totals_ptr + lanes, tl.sum(c, axis=0))

    @triton.jit
    def _route_scatter_kernel(ids_ptr, starts_ptr, totals_ptr, order_ptr, token_ptr, offsets_ptr,
                              R, E, top_k, E_PAD: tl.constexpr, BLOCK_R: tl.constexpr):
        """Launch 3: each slot's sorted row, then `order`, `token_of_row` and (block 0) `offsets`."""
        blk = tl.program_id(0)
        offs = blk * BLOCK_R + tl.arange(0, BLOCK_R)
        valid = offs < R
        ids = tl.load(ids_ptr + offs, mask=valid, other=-1).to(tl.int32)
        lanes = tl.arange(0, E_PAD)
        # Slots of the same expert that come earlier in this block: the stable tie-break.
        same_before = (ids[:, None] == ids[None, :]) & (offs[None, :] < offs[:, None])
        rank = tl.sum(same_before.to(tl.int32), axis=1)
        totals = tl.load(totals_ptr + lanes)
        expert_start = tl.cumsum(totals, axis=0) - totals
        base = expert_start + tl.load(starts_ptr + blk * E_PAD + lanes)
        onehot = ids[:, None] == lanes[None, :]
        dest = tl.sum(tl.where(onehot, base[None, :], 0), axis=1) + rank
        tl.store(order_ptr + dest, offs.to(tl.int64), mask=valid)
        tl.store(token_ptr + dest, (offs // top_k).to(tl.int64), mask=valid)
        if blk == 0:
            tl.store(offsets_ptr + lanes, expert_start.to(tl.int64), mask=lanes < E)
            tl.store(offsets_ptr + E, tl.sum(totals, axis=0).to(tl.int64))

    @triton.jit
    def _gather_rows_kernel(x_ptr, x_stride, token_ptr, out_ptr, out_stride, H,
                            BLOCK: tl.constexpr):
        """Launch 4: `out[row] = x[token_of_row[row]]`, a copy in `x`'s dtype."""
        r = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1)
        t = tl.load(token_ptr + r)
        cols = c * BLOCK + tl.arange(0, BLOCK)
        m = cols < H
        tl.store(out_ptr + r * out_stride + cols, tl.load(x_ptr + t * x_stride + cols, mask=m),
                 mask=m)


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


def _row_offsets(flat_expert: torch.Tensor, num_experts: int) -> torch.Tensor:
    """`offsets[E + 1]` int64: expert `e` owns sorted rows `offsets[e] .. offsets[e+1]`.

    The same ops as `GptOssMxFp4Experts.row_offsets` (`tnd/models/gpt_oss.py`); `scatter_add_` keeps
    them free of a host synchronisation, which `torch.bincount` does not guarantee."""
    counts = torch.zeros(num_experts, dtype=torch.int64, device=flat_expert.device)
    counts.scatter_add_(0, flat_expert.reshape(-1).long(),
                        torch.ones(flat_expert.numel(), dtype=torch.int64,
                                   device=flat_expert.device))
    offsets = torch.zeros(num_experts + 1, dtype=torch.int64, device=flat_expert.device)
    offsets[1:] = counts.cumsum(0)
    return offsets


def _route_permute_torch(x: torch.Tensor, flat_expert: torch.Tensor, top_k: int,
                         num_experts: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor,
                                                    torch.Tensor]:
    """The torch ops `GptOssMxFp4Experts.forward` ran before `route_permute`: the reference, and
    the path for a CPU without Triton. The `argsort` is stable, so rows of one expert keep their
    original order."""
    order = torch.argsort(flat_expert, stable=True)
    token_of_row = torch.div(order, top_k, rounding_mode="floor")
    offsets = _row_offsets(flat_expert, num_experts)
    return x.index_select(0, token_of_row), order, token_of_row, offsets


def _route_permute_triton(x: torch.Tensor, flat_expert: torch.Tensor, top_k: int,
                          num_experts: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor,
                                                     torch.Tensor]:
    """The four launches of the module docstring. `x [T, H]` has unit column stride."""
    rows = flat_expert.numel()
    hidden = x.shape[1]
    dev = x.device
    order = torch.empty(rows, dtype=torch.int64, device=dev)
    token_of_row = torch.empty(rows, dtype=torch.int64, device=dev)
    offsets = torch.empty(num_experts + 1, dtype=torch.int64, device=dev)
    x_sorted = torch.empty(rows, hidden, dtype=x.dtype, device=dev)
    if rows == 0:
        offsets.zero_()
        return x_sorted, order, token_of_row, offsets
    e_pad = triton.next_power_of_2(num_experts)
    num_blocks = triton.cdiv(rows, ROUTE_BLOCK_R)
    scan_experts = min(e_pad, _SCAN_EXPERTS)
    ids = flat_expert.contiguous()
    counts = torch.empty(num_blocks, e_pad, dtype=torch.int32, device=dev)
    totals = torch.empty(e_pad, dtype=torch.int32, device=dev)
    _route_count_kernel[(num_blocks,)](ids, counts, rows, E_PAD=e_pad, BLOCK_R=ROUTE_BLOCK_R,
                                       num_warps=8)
    _route_scan_kernel[(e_pad // scan_experts,)](counts, totals, num_blocks, E_PAD=e_pad,
                                                 EB=scan_experts,
                                                 NB_PAD=triton.next_power_of_2(num_blocks),
                                                 num_warps=1)
    _route_scatter_kernel[(num_blocks,)](ids, counts, totals, order, token_of_row, offsets, rows,
                                         num_experts, top_k, E_PAD=e_pad, BLOCK_R=ROUTE_BLOCK_R,
                                         num_warps=8)
    _gather_rows_kernel[(rows, triton.cdiv(hidden, BLOCK))](
        x, x.stride(0), token_of_row, x_sorted, x_sorted.stride(0), hidden, BLOCK=BLOCK,
        num_warps=4)
    return x_sorted, order, token_of_row, offsets


def route_permute(x: torch.Tensor, flat_expert: torch.Tensor, top_k: int,
                  num_experts: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor,
                                             torch.Tensor]:
    """Sort a MoE layer's routed slots by expert: `(x_sorted, order, token_of_row, offsets)`.

    `x [T, H]` activations, `flat_expert [T * top_k]` the router's expert ids flattened in
    (token, slot) order (the id of slot `p` is `flat_expert[p]`, its token `p // top_k`). Returns:

    * `order [R]` int64, R = T * top_k: the stable sort of the slots by expert, so sorted row `r`
      holds slot `order[r]`, and two slots of one expert keep their original order;
    * `token_of_row [R]` int64: `order // top_k`;
    * `offsets [E + 1]` int64: expert `e` owns sorted rows `offsets[e] .. offsets[e + 1]`;
    * `x_sorted [R, H]` in `x`'s dtype: row `r` is `x[token_of_row[r]]`.

    Each equals, in dtype, shape and value, what `torch.argsort(flat_expert, stable=True)`,
    `torch.div(order, top_k, rounding_mode="floor")`, the `scatter_add_` / `cumsum` offsets and
    `x.index_select(0, token_of_row)` give (:func:`_route_permute_torch`).

    On CUDA (or under `TRITON_INTERPRET=1`, :func:`fused_ok`) it is four Triton launches and no
    host synchronisation; otherwise those torch ops. The ids MUST lie in `[0, num_experts)`; the
    Triton path does not check it, because that would cost a host synchronisation.
    """
    if x.dim() != 2:
        raise ValueError(f"x: expected [T, H], got {tuple(x.shape)}")
    if top_k <= 0 or num_experts <= 0:
        raise ValueError(f"top_k = {top_k} and num_experts = {num_experts} must be positive")
    if flat_expert.dim() != 1 or flat_expert.numel() % top_k:
        raise ValueError(f"flat_expert: expected [T * {top_k}], got {tuple(flat_expert.shape)}")
    if x.shape[0] < flat_expert.numel() // top_k:
        raise ValueError(f"x has {x.shape[0]} rows; flat_expert names "
                         f"{flat_expert.numel() // top_k} tokens")
    if flat_expert.device != x.device:
        raise ValueError(f"x is on {x.device} but flat_expert is on {flat_expert.device}")
    if not fused_ok(x):
        return _route_permute_torch(x, flat_expert, top_k, num_experts)
    if x.stride(1) != 1:
        x = x.contiguous()
    return _route_permute_triton(x, flat_expert, top_k, num_experts)
