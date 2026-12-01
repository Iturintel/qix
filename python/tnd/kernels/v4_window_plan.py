"""The decode step's window plan in one launch (row 1).

WHAT IT REPLACES. `V4LayerStack._decode_step_paged` builds, once per step and before layer 0,
the window addressing every sliding-window read of the step uses:

    ws, wv = window.plan_window(bt, pos, W, graph_safe=True)        # deepseek_v4_paged_window.py
    ws32   = torch.where(wv, ws, -1).to(torch.int32)                # deepseek_v4_stack.py

In torch that is about 28 small kernels in a row on the step's main stream: `plan_window`'s
clamp / arange / where, `slots_for_positions_batched`'s gather, and `store_slots`' block ->
plane map. Inside the selecting decode graph they run beside the three compressor plans on
side streams, and layer 0 cannot start until the last of them ends. On 1x B200 (V4-Flash,
served, nsys --cuda-graph-trace=node, 2026-11-23) layer 0's first kernel started 140 us into
the 4-row graph; SGLang's started at 47 us.

WHAT IT COMPUTES. Per row ``b`` and window lane ``j < W``, the same integers as the torch
chain (every operand is non-negative where the torch code divides, so C's truncating ``//``
and ``%`` equal torch's floor ones):

    lo    = max(pos - W + 1, 0);  n = pos - lo + 1;  valid = j < n
    p     = valid ? lo + j : -1;   pc = max(p, 0)
    blk   = min(pc // bs, cols - 1)                      # the graph-safe clamp
    slot  = bt[b, blk] * bs + pc % bs
    planes:  q = max(slot, 0);  pl = b2p[min(q // bs, len(b2p) - 1)]
             slot = slot < 0 ? -1 : (pl >= 0 ? pl * bs + q % bs : trash)
    ws    = p < 0 ? -1 : slot;  wv = valid;  ws32 = int32(ws)

Only the graph-safe form (no bounds check on the host) is fused; the eager path keeps the
torch chain and its IndexError.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:  # noqa: BLE001 -- no Triton: the torch chain serves every step
    _HAS_TRITON = False

__all__ = ["plan_window_fused", "plan_window_mirror", "plan_window_reference", "fused_ok"]


if _HAS_TRITON:
    @triton.jit(do_not_specialize=["bt_stride", "C", "NB2P", "TRASH"])
    def _window_plan_kernel(bt_ptr, bt_stride, pos_ptr, b2p_ptr, ws_ptr, wv_ptr, ws32_ptr,
                            W, C, BS, NB2P, TRASH,
                            HAS_PLANES: tl.constexpr, BLOCK: tl.constexpr):
        b = tl.program_id(0)
        j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        m = j < W
        pos = tl.load(pos_ptr + b).to(tl.int64)
        lo = tl.maximum(pos - W + 1, 0)
        n = pos - lo + 1
        jj = j.to(tl.int64)
        valid = jj < n
        p = tl.where(valid, lo + jj, -1)
        pc = tl.maximum(p, 0)
        blk = tl.minimum(pc // BS, C - 1)
        ent = tl.load(bt_ptr + b.to(tl.int64) * bt_stride + blk, mask=m, other=0).to(tl.int64)
        slot = ent * BS + pc % BS
        if HAS_PLANES:
            q = tl.maximum(slot, 0)
            pi = tl.minimum(q // BS, NB2P - 1)
            pl = tl.load(b2p_ptr + pi, mask=m, other=-1).to(tl.int64)
            mapped = tl.where(pl >= 0, pl * BS + q % BS, TRASH)
            slot = tl.where(slot < 0, -1, mapped)
        slot = tl.where(p < 0, -1, slot)
        off = b.to(tl.int64) * W + j
        tl.store(ws_ptr + off, slot, mask=m)
        tl.store(wv_ptr + off, valid, mask=m)
        tl.store(ws32_ptr + off, slot.to(tl.int32), mask=m)


def fused_ok(window, block_table: torch.Tensor, positions: torch.Tensor) -> bool:
    """Whether `plan_window_fused` serves this step: Triton, CUDA tensors, a 2-D block table
    with unit column stride, and a window store with the attributes the kernel reads."""
    if not _HAS_TRITON or not positions.is_cuda or block_table.dim() != 2:
        return False
    if block_table.stride(1) != 1 or block_table.dtype not in (torch.int32, torch.int64):
        return False
    if int(getattr(window, "block_size", 0) or 0) <= 0:
        return False
    if getattr(window, "planes", 0) and getattr(window, "b2p", None) is None:
        return False
    return True


def plan_window_fused(window, block_table: torch.Tensor, positions: torch.Tensor,
                      window_size: int):
    """``(ws [B, W] int64, wv [B, W] bool, ws32 [B, W] int32)`` in one launch: what
    `V4PagedWindow.plan_window(..., graph_safe=True)` and the stack's int32 index list
    give, bit for bit (`plan_window_reference`)."""
    B = int(positions.shape[0])
    W = int(window_size)
    dev = positions.device
    ws = torch.empty(B, W, dtype=torch.long, device=dev)
    wv = torch.empty(B, W, dtype=torch.bool, device=dev)
    ws32 = torch.empty(B, W, dtype=torch.int32, device=dev)
    if B == 0 or W == 0:
        return ws, wv, ws32
    pos = positions.reshape(-1)
    planes = bool(getattr(window, "planes", 0))
    b2p = window.b2p if planes else ws          # unread without planes
    BLOCK = min(256, triton.next_power_of_2(W))
    _window_plan_kernel[(B, triton.cdiv(W, BLOCK))](
        block_table, block_table.stride(0), pos, b2p, ws, wv, ws32,
        W, int(block_table.shape[1]), int(window.block_size),
        int(b2p.numel()) if planes else 1, int(getattr(window, "trash", 0)) if planes else 0,
        HAS_PLANES=planes, BLOCK=BLOCK, num_warps=4 if BLOCK >= 128 else 1)
    return ws, wv, ws32


def plan_window_reference(window, block_table: torch.Tensor, positions: torch.Tensor,
                          window_size: int):
    """The torch chain the kernel replaces, as the stack ran it: the graph-safe
    `plan_window` and the int32 index list."""
    ws, wv = window.plan_window(block_table, positions, window_size, graph_safe=True)
    return ws, wv, torch.where(wv, ws, torch.full_like(ws, -1)).to(torch.int32)


def plan_window_mirror(window, block_table: torch.Tensor, positions: torch.Tensor,
                       window_size: int):
    """`_window_plan_kernel`'s statements in torch, one per kernel line, for a CPU without
    Triton: the core test checks that this mirror equals `plan_window_reference`, and the
    interpreter and GPU tests check that the kernel equals both."""
    W = int(window_size)
    bs = int(window.block_size)
    C = int(block_table.shape[1])
    pos = positions.reshape(-1, 1).long()
    j = torch.arange(W, device=positions.device, dtype=torch.long).view(1, W)
    lo = (pos - W + 1).clamp(min=0)
    n = pos - lo + 1
    valid = j < n
    p = torch.where(valid, lo + j, torch.full_like(j, -1))
    pc = p.clamp(min=0)
    blk = torch.minimum(pc // bs, torch.full_like(pc, C - 1))
    ent = torch.gather(block_table.long(), 1, blk)
    slot = ent * bs + pc % bs
    if getattr(window, "planes", 0):
        b2p = window.b2p
        q = slot.clamp(min=0)
        pi = torch.minimum(q // bs, torch.full_like(q, b2p.numel() - 1))
        pl = b2p[pi].long()
        mapped = torch.where(pl >= 0, pl * bs + q % bs, torch.full_like(q, int(window.trash)))
        slot = torch.where(slot < 0, torch.full_like(slot, -1), mapped)
    slot = torch.where(p < 0, torch.full_like(slot, -1), slot)
    return slot, valid, slot.to(torch.int32)
