"""The prefill's attention index lists in ONE Triton launch per layer.

`V4Attention.forward` (split-kernel branch) built, per layer, the window ids
(`window_slot_idxs_batched`), the compressed ids (`compress_slot_idxs` for an HCA
layer, the indexer's selection for a CSA layer), concatenated them, then turned
both halves into flat row indices for `sparse_attn_2src` with `arange`, `where`,
`add`, `reshape` -- ~28 launches per layer of pure index arithmetic (v95 census).

`prefill_index_lists` writes the two flat lists directly, one program per
(sequence, query):
  * window: query s sees tokens ``max(s - W + 1, 0) .. s`` of its own sequence, as
    flat rows ``b * n_raw + m``; a query past ``lengths[b]`` (padding) sees nothing.
  * HCA compressed: every complete entry ``e < min((s + 1) // ratio, L // ratio)``
    as flat rows ``b * n_c + e``.
  * CSA compressed: the indexer's selection ``sel[b, s, :]`` (ids carrying the
    ``n_raw`` offset `index_lists` used) re-based to flat rows ``b * n_c + id``.
``-1`` everywhere else -- the sentinel `sparse_attn_2src` reads as "attend nothing".
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:                                    # pragma: no cover
    HAVE_TRITON = False

if HAVE_TRITON:

    @triton.jit
    def _prefill_index_lists_kernel(i1_ptr, i2_ptr, sel_ptr, len_ptr,
                                    S, KW, K2, n_raw, n_c, ratio, sel_offset,
                                    stride_i1, stride_i2, stride_sel,
                                    W: tl.constexpr, HAVE_LEN: tl.constexpr, MODE: tl.constexpr,
                                    BLOCK_W: tl.constexpr, BLOCK_K: tl.constexpr):
        """MODE 0: window only. MODE 1: window + HCA entries. MODE 2: window + selection."""
        t = tl.program_id(0)
        b = t // S
        s_idx = t % S
        L = S
        if HAVE_LEN:
            L = tl.load(len_ptr + b)
        q_ok = s_idx < L
        # --- window ids
        k = tl.arange(0, BLOCK_W)
        k_ok = k < KW
        m = tl.maximum(s_idx - W + 1, 0) + k
        ok1 = k_ok & q_ok & (m <= s_idx)
        v1 = tl.where(ok1, (b * n_raw + m).to(tl.int32), -1)
        tl.store(i1_ptr + t.to(tl.int64) * stride_i1 + k, v1, mask=k_ok)
        # --- compressed ids
        if MODE == 1:
            e = tl.arange(0, BLOCK_K)
            e_ok = e < K2
            vis = tl.minimum((s_idx + 1) // ratio, L // ratio)
            ok2 = e_ok & q_ok & (e < vis)
            v2 = tl.where(ok2, (b * n_c + e).to(tl.int32), -1)
            tl.store(i2_ptr + t.to(tl.int64) * stride_i2 + e, v2, mask=e_ok)
        if MODE == 2:
            e = tl.arange(0, BLOCK_K)
            e_ok = e < K2
            sel = tl.load(sel_ptr + t.to(tl.int64) * stride_sel + e, mask=e_ok, other=-1)
            ok2 = e_ok & (sel >= 0)
            v2 = tl.where(ok2, (sel - sel_offset + b * n_c).to(tl.int32), -1)
            tl.store(i2_ptr + t.to(tl.int64) * stride_i2 + e, v2, mask=e_ok)


_DUMMIES: dict = {}


def _dummy(device):
    """A one-element int32 tensor per device for the arguments a mode does not read."""
    key = str(device)
    t = _DUMMIES.get(key)
    if t is None:
        t = _DUMMIES[key] = torch.zeros(1, dtype=torch.int32, device=device)
    return t


def prefill_index_lists(b: int, s: int, window_size: int, n_raw: int, n_c: int, ratio: int,
                        lengths: torch.Tensor | None, sel: torch.Tensor | None,
                        sel_offset: int, device):
    """Returns ``(i1 [b*s, kw] int64, i2 [b*s, K2] int64 or None)`` for `sparse_attn_2src`.
    ``n_c`` = 0 means no compressed region. ``sel`` ``[b, s, k]`` (CSA) carries ids
    offset by ``sel_offset``; without it an HCA layer attends every complete entry."""
    kw = min(s, window_size)
    if sel is not None:
        K2 = sel.shape[-1]; mode = 2
    elif n_c > 0:
        K2 = n_c; mode = 1
    else:
        K2 = 0; mode = 0
    # int32 out: `sparse_attn_2src` casts to int32 anyway (a copy per list per layer for int64)
    i1 = torch.empty((b * s, kw), dtype=torch.int32, device=device)
    i2 = torch.empty((b * s, K2), dtype=torch.int32, device=device) if K2 > 0 else None
    have_len = lengths is not None
    dummy = _dummy(device)
    if have_len:
        lens = torch.as_tensor(lengths, device=device)
        if lens.dtype != torch.int32 or not lens.is_contiguous():
            lens = lens.to(torch.int32).contiguous()
    else:
        lens = dummy
    sel2 = sel.reshape(b * s, K2) if sel is not None else dummy
    if sel is not None and not sel2.is_contiguous():
        sel2 = sel2.contiguous()
    _prefill_index_lists_kernel[(b * s,)](
        i1, i2 if i2 is not None else i1, sel2, lens,
        s, kw, K2, n_raw, n_c, int(ratio), int(sel_offset),
        i1.stride(0), i2.stride(0) if i2 is not None else 0, sel2.stride(0) if sel is not None else 0,
        W=window_size, HAVE_LEN=have_len, MODE=mode if K2 > 0 else 0,
        BLOCK_W=triton.next_power_of_2(max(kw, 1)), BLOCK_K=triton.next_power_of_2(max(K2, 1)),
        num_warps=4)
    return i1, i2
