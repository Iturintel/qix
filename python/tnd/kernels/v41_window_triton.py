"""DeepSeek-V4.1's decode window table in one launch (D2b).

A decode step's attention on layer ``l`` reads the window: the previous ``win - 1``
positions of each row from the FP8 window store (`V41WindowStore`: E4M3 values with
an E8M0 scale per 32 lanes, lossless) and this token's row, which
`V41Attention.window_kv_write` has just written. The torch chain was, per layer:
a clamp, a uint8 gather, a view, the dequantisation (`dequant_window`: a cast, a
shift, a view, a product, two reshapes), the validity product and a `cat` with
the new row -- ~10 launches on a [B, win, 512] table, forty times a step. Here one
kernel per layer: program (row, position) reads the slot's 512 bytes and 16 scale
bytes, dequantises in bf16 (exact: an E4M3 value has 3 mantissa bits and the
scale is a power of two, as `dequant_window` says), writes zeros where the
position is invalid, and copies the new row into the last position.

The chunk road (`_attention_chunk`) appends ``S`` new rows instead of one: the same
kernel, grid ``(B, win - 1 + S)``.

`window_read_torch` is the twin: the chain, as `V41PagedRunner._attention_decode`
ran it. `TND_V41_WINDOW_READ_FUSED=0` keeps the chain.
"""
from __future__ import annotations

import os

import torch

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:                                    # pragma: no cover
    HAVE_TRITON = False

GROUP = 32          # lanes per E8M0 scale (deepseek_v41_window.GROUP)
_E_MIN, _E_MAX = -127, 127


def window_read_fused(x: torch.Tensor) -> bool:
    """Whether the decode road takes `window_read` for tensors on ``x``'s device."""
    return (os.environ.get("TND_V41_WINDOW_READ_FUSED", "1") == "1" and HAVE_TRITON
            and x.is_cuda)


def window_read_torch(vals: torch.Tensor, scales: torch.Tensor, slots: torch.Tensor,
                      valid: torch.Tensor, kv_new: torch.Tensor) -> torch.Tensor:
    """The chain: ``[B, win-1+S, D]`` bf16 = ``cat(read_planned(slots, valid), kv_new)``.
    ``vals`` ``[N, D]`` fp8 (or its uint8 view), ``scales`` ``[N, D/32]`` uint8,
    ``slots`` / ``valid`` ``[B, win-1]``, ``kv_new`` ``[B, S, D]`` bf16."""
    from tnd.models.deepseek_v41_window import dequant_window
    idx = slots.clamp(min=0)
    v = vals.view(torch.uint8)[idx].view(torch.float8_e4m3fn)
    kv = dequant_window(v, scales[idx])
    prev = kv * valid.unsqueeze(-1).to(kv.dtype)
    return torch.cat([prev, kv_new.to(prev.dtype)], dim=1)


if HAVE_TRITON:

    @triton.jit
    def _window_read_kernel(vals_ptr, scales_ptr, slots_ptr, valid_ptr, new_ptr, out_ptr,
                            prev, stride_sb, stride_nb, stride_ns, stride_ob,
                            D: tl.constexpr, GROUP: tl.constexpr):
        b = tl.program_id(0)
        j = tl.program_id(1)                          # 0 .. prev-1 from the store, then the new rows
        d = tl.arange(0, D)
        ob = out_ptr + b * stride_ob + j * D
        if j >= prev:
            row = tl.load(new_ptr + b * stride_nb + (j - prev) * stride_ns + d)
            tl.store(ob + d, row)
            return
        slot = tl.load(slots_ptr + b * stride_sb + j)
        ok = tl.load(valid_ptr + b * stride_sb + j) != 0
        s = tl.where(slot < 0, 0, slot).to(tl.int64)
        v = tl.load(vals_ptr + s * D + d).to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)
        e = tl.load(scales_ptr + s * (D // GROUP) + d // GROUP).to(tl.int16)
        e = tl.minimum(tl.maximum(e, 0), 254)         # _E_MIN + 127 .. _E_MAX + 127
        scale = (e << 7).to(tl.int16).to(tl.bfloat16, bitcast=True)   # 2 ** (byte - 127) from its bits
        row = v * scale                               # exact in bf16 (3 mantissa bits x a power of two)
        row = tl.where(ok, row, 0.0).to(tl.bfloat16)
        tl.store(ob + d, row)


def window_read(vals: torch.Tensor, scales: torch.Tensor, slots: torch.Tensor,
                valid: torch.Tensor, kv_new: torch.Tensor,
                out: torch.Tensor | None = None) -> torch.Tensor:
    """``[B, win-1+S, D]`` bf16 in one launch: positions ``0 .. win-2`` from the store
    at ``slots`` (zero where ``valid`` is false), then the ``S`` rows of ``kv_new``
    ``[B, S, D]`` (one at decode, the chunk at prefill). Off CUDA or without Triton
    it runs the twin."""
    B, wm1 = slots.shape
    D = vals.shape[-1]
    S = kv_new.shape[1] if kv_new.dim() == 3 else 1
    if not (HAVE_TRITON and vals.is_cuda):
        return window_read_torch(vals, scales, slots, valid, kv_new)
    if D & (D - 1) or D % GROUP:
        raise ValueError(f"window width {D} must be a power of two and a multiple of {GROUP}")
    if scales.shape[-1] != D // GROUP:
        raise ValueError(f"scales {tuple(scales.shape)} do not match a width-{D} store")
    v8 = vals.view(torch.uint8)
    v8 = v8 if v8.is_contiguous() else v8.contiguous()
    sc = scales if scales.is_contiguous() else scales.contiguous()
    sl = slots if slots.stride(-1) == 1 else slots.contiguous()
    va = valid.view(torch.uint8) if valid.dtype == torch.bool else valid
    va = va if va.stride(-1) == 1 and va.stride(0) == sl.stride(0) else va.contiguous()
    if va.stride(0) != sl.stride(0):
        sl = sl.contiguous(); va = va.contiguous()
    new = kv_new.reshape(B, S, D)
    if new.dtype != torch.bfloat16:
        new = new.to(torch.bfloat16)
    new = new if new.stride(-1) == 1 else new.contiguous()
    rows = wm1 + S
    if out is None:
        out = torch.empty((B, rows, D), dtype=torch.bfloat16, device=vals.device)
    elif tuple(out.shape) != (B, rows, D) or out.dtype != torch.bfloat16 or not out.is_contiguous():
        raise ValueError(f"window_read: `out` must be a contiguous bf16 [B, {rows}, D]")
    if B == 0:
        return out
    _window_read_kernel[(B, rows)](v8, sc, sl, va, new, out, wm1, sl.stride(0), new.stride(0),
                                   new.stride(1), out.stride(0), D=D, GROUP=GROUP, num_warps=4)
    return out
