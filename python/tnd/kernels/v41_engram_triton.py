"""DeepSeek-V4.1's Engram gate in one launch ( row 4).

`V41Engram.forward` (`models/deepseek_v41_layers.py`) looks up the n-gram rows and
runs the `wkv` GEMM; everything after that is a chain of ~10 fp32 passes over the
``[T, hc, dim]`` stream: the GEMM output split into a per-copy key and a shared
value, the stream and the key normalised per (token, copy) by their own RMS, the
weighted dot of stream against key scaled by ``dim^-0.5``, a signed square root
floored at 1e-6, a sigmoid, and ``stream + gate * value`` back into every copy.
`engram_gate` does that in one kernel: one program per (token, copy), two passes
over the lanes in steps of ``BLOCK`` (the largest power of two dividing ``dim``,
at most 1,024: V4.1-Flash's 5,120 is 5 steps):

1. the sums of ``stream^2``, ``key^2`` and ``stream * weight * key``;
2. the gate from the three sums;
3. ``(stream + gate * value)`` written in bf16.

Numerics: fp32 throughout, as the chain; the three reductions sum in another
order, so the gate can move by an fp32 ulp and a bf16 lane can flip by one ulp
on rare lanes. `engram_gate_torch` is the twin: the same ops in the kernel's
order, bit-equal to the chain on CPU. ``TND_V41_ENGRAM_FUSED=0`` keeps the chain.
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

CLAMP = 1e-6            # the reference's `clamp_value`: the floor under |dot| before the sqrt


def engram_fused(x: torch.Tensor) -> bool:
    """Whether `V41Engram.forward` runs `engram_gate`: on CUDA with Triton unless
    ``TND_V41_ENGRAM_FUSED=0``. The torch chain is the reference elsewhere."""
    return HAVE_TRITON and x.is_cuda and os.environ.get("TND_V41_ENGRAM_FUSED", "1") != "0"


def gate_block(dim: int) -> int:
    """Lanes per step: the largest power of two dividing ``dim``, at most 1,024."""
    b = min(dim & -dim, 1024)
    if b < 16:
        raise ValueError(f"dim={dim}: the largest power of two dividing it is {b}; the Engram "
                         "gate kernel needs steps of at least 16 lanes")
    return b


if HAVE_TRITON:

    @triton.jit
    def _engram_gate_kernel(x_ptr, kv_ptr, w_ptr, mask_ptr, out_ptr,
                            stride_xt, stride_kt,
                            HC: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr,
                            EPS: tl.constexpr, SCALE: tl.constexpr, CLAMP: tl.constexpr,
                            MASK: tl.constexpr):
        t = tl.program_id(0)
        c = tl.program_id(1)
        xb = x_ptr + t.to(tl.int64) * stride_xt + c * D           # the stream copy [D] bf16
        kb = kv_ptr + t.to(tl.int64) * stride_kt + c * D          # the key copy [D] bf16 (kv[:, :HC*D])
        vb = kv_ptr + t.to(tl.int64) * stride_kt + HC * D         # the shared value [D] bf16
        wb = w_ptr + c * D                                        # the fp32 weight row [D]
        ob = out_ptr + t.to(tl.int64) * HC * D + c * D
        ss_h = tl.zeros([1], dtype=tl.float32)
        ss_k = tl.zeros([1], dtype=tl.float32)
        dot = tl.zeros([1], dtype=tl.float32)
        for d0 in tl.static_range(0, D, BLOCK):
            d = d0 + tl.arange(0, BLOCK)
            h = tl.load(xb + d).to(tl.float32)
            k = tl.load(kb + d).to(tl.float32)
            w = tl.load(wb + d).to(tl.float32)
            ss_h += tl.sum(h * h, axis=0)
            ss_k += tl.sum(k * k, axis=0)
            dot += tl.sum(h * w * k, axis=0)
        rstd = tl.rsqrt(ss_h / D + EPS) * tl.rsqrt(ss_k / D + EPS)
        dot = dot * rstd * SCALE
        mag = tl.sqrt(tl.maximum(tl.abs(dot), CLAMP))
        gate = tl.sigmoid(tl.where(dot < 0, -mag, mag))            # copysign(sqrt(...), dot)
        if MASK:
            keep = tl.load(mask_ptr + t)
            gate = tl.where(keep != 0, gate, 0.0)
        for d0 in tl.static_range(0, D, BLOCK):
            d = d0 + tl.arange(0, BLOCK)
            h = tl.load(xb + d).to(tl.float32)
            v = tl.load(vb + d).to(tl.float32)
            tl.store(ob + d, (h + gate * v).to(tl.bfloat16))


def engram_gate(x: torch.Tensor, kv: torch.Tensor, weight: torch.Tensor, eps: float,
                token_mask: torch.Tensor | None = None) -> torch.Tensor:
    """``x`` ``[..., hc, dim]`` bf16 (the stream), ``kv`` ``[..., dim * (hc + 1)]`` bf16
    (the `wkv` output: ``hc`` keys then the value), ``weight`` ``[hc, dim]`` fp32
    (``q_weight * k_weight``), ``token_mask`` ``[...]`` bool or None. Returns the
    gated stream in ``x``'s shape and dtype."""
    if not (HAVE_TRITON and x.is_cuda):
        raise RuntimeError("engram_gate needs Triton and a CUDA tensor")
    HC, D = x.shape[-2], x.shape[-1]
    if kv.shape[-1] != D * (HC + 1):
        raise ValueError(f"kv has {kv.shape[-1]} lanes, expected dim * (hc + 1) = {D * (HC + 1)}")
    if x.dtype != torch.bfloat16 or kv.dtype != torch.bfloat16:
        raise ValueError("the Engram gate kernel takes a bf16 stream and a bf16 wkv output")
    lead = x.shape[:-2]
    x2 = x.reshape(-1, HC, D)
    if x2.stride(-1) != 1 or x2.stride(-2) != D:
        x2 = x2.contiguous()
    kv2 = kv.reshape(-1, D * (HC + 1))
    if kv2.stride(-1) != 1:
        kv2 = kv2.contiguous()
    T = x2.shape[0]
    if kv2.shape[0] != T:
        raise ValueError(f"{T} stream rows, {kv2.shape[0]} wkv rows")
    w = weight.reshape(HC, D)
    if w.dtype != torch.float32 or not w.is_contiguous():
        w = w.float().contiguous()
    out = torch.empty_like(x2)
    if token_mask is not None:
        m = token_mask.reshape(-1)
        if m.numel() != T:
            raise ValueError(f"{T} rows, {m.numel()} mask entries")
        m = (m.view(torch.uint8) if m.dtype == torch.bool else m.to(torch.uint8)).contiguous()
    else:
        m = out                                                  # unused pointer
    if T:
        _engram_gate_kernel[(T, HC)](
            x2, kv2, w, m, out, x2.stride(0), kv2.stride(0),
            HC=HC, D=D, BLOCK=gate_block(D), EPS=eps, SCALE=D ** -0.5, CLAMP=CLAMP,
            MASK=token_mask is not None, num_warps=4)
    return out.reshape(*lead, HC, D)


def engram_gate_torch(x: torch.Tensor, kv: torch.Tensor, weight: torch.Tensor, eps: float,
                      token_mask: torch.Tensor | None = None) -> torch.Tensor:
    """The kernel's arithmetic in torch, in its order: the CPU twin of `engram_gate`
    (and the chain `V41Engram.forward` runs after `wkv`, op for op)."""
    HC, D = x.shape[-2], x.shape[-1]
    key, value = kv.split([HC * D, D], dim=-1)
    key = key.float().unflatten(-1, (HC, D))
    h = x.float()
    w = weight.float()
    rstd = torch.rsqrt(h.square().mean(-1) + eps) * torch.rsqrt(key.square().mean(-1) + eps)
    dot = (h * w * key).sum(-1) * rstd * D ** -0.5
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(CLAMP).sqrt(), dot))
    if token_mask is not None:
        gate = gate.masked_fill(~token_mask.unsqueeze(-1), 0)
    return (h + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(x.dtype)
