"""2f: the V4 decoder block -- mHC wiring around attention and the FFN.

WHAT mHC CHANGES. Every other decoder in TND carries ONE residual tensor
``[b, s, d]`` and adds each sublayer's output to it. V4 carries ``hc_mult``
copies -- the stream is ``[b, s, hc, d]`` -- and each sublayer:

    residual = stream                         # [b, s, hc, d]
    x, post, comb = hc_pre(stream, ...)       # collapse hc -> 1, [b, s, d]
    x = norm(x)
    x = sublayer(x)
    stream = hc_post(x, residual, post, comb) # expand 1 -> hc, mixing old copies

So it is not a residual ADD at all: ``hc_post`` writes each of the ``hc`` copies
as a learned combination of the sublayer output and a Sinkhorn-normalised mix of
the previous copies. That is why 2b could not be "bolted on": the stream SHAPE
differs, so every sublayer boundary in the block changes.

THE ORDER MATTERS AND IS EASY TO INVERT. ``attn_norm`` / ``ffn_norm`` are
weighted RMSNorms and they come AFTER the ``hc_pre`` reduction, not before it.
``hc_pre`` does its own unweighted normalisation internally. Normalising the
stream before reducing it applies a weighted norm to ``hc*d`` values, which is
the wrong function and the wrong parameter shape.

TWO INDEPENDENT PARAMETER SETS. The attention and FFN halves each own
``hc_fn`` ``[mix_hc, hc*d]``, ``hc_base`` ``[mix_hc]`` and ``hc_scale`` ``[3]``,
where ``mix_hc = (2 + hc_mult) * hc_mult`` -- 24 at ``hc_mult=4``, which splits
as ``pre`` (4) + ``post`` (4) + ``comb`` (16). Sharing one set between the two
halves halves the parameter count and silently ties two different mixings.

The FFN is injected rather than constructed here: the real one is the V4 MoE
(hash routing, ``sqrtsoftplus``, clamped SwiGLU -- 2a), and keeping it out lets
the mHC wiring be tested against a trivial FFN with no MoE machinery in the way.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from tnd.kernels.mhc import hc_post, hc_pre

__all__ = ["mix_hc_width", "V4Block"]


def mix_hc_width(hc_mult: int) -> int:
    """``(2 + hc_mult) * hc_mult`` -- the width `hc_split_sinkhorn` splits.

    It is ``pre`` (hc) + ``post`` (hc) + ``comb`` (hc*hc). At hc_mult=4 that is
    4 + 4 + 16 = 24.
    """
    return (2 + hc_mult) * hc_mult


class V4Block(nn.Module):

    def __init__(self, layer_id: int, dim: int, attn: nn.Module, ffn: nn.Module,
                 hc_mult: int = 4, hc_sinkhorn_iters: int = 20,
                 norm_eps: float = 1e-6, hc_eps: float = 1e-6,
                 dtype: torch.dtype = torch.float32):
        super().__init__()
        self.layer_id = layer_id
        self.dim = dim
        self.hc_mult = hc_mult
        self.hc_sinkhorn_iters = hc_sinkhorn_iters
        self.norm_eps = norm_eps
        self.hc_eps = hc_eps
        self.attn = attn
        self.ffn = ffn

        mix = mix_hc_width(hc_mult)
        hc_dim = hc_mult * dim
        # fp32: the Sinkhorn normalisation is iterative and runs in fp32 in the
        # reference, so its inputs are kept there too.
        self.hc_attn_fn = nn.Parameter(torch.zeros(mix, hc_dim, dtype=torch.float32))
        self.hc_ffn_fn = nn.Parameter(torch.zeros(mix, hc_dim, dtype=torch.float32))
        self.hc_attn_base = nn.Parameter(torch.zeros(mix, dtype=torch.float32))
        self.hc_ffn_base = nn.Parameter(torch.zeros(mix, dtype=torch.float32))
        self.hc_attn_scale = nn.Parameter(torch.ones(3, dtype=torch.float32))
        self.hc_ffn_scale = nn.Parameter(torch.ones(3, dtype=torch.float32))
        # Weighted RMSNorms, applied AFTER the hc_pre reduction.
        self.attn_norm_weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        self.ffn_norm_weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def _rmsnorm(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        h = x.float()
        h = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + self.norm_eps)
        return (h * weight).to(x.dtype)

    def forward(self, stream: torch.Tensor, *, attn_kwargs=None,
                ffn_kwargs=None, sp=None) -> torch.Tensor:
        """``[b, s, hc, d]`` in, ``[b, s, hc, d]`` out.

        ``sp``: the step's `deepseek_v4_seqpar.ShardCtx` under sequence
        parallelism -- ``stream`` is then this rank's ``[T/N, hc, d]`` rows and
        the attention and the MoE see the gathered rows and return partials
        the context reduce-scatters. None (or an identity context) is the
        plain path."""
        from tnd.models.deepseek_v4_seqpar import IDENTITY
        sp = sp if sp is not None else IDENTITY
        if sp.active:
            if stream.dim() != 3 or stream.shape[-2] != self.hc_mult:
                raise ValueError(f"a sharded stream is [T/N, hc={self.hc_mult}, d], got "
                                 f"{tuple(stream.shape)}")
        elif stream.dim() != 4 or stream.shape[-2] != self.hc_mult:
            raise ValueError(
                f"stream must be [b, s, hc={self.hc_mult}, d={self.dim}], got "
                f"{tuple(stream.shape)}. V4's residual is hc_mult parallel "
                f"copies, not one tensor -- entering with [b, s, d] means the "
                f"mHC wiring was skipped.")
        attn_kwargs = attn_kwargs or {}
        ffn_kwargs = ffn_kwargs or {}

        residual = stream
        x, post, comb = hc_pre(stream, self.hc_attn_fn, self.hc_attn_scale,
                               self.hc_attn_base, self.hc_mult,
                               self.hc_sinkhorn_iters, self.norm_eps, self.hc_eps)
        x = self._rmsnorm(x, self.attn_norm_weight)
        # `rows`: under data-parallel attention this rank's rows of the step
        # (`sp.span()`), else None; `attn_y` pads (DPA) or reduce-scatters
        x = sp.attn_y(self.attn(sp.gather_x(x), rows=sp.span(), **attn_kwargs))
        stream = hc_post(x, residual, post, comb)

        residual = stream
        x, post, comb = hc_pre(stream, self.hc_ffn_fn, self.hc_ffn_scale,
                               self.hc_ffn_base, self.hc_mult,
                               self.hc_sinkhorn_iters, self.norm_eps, self.hc_eps)
        x = self._rmsnorm(x, self.ffn_norm_weight)
        x = sp.scatter_y(self.ffn(sp.gather_x(x), **ffn_kwargs))
        return hc_post(x, residual, post, comb)
