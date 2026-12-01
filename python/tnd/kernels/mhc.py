"""mHC — Manifold-Constrained Hyper-Connections (DeepSeek-V4).

mHC REPLACES THE RESIDUAL STREAM. Every TND decoder layer today does

    x = x + attn(norm(x));  x = x + ffn(norm(x))

V4 instead carries ``hc_mult`` copies of the hidden state (4 on both released
variants) and mixes them with per-token, per-layer weights derived from the state
itself. So this is a change to the layer skeleton, not an op bolted on -- which
is why Phase 2b comes before the KV and attention work: everything after it
builds on this shape.

Reference: ``inference/model.py`` (``Block.hc_pre``/``hc_post``,
``ParallelHead.hc_head``) and ``inference/kernel.py``
(``hc_split_sinkhorn_kernel``) shipped with ``deepseek-ai/DeepSeek-V4-Flash``.
Everything below is transcribed from those, not inferred.

Shapes, once:

    stream    [..., hc, d]        the hc copies
    hc_fn     [mix_hc, hc*d]      mix_hc = (2 + hc) * hc
    hc_base   [mix_hc]
    hc_scale  [3]                 one scale each for pre / post / comb
    pre       [..., hc]           reduce hc copies -> 1
    post      [..., hc]           expand the layer output back to hc
    comb      [..., hc, hc]       mix the old copies among themselves

THE THREE OUTPUTS COME FROM ONE PROJECTION. `mixes` is a single
``[..., mix_hc]`` vector, split by offset: ``[0, hc)`` is pre, ``[hc, 2hc)`` is
post, and the remaining ``hc*hc`` is comb. Reading those slices in a different
order is the easy mistake and produces a plausible model that mixes the wrong
things.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def hc_split_sinkhorn(
    mixes: torch.Tensor,          # [..., (2+hc)*hc] fp32
    hc_scale: torch.Tensor,       # [3] fp32
    hc_base: torch.Tensor,        # [(2+hc)*hc] fp32
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split ``mixes`` into ``(pre, post, comb)`` and Sinkhorn-normalise comb.

    Transcribed from ``hc_split_sinkhorn_kernel``. Four details matter and none
    of them are guessable from the shapes:

    * ``pre`` adds ``eps`` AFTER the sigmoid; ``post`` does not, and is scaled
      by **2**. They use different entries of ``hc_scale`` (0 and 1) and
      different slices of ``hc_base``.
    * ``comb`` is a plain affine read of the remaining ``hc*hc`` entries with
      ``hc_scale[2]``, then row-**softmax** plus ``eps``.
    * the sequence is one row softmax, then ONE column normalise, then
      ``iters - 1`` × (row, column) -- ``iters`` column passes and ``iters - 1``
      row passes. Transcribed faithfully, but MEASURED to be numerically
      immaterial: the pass the reference omits is the one IMMEDIATELY AFTER the
      row softmax, and there -- and only there -- a row normalise divides by
      ~1. Downstream row passes are kept and do matter. Sinkhorn also converges
      long before 20 iterations. Symmetric ``iters`` × (row, column) agrees to 8.9e-08 (fp32
      epsilon). Kept in this form because matching the reference costs nothing
      and removes a question; NOT because a symmetric version would be wrong.
    * every division carries ``+ eps`` in the denominator EXCEPT the row softmax,
      which is a true softmax.

    Runs in fp32. The reference declares these parameters under
    ``set_dtype(torch.float32)`` and the whole path is fp32; Sinkhorn is 20
    iterations of divide-by-sum, so bf16 would drift.
    """
    hc = int(hc_mult)
    mix_hc = (2 + hc) * hc
    if mixes.shape[-1] != mix_hc:
        raise ValueError(
            f"hc_split_sinkhorn: mixes last dim is {mixes.shape[-1]}, expected "
            f"(2 + hc_mult) * hc_mult = (2 + {hc}) * {hc} = {mix_hc}."
        )
    if hc_base.shape[-1] != mix_hc:
        raise ValueError(
            f"hc_split_sinkhorn: hc_base has {hc_base.shape[-1]} entries, "
            f"expected {mix_hc}."
        )
    if hc_scale.numel() != 3:
        raise ValueError(
            f"hc_split_sinkhorn: hc_scale must have 3 entries (pre, post, "
            f"comb); got {hc_scale.numel()}."
        )

    m = mixes.float()
    base = hc_base.float()
    scale = hc_scale.float()

    pre = torch.sigmoid(m[..., :hc] * scale[0] + base[:hc]) + eps
    post = 2.0 * torch.sigmoid(m[..., hc:2 * hc] * scale[1] + base[hc:2 * hc])

    lead = m.shape[:-1]
    comb = (m[..., 2 * hc:] * scale[2] + base[2 * hc:]).reshape(*lead, hc, hc)

    # comb = softmax(comb, -1) + eps   -- a true softmax, no eps in the sum
    comb = comb.softmax(dim=-1) + eps
    # comb = comb / (comb.sum(-2) + eps)
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(int(sinkhorn_iters) - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


def hc_pre(
    stream: torch.Tensor,         # [..., hc, d]
    hc_fn: torch.Tensor,          # [mix_hc, hc*d]
    hc_scale: torch.Tensor,       # [3]
    hc_base: torch.Tensor,        # [mix_hc]
    hc_mult: int,
    sinkhorn_iters: int,
    norm_eps: float,
    hc_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reduce ``hc`` copies to one, and produce the weights ``hc_post`` needs.

    Reference ``Block.hc_pre``. ``rsqrt`` comes from the FLATTENED STREAM's mean
    square and multiplies the PROJECTION: ``mixes = F.linear(x, hc_fn) * rsqrt``.

    Written that way for fidelity, but note what it is NOT: it is not a
    distinction that can be got wrong by accident. ``F.linear`` is linear and
    ``rsqrt`` is one scalar per row, so scaling the projection and scaling the
    input are algebraically identical -- measured equal to 4.8e-07 here. The
    form only matters against a WEIGHTED RMSNorm (``x * rsqrt * w``), which is a
    different function; the reference applies no weight at this point, and
    ``attn_norm``/``ffn_norm`` (which do carry weights) come AFTER this
    reduction, not before it.
    """
    shape, dtype = stream.shape, stream.dtype
    x = stream.flatten(-2).float()                       # [..., hc*d]
    rsqrt = torch.rsqrt(x.square().mean(-1, keepdim=True) + norm_eps)
    mixes = F.linear(x, hc_fn.float()) * rsqrt           # [..., mix_hc]
    # One fused launch on CUDA. `comb` is 4x4 and the 20 iterations are
    # register work, but as separate ops they are ~40 tiny kernel launches per
    # call -- 1,720 per token across 43 layers x 2 halves, which measured 85.6 ms
    # of a 325 ms decode step. Falls back to the torch version elsewhere.
    from tnd.kernels.v4_sinkhorn import HAVE_TRITON as _HAVE_SK
    from tnd.kernels.v4_sinkhorn import hc_split_sinkhorn_fused as _sk_fused
    _split = _sk_fused if (_HAVE_SK and mixes.is_cuda) else hc_split_sinkhorn
    pre, post, comb = _split(
        mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, hc_eps,
    )
    y = torch.sum(pre.unsqueeze(-1) * x.view(shape), dim=-2)   # [..., d]
    return y.to(dtype), post, comb


def hc_post(
    x: torch.Tensor,              # [..., d]      the layer's output
    residual: torch.Tensor,       # [..., hc, d]  the stream as it entered
    post: torch.Tensor,           # [..., hc]
    comb: torch.Tensor,           # [..., hc, hc]
) -> torch.Tensor:                # [..., hc, d]
    """Expand the layer output back to ``hc`` copies and mix in the old ones.

    Reference ``Block.hc_post``:

        y = post[..., :, None] * x[..., None, :]
            + sum_j comb[..., j, k] * residual[..., j, :]

    THE CONTRACTION IS OVER comb's FIRST index. The reference writes
    ``sum(comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2)``, and with
    ``comb`` as ``[..., hc, hc]`` and the sum over the leading hc axis that is
    ``einsum("...jk,...jd->...kd")`` -- a COLUMN contraction. Contracting the
    second index instead (``...jk,...kd->...jd``) type-checks, runs, and mixes
    the copies the wrong way round.
    """
    expanded = post.unsqueeze(-1) * x.unsqueeze(-2)                  # [..., hc, d]
    mixed = torch.einsum("...jk,...jd->...kd", comb.float(), residual.float())
    return (expanded.float() + mixed).type_as(x)


def hc_reduce_head(
    stream: torch.Tensor,         # [..., hc, d]
    hc_fn: torch.Tensor,          # [hc, hc*d]
    hc_scale: torch.Tensor,       # [1]
    hc_base: torch.Tensor,        # [hc]
    norm_eps: float,
    hc_eps: float,
) -> torch.Tensor:                # [..., d]
    """Collapse the stream to one copy before the LM head.

    Reference ``ParallelHead.hc_head``. Same normalisation trick as `hc_pre`,
    but there is NO Sinkhorn and no post/comb: ``hc_fn`` is ``[hc, hc*d]``, so
    ``mixes`` is already ``[..., hc]`` and becomes ``pre`` directly.
    """
    shape, dtype = stream.shape, stream.dtype
    x = stream.flatten(-2).float()
    rsqrt = torch.rsqrt(x.square().mean(-1, keepdim=True) + norm_eps)
    mixes = F.linear(x, hc_fn.float()) * rsqrt                       # [..., hc]
    pre = torch.sigmoid(mixes * hc_scale.float() + hc_base.float()) + hc_eps
    return torch.sum(pre.unsqueeze(-1) * x.view(shape), dim=-2).to(dtype)


def hc_expand(h: torch.Tensor, hc_mult: int) -> torch.Tensor:
    """Enter the stream: one copy -> ``hc_mult`` identical copies.

    Reference: ``h.unsqueeze(2).repeat(1, 1, hc_mult, 1)`` after the embedding.
    A view/expand would alias, and the first ``hc_post`` writes each copy
    differently, so the copies must be real.
    """
    return h.unsqueeze(-2).repeat(*([1] * (h.dim() - 1)), int(hc_mult), 1)
