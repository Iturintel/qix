"""Fused mHC split + Sinkhorn: 20 iterations in one launch.

WHY. Measured on a B300 after the MXFP4 kernel landed, a 43-layer decode step is
325 ms of which `hc_pre` is 85.6 ms (26.3%). The arithmetic is trivial -- `comb`
is a 4x4 matrix, 16 numbers -- but the SHAPE of the computation is 20 sequential
row/column normalisations, each a separate tiny kernel:

    43 layers x 2 halves x 20 iterations = 1,720 sequential ops per token,
    each a reduction over 16 elements.

That is pure launch overhead. Everything fits in registers, so one program per
row does the split, the softmax and all 20 iterations without touching memory in
between, collapsing ~40 launches per call into 1.

THE FOUR DETAILS THE TORCH VERSION DOCUMENTS, preserved exactly:

  * `pre` adds eps AFTER the sigmoid; `post` does not, and is scaled by 2. They
    use different entries of hc_scale (0 and 1) and different slices of hc_base.
  * `comb` is an affine read with hc_scale[2], then a row SOFTMAX plus eps.
  * the order is: row softmax, ONE column normalise, then (iters-1) x (row,
    column) -- so `iters` column passes and `iters-1` row passes. Asymmetric, and
    faithfully so.
  * every division carries + eps EXCEPT the row softmax, which is a true softmax.

fp32 throughout: 20 divide-by-sum passes in bf16 would drift.
"""
from __future__ import annotations

import torch

__all__ = ["HAVE_TRITON", "hc_split_sinkhorn_fused"]

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:                                     # pragma: no cover
    triton = None
    tl = None
    HAVE_TRITON = False


if HAVE_TRITON:

    @triton.jit
    def _hc_split_sinkhorn_kernel(
        mixes_ptr, scale_ptr, base_ptr, pre_ptr, post_ptr, comb_ptr,
        n_rows, MIX: tl.constexpr, HC: tl.constexpr, ITERS: tl.constexpr,
        EPS: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= n_rows:
            return
        h = tl.arange(0, HC)
        s0 = tl.load(scale_ptr + 0)
        s1 = tl.load(scale_ptr + 1)
        s2 = tl.load(scale_ptr + 2)
        base_m = mixes_ptr + row * MIX

        # pre: sigmoid THEN + eps
        pre = tl.sigmoid(tl.load(base_m + h) * s0 + tl.load(base_ptr + h)) + EPS
        # post: scaled by 2, and NO eps
        post = 2.0 * tl.sigmoid(
            tl.load(base_m + HC + h) * s1 + tl.load(base_ptr + HC + h))

        # comb: affine, then row softmax + eps
        off = 2 * HC + h[:, None] * HC + h[None, :]
        c = tl.load(base_m + off) * s2 + tl.load(base_ptr + off)
        c = c - tl.max(c, axis=1)[:, None]
        c = tl.exp(c)
        c = c / tl.sum(c, axis=1)[:, None]
        c = c + EPS

        # ONE column pass, then (ITERS-1) x (row, column). Asymmetric on purpose.
        c = c / (tl.sum(c, axis=0)[None, :] + EPS)
        for _ in tl.static_range(ITERS - 1):
            c = c / (tl.sum(c, axis=1)[:, None] + EPS)
            c = c / (tl.sum(c, axis=0)[None, :] + EPS)

        tl.store(pre_ptr + row * HC + h, pre)
        tl.store(post_ptr + row * HC + h, post)
        tl.store(comb_ptr + row * HC * HC + h[:, None] * HC + h[None, :], c)


def hc_split_sinkhorn_fused(mixes: torch.Tensor, hc_scale: torch.Tensor,
                            hc_base: torch.Tensor, hc_mult: int = 4,
                            sinkhorn_iters: int = 20, eps: float = 1e-6):
    """One-launch replacement for ``mhc.hc_split_sinkhorn``.

    Falls back to the torch version off-CUDA or without Triton, so correctness
    never depends on the kernel being present.
    """
    hc = int(hc_mult)
    mix_hc = (2 + hc) * hc
    if mixes.shape[-1] != mix_hc:
        raise ValueError(
            f"mixes last dim is {mixes.shape[-1]}, expected (2 + {hc}) * {hc} "
            f"= {mix_hc}")
    if not (HAVE_TRITON and mixes.is_cuda):
        from tnd.kernels.mhc import hc_split_sinkhorn
        return hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult,
                                 sinkhorn_iters, eps)

    lead = mixes.shape[:-1]
    m = mixes.reshape(-1, mix_hc).float().contiguous()
    n = m.shape[0]
    pre = torch.empty((n, hc), device=m.device, dtype=torch.float32)
    post = torch.empty((n, hc), device=m.device, dtype=torch.float32)
    comb = torch.empty((n, hc, hc), device=m.device, dtype=torch.float32)
    _hc_split_sinkhorn_kernel[(n,)](
        m, hc_scale.float().contiguous(), hc_base.float().contiguous(),
        pre, post, comb, n,
        MIX=mix_hc, HC=hc, ITERS=int(sinkhorn_iters), EPS=eps,
    )
    return (pre.reshape(*lead, hc), post.reshape(*lead, hc),
            comb.reshape(*lead, hc, hc))
