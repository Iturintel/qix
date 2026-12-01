"""Fused gathered sparse attention with an attention sink.

SEPARATE FROM `v4_sparse_attn_triton` ON PURPOSE. That module transcribes the
reference kernel and guarantees it never touches CUDA at import time: triton is
imported lazily inside the call, and its own test asserts the module has no
`triton` attribute at module scope. This one needs `@triton.jit` at module
scope, so the two cannot share a file without breaking that guarantee.

WHY. Measured on a B300 after three kernels, attention is 79.3 ms of a 143 ms
decode step, and inside it:

    sparse_attn   34.0 ms   <- the largest single item
    compressor    13.2 ms
    q_path        13.0 ms
    kv_path        7.4 ms
    out_proj       7.3 ms
    rope           5.2 ms
    cache_cat      1.1 ms   <- not the problem, contrary to expectation

The torch version does gather -> einsum -> masked_fill -> amax -> exp -> sum ->
einsum -> divide, materialising a [k, 512] gather per layer. This does all of it
in one pass with a FlashAttention-style online softmax: KV rows are read straight
from the cache at their indices and accumulated, never assembled.

THE SINK ENTERS THE DENOMINATOR ONLY. After the loop,

    sum_exp += exp(attn_sink[h] - running_max)

and nothing is added to the numerator, so a head can decline to attend and its
output shrinks toward zero. Adding it to the numerator too -- the obvious
misreading -- passes every shape check and fails the limit tests.

A ``-1`` INDEX MUST CONTRIBUTE NOTHING. It is common: early queries have no
complete compressed block and an unwrapped window ring has empty slots. The
gather is masked to zero AND the logit forced to -inf, because a zeroed KV row
still yields a logit of 0, which after softmax is an ordinary weight.

Falls back to the torch implementation without Triton or off-CUDA.
"""
from __future__ import annotations

import torch

__all__ = ["HAVE_TRITON", "sparse_attn_fused"]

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
    def _sparse_attn_kernel(
        q_ptr, kv_ptr, sink_ptr, idx_ptr, o_ptr,
        M, H, N, KTOP,
        stride_qm, stride_qh, stride_qd,
        stride_kn, stride_kd,
        stride_im, stride_ik,
        stride_om, stride_oh, stride_od,
        scale,
        D: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        """One program per (query position, head tile). Batch is folded into M."""
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        if pid_m >= M:
            return
        offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        offs_d = tl.arange(0, D)
        q = tl.load(
            q_ptr + pid_m * stride_qm + offs_h[:, None] * stride_qh
            + offs_d[None, :] * stride_qd,
            mask=(offs_h[:, None] < H), other=0.0,
        ).to(tl.float32)

        acc = tl.zeros((BLOCK_H, D), dtype=tl.float32)
        m_i = tl.full((BLOCK_H,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)

        for k0 in range(0, KTOP, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            kmask = offs_k < KTOP
            idx = tl.load(idx_ptr + pid_m * stride_im + offs_k * stride_ik,
                          mask=kmask, other=-1)
            valid = (idx >= 0) & kmask
            safe = tl.where(valid, idx, 0)
            kv = tl.load(
                kv_ptr + safe[:, None] * stride_kn + offs_d[None, :] * stride_kd,
                mask=valid[:, None], other=0.0,
            ).to(tl.float32)

            s = tl.dot(q, tl.trans(kv), allow_tf32=False) * scale
            # A zeroed KV row still gives a logit of 0; the mask must be on the
            # LOGIT, not only on the gather.
            s = tl.where(valid[None, :], s, float("-inf"))

            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            alpha = tl.exp(tl.where(m_i == float("-inf"), 0.0, m_i - m_new))
            p = tl.exp(s - m_new[:, None])
            p = tl.where(valid[None, :], p, 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(kv.dtype), kv,
                                                allow_tf32=False)
            m_i = m_new

        # The sink adds to the DENOMINATOR only.
        sink = tl.load(sink_ptr + offs_h, mask=offs_h < H, other=0.0).to(tl.float32)
        m_safe = tl.where(m_i == float("-inf"), 0.0, m_i)
        l_i = l_i + tl.exp(sink - m_safe)
        out = acc / l_i[:, None]

        tl.store(
            o_ptr + pid_m * stride_om + offs_h[:, None] * stride_oh
            + offs_d[None, :] * stride_od,
            out, mask=(offs_h[:, None] < H),
        )


def sparse_attn_fused(q: torch.Tensor, kv: torch.Tensor, attn_sink: torch.Tensor,
                      topk_idxs: torch.Tensor, softmax_scale: float | None = None):
    """One-pass replacement for ``v4_sparse_attn.sparse_attn``.

    ``q`` ``[b, m, h, d]``, ``kv`` ``[b, n, d]``, ``attn_sink`` ``[h]``,
    ``topk_idxs`` ``[b, m, k]``.
    """
    from tnd.kernels.v4_sparse_attn import sparse_attn as _torch_sa

    if not (HAVE_TRITON and q.is_cuda):
        return _torch_sa(q, kv, attn_sink, topk_idxs, softmax_scale)
    b, m, h, d = q.shape
    if kv.shape[0] != b:
        raise ValueError(f"batch mismatch: q {b}, kv {kv.shape[0]}")
    if b != 1:
        # Folding batch into M needs kv to be shared; with b>1 each sequence has
        # its own cache, so fall back rather than silently attend the wrong one.
        return _torch_sa(q, kv, attn_sink, topk_idxs, softmax_scale)
    scale = softmax_scale if softmax_scale is not None else d ** -0.5
    ktop = topk_idxs.shape[-1]
    qf = q.reshape(m, h, d).contiguous()
    kvf = kv.reshape(-1, d).contiguous()
    idx = topk_idxs.reshape(m, ktop).to(torch.int32).contiguous()
    o = torch.empty((m, h, d), device=q.device, dtype=torch.float32)
    BLOCK_H = 16
    BLOCK_K = 32
    grid = (m, triton.cdiv(h, BLOCK_H))
    _sparse_attn_kernel[grid](
        qf, kvf, attn_sink.float().contiguous(), idx, o,
        m, h, kvf.shape[0], ktop,
        qf.stride(0), qf.stride(1), qf.stride(2),
        kvf.stride(0), kvf.stride(1),
        idx.stride(0), idx.stride(1),
        o.stride(0), o.stride(1), o.stride(2),
        scale, D=d, BLOCK_H=BLOCK_H, BLOCK_K=BLOCK_K,
    )
    return o.reshape(b, m, h, d).to(q.dtype)
