"""Grouped MXFP4 GEMM: every selected expert in ONE launch.

WHY, measured. After the per-call MXFP4 kernel landed, the MoE was 145.3 ms of a
270 ms decode step, and inside it:

    expert_gemm   108.1 ms   <- 774 calls (43 layers x 6 experts x 3 weights)
    where          14.8 ms
    shared          8.2 ms
    gate            7.9 ms
    bincount sync   6.0 ms   <- NOT the problem, contrary to expectation

108.1 / 774 = 140 us per call, against the kernel's own 130 us floor. The GEMMs
are not slow; there are 774 of them, each doing [1, 4096] @ [2048, 4096] -- a
rounding error of arithmetic wrapped in a launch.

The fix is fewer, larger launches, and that needs a LAYOUT change: 256 separate
per-expert buffers cannot be addressed by one kernel. Stacked as
``[E, N, K/2]``, one program can pick its expert by index. ``fused_moe_triton``
lays out the V2/GLM path the same way, for the same reason.

W1 AND W3 ARE STACKED TOGETHER as ``[E, 2I, K/2]``. They take the same input and
have the same shape, so one grouped call produces both halves of the SwiGLU and
halves the launch count again.

    43 layers x 6 experts x 3 weights = 774 launches
    43 layers x 2 grouped calls       =  86 launches

The kernel maps program -> (token, slot) -> expert id, so the six experts a token
selects are computed concurrently rather than in a Python loop.
"""
from __future__ import annotations

import torch

__all__ = ["HAVE_TRITON", "grouped_mxfp4_gemm", "grouped_mxfp4_gemm_torch"]

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:                                     # pragma: no cover
    triton = None
    tl = None
    HAVE_TRITON = False


def grouped_mxfp4_gemm_torch(x, packed, scale, expert_ids, block: int = 32):
    """Reference: loop the pairs. The oracle the kernel must match.

    Args:
        x: ``[T, K]``
        packed: ``[E, N, K//2]``
        scale: ``[E, N, K//block]``
        expert_ids: ``[T, S]`` -- which expert each of a token's S slots picked
    Returns:
        ``[T, S, N]``
    """
    from tnd.models.deepseek_v4_quant import dequant_mxfp4
    T, S = expert_ids.shape
    N = packed.shape[1]
    out = torch.empty((T, S, N), device=x.device, dtype=x.dtype)
    E = packed.shape[0]
    for t in range(T):
        for s in range(S):
            e = int(expert_ids[t, s])
            if not 0 <= e < E:
                # Same rule as the kernel and the per-expert reference. Note
                # `packed[-1]` would be the LAST expert here, not an error, so
                # an oracle without this branch disagrees with both.
                out[t, s] = 0
                continue
            w = dequant_mxfp4(packed[e], scale[e], block, x.dtype)
            out[t, s] = x[t] @ w.T
    return out


if HAVE_TRITON:

    @triton.jit
    def _grouped_kernel(
        x_ptr, w_ptr, s_ptr, ids_ptr, o_ptr,
        T, S, N, K, E,
        stride_xt, stride_xk,
        stride_we, stride_wn, stride_wk,
        stride_se, stride_sn, stride_sk,
        stride_ot, stride_os, stride_on,
        BLOCK_N: tl.constexpr, BLOCK_B: tl.constexpr, MX: tl.constexpr,
    ):
        """One program per (token, slot, N-tile).

        The expert is chosen by INDEX, which is the whole point of the stacked
        layout: `w_ptr + e * stride_we` reaches any expert's weights without a
        separate launch or a separate buffer.
        """
        pid = tl.program_id(0)
        pid_n = tl.program_id(1)
        t = pid // S
        s = pid % S
        if t >= T:
            return
        # INT64 because the headroom is zero, not because it currently wraps.
        # w13_packed is [E=256, 2I=4096, K/2=2048] uint8, so the last valid byte
        # offset is
        #
        #   (E-1)*N*Kh + (N-1)*Kh + (Kh-1) = 2,147,483,647
        #
        # which is int32 max EXACTLY: 2.000 GiB, representable, no wrap. The
        # promotion buys nothing today and costs nothing. It matters for the
        # next model, because the threshold is a stacked tensor over 2.000 GiB
        # -- one wider expert or one more routed expert and int32 arithmetic
        # starts reading a different expert's bytes with no error anywhere.
        #
        # NOTE: this is NOT the cause of the grouped-MoE regression. That was
        # the hypothesis; the arithmetic above refutes it.
        e = tl.load(ids_ptr + t * S + s).to(tl.int64)

        # AN ID OUTSIDE [0, E) CONTRIBUTES ZERO -- it does not address memory.
        #
        # The per-expert reference selects experts the other way round:
        #
        #     for i in range(n_routed_experts):
        #         idx, top = torch.where(indices == i)
        #
        # so an id of 300 or -1 matches no iteration and is simply DROPPED: the
        # token gets fewer experts and the output stays well-formed. This kernel
        # selects by address instead, so the same id reads whatever bytes sit at
        # `w_ptr + 300 * stride_we` -- past the end of a 2 GiB buffer -- and
        # returns them as weights. Two paths, same routing, one silently lenient
        # and one silently corrupt.
        #
        # Matching the reference's semantics makes them agree by construction.
        # `TND_V4_CHECK_IDS=1` turns the same condition into a loud failure for
        # anyone who would rather know than be tolerated.
        valid = (e >= 0) & (e < E)
        e = tl.where(valid, e, 0)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        wbase = w_ptr + e * stride_we
        sbase = s_ptr + e * stride_se
        n_bytes = K // 2

        for b0 in range(0, n_bytes, BLOCK_B):
            offs_b = b0 + tl.arange(0, BLOCK_B)
            bmask = offs_b < n_bytes
            wp = tl.load(
                wbase + offs_n[:, None] * stride_wn + offs_b[None, :] * stride_wk,
                mask=(offs_n[:, None] < N) & bmask[None, :], other=0,
            ).to(tl.int32)
            lo = wp & 0xF
            hi = (wp >> 4) & 0xF
            # e2m1 arithmetically; a table would be a gather.
            sl = tl.where((lo >> 3) != 0, -1.0, 1.0)
            el = (lo >> 1) & 3
            ml = (lo & 1).to(tl.float32)
            vlo = sl * tl.where(el == 0, ml * 0.5,
                                (1.0 + ml * 0.5) * tl.exp2((el - 1).to(tl.float32)))
            sh = tl.where((hi >> 3) != 0, -1.0, 1.0)
            eh = (hi >> 1) & 3
            mh = (hi & 1).to(tl.float32)
            vhi = sh * tl.where(eh == 0, mh * 0.5,
                                (1.0 + mh * 0.5) * tl.exp2((eh - 1).to(tl.float32)))
            offs_s = offs_b // (MX // 2)
            sb = tl.load(
                sbase + offs_n[:, None] * stride_sn + offs_s[None, :] * stride_sk,
                mask=(offs_n[:, None] < N) & bmask[None, :], other=0,
            ).to(tl.int32)
            sc = tl.where(sb == 0, 0.0, tl.exp2((sb - 127).to(tl.float32)))
            vlo = vlo * sc
            vhi = vhi * sc

            k_even = offs_b * 2
            xe = tl.load(x_ptr + t * stride_xt + k_even * stride_xk,
                         mask=(k_even < K) & bmask, other=0.0).to(tl.float32)
            xo = tl.load(x_ptr + t * stride_xt + (k_even + 1) * stride_xk,
                         mask=(k_even + 1 < K) & bmask, other=0.0).to(tl.float32)
            acc += tl.sum(vlo * xe[None, :], axis=1)
            acc += tl.sum(vhi * xo[None, :], axis=1)

        acc = tl.where(valid, acc, 0.0)
        tl.store(o_ptr + t * stride_ot + s * stride_os + offs_n * stride_on,
                 acc, mask=offs_n < N)


def grouped_mxfp4_gemm(x, packed, scale, expert_ids, block: int = 32,
                       out_dtype=None):
    """``out[t, s] = x[t] @ dequant(packed[expert_ids[t, s]])^T`` in one launch."""
    if x.dim() != 2:
        raise ValueError(f"x must be [T, K], got {tuple(x.shape)}")
    if packed.dim() != 3:
        raise ValueError(
            f"packed must be STACKED [E, N, K//2], got {tuple(packed.shape)}. "
            f"Per-expert buffers cannot be addressed by one kernel -- the stack "
            f"is what makes the grouping possible.")
    T, K = x.shape
    E, N, Kh = packed.shape
    if Kh * 2 != K:
        raise ValueError(
            f"K mismatch: x has {K}, packed implies {Kh*2} (packed is HALF width)")
    out_dtype = out_dtype or x.dtype
    if not (HAVE_TRITON and x.is_cuda):
        return grouped_mxfp4_gemm_torch(x, packed, scale, expert_ids,
                                        block).to(out_dtype)
    S = expert_ids.shape[1]
    o = torch.empty((T, S, N), device=x.device, dtype=torch.float32)
    xf = x.float().contiguous()
    ids = expert_ids.to(torch.int32).contiguous()
    BLOCK_N, BLOCK_B = 64, 32
    grid = (T * S, triton.cdiv(N, BLOCK_N))
    _grouped_kernel[grid](
        xf, packed, scale, ids, o, T, S, N, K, E,
        xf.stride(0), xf.stride(1),
        packed.stride(0), packed.stride(1), packed.stride(2),
        scale.stride(0), scale.stride(1), scale.stride(2),
        o.stride(0), o.stride(1), o.stride(2),
        BLOCK_N=BLOCK_N, BLOCK_B=BLOCK_B, MX=block,
    )
    return o.to(out_dtype)
