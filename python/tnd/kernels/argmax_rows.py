"""Greedy sampling's argmax over the vocabulary, split across many CTAs (row 4).

WHY. `torch.argmax(logits, -1)` on ``[rows, 129,280]`` ran 28.8 us at 4 rows and 32.9 us at 128 rows on 1x B200
(DeepSeek-V4-Flash served, nsys 2026-11-23, the `reduce_kernel` between two decode graphs); SGLang pays the same
torch op (29.2 / 46.2 us). Torch reduces a row inside few CTAs, so at 4 rows most of the GPU waits.

WHAT. Two launches. `_argmax_part_kernel`: grid (rows, parts), each CTA scans one contiguous part of a row and
writes its maximum, the first index holding it, and the first NaN index. `_argmax_join_kernel`: one program per
row joins the parts in order. The result equals `torch.argmax(x, -1)` bit for bit: the first index of the largest
value, a NaN counting as larger than everything (its first index wins), and index 0 for a row of all -inf.
`argmax_rows_mirror` is the same two passes in torch, for a CPU.
"""
from __future__ import annotations

import os

import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:  # noqa: BLE001 -- no Triton: torch.argmax serves
    _HAS_TRITON = False

__all__ = ["argmax_rows", "argmax_rows_mirror", "chunk_for", "fast_ok", "parts_for"]

_BIG = 2147483647
BLOCK = 1024
#: Vocabularies narrower than this keep torch.argmax (one CTA a row is enough there).
MIN_VOCAB = 16384


def chunk_for(vocab: int, parts: int) -> int:
    """A part's width: ``vocab / parts`` rounded up to a power of two, at least `BLOCK`. A
    compile-time constant of the kernel, so at most a handful of variants exist."""
    want = max(BLOCK, -(-vocab // max(parts, 1)))
    return 1 << (want - 1).bit_length()


def parts_for(rows: int, vocab: int, sms: int = 148) -> int:
    """Parts a row is split into: about two CTAs per SM over the batch, each part at least one
    `BLOCK`, at most 64."""
    want = max(1, -(-2 * sms // max(rows, 1)))
    return int(max(1, min(64, want, -(-vocab // BLOCK))))


if _HAS_TRITON:
    _BIGC = tl.constexpr(_BIG)   # a kernel reads a module global only as a constexpr

    @triton.jit(do_not_specialize=["stride", "V"])
    def _argmax_part_kernel(x_ptr, stride, V, pv_ptr, pi_ptr, pn_ptr, NP, CH: tl.constexpr,
                            BLOCK: tl.constexpr):
        r = tl.program_id(0)
        p = tl.program_id(1)
        lo = p * CH
        hi = tl.minimum(lo + CH, V)
        base = x_ptr + r.to(tl.int64) * stride
        best_v = tl.full([BLOCK], float("-inf"), tl.float32)
        best_i = tl.full([BLOCK], _BIGC, tl.int32)
        nan_i = tl.full([BLOCK], _BIGC, tl.int32)
        for k in range(0, CH, BLOCK):
            idx = lo + k + tl.arange(0, BLOCK)
            m = idx < hi
            v = tl.load(base + idx, mask=m, other=float("-inf")).to(tl.float32)
            nan_i = tl.minimum(nan_i, tl.where(m & (v != v), idx, _BIGC))
            # a lane sees its indices in increasing order: strictly greater keeps the first;
            # the lane's first element always sets it (a row of -inf answers its first index)
            upd = m & ((v > best_v) | (best_i == _BIGC))
            best_v = tl.where(upd, v, best_v)
            best_i = tl.where(upd, idx, best_i)
        mv = tl.max(best_v, axis=0)
        bi = tl.min(tl.where(best_v == mv, best_i, _BIGC), axis=0)
        o = r * NP + p
        tl.store(pv_ptr + o, mv)
        tl.store(pi_ptr + o, bi)
        tl.store(pn_ptr + o, tl.min(nan_i, axis=0))

    @triton.jit
    def _argmax_join_kernel(pv_ptr, pi_ptr, pn_ptr, out_ptr, NP, NP2: tl.constexpr):
        r = tl.program_id(0)
        j = tl.arange(0, NP2)
        m = j < NP
        pv = tl.load(pv_ptr + r * NP + j, mask=m, other=float("-inf"))
        pi = tl.load(pi_ptr + r * NP + j, mask=m, other=_BIGC)
        pn = tl.load(pn_ptr + r * NP + j, mask=m, other=_BIGC)
        fn = tl.min(pn, axis=0)
        mv = tl.max(pv, axis=0)
        bi = tl.min(tl.where(m & (pv == mv), pi, _BIGC), axis=0)
        tl.store(out_ptr + r, tl.where(fn < _BIGC, fn, bi).to(tl.int64))


def fast_ok(x: torch.Tensor) -> bool:
    """Whether `argmax_rows` takes ``x``: Triton, a CUDA 2-D float tensor with unit last stride and a
    vocabulary of at least `MIN_VOCAB`. ``TND_ARGMAX_ROWS=0`` keeps torch.argmax."""
    return (_HAS_TRITON and x.is_cuda and x.dim() == 2 and x.shape[0] > 0 and x.shape[1] >= MIN_VOCAB
            and x.stride(1) == 1 and x.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and x.shape[1] < _BIG and os.environ.get("TND_ARGMAX_ROWS", "1") != "0")


_SMS: dict = {}


def argmax_rows(x: torch.Tensor) -> torch.Tensor:
    """``torch.argmax(x, -1)`` (int64 ``[rows]``) in two launches; torch.argmax when not `fast_ok`."""
    if not fast_ok(x):
        return x.argmax(dim=-1)
    R, V = int(x.shape[0]), int(x.shape[1])
    dev = x.device
    sms = _SMS.get(dev.index)
    if sms is None:
        sms = _SMS[dev.index] = torch.cuda.get_device_properties(dev).multi_processor_count
    CH = chunk_for(V, parts_for(R, V, sms))
    NP = -(-V // CH)
    pv = torch.empty(R, NP, dtype=torch.float32, device=dev)
    pi = torch.empty(R, NP, dtype=torch.int32, device=dev)
    pn = torch.empty(R, NP, dtype=torch.int32, device=dev)
    out = torch.empty(R, dtype=torch.long, device=dev)
    _argmax_part_kernel[(R, NP)](x, x.stride(0), V, pv, pi, pn, NP, CH=CH, BLOCK=BLOCK, num_warps=4)
    _argmax_join_kernel[(R,)](pv, pi, pn, out, NP, NP2=triton.next_power_of_2(NP), num_warps=1)
    return out


def argmax_rows_mirror(x: torch.Tensor, parts: int) -> torch.Tensor:
    """The kernels' two passes in torch: per part the maximum, its first index and the first NaN
    index; then the join. For a CPU test against torch.argmax."""
    R, V = x.shape
    ch = -(-V // parts)
    v = x.float()
    pvs, pis, pns = [], [], []
    for lo in range(0, V, ch):
        c = v[:, lo:lo + ch]
        idx = torch.arange(lo, lo + c.shape[1]).expand_as(c)
        isn = torch.isnan(c)
        pns.append(torch.where(isn, idx, torch.full_like(idx, _BIG)).min(-1).values)
        cv = torch.where(isn, torch.full_like(c, float("-inf")), c)
        mv = cv.max(-1).values
        pvs.append(mv)
        pis.append(torch.where(cv == mv[:, None], idx, torch.full_like(idx, _BIG)).min(-1).values)
    pv, pi, pn = torch.stack(pvs, 1), torch.stack(pis, 1), torch.stack(pns, 1)
    fn = pn.min(-1).values
    mv = pv.max(-1).values
    bi = torch.where(pv == mv[:, None], pi, torch.full_like(pi, _BIG)).min(-1).values
    return torch.where(fn < _BIG, fn, bi).long()
