"""DeepSeek-V4 sparse MQA attention as one kernel over two paged tables, split-K.

WHAT IT COMPUTES. For query row t and head h:

    keys   = rows of table1 at idx1[t, :]  ++  rows of table2 at idx2[t, :]
    logits = q[t, h] . keys * scale                 (-inf where the id is -1)
    p      = softmax(logits)  with  exp(sink[h] - max) added to the DENOMINATOR
    out    = p . keys                                (value == key: one latent)

which is exactly `v4_sparse_attn.sparse_attn(q, cat(table1, table2), sink,
cat(idx1, idx2 + N1))`, and DeepSeek's own `kernel.sparse_attn` -- without ever
building the concatenation or the gathered copy. The two tables are V4's two
homes for KV: the window arena (one row per token slot) and the compressed-entry
arena (one row per finished entry); in prefill they are the raw KV of the prompt
and its compressed entries.

WHY SPLIT-K. The first fused version (v65, `v4_sparse_attn_fused.py`) was
correct and 3.1x SLOWER at batch-1 decode: one program per (query, head tile)
is 4 programs on a 148-SM B300. Here the key axis is cut into tiles of BLOCK_K
and a program takes a RANGE of tiles; when there are few queries the range is
one tile, so batch 1 runs 40 programs and batch 32 runs 384. Each program
leaves a partial (running max m, denominator l, unnormalised numerator acc)
and a second small kernel merges them and applies the sink. When there are
many queries (prefill) one program covers every tile and writes the answer
directly -- no partials, no second launch.

NUMERICS, chosen to match the reference kernel (kernel.py:276-368): logits in
fp32 from bf16 q and k through tensor cores; probabilities cast to bf16 before
the value product, fp32 accumulate; sink in the denominator only. A `-1` id
zeroes the row AND forces the logit to -inf -- a zeroed row alone would still
get an ordinary softmax weight. An all-`-1` row returns exactly 0.

Falls back to `sparse_attn_2src_torch` without Triton or off-CUDA; that twin is
also the CPU oracle in tests.
"""
from __future__ import annotations

import os

import torch
from tnd.fp_bits import e8m0_to_float32  # 2**e without NVRTC (torch.exp2 is run-time compiled)

__all__ = ["HAVE_TRITON", "sparse_attn_2src", "sparse_attn_2src_torch",
           "choose_splits", "page_block_k", "page_num_stages"]

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:                                     # pragma: no cover
    triton = None
    tl = None
    HAVE_TRITON = False

BLOCK_K = 64          # keys per tile (the reference kernel's block)
#: Keys per tile on the fp8-window path. The 2026-09-29 tile loop held an fp32
#: [BLOCK_K, D] dequantised tile plus three `where` operands, 246,272 B of
#: shared memory at 64 keys against the B300's 232,448 (sm_103), so the fp8
#: path ran at 32 keys (-8 % at c32, review-2026-09-29). The loop now
#: dequantises in bf16 with no fp32 tile; whether 64 keys fit again is
#: measured on the card, not assumed: `TND_V4_FP8_ATTN_BLOCK_K` picks the
#: tile (32 stays the default until that measurement lands).
FP8_BLOCK_K_DEFAULT = 32


def fp8_block_k() -> int:
    """Keys per tile for an fp8 window table; env `TND_V4_FP8_ATTN_BLOCK_K`
    (a power of two between 16 and `BLOCK_K`) overrides the default."""
    raw = os.environ.get("TND_V4_FP8_ATTN_BLOCK_K", "").strip()
    if not raw:
        return FP8_BLOCK_K_DEFAULT
    v = int(raw)
    if v < 16 or v > BLOCK_K or v & (v - 1):
        raise ValueError(f"TND_V4_FP8_ATTN_BLOCK_K={raw}: want a power of two in [16, {BLOCK_K}]")
    return v


def e8m0_to_bf16(scale_u8: torch.Tensor) -> torch.Tensor:
    """The exact bf16 value 2^(e-127) of an E8M0 exponent byte, built as the
    bit pattern `e << 7` -- the CPU twin of the tile loop's in-register
    dequant, bit-identical to `exp2(e - 127)` rounded to bf16."""
    return (scale_u8.to(torch.int16) << 7).view(torch.bfloat16)
BLOCK_H = 16          # heads per program (tl.dot needs >= 16 rows)
_SMS = {}


def _sm_count(device) -> int:
    i = device.index if device.index is not None else torch.cuda.current_device()
    if i not in _SMS:
        _SMS[i] = torch.cuda.get_device_properties(i).multi_processor_count
    return _SMS[i]


def choose_splits(n_rows: int, n_head_groups: int, n_tiles: int, sms: int) -> int:
    """How many programs share one query's key tiles.

    One program per (row, head group) already fills the card when
    ``n_rows * n_head_groups >= 2 * sms``; then no split, no partials. Otherwise
    split until the grid is about two programs per SM, never beyond one tile
    per program.
    """
    if n_tiles <= 1:
        return 1
    base = n_rows * n_head_groups
    if base >= 2 * sms:
        return 1
    want = -(-2 * sms // max(base, 1))
    return max(1, min(n_tiles, want))


# --------------------------------------------------------------------------
# torch twin: the oracle and the fallback

def sparse_attn_2src_torch(q, tab1, idx1, tab2, idx2, sink, scale,
                           row_chunk: int = 1024):
    """``q`` ``[T, H, D]``; tables ``[N, D]``; index lists ``[T, K]`` (``-1`` =
    nothing); ``sink`` ``[H]``. Returns ``[T, H, D]`` in q's dtype."""
    T, H, D = q.shape
    outs = []
    for lo in range(0, T, row_chunk):
        hi = min(T, lo + row_chunk)
        parts, valids = [], []
        for tab, idx in ((tab1, idx1), (tab2, idx2)):
            if tab is None or idx is None or idx.shape[-1] == 0:
                continue
            ii = idx[lo:hi].long()
            v = ii >= 0
            g = tab[ii.clamp(min=0)]                              # [t, K, D]
            parts.append(g * v.unsqueeze(-1).to(g.dtype))
            valids.append(v)
        if not parts:
            outs.append(torch.zeros(hi - lo, H, D, dtype=q.dtype, device=q.device))
            continue
        keys = torch.cat(parts, dim=1)                            # [t, K, D]
        valid = torch.cat(valids, dim=1)                          # [t, K]
        logits = torch.einsum("thd,tkd->thk", q[lo:hi].float(), keys.float()) * scale
        logits = logits.masked_fill(~valid.unsqueeze(1), float("-inf"))
        mx = logits.amax(dim=-1)
        any_valid = valid.any(dim=-1, keepdim=True)
        mx = torch.where(any_valid.expand_as(mx), mx, torch.zeros_like(mx))
        p = torch.exp(logits - mx.unsqueeze(-1))
        p = torch.where(valid.unsqueeze(1), p, torch.zeros_like(p))
        denom = p.sum(dim=-1) + torch.exp(sink.float().view(1, H) - mx)
        # bf16 probabilities into the value product, as the reference kernel
        pv = torch.einsum("thk,tkd->thd", p.to(torch.bfloat16).float(), keys.float())
        outs.append((pv / denom.unsqueeze(-1)).to(q.dtype))
    return torch.cat(outs, dim=0)


# --------------------------------------------------------------------------
# the kernels

if HAVE_TRITON:

    @triton.jit
    def _tiles(q, t_ptr, i_ptr, stride_tn, stride_im, row, K, lo, hi, scale,
               m_i, l_i, acc, offs_d, sc_ptr, rp_ptr, stride_sn, stride_rn,
               D: tl.constexpr, BLOCK_K: tl.constexpr,
               FP8: tl.constexpr = False, RD: tl.constexpr = 0,
               SB: tl.constexpr = 64, PAGE: tl.constexpr = 0,
               ROWB: tl.constexpr = 0, SROW: tl.constexpr = 0, OPAQUE: tl.constexpr = True):
        """Fold key tiles [lo, hi) of ONE table into the running (m, l, acc).

        ``PAGE`` > 0 reads the table as FlashMLA V4 FP8 pages of ``PAGE`` rows
        (`tnd.kv_storage.Fp8PageLane`;): ``t_ptr``
        is one layer's pages (uint8, ``stride_tn`` bytes a page) and id ``i`` is row
        ``i % PAGE`` of page ``i // PAGE``. Row ``r`` holds ``D - RD`` e4m3 bytes and
        ``RD`` bf16 RoPE values at ``r * ROWB``; its UE8M0 bytes (one per ``SB``)
        start at ``PAGE * ROWB + r * SROW``. The tile is the bf16 table an unpack
        would build, bit for bit, and enters the dots through the bf16 path's
        masked select, so the result is the unpack-then-attend result.

        ``FP8`` reads the window arena in its stored form: an fp8 payload over
        the first ``D - RD`` lanes with one E8M0 exponent per ``SB`` lanes, and
        the rotated tail bf16 alongside. The tile is dequantised to bf16 ONCE
        and both dots use it, so the `p.to(kv.dtype)` below stays bf16 rather
        than trying to cast probabilities into fp8."""
        for tile in range(lo, hi):
            offs_k = tile * BLOCK_K + tl.arange(0, BLOCK_K)
            kmask = offs_k < K
            idx = tl.load(i_ptr + row * stride_im + offs_k, mask=kmask, other=-1)
            valid = (idx >= 0) & kmask
            safe = tl.where(valid, idx, 0).to(tl.int64)
            if PAGE > 0:
                kv = _page_tile(t_ptr, safe, valid, stride_tn, offs_d, D, RD, SB, PAGE,
                                ROWB, SROW, OPAQUE)
            elif FP8:
                # Dequantise in bf16 and exactly, with no fp32 tile and no
                # `where`: an E8M0 exponent e IS the bf16 bit pattern e << 7
                # (sign 0, exponent e, mantissa 0 = 2^(e-127)); an e4m3 value
                # times a power of two is exact in bf16 (3 mantissa bits into
                # 7, the quantiser kept |v * scale| in bf16's range). The two
                # masked loads leave zeros on each other's lanes, so the sum
                # is the concatenation. The 2026-09-29 form held an fp32
                # [BLOCK_K, D] tile and three `where` operands per tile,
                # which is what pushed the B300 past its 232,448 B of shared
                # memory and halved the key tile (review-2026-09-29).
                is_pay = offs_d < (D - RD)
                pv = tl.load(t_ptr + safe[:, None] * stride_tn + offs_d[None, :],
                             mask=valid[:, None] & is_pay[None, :], other=0.0)
                se = tl.load(sc_ptr + safe[:, None] * stride_sn
                             + (offs_d // SB)[None, :],
                             mask=valid[:, None] & is_pay[None, :], other=127)
                sc = (se.to(tl.uint16) << 7).to(tl.bfloat16, bitcast=True)
                rv = tl.load(rp_ptr + safe[:, None] * stride_rn
                             + (offs_d - (D - RD))[None, :],
                             mask=valid[:, None] & (offs_d >= (D - RD))[None, :],
                             other=0.0)
                kv = pv.to(tl.bfloat16) * sc + rv.to(tl.bfloat16)
            else:
                kv = tl.load(t_ptr + safe[:, None] * stride_tn + offs_d[None, :],
                             mask=valid[:, None], other=0.0)             # bf16
            s = tl.dot(q, tl.trans(kv), allow_tf32=False) * scale          # fp32
            s = tl.where(valid[None, :], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp(tl.where(m_i == float("-inf"), float("-inf"), m_i - m_safe))
            p = tl.exp(s - m_safe[:, None])
            p = tl.where(valid[None, :], p, 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(kv.dtype), kv, allow_tf32=False)
            m_i = m_new
        return m_i, l_i, acc

    @triton.jit
    def _page_tile(t_ptr, safe, valid, stride_p, offs_d, D: tl.constexpr, RD: tl.constexpr,
                   SB: tl.constexpr, PAGE: tl.constexpr, ROWB: tl.constexpr,
                   SROW: tl.constexpr, OPAQUE: tl.constexpr = True):
        """``[BLOCK_K, D]`` bf16 rows ``safe`` of one layer's FP8 pages (``_tiles``,
        ``PAGE``): payload e4m3 times its power-of-two scale (exact in bf16: the
        scale byte ``e`` is the bf16 bit pattern ``e << 7``), the RoPE tail as
        stored. Invalid rows are 0."""
        blk = safe // PAGE
        r = safe % PAGE
        pbase = t_ptr + blk * stride_p
        row = pbase + r * ROWB
        is_pay = offs_d < (D - RD)
        pv = tl.load(row[:, None] + offs_d[None, :],
                     mask=valid[:, None] & is_pay[None, :], other=0)
        pv = pv.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)
        if (SB & (SB - 1)) == 0 and D % SB == 0:
            # the scale bytes once per group (D / SB of them), spread over its lanes
            g = tl.arange(0, D // SB)
            se = tl.load(pbase[:, None] + PAGE * ROWB + r[:, None] * SROW + g[None, :],
                         mask=valid[:, None] & (g < (D - RD) // SB)[None, :], other=127)
            sc = (se.to(tl.uint16) << 7).to(tl.bfloat16, bitcast=True)
            sc = tl.reshape(tl.broadcast_to(sc[:, :, None], (sc.shape[0], D // SB, SB)),
                            (sc.shape[0], D))
        else:
            # a group that is not a power of two (a payload narrower than 64): per lane
            se = tl.load(pbase[:, None] + PAGE * ROWB + r[:, None] * SROW + (offs_d // SB)[None, :],
                         mask=valid[:, None] & is_pay[None, :], other=127)
            sc = (se.to(tl.uint16) << 7).to(tl.bfloat16, bitcast=True)
        rp = (row + (D - RD)).to(tl.pointer_type(tl.bfloat16))
        rv = tl.load(rp[:, None] + (offs_d - (D - RD))[None, :],
                     mask=valid[:, None] & (offs_d >= (D - RD))[None, :], other=0.0)
        kv = pv * sc + rv
        # An opaque identity: the compiler's backward walk from the dots stops here, so
        # the 8-bit page loads do not widen the dot operands' k-interleave; the select
        # below then stands where the bf16 table's masked load stands, and the sums run
        # in the bf16 path's order (the same device as
        # `tnd.kernels.v4_index_score._mx4_tile`)
        if OPAQUE:                               # off only under TRITON_INTERPRET
            kv = tl.inline_asm_elementwise("mov.b32 $0, $1;", "=r,r", [kv], dtype=tl.bfloat16,
                                           is_pure=False, pack=2)
        return tl.where(valid[:, None], kv, 0.0)

    @triton.jit
    def _attn_2src_kernel(
        q_ptr, t1_ptr, i1_ptr, t2_ptr, i2_ptr, sink_ptr, o_ptr,
        pm_ptr, pl_ptr, pacc_ptr, s1_ptr, r1_ptr,
        T, H, K1, K2, NT1, NTILES, TPS, NSPLIT,
        stride_qt, stride_qh, stride_t1, stride_i1, stride_t2, stride_i2,
        stride_ot, stride_oh, stride_s1, stride_r1,
        scale,
        D: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_K: tl.constexpr,
        FINAL: tl.constexpr, HAS2: tl.constexpr,
        FP8_1: tl.constexpr = False, RD: tl.constexpr = 0, SB: tl.constexpr = 64,
        PAGE1: tl.constexpr = 0, PAGE2: tl.constexpr = 0, ROWB: tl.constexpr = 0,
        SROW: tl.constexpr = 0, OPAQUE: tl.constexpr = True,
    ):
        row = tl.program_id(0)
        split = tl.program_id(1)
        hg = tl.program_id(2)
        offs_h = hg * BLOCK_H + tl.arange(0, BLOCK_H)
        hmask = offs_h < H
        offs_d = tl.arange(0, D)
        q = tl.load(q_ptr + row * stride_qt + offs_h[:, None] * stride_qh + offs_d[None, :],
                    mask=hmask[:, None], other=0.0)                          # bf16

        m_i = tl.full((BLOCK_H,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_H, D), dtype=tl.float32)

        t_lo = split * TPS
        t_hi = tl.minimum(t_lo + TPS, NTILES)
        # table 1 owns tiles [0, NT1), table 2 owns [NT1, NTILES)
        lo1 = t_lo
        hi1 = tl.minimum(t_hi, NT1)
        m_i, l_i, acc = _tiles(q, t1_ptr, i1_ptr, stride_t1, stride_i1, row, K1,
                               lo1, hi1, scale, m_i, l_i, acc, offs_d,
                               s1_ptr, r1_ptr, stride_s1, stride_r1,
                               D, BLOCK_K, FP8_1, RD, SB, PAGE1, ROWB, SROW, OPAQUE)
        if HAS2:
            lo2 = tl.maximum(t_lo, NT1) - NT1
            hi2 = t_hi - NT1
            # table 2 (the compressed entries): bf16, or FP8 pages (PAGE2)
            m_i, l_i, acc = _tiles(q, t2_ptr, i2_ptr, stride_t2, stride_i2, row, K2,
                                   lo2, hi2, scale, m_i, l_i, acc, offs_d,
                                   s1_ptr, r1_ptr, stride_s1, stride_r1,
                                   D, BLOCK_K, False, RD, SB, PAGE2, ROWB, SROW, OPAQUE)

        if FINAL:
            sink = tl.load(sink_ptr + offs_h, mask=hmask, other=0.0).to(tl.float32)
            m_safe = tl.where(m_i == float("-inf"), 0.0, m_i)
            l_i = l_i + tl.exp(sink - m_safe)
            out = acc / l_i[:, None]
            tl.store(o_ptr + row * stride_ot + offs_h[:, None] * stride_oh + offs_d[None, :],
                     out.to(o_ptr.dtype.element_ty), mask=hmask[:, None])
        else:
            base = (row * NSPLIT + split) * H
            tl.store(pm_ptr + base + offs_h, m_i, mask=hmask)
            tl.store(pl_ptr + base + offs_h, l_i, mask=hmask)
            tl.store(pacc_ptr + (base + offs_h)[:, None] * D + offs_d[None, :], acc,
                     mask=hmask[:, None])

    @triton.jit
    def _attn_combine_kernel(
        pm_ptr, pl_ptr, pacc_ptr, sink_ptr, o_ptr,
        H, NSPLIT, stride_ot, stride_oh,
        D: tl.constexpr, BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0)
        hg = tl.program_id(1)
        offs_h = hg * BLOCK_H + tl.arange(0, BLOCK_H)
        hmask = offs_h < H
        offs_d = tl.arange(0, D)
        m_all = tl.full((BLOCK_H,), float("-inf"), dtype=tl.float32)
        for s in range(0, NSPLIT):
            m_s = tl.load(pm_ptr + (row * NSPLIT + s) * H + offs_h, mask=hmask, other=float("-inf"))
            m_all = tl.maximum(m_all, m_s)
        m_safe = tl.where(m_all == float("-inf"), 0.0, m_all)
        l = tl.zeros((BLOCK_H,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_H, D), dtype=tl.float32)
        for s in range(0, NSPLIT):
            base = (row * NSPLIT + s) * H
            m_s = tl.load(pm_ptr + base + offs_h, mask=hmask, other=float("-inf"))
            w = tl.exp(tl.where(m_s == float("-inf"), float("-inf"), m_s - m_safe))
            l_s = tl.load(pl_ptr + base + offs_h, mask=hmask, other=0.0)
            a_s = tl.load(pacc_ptr + (base + offs_h)[:, None] * D + offs_d[None, :],
                          mask=hmask[:, None], other=0.0)
            l += l_s * w
            acc += a_s * w[:, None]
        sink = tl.load(sink_ptr + offs_h, mask=hmask, other=0.0).to(tl.float32)
        l = l + tl.exp(sink - m_safe)
        out = acc / l[:, None]
        tl.store(o_ptr + row * stride_ot + offs_h[:, None] * stride_oh + offs_d[None, :],
                 out.to(o_ptr.dtype.element_ty), mask=hmask[:, None])


def _dequant_window_torch(pay: torch.Tensor, scale: torch.Tensor,
                          rope: torch.Tensor, block: int) -> torch.Tensor:
    """fp8 window arena -> one bf16 table, for the CPU twin."""
    sc = e8m0_to_float32(scale).unsqueeze(-1)
    y = (pay.float().reshape(*pay.shape[:-1], -1, block) * sc).reshape(pay.shape)
    return torch.cat([y.to(rope.dtype), rope], dim=-1)


def _smem_optin(device) -> int:
    """Per-block opt-in shared memory budget (bytes) for ``device``, cached in `_SMS`."""
    dev = device if isinstance(device, torch.device) else torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return 0
    i = dev.index if dev.index is not None else torch.cuda.current_device()
    key = ("smem", i)
    if key not in _SMS:
        p = torch.cuda.get_device_properties(i)
        _SMS[key] = int(getattr(p, "shared_memory_per_block_optin", 0) or 101376)
    return _SMS[key]


def page_block_k(D: int, device) -> int:
    """Keys per tile when a table is FP8 pages: `BLOCK_K` (64, the bf16 tile, so
    the sums are the unpacked table's) when the card's per-block shared memory holds
    it, else 32. Without pipelining a 64-key page tile takes about ``224 * D`` bytes
    (sm_120, D = 512: 115,200 measured, against 84,480 for the bf16 tile): the query
    tile ``16 * D * 2``, the key tile ``64 * D * 2`` and ``64 * D`` of layout
    scratch. RTX 5080 (101,376 B a block) runs D = 512 at 32 keys; a B200 (232,448)
    at 64."""
    return BLOCK_K if 224 * int(D) <= _smem_optin(device) else 32


def page_num_stages(D: int, bk: int, device) -> int:
    """Software-pipeline stages for `_attn_2src_kernel` when a table is FP8 pages.

    Models per-block shared memory from the measured single-stage footprint
    (115,200 B at D = 512, bk = 64): fixed query tile ``BLOCK_H * D * 2`` plus
    ``3 * bk * D + bk * 8`` bytes per pipeline stage (bf16 key tile, e4m3
    payload/layout scratch, and scale/index overhead).

    Requires at least 2 concurrent CTAs per SM (`2 * (q_bytes + 2 * stage_bytes) <= smem`)
    before enabling 2 stages: on B300 (sm_103, 232,448 B opt-in smem), ``D = 512,
    bk = 64`` at 2 stages takes 214,016 B/CTA (dropping occupancy from 2 CTAs/SM
    to 1 CTA/SM) and regressed 128-row sparse_attn_2src from 153.2 us (1 stage)
    to 260.5 us (2 stages, 1.70x slower; measured 2026-12-09 on 1x B300 SXM6)."""
    smem = _smem_optin(device)
    q_bytes = BLOCK_H * int(D) * 2
    stage_bytes = 3 * int(bk) * int(D) + int(bk) * 8
    return 2 if 2 * (q_bytes + 2 * stage_bytes) <= smem else 1


def _page_rows_torch(pages: torch.Tensor, ids: torch.Tensor, P: int, width: int, rope: int):
    """FP8 page rows named by ``ids`` unpacked into a dense table, and ids into it
    (the CPU twin of the ``PAGE`` tile)."""
    from tnd.kv_storage import fp8_page_row_bytes, fp8_page_unpack_rows
    rowb, srow = fp8_page_row_bytes(width, rope)
    flat = ids.reshape(-1).long()
    safe = flat.clamp(min=0)
    b, r = safe // P, safe % P
    dev = pages.device
    data = pages[b.unsqueeze(1), (r * rowb).unsqueeze(1) + torch.arange(rowb, device=dev)]
    sc = pages[b.unsqueeze(1), (P * rowb + r * srow).unsqueeze(1) + torch.arange(srow, device=dev)]
    tab = fp8_page_unpack_rows(data, sc, width, rope, torch.bfloat16)
    compact = torch.arange(flat.numel(), device=dev).view(ids.shape)
    return tab, torch.where(ids >= 0, compact, torch.full_like(compact, -1))


def sparse_attn_2src(q: torch.Tensor, tab1: torch.Tensor, idx1: torch.Tensor,
                     tab2: torch.Tensor | None, idx2: torch.Tensor | None,
                     sink: torch.Tensor, scale: float | None = None,
                     n_splits: int | None = None,
                     t1_scale: torch.Tensor | None = None,
                     t1_rope: torch.Tensor | None = None,
                     t1_rope_dim: int = 0,
                     t1_scale_block: int = 64,
                     t1_page: int = 0, t2_page: int = 0,
                     page_rope: int = 0, block_k: int | None = None) -> torch.Tensor:
    """Attention of ``q`` ``[T, H, D]`` over rows of two tables named by two
    index lists (``-1`` = nothing), sink in the denominator. Returns ``[T, H, D]``.

    ``n_splits`` overrides the split heuristic (tests sweep it).

    ``t1_scale``/``t1_rope`` make table 1 an fp8 window arena: ``tab1`` is then
    the fp8 payload over ``D - t1_rope_dim`` lanes, ``t1_scale`` its E8M0
    exponent per ``t1_scale_block`` lanes, ``t1_rope`` the bf16 rotated tail.

    ``t1_page`` / ``t2_page`` = P > 0: that table is one layer of FP8 pages of P
    rows (`tnd.kv_storage.Fp8PageLane`, ``[num_pages, page_bytes]`` uint8, ``page_rope``
    bf16 RoPE values a row), read in place; id ``i`` is row ``i % P`` of page
    ``i // P``. The result equals the result
    over the unpacked bf16 rows, bit for bit, at the same tile (``block_k``
    overrides the tile for every table; tests compare two paths at one tile)."""
    T, H, D = q.shape
    if scale is None:
        scale = D ** -0.5
    fp8_1 = t1_scale is not None and t1_rope is not None
    if (t1_page and fp8_1) or (t1_page < 0 or t2_page < 0):
        raise ValueError("table 1 is either the split fp8 window or FP8 pages, not both")
    if t1_page or t2_page:
        from tnd.kv_storage import fp8_page_row_bytes
        rowb, srow = fp8_page_row_bytes(D, int(page_rope))
    if not (HAVE_TRITON and q.is_cuda):
        if fp8_1:
            tab1 = _dequant_window_torch(tab1, t1_scale, t1_rope, t1_scale_block)
        if t1_page:
            tab1, idx1 = _page_rows_torch(tab1, idx1, int(t1_page), D, int(page_rope))
        if t2_page and tab2 is not None and idx2 is not None:
            tab2, idx2 = _page_rows_torch(tab2, idx2, int(t2_page), D, int(page_rope))
        return sparse_attn_2src_torch(q, tab1, idx1, tab2, idx2, sink, scale)
    if D & (D - 1) or D < 16:
        raise ValueError(f"D must be a power of two >= 16 for the tiled kernel, got {D}")
    has2 = tab2 is not None and idx2 is not None and idx2.shape[-1] > 0
    K1 = idx1.shape[-1]
    K2 = idx2.shape[-1] if has2 else 0
    if K1 == 0 and not has2:
        return torch.zeros_like(q)
    qc = q.contiguous()
    t1 = tab1.contiguous()
    if (t1_page and t1.dtype != torch.uint8) or (t2_page and has2 and tab2.dtype != torch.uint8):
        raise ValueError("an FP8 page table is the layer's uint8 pages")
    s1 = t1_scale.contiguous() if fp8_1 else t1
    r1 = t1_rope.contiguous() if fp8_1 else t1
    i1 = idx1.to(torch.int32).contiguous()
    if has2:
        t2 = tab2.contiguous()
        i2 = idx2.to(torch.int32).contiguous()
    else:
        t2, i2 = t1, i1                                # never read: HAS2 is False
    bk = fp8_block_k() if fp8_1 else BLOCK_K
    if (t1_page or t2_page) and not fp8_1:
        # page tables keep the bf16 tile (64 keys, the same sums as over unpacked rows)
        # where the card's shared memory holds it; else 32 (`page_block_k`)
        bk = page_block_k(D, q.device)
    if block_k is not None:
        bk = int(block_k)
    rd, sb = int(t1_rope_dim), int(t1_scale_block)
    page_kw = {}
    if t1_page or t2_page:
        pay = D - int(page_rope)
        sbp = pay if pay < 64 else 64                 # `fp8_page_pack_rows`'s group
        if fp8_1 and (rd != int(page_rope) or sb != sbp):
            raise ValueError("the split fp8 window and the FP8 pages disagree on RoPE width or "
                             "scale group")
        rd, sb = int(page_rope), sbp
        page_kw = dict(PAGE1=int(t1_page), PAGE2=int(t2_page) if has2 else 0, ROWB=rowb, SROW=srow,
                       OPAQUE=os.environ.get("TRITON_INTERPRET", "0") != "1")
        page_kw["num_stages"] = page_num_stages(D, bk, q.device)
    nt1 = triton.cdiv(K1, bk)
    ntiles = nt1 + (triton.cdiv(K2, bk) if has2 else 0)
    n_hg = triton.cdiv(H, BLOCK_H)
    nsplit = n_splits if n_splits is not None else choose_splits(T, n_hg, ntiles, _sm_count(q.device))
    nsplit = max(1, min(nsplit, ntiles))
    tps = triton.cdiv(ntiles, nsplit)
    nsplit = triton.cdiv(ntiles, tps)                  # drop empty trailing splits
    sinkf = sink.float().contiguous()
    out = torch.empty_like(qc)
    if nsplit == 1:
        _attn_2src_kernel[(T, 1, n_hg)](
            qc, t1, i1, t2, i2, sinkf, out, out, out, out, s1, r1,
            T, H, K1, K2, nt1, ntiles, tps, 1,
            qc.stride(0), qc.stride(1), t1.stride(0), i1.stride(0), t2.stride(0), i2.stride(0),
            out.stride(0), out.stride(1), s1.stride(0), r1.stride(0), scale,
            D=D, BLOCK_H=BLOCK_H, BLOCK_K=bk, FINAL=True, HAS2=has2,
            FP8_1=fp8_1, RD=rd, SB=sb, **page_kw)
        return out
    pm = torch.empty(T * nsplit * H, device=q.device, dtype=torch.float32)
    pl = torch.empty_like(pm)
    pacc = torch.empty(T * nsplit * H * D, device=q.device, dtype=torch.float32)
    _attn_2src_kernel[(T, nsplit, n_hg)](
        qc, t1, i1, t2, i2, sinkf, out, pm, pl, pacc, s1, r1,
        T, H, K1, K2, nt1, ntiles, tps, nsplit,
        qc.stride(0), qc.stride(1), t1.stride(0), i1.stride(0), t2.stride(0), i2.stride(0),
        out.stride(0), out.stride(1), s1.stride(0), r1.stride(0), scale,
        D=D, BLOCK_H=BLOCK_H, BLOCK_K=bk, FINAL=False, HAS2=has2,
        FP8_1=fp8_1, RD=rd, SB=sb, **page_kw)
    _attn_combine_kernel[(T, n_hg)](
        pm, pl, pacc, sinkf, out, H, nsplit, out.stride(0), out.stride(1),
        D=D, BLOCK_H=BLOCK_H)
    return out


# ---- in-place reader this module provides (tnd.kv_spec) ----

def _page_reader_reason(device) -> str:
    """Why the FP8-page tile (`_page_tile`) does not run on ``device``; "" when it does."""
    if not HAVE_TRITON:
        return "Triton is not importable"
    if device is None or device.type != "cuda":
        return f"device {device} is not CUDA"
    return ""


def _register_readers() -> None:
    from tnd.kv_spec import FP8_PAGE, register_lane_reader
    register_lane_reader("sparse_attn_page", FP8_PAGE, _page_reader_reason)


_register_readers()
