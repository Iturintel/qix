"""Fused indexer score for DeepSeek-V4's lightning indexer: one kernel, no
``[rows, heads, Kc]`` temporaries (plan-2026-10-11 Phase E, first step).

What the indexer computes, per query row ``b`` and compressed entry ``n``::

    score[b, n] = sum_h  relu(q[b, h, :] . k[n, :]) * hw[b, h]

`tnd.dsa_index.select_blocks_shared_keys` does this as an fp32 ``matmul``
producing ``[rows, H, Kc]``, then ``relu``, ``* hw`` and ``.sum`` -- three
temporaries of that size per layer (at 2,048 rows, 64 heads, 15k entries:
~7.9 GB each) on CUDA cores (no TF32 is enabled). This kernel streams the
heads: each program holds one ``[BLOCK_K, D]`` key tile and, head by head,
dots a ``[BLOCK_B, D]`` query tile against it on the tensor cores, applies
ReLU and the head weight, and accumulates into one ``[BLOCK_B, BLOCK_K]``
fp32 tile. Only ``score`` is written.

Numerics: bf16 x bf16 products are exact in fp32, as in the reference
(which up-casts the same bf16 values); the sum over ``D`` and over heads
runs in a different order, so scores agree to fp32 rounding, not bit-for-bit.
The reference stays under ``TND_V4_INDEX_KERNEL=0`` (the default until the
GPU parity run in plan-2026-10-11 Phase J).

The selection key (``KEY=True``, `index_key_fused`): the same kernel stores the
int64 top-k key instead of the fp32 score -- the visibility mask, the ``-0.0``
fold, the order-preserving bit flip and the lower-index tie-break that
`tnd.dsa_index.topk_low_index` builds in ~10 torch ops after ``masked_fill``.
`select_finish` turns the winning keys into ``sel`` (``-1`` where the score is
infinite) and the arena rows. Both replace torch glue named in
§0 rows 2 and 5.

Known cost (census §6): the grid's fast axis is the row tile, so each of the
``cdiv(Kc, 64)`` key tiles reloads all heads of its 64 query rows -- 8.6 GB
per call at 8,192 rows x 4,096 entries, 1.13 ms measured. The prompt steps
therefore score with `index_score_prompt` (one tiled kernel for roads A, B and
C, which reads each query row once and skips what a row cannot see); this
kernel stays behind `index_key_fused` (``TND_V4_SELECT_FUSED=1``).
"""
from __future__ import annotations

import functools
import logging
import os

import torch

from tnd.kernels import pdl as _pdl

try:
    import triton
    import triton.language as tl
    from tnd.kernels.pdl import gdc_wait          # `if PDL: gdc_wait()` (phase P)
    from triton.language.extra import libdevice
    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only hosts
    _HAS_TRITON = False

logger = logging.getLogger(__name__)


#: The opaque identity of the packed-lane tiles (`_mx4_tile`, and
#: `v4_sparse_attn_split._page_tile`) is inline PTX, which the CPU interpreter
#: (``TRITON_INTERPRET=1``, the kernel pre-flight's math gate) cannot run. It only
#: steers the compiler's dot-operand layout, so the interpreter's values are the same
#: without it.
OPAQUE = os.environ.get("TRITON_INTERPRET", "0") != "1"


def index_kernel_on() -> bool:
    """Default on (see `tnd.dsa_index._index_kernel_on`); ``TND_V4_INDEX_KERNEL=0`` turns it off."""
    return os.environ.get("TND_V4_INDEX_KERNEL", "1") == "1"


if _HAS_TRITON:

    @triton.jit
    def _index_score_kernel(q_ptr, k_ptr, hw_ptr, out_ptr, valid_ptr, B, Kc,
                            stride_qb, stride_qh, stride_kn, stride_hb, stride_ob,
                            stride_vb, stride_vk,
                            H: tl.constexpr, D: tl.constexpr,
                            BLOCK_B: tl.constexpr, BLOCK_K: tl.constexpr,
                            KEY: tl.constexpr, ROUND: tl.constexpr):
        # ROUND: DeepSeek-V4.1's reference scores in bf16 (`V41Indexer._score_slice`:
        # a bf16 einsum, relu, the bf16 product with the head weight, the head sum
        # accumulated in fp32 and rounded once): the dot and the weighted product
        # are rounded to bf16 here, so the kernel's score is the chain's up to the
        # dot's own summation order. The store casts to the output's dtype (bf16).
        pid_b = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        offs_d = tl.arange(0, D)
        bmask = offs_b < B
        kmask = offs_k < Kc
        k = tl.load(k_ptr + offs_k[:, None] * stride_kn + offs_d[None, :],
                    mask=kmask[:, None], other=0.0)                      # [BK, D] bf16
        kt = tl.trans(k)                                                  # [D, BK]
        acc = tl.zeros((BLOCK_B, BLOCK_K), dtype=tl.float32)
        for h in range(H):
            qh = tl.load(q_ptr + offs_b[:, None] * stride_qb + h * stride_qh + offs_d[None, :],
                         mask=bmask[:, None], other=0.0)                 # [BB, D] bf16
            s = tl.dot(qh, kt)                                            # fp32 [BB, BK]
            if ROUND:
                s = s.to(tl.bfloat16).to(tl.float32)
            w = tl.load(hw_ptr + offs_b * stride_hb + h, mask=bmask, other=0.0)
            p = tl.maximum(s, 0.0) * w[:, None]
            if ROUND:
                p = p.to(tl.bfloat16).to(tl.float32)
            acc += p
        if KEY:
            # The top-k key of `tnd.dsa_index.topk_low_index`, built from the
            # fp32 bits of `acc` with integer ops only (twin: `select_key_ref`):
            # -0.0 becomes +0.0; an entry the row may not see becomes -inf
            # (0xFF800000); a negative score has its low 31 bits flipped, so the
            # integer order is the float order; then * 2^32 + (2^32 - 1 - entry),
            # so equal scores go to the lower entry.
            smask = bmask[:, None] & kmask[None, :]
            vis = tl.load(valid_ptr + offs_b[:, None] * stride_vb + offs_k[None, :] * stride_vk,
                          mask=smask, other=0)
            bits = acc.to(tl.int32, bitcast=True).to(tl.int64)          # sign-extended
            bits = tl.where(bits == -2147483648, 0, bits)                 # -0.0 -> +0.0
            bits = tl.where(vis != 0, bits, -8388608)                     # -inf
            bits = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
            low = 4294967296 - (offs_k.to(tl.int64) + 1)                  # 2^32 - 1 - entry
            tl.store(out_ptr + offs_b[:, None] * stride_ob + offs_k[None, :],
                     bits * 4294967296 + low[None, :], mask=smask)
        else:
            tl.store(out_ptr + offs_b[:, None] * stride_ob + offs_k[None, :], acc,
                     mask=bmask[:, None] & kmask[None, :])


if _HAS_TRITON:

    @triton.jit
    def _index_score_prompt_kernel(q_ptr, k_ptr, w_ptr, nv_ptr, len_ptr, out_ptr,
                                   S, Kc, q_offset, ratio, tiles_per_split,
                                   stride_qt, stride_kb, stride_kn, stride_wt, stride_ot,
                                   H: tl.constexpr, D: tl.constexpr,
                                   BT: tl.constexpr, BN: tl.constexpr,
                                   VIS: tl.constexpr, HAVE_LEN: tl.constexpr):
        """One program = ``BT`` query rows of sequence ``b`` x a run of key tiles
        (`index_score_prompt`).

        One ``tl.dot`` per key tile: the ``[BN, D]`` key tile is M, the rows'
        ``BT * H`` (token, head) queries are N, ``D`` is K. The queries are
        loaded once and stay in shared memory while the keys stream past. On a
        Blackwell tensor core each thread then holds one key's ``BT * H``
        products, so ReLU, the head weight and the head sum run in registers
        (the reshape below moves nothing).

        ``nv`` is how many leading entries each row sees. Tiles past the
        largest are written ``-inf`` without loading a key; so are the rows of a
        program whose rows see nothing."""
        b = tl.program_id(2)
        s0 = (tl.num_programs(0) - 1 - tl.program_id(0)) * BT     # the longest rows first
        lo = tl.program_id(1) * tiles_per_split * BN
        end = tl.minimum(lo + tiles_per_split * BN, Kc)
        s_idx = s0 + tl.arange(0, BT)
        rm = s_idx < S
        rows = b * S + s_idx                                        # flat output rows
        if VIS == 1:                                                # the caller's counts
            nv = tl.load(nv_ptr + rows, mask=rm, other=0).to(tl.int32)
        elif VIS == 2:                                              # `causal_block_mask`
            nv = (s_idx + 1 + q_offset) // ratio
            if HAVE_LEN:
                L = tl.load(len_ptr + b)                            # absolute positions
                nv = tl.where(s_idx + q_offset < L, tl.minimum(nv, L // ratio), 0)
        else:
            nv = tl.full((BT,), Kc, tl.int32)
        nv = tl.where(rm, tl.minimum(nv, Kc), 0)
        hi = tl.minimum(tl.max(nv, axis=0), end)
        n_ar = tl.arange(0, BN)
        o_ptr = out_ptr + rows[None, :].to(tl.int64) * stride_ot
        if hi > lo:
            m = tl.arange(0, BT * H)
            mt = s0 + m // H
            tok = (b * S + mt).to(tl.int64)
            hh = m % H
            d = tl.arange(0, D)
            qm = mt < S
            Q = tl.load(q_ptr + tok[:, None] * stride_qt + hh[:, None] * D + d[None, :],
                        mask=qm[:, None], other=0.0)                # [BT*H, D] bf16
            W = tl.load(w_ptr + tok * stride_wt + hh, mask=qm, other=0.0)
            Qt = tl.trans(Q)
            kb = k_ptr + b.to(tl.int64) * stride_kb
            for n0 in range(lo, hi, BN):
                n = n0 + n_ar
                K = tl.load(kb + n[:, None] * stride_kn + d[None, :],     # Kc * D < 2^31
                            mask=(n < Kc)[:, None], other=0.0)      # [BN, D] bf16
                sc = tl.maximum(tl.dot(K, Qt), 0.0) * W[None, :]    # [BN, BT*H] fp32
                sc = tl.sum(tl.reshape(sc, (BN, BT, H)), axis=2)    # [BN, BT]
                sc = tl.where(n[:, None] < nv[None, :], sc, float("-inf"))
                tl.store(o_ptr + n[:, None], sc, mask=rm[None, :] & (n < Kc)[:, None])
        ninf = tl.full((BN, BT), float("-inf"), tl.float32)
        for n0 in range(tl.maximum(lo, tl.cdiv(hi, BN) * BN), end, BN):
            n = n0 + n_ar
            tl.store(o_ptr + n[:, None], ninf, mask=rm[None, :] & (n < Kc)[:, None])


if _HAS_TRITON:

    @triton.jit
    def _select_finish_kernel(key_ptr, idx_ptr, flat_ptr, sel_ptr, ent_ptr, n, stride_f,
                              HAS_FLAT: tl.constexpr, BLOCK: tl.constexpr):
        """One pass over ``topk``'s ``[rows, k]`` output (twin: `select_finish_ref`).

        ``sel`` is the entry number, or ``-1`` where the winning key holds an
        infinite score -- the ``isinf(vals)`` of `select_blocks_decode`; an
        entry the row may not see was keyed as -inf. ``ent`` is ``flat[sel]``,
        the entry's arena row, or ``-1``.
        """
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        key = tl.load(key_ptr + offs, mask=m, other=0)
        idx = tl.load(idx_ptr + offs, mask=m, other=0)
        hi = key >> 32                                     # arithmetic: the mapped bits
        bits = tl.where(hi < 0, hi ^ 0x7FFFFFFF, hi)       # undo the flip: the fp32 bits
        sel = tl.where((bits & 0x7FFFFFFF) == 0x7F800000, -1, idx)
        tl.store(sel_ptr + offs, sel, mask=m)
        if HAS_FLAT:
            hit = m & (sel >= 0)
            row = tl.load(flat_ptr + tl.where(hit, sel, 0) * stride_f, mask=hit, other=0)
            tl.store(ent_ptr + offs, tl.where(hit, row.to(tl.int64), -1), mask=m)


if _HAS_TRITON:

    # ``Kc`` (the planned width) and the row strides that equal it change from step to
    # step. Their %16 class only widens the loads of ``ids`` / ``valid`` and the stores of
    # ``out`` (8 B per entry) next to the [BLOCK_K, D] entry gather (256 B per entry), so it
    # is not specialised: every class compiled once more inside a served step (2026-11-24,
    # rank 1, step 3193). With the row strides unknown, the alignment of ``ids`` / ``valid``
    # (row slices of a step's lists) buys nothing either. UNMEASURED: the time of the
    # unspecialised variant at Kc % 16 == 0.
    @triton.jit(do_not_specialize=["Kc", "stride_ib", "stride_ob", "stride_vb", "ids_ptr",
                                   "valid_ptr"])
    def _index_score_gather_kernel(q_ptr, e_ptr, ids_ptr, hw_ptr, out_ptr, valid_ptr, Kc,
                                   stride_qb, stride_qh, stride_en, stride_ib,
                                   stride_hb, stride_ob, stride_vb,
                                   H: tl.constexpr, HP: tl.constexpr, D: tl.constexpr,
                                   BLOCK_K: tl.constexpr, KEY: tl.constexpr,
                                   ROUND: tl.constexpr, MASK: tl.constexpr,
                                   MX4: tl.constexpr = False, EPB: tl.constexpr = 1,
                                   OPAQUE: tl.constexpr = True):
        """One program = one query row x one tile of BLOCK_K planned entries.
        ``ROUND``: V4.1's bf16 rounding points (`_index_score_kernel`).

        ``MX4``: the arena is one layer of an
        MXFP4 key lane (`tnd.kv_storage.Mxfp4Lane`, DeepGEMM's fused page), not a
        bf16 table. ``e_ptr`` is the layer's pages ``[nb, EPB * (D/2 + D/32)]``
        uint8 and ``stride_en`` the page stride; flat id ``i`` is entry ``i % EPB``
        of block ``i // EPB``. The tile decodes the e2m1 codes and the UE8M0
        scales in registers (`_mx4_tile`) into the bf16 values the unpacked
        table would hold, bit for bit; everything after the load is the bf16
        path's, so the scores are the unpack-then-score scores.

        The entries are gathered by flat id straight from the arena (an id of
        -1 is padding): no ``[B, Kc, D]`` copy and no ``[B, H, Kc]`` score
        temporary. ``Q`` is the row's ``[HP, D]`` head tile (HP = H rounded up
        to the tensor-core minimum of 16; the pad heads load as zero and carry
        a zero weight), ``E`` the ``[BLOCK_K, D]`` entry tile; one ``tl.dot``
        gives ``[HP, BLOCK_K]`` fp32, ReLU, times the head weight, summed over
        heads. Padding entries are written as -inf so the top-k that follows
        never picks them. A tile with no real entry returns before loading
        anything (the right tail of a static width is mostly such tiles).

        KEY (DEC-1 R2): the plan's ``valid`` mask is read here (no caller-side
        ``where``) and the int64 key of `tnd.dsa_index.low_index_key` is written
        in place of the score, for the ``topk`` that follows.

        MASK without KEY: the same mask, and the bf16 score with ``-0.0`` folded to
        ``+0.0`` (the key's fold), for `topk_flat_wide`. KEY implies MASK.
        """
        b = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        kmask = offs_k < Kc
        ids = tl.load(ids_ptr + b * stride_ib + offs_k, mask=kmask, other=-1)
        kvalid = kmask & (ids >= 0)
        if MASK:
            kvalid = kvalid & (tl.load(valid_ptr + b * stride_vb + offs_k, mask=kmask, other=0) != 0)
        n_valid = tl.sum(kvalid.to(tl.int32), axis=0)
        if n_valid == 0:
            ninf = tl.full((BLOCK_K,), float("-inf"), tl.float32)
            if KEY:
                tl.store(out_ptr + b * stride_ob + offs_k, _low_index_key(ninf, offs_k), mask=kmask)
            else:
                tl.store(out_ptr + b * stride_ob + offs_k, ninf, mask=kmask)
            return
        offs_d = tl.arange(0, D)
        offs_h = tl.arange(0, HP)
        hmask = offs_h < H
        safe = tl.where(kvalid, ids, 0)
        q = tl.load(q_ptr + b * stride_qb + offs_h[:, None] * stride_qh + offs_d[None, :],
                    mask=hmask[:, None], other=0.0)                      # [HP, D]
        if MX4:
            e = _mx4_tile(e_ptr, safe.to(tl.int64), kvalid, stride_en, EPB, D, BLOCK_K, OPAQUE)
            # the masked select stands where the bf16 path's masked load stands, so the
            # compiler derives the same dot-operand layout from the same mask chain
            # (`_mx4_tile`'s note): the tiles' sums run in the bf16 path's order
            e = tl.where(kvalid[:, None], e, 0.0).to(q.dtype)
        else:
            e = tl.load(e_ptr + safe[:, None] * stride_en + offs_d[None, :],
                        mask=kvalid[:, None], other=0.0)                 # [BK, D]
        s = tl.dot(q, tl.trans(e))                                        # fp32 [HP, BK]
        if ROUND:
            s = s.to(tl.bfloat16).to(tl.float32)
        w = tl.load(hw_ptr + b * stride_hb + offs_h, mask=hmask, other=0.0)
        p = tl.maximum(s, 0.0) * w[:, None]
        if ROUND:
            p = p.to(tl.bfloat16).to(tl.float32)
        acc = tl.sum(p, axis=0)                                           # [BK]
        if MASK and ROUND:
            # the key (or the masked score) orders the bf16 score the score form would
            # store (V4.1's selection runs on bf16 scores; ties then break by the lower
            # entry); bf16 -> fp32 is exact
            acc = acc.to(tl.bfloat16).to(tl.float32)
        acc = tl.where(kvalid, acc, float("-inf"))
        if KEY:
            tl.store(out_ptr + b * stride_ob + offs_k, _low_index_key(acc, offs_k), mask=kmask)
        else:
            if MASK:
                acc = tl.where(acc == 0.0, 0.0, acc)              # -0.0 -> +0.0, the key's fold
            tl.store(out_ptr + b * stride_ob + offs_k, acc, mask=kmask)

    @triton.jit
    def _mx4_tile(p_ptr, ids, ok, stride_p, EPB: tl.constexpr, D: tl.constexpr,
                  BLOCK_K: tl.constexpr, OPAQUE: tl.constexpr = True):
        """``[BLOCK_K, D]`` bf16 values of the MXFP4 entries ``ids`` (flat ids into
        one layer's pages; rows with ``ok`` False are 0). The page layout is
        `tnd.kernels.v4_index_dg`'s: entry ``j`` of a block has its ``D/2`` code
        bytes at ``j * D/2`` (dim ``2i`` in the low nibble of byte ``i``) and its
        ``D/32`` UE8M0 bytes at ``EPB * D/2 + j * D/32``.

        The bf16 bits are built with integer arithmetic, so they are exact: an
        e2m1 code ``c`` (sign bit 3, magnitude ``m = c & 7``) times 2^(s - 127) is
        ``2^(s - 1)`` for ``m = 1`` and ``(1 + (m & 1) / 2) * 2^(s + (m >> 1) - 1 -
        127)`` for ``m >= 2``: bf16 exponent field ``s + (m >> 1) - 1``, mantissa
        ``(m & 1) << 6``. A field below 1 is a bf16 subnormal: the significand
        ``0x80 | mantissa`` shifted right by ``1 - field`` (at most 2 places, no
        bit lost). These are the bits `tnd.kv_storage.mx4_unpack_rows` returns."""
        blk = ids // EPB
        off = ids % EPB
        base = blk * stride_p
        c2 = tl.arange(0, D // 2)
        cb = tl.load(p_ptr + base[:, None] + off[:, None] * (D // 2) + c2[None, :],
                     mask=ok[:, None], other=0).to(tl.int32)             # [BK, D/2]
        code = tl.reshape(tl.join(cb & 0xF, cb >> 4), (BLOCK_K, D))       # dim 2i = low nibble
        c4 = tl.arange(0, D // 32)
        s4 = tl.load(p_ptr + base[:, None] + EPB * (D // 2) + off[:, None] * (D // 32)
                     + c4[None, :], mask=ok[:, None], other=127).to(tl.int32)  # [BK, D/32]
        sb = tl.reshape(tl.broadcast_to(s4[:, :, None], (BLOCK_K, D // 32, 32)), (BLOCK_K, D))
        m = code & 7
        fld = sb + (m >> 1) - 1
        man = tl.where(m >= 2, (m & 1) << 6, 0)
        mag = tl.where(fld >= 1, (fld << 7) | man, (0x80 | man) >> (1 - fld))
        bits = tl.where(m == 0, 0, mag) | ((code & 8) << 12)
        # An opaque identity (not pure, so the compiler's backward walk from the dot
        # stops here; the caller's masked select then stands where the bf16 path's
        # masked load stands). Without it Triton sees the 8-bit loads behind the tile
        # and gives both dot operands a wider k-interleave (kWidth 8 against the bf16
        # table's 2 or 4), which sums the same products in another order: scores then
        # differ from the unpack-then-score scores in the last fp32 bits (RTX 5080,
        # 2026-11-17: 361 of 6,741 scores). With it they are bit-equal.
        if OPAQUE:                               # off only under TRITON_INTERPRET (`OPAQUE`)
            bits = tl.inline_asm_elementwise("mov.b32 $0, $1;", "=r,r", [bits], dtype=tl.int32,
                                             is_pure=False, pack=1)
        return bits.to(tl.int16).to(tl.bfloat16, bitcast=True)

    @triton.jit
    def _low_index_key(s, offs_k):
        """`tnd.dsa_index.low_index_key` of fp32 scores ``s`` at entries ``offs_k``,
        after the ``-0.0`` fold. The fold is a select, not ``s + 0.0``, which a
        compiler may drop; the low word is built in int64 (2^32 - 1 is no int32)."""
        s = tl.where(s == 0.0, 0.0, s)
        bits = s.to(tl.int32, bitcast=True)
        bits = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits).to(tl.int64)
        lo = tl.full(offs_k.shape, 0xFFFFFFFF, tl.int64) - offs_k.to(tl.int64)
        return (bits << 32) + lo

    @triton.jit
    def _select_flat_kernel(top_ptr, bt_ptr, out_ptr, k, n_cols,
                            stride_tb, stride_bb, stride_ob,
                            RATIO: tl.constexpr, BLOCK_SIZE: tl.constexpr, EPB: tl.constexpr,
                            BLOCK: tl.constexpr):
        """One program per row: the top-k keys -> int32 flat ids into the
        attention arena, ``-1`` where the key's high word is the one of +-inf
        (`torch.isinf` on the score, the sentinel rule of `select_blocks_decode`).
        Entry ``j`` lives in block ``bt[b, j * RATIO // BLOCK_SIZE]`` at offset
        ``j % EPB``, as `V4PagedCompressor.selected_flat_ids` addresses it."""
        b = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        m = offs < k
        key = tl.load(top_ptr + b * stride_tb + offs, mask=m, other=0)
        hi = key >> 32
        j = tl.full((BLOCK,), 0xFFFFFFFF, tl.int64) - (key - (hi << 32))
        bi = (j * RATIO) // BLOCK_SIZE
        ok = m & (hi != 0x7F800000) & (hi != -0x7F800001) & (bi < n_cols)
        blk = tl.load(bt_ptr + b * stride_bb + bi, mask=ok, other=0).to(tl.int64)
        flat = tl.where(ok, blk * EPB + j % EPB, -1)
        tl.store(out_ptr + b * stride_ob + offs, flat.to(tl.int32), mask=m)


if _HAS_TRITON:
    @triton.jit
    def _order_key(x):
        """fp32 -> the uint32 whose unsigned order is the score order, ``-0.0``
        folded onto ``+0.0`` (`tnd.dsa_index.low_index_key`'s high word, with
        the sign bit flipped). The fold is a select, not ``x + 0.0``."""
        x = tl.where(x == 0.0, 0.0, x)
        bits = x.to(tl.int32, bitcast=True)
        hi = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
        return (hi.to(tl.uint32, bitcast=True) ^ 0x80000000).to(tl.uint32)

    @triton.jit
    def _lane_words(x, BLOCK: tl.constexpr):
        """``x`` [BLOCK] uint32, at most lane ``j % 32``'s bit set per lane ->
        ``(word, count)`` [BLOCK // 32]: the bits of each 32-lane group OR-ed
        into one word (a warp sum), and its popcount."""
        w = tl.sum(tl.reshape(x, (BLOCK // 32, 32)), axis=1)
        return w, libdevice.popc(w.to(tl.int32, bitcast=True))

    @triton.jit
    def _spread(w, BLOCK: tl.constexpr):
        """[BLOCK // 32] per-word values -> [BLOCK], each lane its group's."""
        return tl.reshape(tl.broadcast_to(w[:, None], (BLOCK // 32, 32)), (BLOCK,))

    @triton.jit
    def _topk_slots(u, offs, m, k, BLOCK: tl.constexpr, LOW: tl.constexpr):
        """The top ``k`` of one row held in registers: ``u`` the order-preserving
        uint32 score bits of each lane (`_order_key`), 0 off the row (no key is
        lower; a -NaN of bits 0xFFFFFFFF keys 0 too, and wins the tie by its
        lower entry), ``m`` the lanes in the row, ``1 <= k <=`` the row's width.
        Returns ``(sel, pos)``: whether a lane is in the top ``k``, and its
        output slot in entry order; every one of the ``k`` slots is written.
        Shared by `_topk_flat_kernel` and `_topk_entries_kernel`.

        The k-th largest key ``t`` is found by counting, not by histograms: a
        bitwise binary search, one ``sum(u >= candidate)`` per bit. A 256-bin
        ``tl.histogram`` pass cost ~70 integer instructions per entry on the
        B300 (ncu, 8,192 rows x 3,300 entries) and three to four passes ran per
        row; a count costs ~3. Three shortcuts cut the counts per row from ~21
        to ~12 (bench rows):
          * at most ``k`` entries above -inf and at least ``k`` at or above
            it: ``t`` is the key of -inf, no search (a prompt's first 2,048
            rows see fewer than 512 entries). A -NaN keys below -inf, so a
            row short of ``k`` without it runs the search;
          * a bracket ``[mu + (z -+ 0.25) sd]`` around the k-th score, ``z`` the
            normal quantile of ``1 - k / n``, checked by one count of both
            ends; when it holds, the search starts below the bits its two keys
            share. When it misses (a row far from normal), the search runs all
            32 bits: the bracket only moves the start, never the answer;
          * the search stops as soon as a candidate counts exactly ``k``.

        Then every entry above ``t`` is taken, and the first ``need`` entries
        equal to ``t`` in entry order: equal scores go to the lower entry, the
        tie rule of `tnd.dsa_index.topk_low_index`. The output slot is the count
        of taken entries before a lane: each 32-lane group's taken bits are
        summed into one word (`_lane_words`), the words' popcounts scanned, and
        a lane adds ``popc(word & lanes_up_to_mine)``. A ``tl.cumsum`` over the
        lanes cost ~3x the instructions (a shuffle scan per register of each
        thread, then a cross-warp pass per register).
        Without ties at ``t`` (the common case) one word set suffices; with
        ties, the taken and the tied words pack into one scan, ``gt + (eq <<
        16)``: both counts fit, Kc <= TOPK_FLAT_MAX_KC < 2^15.

        ``LOW`` = 16 when every key comes from a bf16 score (`_order_key` of a
        bf16 value: its low 16 bits are all 0 for a score >= +0, all 1 below).
        The search then stops at bit 16. A bf16 row has many scores equal to
        the k-th, so no candidate counts exactly ``k`` and the early stop never
        fires: the search ran all 16 low bits, one count each, and found
        nothing (the DeepGEMM prompt route, 1x B200, 131,072 tokens of context:
        160 ms of top-k per chunk against 111 ms on fp32 scores). The k-th
        key's low bits are its sign's, set after the search."""
        NEG: tl.constexpr = 0x007FFFFF                  # _order_key(-inf)
        n_fin = tl.sum((u > NEG).to(tl.int32), axis=0)
        done = n_fin <= k                               # t = -inf (+1 when exactly k are finite)
        if n_fin < k:
            # -inf must fill the rest: a -NaN keys below it. Counted only on
            # these rows; packed into the first count for every row it cost
            # 157 -> 161.5 us per call at 8,192 rows x 3,300 entries (B300)
            done = tl.sum((u >= NEG).to(tl.int32), axis=0) >= k
        tied = done & (n_fin < k)
        t = tl.where(done, NEG + (n_fin == k).to(tl.int32), 0).to(tl.uint32)
        top = tl.full([], 32, tl.int32)                 # bits still to search: top-1 .. 0
        if not done:
            hi = (u ^ 0x80000000).to(tl.int32, bitcast=True)
            x = tl.where(hi < 0, hi ^ 0x7FFFFFFF, hi).to(tl.float32, bitcast=True)
            x = tl.where(u > NEG, x, 0.0)
            nf = n_fin.to(tl.float32)
            mu = tl.sum(x, axis=0) / nf
            sd = tl.sqrt(tl.maximum(tl.sum(x * x, axis=0) / nf - mu * mu, 0.0))
            z = 1.4142135623730951 * libdevice.erfinv(1.0 - 2.0 * k / nf)
            kl = _order_key(mu + (z - 0.25) * sd)
            kh = _order_key(mu + (z + 0.25) * sd)
            c = tl.sum((u >= kl).to(tl.int32) + ((u >= kh).to(tl.int32) << 16), axis=0)
            ok = ((c & 0xFFFF) >= k) & ((c >> 16) < k) & (kl < kh)
            nb = 32 - libdevice.clz((kl ^ (kh - 1)).to(tl.int32, bitcast=True))
            low = tl.where(nb == 0, 0, 0xFFFFFFFF >> (32 - nb).to(tl.uint32)).to(tl.uint32)
            done = ok & ((c & 0xFFFF) == k)
            t = tl.where(done, kl, tl.where(ok, kl & ~low, t))
            top = tl.where(ok, nb, top)
        p = top - 1
        while (p >= LOW) & (not done):
            cand = t | (tl.full([], 1, tl.uint32) << p.to(tl.uint32))
            c = tl.sum((u >= cand).to(tl.int32), axis=0)
            take = c >= k
            t = tl.where(take, cand, t)
            done = take & (c == k)
            p -= 1
        if LOW > 0:
            if not done:
                # t's high bits are the k-th key's; its low bits are 1s below zero
                lo = tl.where((t >> 31) == 0, (1 << LOW) - 1, 0).to(tl.uint32)
                t = ((t >> LOW) << LOW) | lo
        lane = (offs & 31).to(tl.uint32)
        bit = tl.full([BLOCK], 1, tl.uint32) << lane
        upto = 0xFFFFFFFF >> (31 - lane)                # lanes 0..mine of the group
        if done & (not tied):                           # exactly k at or above t
            w, cnt = _lane_words(tl.where(u >= t, bit, 0), BLOCK)
            excl = tl.cumsum(cnt, axis=0) - cnt
            pos = _spread(excl, BLOCK) + libdevice.popc(
                (_spread(w, BLOCK) & upto).to(tl.int32, bitcast=True)) - 1
            sel = u >= t
        else:
            need = k - tl.sum((u > t).to(tl.int32), axis=0)
            wg, cg = _lane_words(tl.where(u > t, bit, 0), BLOCK)
            we, ce = _lane_words(tl.where(u == t, bit, 0), BLOCK)
            cnt = cg + (ce << 16)
            excl = tl.cumsum(cnt, axis=0) - cnt
            c = (_spread(excl, BLOCK)
                 + libdevice.popc((_spread(wg, BLOCK) & upto).to(tl.int32, bitcast=True))
                 + (libdevice.popc((_spread(we, BLOCK) & upto).to(tl.int32, bitcast=True)) << 16))
            r_eq = c >> 16
            sel = (u > t) | ((u == t) & (r_eq <= need))
            pos = (c & 0xFFFF) + tl.minimum(r_eq, need) - 1
        return sel, pos

    # The lane width ``Kc``, ``k = min(k, Kc)``, the block-table width and the row strides
    # change with the step (a captured graph has a power-of-two lane, an eager step its own).
    # The row is read through ``min(offs, Kc - 1)`` (contiguity 1: one load per lane whatever
    # the class), and the block-table reads and the stores are gathers: no %16 class widens an
    # access, so none is specialised. ``bt_ptr`` may be a row slice. Specialised, eager steps
    # compiled anew (099c3bd64 EP4 run, 2026-11-24: ``k``/``stride_ob`` and ``Kc`` classes).
    # ``BLOCK`` (`topk_block`) stays a constexpr: `tnd.kernels.v4_variant_warm` compiles
    # every bucket at load.
    @triton.jit(do_not_specialize=["bt_ptr", "Kc", "k", "n_cols", "stride_kb", "stride_bb",
                                   "stride_ob"])
    def _topk_flat_kernel(key_ptr, bt_ptr, out_ptr, Kc, k, n_cols,
                          stride_kb, stride_bb, stride_ob,
                          RATIO: tl.constexpr, BLOCK_SIZE: tl.constexpr, EPB: tl.constexpr,
                          BLOCK: tl.constexpr):
        """One program per row: the top ``k`` of the row's ``Kc`` int64 keys
        (`_low_index_key`) straight to int32 flat ids into the attention arena,
        in place of ``topk`` + `_select_flat_kernel`. The selection runs on the
        key's high word, the order-preserving score bits (`_topk_slots`); the
        low word's tie rule is the scan's entry order."""
        b = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        m = offs < Kc
        # unmasked loads of the row (off-row lanes re-read its last entry): a
        # masked load needs one predicate register per lane, and with 16-32
        # lanes per thread ptxas then issued the loads a few at a time and
        # waited on each (B300, 8,192 rows x 3,300: 259 -> 157 us per call)
        key = tl.load(key_ptr + b * stride_kb + tl.minimum(offs, Kc - 1))
        hi = (key >> 32).to(tl.int32)
        # unsigned order of the signed high word
        u = tl.where(m, (hi.to(tl.uint32, bitcast=True) ^ 0x80000000).to(tl.uint32), 0)
        sel, pos = _topk_slots(u, offs, m, k, BLOCK, 0)
        j = offs.to(tl.int64)
        bi = (j * RATIO) // BLOCK_SIZE
        ok = sel & (hi != 0x7F800000) & (hi != -0x7F800001) & (bi < n_cols)
        blk = tl.load(bt_ptr + b * stride_bb + bi, mask=ok, other=0).to(tl.int64)
        flat = tl.where(ok, blk * EPB + j % EPB, -1)
        tl.store(out_ptr + b * stride_ob + pos, flat.to(tl.int32), mask=sel)

    @triton.jit
    def _topk_flat_score_kernel(score_ptr, nv_ptr, bt_ptr, out_ptr, Kc, k, n_cols,
                                stride_sb, stride_bb, stride_ob,
                                RATIO: tl.constexpr, BLOCK_SIZE: tl.constexpr, EPB: tl.constexpr,
                                BLOCK: tl.constexpr, LOW: tl.constexpr):
        """`_topk_flat_kernel` over a row of SCORES (bf16 or fp32, any row stride)
        instead of int64 keys: entry ``j >= nv[b]`` ranks as -inf without its score
        being read as one (DeepGEMM's paged logits leave those columns unwritten,
        `tnd.kernels.v4_index_dg`). The key is built in registers as
        `_topk_entries_kernel` builds it, so the tie rule is the key route's."""
        b = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        m = offs < Kc
        s = tl.load(score_ptr + b.to(tl.int64) * stride_sb + tl.minimum(offs, Kc - 1)).to(tl.float32)
        s = tl.where(offs < tl.load(nv_ptr + b), s, float("-inf"))
        u = tl.where(m, _order_key(s), 0)
        sel, pos = _topk_slots(u, offs, m, k, BLOCK, LOW)
        hi = (u ^ 0x80000000).to(tl.int32, bitcast=True)
        j = offs.to(tl.int64)
        bi = (j * RATIO) // BLOCK_SIZE
        ok = sel & (hi != 0x7F800000) & (hi != -0x7F800001) & (bi < n_cols)
        blk = tl.load(bt_ptr + b * stride_bb + bi, mask=ok, other=0).to(tl.int64)
        flat = tl.where(ok, blk * EPB + j % EPB, -1)
        tl.store(out_ptr + b * stride_ob + pos, flat.to(tl.int32), mask=sel)

    # The step's counts and offsets (``Kc``, ``k``, ``offset``, ``part0``), the row strides
    # that equal them, and the per-row inputs that may be row slices of a step's lists
    # (``score``, ``valid``, ``flat``, ``nv``, ``cand``) are not specialised. Every read of a
    # row goes through ``min(offs, n - 1)`` or a picked entry (contiguity 1), and every store
    # is a scatter or masked by a count read at run time: no %16 class or alignment widens an
    # access. Specialised, the measured cells of the 099c3bd64 EP4 run compiled 21 variants
    # inside served steps (``Kc``, ``stride_sb``, ``nv_ptr``). ``PART``/``BLOCK``
    # (`topk_block`), the flags and the warp count stay compile-time:
    # `tnd.kernels.v4_variant_warm` compiles every bucket a prompt selection can take.
    @triton.jit(do_not_specialize=["score_ptr", "valid_ptr", "flat_ptr", "nv_ptr", "cand_ptr",
                                   "Kc", "k", "offset", "stride_sb", "stride_vb", "stride_vk",
                                   "stride_ob", "stride_eb", "stride_cb", "part0"])
    def _topk_entries_kernel(score_ptr, valid_ptr, flat_ptr, out_ptr, ent_ptr, Kc, k, offset,
                             stride_sb, stride_vb, stride_vk, stride_f, stride_ob, stride_eb,
                             cand_ptr, stride_cb, part0, nv_ptr,
                             HAS_VALID: tl.constexpr, HAS_FLAT: tl.constexpr, HAS_NV: tl.constexpr,
                             KEEP_POS_INF: tl.constexpr, CAND: tl.constexpr,
                             PART: tl.constexpr, BLOCK: tl.constexpr, LOW: tl.constexpr):
        """One program per row: the top ``k`` of the row's ``Kc`` fp32 scores
        (`topk_entries`). The key `_low_index_key` would store is built here in
        registers: the mask as -inf, the ``-0.0`` fold as a select, the
        order-preserving flip of a negative. The row is read as 4 bytes per
        entry, not the 8 of the int64 key.

        `topk_entries_wide` runs it twice. FIRST PASS: a ``(row, part)`` grid;
        program ``(b, p)`` takes entries ``(part0 + p) * PART ..`` of row ``b``
        (``BLOCK <= PART`` lanes: the row's last, partial part gets its own
        launch at its own width) and writes its winners to columns
        ``(part0 + p) * k ..`` (``-1`` for slots past a part narrower than
        ``k``); ``KEEP_POS_INF``: a ``+inf`` winner keeps its number (only
        ``-inf`` is ``-1``). SECOND PASS (``CAND``): the row's
        ``Kc`` candidates are entry numbers read from ``cand`` (``-1`` scores
        ``-inf``), each scored from ``score`` at its number; a candidate's
        position orders ties, and its number is what is written.

        Scores may be fp32 or bf16 (DeepGEMM's prompt logits, read in place;
        ``LOW`` = 16 then, `_topk_slots`). ``HAS_NV``: entry ``j`` of row ``b`` scores -inf when ``j >= nv[b]`` (the
        row's visible count; the score kernel left those columns unwritten)."""
        b = tl.program_id(0).to(tl.int64)
        part = part0 + tl.program_id(1).to(tl.int64)
        base = part * PART
        offs = tl.arange(0, BLOCK)
        n = tl.minimum(Kc - base, BLOCK).to(tl.int32)      # entries of this part (>= 1)
        m = offs < n
        oc = tl.minimum(offs, n - 1)           # unmasked loads, as `_topk_flat_kernel`'s
        if CAND:
            j = tl.load(cand_ptr + b * stride_cb + oc)
            s = tl.load(score_ptr + b * stride_sb + tl.maximum(j, 0)).to(tl.float32)
            s = tl.where(j >= 0, s, float("-inf"))
        else:
            s = tl.load(score_ptr + b * stride_sb + base + oc).to(tl.float32)
            if HAS_VALID:
                v = tl.load(valid_ptr + b * stride_vb + (base + oc) * stride_vk)
                s = tl.where(v != 0, s, float("-inf"))
            j = base + offs.to(tl.int64)
            if HAS_NV:
                s = tl.where(j < tl.load(nv_ptr + b).to(tl.int64), s, float("-inf"))
        u = tl.where(m, _order_key(s), 0)
        kp = tl.minimum(k, n)
        sel, pos = _topk_slots(u, offs, m, kp, BLOCK, LOW)
        # -1 where the selected score is +-inf: `select_blocks_decode`'s isinf
        hi = (u ^ 0x80000000).to(tl.int32, bitcast=True)
        if KEEP_POS_INF:
            keep = sel & (hi != -0x7F800001)
        else:
            keep = sel & (hi != 0x7F800000) & (hi != -0x7F800001)
        col = part * k + pos
        tl.store(out_ptr + b * stride_ob + col, tl.where(keep, j + offset, -1), mask=sel)
        if kp < k:                             # BLOCK >= k on every route: every slot is written
            tl.store(out_ptr + b * stride_ob + part * k + offs, tl.full([BLOCK], -1, tl.int64),
                     mask=(offs >= kp) & (offs < k))
        if HAS_FLAT:
            row = tl.load(flat_ptr + tl.where(keep, j, 0) * stride_f, mask=keep, other=0)
            tl.store(ent_ptr + b * stride_eb + col, tl.where(keep, row.to(tl.int64), -1),
                     mask=sel)

    @triton.jit
    def _order_flat_kernel(idx_ptr, val_ptr, bt_ptr, out_ptr, k, n_cols,
                           stride_ib, stride_vb, stride_bb, stride_ob,
                           RATIO: tl.constexpr, BLOCK_SIZE: tl.constexpr, EPB: tl.constexpr,
                           BLOCK: tl.constexpr, PDL: tl.constexpr = False):
        """One program per row: the ``k`` picks of a top-k (entry ``idx``, score
        ``val``) sorted into entry order, then int32 flat ids into the attention
        arena as `_topk_flat_kernel` writes them: ``-1`` where the pick's score is
        infinite. The entry and an infinite-score flag travel as one int64
        (``2 * entry + flag``), so one sort orders both."""
        if PDL:            # before any load or store (`tnd.kernels.pdl`)
            gdc_wait()
        b = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        m = offs < k
        j = tl.load(idx_ptr + b * stride_ib + offs, mask=m, other=0).to(tl.int64)
        v = tl.load(val_ptr + b * stride_vb + offs, mask=m, other=0.0).to(tl.float32)
        inf = (v == float("inf")) | (v == float("-inf"))
        packed = tl.where(m, j * 2 + inf.to(tl.int64), 0x7FFFFFFFFFFFFFFF)
        packed = tl.sort(packed)
        j = packed >> 1
        bi = (j * RATIO) // BLOCK_SIZE
        ok = m & ((packed & 1) == 0) & (bi < n_cols)
        blk = tl.load(bt_ptr + b * stride_bb + bi, mask=ok, other=0).to(tl.int64)
        flat = tl.where(ok, blk * EPB + j % EPB, -1)
        tl.store(out_ptr + b * stride_ob + offs, flat.to(tl.int32), mask=m)


# The widest lane `_topk_flat_kernel` takes: one program holds the whole row in
# registers, and its packed scan needs Kc < 2^15. Wider lanes (past 64k tokens of
# context at ratio 4) keep ``topk`` + `select_flat_from_keys`. B300, 64 rows, graph:
# at 16,384 entries the kernel takes 50 us against 118 us for the two launches.
TOPK_FLAT_MAX_KC = 16384


def topk_block(Kc: int) -> int:
    """The ``BLOCK`` (lanes per program, a constexpr) `_topk_flat_kernel` and the narrow
    `_topk_entries_kernel` launch take for a ``Kc``-entry row: ``Kc`` rounded up to a power
    of two, at least 32. One compile per value: `tnd.kernels.v4_variant_warm` compiles each
    one a served step can reach before the server is ready."""
    return max(1 << (max(int(Kc), 1) - 1).bit_length(), 32)


def _low_bits(score: torch.Tensor) -> int:
    """`_topk_slots`'s ``LOW``: 16 for bf16 scores (the low 16 bits of every key are
    its sign's), 0 for fp32."""
    return 16 if score.dtype == torch.bfloat16 else 0


def _topk_flat_warps(block: int, rows: int) -> int:
    # Also `topk_entries`'s. Each count of `_topk_slots` costs every warp a fixed
    # ~35 instructions, so fewer warps per row win once the rows fill the GPU.
    # A 2-32 warp sweep (B300, 2026-10-20, us per call, graph): 8,192 rows x
    # 3,300 entries 4 warps 157, 8 191, 16 217; at 16,384 entries 16 warps (770,
    # 8: 761 but 1,248 with the mask); 64 rows x 8,192 entries 8 warps 11.5,
    # 4 12.8 (few rows: the row's latency is the call's).
    if block >= 16384:
        return 16
    return 8 if rows < 512 and block >= 4096 else 4


def topk_flat_from_keys(key: torch.Tensor, k: int, block_table: torch.Tensor, ratio: int,
                        block_size: int, entries_per_block: int) -> torch.Tensor:
    """``key`` ``[B, Kc]`` int64 (`index_score_gathered(..., valid=)`) -> int32 ``[B, k]``
    flat ids into the attention arena of the top ``k`` keys, ``-1`` = none.

    One launch in place of ``key.topk(k)`` + `select_flat_from_keys`: the same
    ids per row, in entry order instead of score order (the split attention
    kernel reads them in any order). B300, k = 512, CUDA graph, 64 rows x 4,096
    entries: 51 us for the two launches; this kernel 16.1 with the radix
    histogram select, 7.9 with the counting one (`_topk_slots`; 2026-10-20,
    benchmarks/bench_v4_prefill_topk.py, ``key``). Static shapes, no host read,
    no host value that changes per step: capturable. Lanes
    wider than `TOPK_FLAT_MAX_KC` take ``topk`` + `select_flat_from_keys`, with
    the winners sorted into entry order first, so both routes return the same
    ids in the same places and a row's order never depends on its batch's
    widest lane.

    The order is not free: the split kernel sums the entries in the order it
    gets them, so its bf16 rounding moves. V4-Flash, 32 rows at 13.4k context
    (2026-10-17): the ids equal topk + select's on every row, the logits equal
    the old chain's once its ids are put in entry order, and they differ from
    the score-order logits by 2-3 % rel-L2 (argmax 30/32 rows equal). Task
    accuracy holds: GSM8K-1319 at ~5.6k tokens 1,274 -> 1,272
    (`tnd.dsa_index.select_key_decode_on` has the run)."""
    if not _HAS_TRITON or not key.is_cuda:
        raise RuntimeError("topk_flat_from_keys needs Triton and a CUDA tensor")
    B, Kc = key.shape
    k = min(int(k), Kc)
    if Kc > TOPK_FLAT_MAX_KC:
        # entry order, as the kernel writes it: a key's index in the row is its entry
        idx = key.topk(k, dim=-1).indices.sort(dim=-1).values
        return select_flat_from_keys(key.gather(-1, idx), block_table, ratio, block_size,
                                     entries_per_block)
    out = torch.empty((B, k), device=key.device, dtype=torch.int32)
    if B == 0 or k == 0:
        return out
    key = key if key.stride(-1) == 1 else key.contiguous()
    bt = block_table if block_table.stride(-1) == 1 else block_table.contiguous()
    BLOCK = topk_block(Kc)
    _topk_flat_kernel[(B,)](
        key, bt, out, Kc, k, bt.shape[1], key.stride(0), bt.stride(0), out.stride(0),
        RATIO=int(ratio), BLOCK_SIZE=int(block_size), EPB=int(entries_per_block),
        BLOCK=BLOCK, num_warps=_topk_flat_warps(BLOCK, B))
    return out


def topk_flat_from_scores(score: torch.Tensor, n_vis: torch.Tensor, k: int,
                          block_table: torch.Tensor, ratio: int, block_size: int,
                          entries_per_block: int) -> torch.Tensor:
    """``score`` ``[B, Kc]`` (bf16 or fp32, any row stride; columns ``>= n_vis[b]``
    are not read as scores) -> int32 ``[B, min(k, Kc)]`` flat ids into the attention
    arena of each row's top ``k``, ``-1`` = none: `topk_flat_from_keys` of the key
    `index_score_gathered(..., valid=arange(Kc) < n_vis)` would build from these
    scores, without the int64 key in memory. Lanes wider than `TOPK_FLAT_MAX_KC`
    (past 64k tokens) mask and fold the row in torch, then take the same top-k as
    the bf16 decode route (`tnd.dsa_index.select_blocks_decode_gathered`): with
    ``TND_V4_WIDE_TOPK`` on (`tnd.dsa_index.wide_topk_on`, the default) and FlashInfer
    able to run here, `topk_flat_wide` (FlashInfer's radix top_k); otherwise the int64
    key and `topk_flat_from_keys`'s wide route (torch topk + sort). So the DeepGEMM
    route changes the score and nothing else. Static shapes, no host read: capturable."""
    if not _HAS_TRITON or not score.is_cuda:
        raise RuntimeError("topk_flat_from_scores needs Triton and a CUDA tensor")
    B, Kc = score.shape
    k = min(int(k), Kc)
    if Kc > TOPK_FLAT_MAX_KC:
        from tnd.dsa_index import wide_topk_on
        if wide_topk_on() and wide_topk_available() and _wide_route(score, k) == "cluster":
            # the cluster op reads n_vis and treats -0.0 as +0.0: no masking pass
            return topk_flat_cluster(score, k, block_table, ratio, block_size, entries_per_block,
                                     n_vis)
        s = score.masked_fill(torch.arange(Kc, device=score.device)[None, :]
                              >= n_vis.view(-1, 1), float("-inf"))
        s = s.masked_fill(s == 0, 0.0)                                  # the -0.0 fold
        if wide_topk_on() and wide_topk_available():
            return topk_flat_wide(s, k, block_table, ratio, block_size, entries_per_block)
        from tnd.dsa_index import low_index_key
        return topk_flat_from_keys(low_index_key(s.float()), k, block_table, ratio, block_size,
                                   entries_per_block)
    out = torch.empty((B, k), device=score.device, dtype=torch.int32)
    if B == 0 or k == 0:
        return out
    if score.stride(-1) != 1:
        score = score.contiguous()
    bt = block_table if block_table.stride(-1) == 1 else block_table.contiguous()
    nv = n_vis if n_vis.is_contiguous() else n_vis.contiguous()
    BLOCK = max(triton.next_power_of_2(Kc), 32)
    _topk_flat_score_kernel[(B,)](
        score, nv, bt, out, Kc, k, bt.shape[1], score.stride(0), bt.stride(0), out.stride(0),
        RATIO=int(ratio), BLOCK_SIZE=int(block_size), EPB=int(entries_per_block),
        BLOCK=BLOCK, LOW=_low_bits(score), num_warps=_topk_flat_warps(BLOCK, B))
    return out


def topk_entries(score: torch.Tensor, k: int, valid: torch.Tensor | None = None,
                 offset: int = 0, flat: torch.Tensor | None = None,
                 keep_pos_inf: bool = False, n_vis: torch.Tensor | None = None):
    """The PREFILL selection in one launch: ``score`` ``[B, Kc]`` fp32 ->
    ``(sel, ent)``. ``sel`` int64 ``[B, min(k, Kc)]`` holds the entry numbers of
    the row's top ``k`` plus ``offset``, ``-1`` where the selected score is
    +-inf. ``valid`` ``[B, Kc]`` bool (any strides): an entry where it is False
    scores -inf. ``flat`` ``[>= Kc]``: ``ent`` is ``flat[j]`` for each selected
    entry ``j``, ``-1`` for the sentinel (`tnd.dsa_index.entry_rows`); else None.

    The same ids per row as ``masked_fill`` + `tnd.dsa_index.topk_low_index` +
    the isinf sentinel (ties to the lower entry, -0.0 = +0.0), in ENTRY order
    instead of score order, as `topk_flat_from_keys` writes the decode step's.
    That chain took ~10 launches plus ``topk``'s 7 radix passes per CSA layer.
    B300, k = 512, CUDA graph, GPU us per call (benchmarks/bench_v4_prefill_topk.py,
    2026-10-20), torch chain -> this kernel with the radix histogram select ->
    with the counting select (`_topk_slots`): 8,192 rows x 3,300 entries
    1,616 -> 539 -> 157 (road A), 1,745 -> 601 -> 194 with the mask and the
    arena rows (roads B, C); 2,048 x 3,300 409 -> 139 -> 42. The same select
    reading the int64 key instead (`topk_flat_from_keys`) takes 201, and the
    score kernel writes that key slower than the fp32 score (1-6 % at 8,192
    rows, 3-15 % at 2,048), so the row is read as fp32.
    Static shapes, no host read: capturable. Rows wider than
    `TOPK_FLAT_MAX_KC` take `topk_entries_wide`: this kernel on each
    `TOPK_FLAT_MAX_KC`-entry part, then on the parts' winners. Both routes return
    the same ids in the same places as the chain (`_topk_entries_chain`)."""
    if not _HAS_TRITON or not score.is_cuda:
        raise RuntimeError("topk_entries needs Triton and a CUDA tensor")
    B, Kc = score.shape
    k = max(min(int(k), Kc), 0)
    if flat is not None and (flat.dim() != 1 or flat.shape[0] < Kc):
        raise ValueError(f"flat must be [>= {Kc}] arena rows, got {tuple(flat.shape)}")
    if prompt_topk_takes(score, k, valid, flat, keep_pos_inf):
        return _topk_entries_cuda(score, k, offset, flat, n_vis)
    if Kc > TOPK_FLAT_MAX_KC:
        if wide_parts(Kc, k) is None or keep_pos_inf:
            return _topk_entries_chain(score, k, _with_n_vis(valid, n_vis, score), offset, flat,
                                       keep_pos_inf)
        return topk_entries_wide(score, k, valid, offset, flat, n_vis=n_vis)
    sel = torch.empty((B, k), device=score.device, dtype=torch.int64)
    ent = None if flat is None else torch.empty_like(sel)
    if B == 0 or k == 0:
        return sel, ent
    s = score if score.dtype in (torch.float32, torch.bfloat16) else score.float()
    s = s if s.stride(-1) == 1 else s.contiguous()
    v = s if valid is None else (valid.view(torch.uint8) if valid.dtype == torch.bool else valid)
    BLOCK = topk_block(Kc)
    _topk_entries_kernel[(B,)](
        s, v, sel if flat is None else flat, sel, sel if ent is None else ent, Kc, k, int(offset),
        s.stride(0), v.stride(0) if valid is not None else 0,
        v.stride(1) if valid is not None else 0, 0 if flat is None else flat.stride(0),
        sel.stride(0), sel.stride(0), s, 0, 0, s if n_vis is None else n_vis,
        HAS_VALID=valid is not None, HAS_FLAT=flat is not None, HAS_NV=n_vis is not None,
        KEEP_POS_INF=bool(keep_pos_inf), CAND=False, PART=BLOCK, BLOCK=BLOCK, LOW=_low_bits(s),
        num_warps=_topk_flat_warps(BLOCK, B))
    return sel, ent


# ---- the prompt top-k on CUDA (csrc/models/v4_prompt_topk.cu) ----------------------------
#: The narrowest row `topk_entries` hands to the CUDA op: the narrowest width measured where it
#: wins. B200, k = 512, CUDA graph, us per call, op / Triton (benchmarks/bench_v4_prompt_wide_topk.py,
#: 2026-11-21, a chunk's last tile): 2,048 rows x 2,048 entries 42.3 / 29.6, x 3,300 45.6 / 56.2;
#: 8,192 x 3,300 173 / 207; 1,820 x 36,864 119 / 548 (fp32), 112 / 580 (bf16). Below ~3k entries
#: the op's fixed per-row cost (a 4,096-bin histogram, its scan, the finish) outweighs the row.
PROMPT_TOPK_MIN_KC = 3300
PROMPT_TOPK_MAX_K = 2048
_PROMPT_TOPK_OP: list = []


def prompt_topk_op():
    """``torch.ops.tnd_paged.v4_prompt_topk``, or None without a build that registers it."""
    if not _PROMPT_TOPK_OP:
        op = None
        try:
            import tnd.sampler  # noqa: F401 -- loads libtnd_paged_cuda.so, the torch.ops library
            op = torch.ops.tnd_paged.v4_prompt_topk
        except Exception:   # noqa: BLE001 -- no library, or a library without the op
            op = None
        _PROMPT_TOPK_OP.append(op)
    return _PROMPT_TOPK_OP[0]


def prompt_topk_cuda_on() -> bool:
    """``TND_V4_PROMPT_TOPK`` unset or ``cuda``: `topk_entries` takes the CUDA op where it
    can; ``triton``: the Triton counting select everywhere (`_topk_entries_kernel`)."""
    return os.environ.get("TND_V4_PROMPT_TOPK", "cuda") != "triton"


def prompt_topk_takes(score: torch.Tensor, k: int, valid, flat, keep_pos_inf: bool) -> bool:
    """Whether `topk_entries` runs this call on the CUDA op: a CUDA build that registers
    it, the switch on, no arbitrary ``valid`` mask (the op takes a visible count per row,
    ``n_vis``), not the first pass of the two-pass route (``keep_pos_inf``), fp32 or bf16
    scores, rows of `PROMPT_TOPK_MIN_KC` to 2^24 entries, ``1 <= k <= 2,048``, and int32 or
    int64 arena rows."""
    B, Kc = score.shape
    return (valid is None and not keep_pos_inf and B > 0 and 1 <= k <= PROMPT_TOPK_MAX_K
            and PROMPT_TOPK_MIN_KC <= Kc < (1 << 24)
            and score.dtype in (torch.float32, torch.bfloat16)
            and (flat is None or flat.dtype in (torch.int32, torch.int64))
            and prompt_topk_cuda_on() and prompt_topk_op() is not None)


def _topk_entries_cuda(score: torch.Tensor, k: int, offset: int, flat, n_vis):
    """`topk_entries` on ``tnd_paged::v4_prompt_topk``: one launch, one 1,024-thread block
    per row (SGLang's streaming top-k, adapted: TND's order key and tie rule, bf16 read in
    place, the picks written in entry order with the sentinel and the arena rows). Without
    ``n_vis`` every row sees all ``Kc`` entries. The same ids in the same places as
    `_topk_entries_chain`."""
    B, Kc = score.shape
    s = score if score.stride(-1) == 1 else score.contiguous()
    if n_vis is None:
        nv = torch.full((B,), Kc, dtype=torch.int32, device=s.device)
    else:
        nv = n_vis.reshape(-1)
        nv = nv if nv.dtype == torch.int32 and nv.is_contiguous() else nv.to(torch.int32).contiguous()
    sel = torch.empty((B, k), device=s.device, dtype=torch.int64)
    ent = None if flat is None else torch.empty_like(sel)
    prompt_topk_op()(s, nv, int(offset), flat, sel, ent)
    return sel, ent


def wide_parts(Kc: int, k: int, part: int = TOPK_FLAT_MAX_KC) -> int | None:
    """How many ``part``-entry parts `topk_entries_wide` cuts a ``Kc``-entry row
    into, or None when the parts' ``k`` winners each would not fit one part again
    (more than ``part // k`` parts: past 524,288 entries, 2.1M tokens at ratio 4,
    for k = 512). None: the row keeps `_topk_entries_chain`."""
    n = -(-int(Kc) // int(part))
    return n if n * min(int(k), int(part)) <= int(part) else None


def _topk_entries_chain(score: torch.Tensor, k: int, valid: torch.Tensor | None = None,
                        offset: int = 0, flat: torch.Tensor | None = None,
                        keep_pos_inf: bool = False):
    """`topk_entries` in torch: the mask, `tnd.dsa_index.topk_low_index` (``topk`` on
    an int64 key, ties to the lower entry, ``-0.0`` = ``+0.0``), the winners sorted
    into entry order, ``-1`` where the selected score is +-inf. The reference every
    kernel route equals, and the route of rows `wide_parts` refuses. About ten
    launches plus ``topk``'s radix passes, per call. ``keep_pos_inf``: only a
    ``-inf`` winner is ``-1`` (the first pass of `topk_entries_wide`)."""
    from tnd.dsa_index import topk_low_index
    k = max(min(int(k), score.shape[-1]), 0)
    s = score if valid is None else score.masked_fill(~valid, float("-inf"))
    vals, idx = topk_low_index(s, k)
    idx, order = idx.sort(dim=-1)
    v = vals.gather(-1, order)
    inf = torch.isneginf(v) if keep_pos_inf else torch.isinf(v)
    neg = torch.full_like(idx, -1)
    sel = torch.where(inf, neg, idx + int(offset))
    return sel, (None if flat is None else torch.where(inf, neg, flat[idx].long()))


def topk_entries_wide(score: torch.Tensor, k: int, valid: torch.Tensor | None = None,
                      offset: int = 0, flat: torch.Tensor | None = None,
                      part: int = TOPK_FLAT_MAX_KC, narrow=None, n_vis: torch.Tensor | None = None):
    """`topk_entries` for rows wider than one program can hold: the narrow selection
    on each ``part``-entry slice of the row, then on the slices' winners.

    EXACT. Order the entries by (score descending, entry ascending), the rule every
    route shares. An entry in the row's top ``k`` has fewer than ``k`` entries ahead
    of it in the whole row, so fewer than ``k`` in its own slice: it is in its slice's
    top ``k``. The winners are laid out slice after slice, each slice's in entry
    order, so a winner's position grows with its entry number and the second pass
    breaks a tie the same way. The first pass keeps a ``+inf`` winner's number
    (``keep_pos_inf``), so the second pass sees the ``+inf`` and spends a slot on it
    as the chain does; a ``-inf`` winner is ``-1`` there and scores ``-inf`` in the
    second pass.

    WHY. Before 2026-11-21 these rows took `_topk_entries_chain`: ``topk`` on an int64
    key, a sort and about ten elementwise launches per call. A 16,384-row chunk at
    131,072 tokens of context scores 36,864 entries per row in 10 tiles per CSA
    layer; on 1x B200 the chain's ``topk`` alone was 328 ms of the chunk's 1,040 ms
    of GPU time (`benchmarks/bench_v4_deep_census.py`, 21 CSA layers), where the
    32,768-token chunk's narrow kernel took 41 ms. Decode had moved its wide rows off
    the chain on 2026-11-10 (`topk_flat_wide`); the prompt selection had not.

    On CUDA (``narrow`` None) the two passes are two launches of
    `_topk_entries_kernel` (`_topk_entries_wide_kernel`). ``narrow``: a selection for
    one slice, ``(score, k, valid, offset, keep_pos_inf) -> (sel, None)``, run here in
    torch glue; tests pass `_topk_entries_chain` to check the cut and the merge on a
    CPU. Static shapes, no host read."""
    B, Kc = score.shape
    k = max(min(int(k), Kc), 0)
    if B == 0 or k == 0:
        sel = torch.empty((B, k), device=score.device, dtype=torch.int64)
        return sel, (None if flat is None else torch.empty_like(sel))
    if narrow is None:
        s = score if score.dtype in (torch.float32, torch.bfloat16) else score.float()
        return _topk_entries_wide_kernel(s, k, valid, offset, flat, part, n_vis)
    s = score.float()
    valid = _with_n_vis(valid, n_vis, s)
    cand = []
    for lo in range(0, Kc, part):
        hi = min(Kc, lo + part)
        sl, _ = narrow(s[:, lo:hi], k, None if valid is None else valid[:, lo:hi], lo, True)
        cand.append(sl)
    cand = torch.cat(cand, dim=1)                         # [B, <= n * k] entry numbers, -1 = -inf
    cs = s.gather(1, cand.clamp(min=0)).masked_fill(cand < 0, float("-inf"))
    pos, _ = narrow(cs, k, None, 0, False)                # positions in cand, -1 = +-inf
    ids = cand.gather(1, pos.clamp(min=0)).masked_fill(pos < 0, -1)
    sel = torch.where(ids < 0, ids, ids + int(offset))
    ent = None if flat is None else torch.where(ids < 0, ids, flat[ids.clamp(min=0)].long())
    return sel, ent


def _with_n_vis(valid, n_vis, score):
    """``valid`` with entries at or past each row's ``n_vis`` turned off (the torch
    routes' form of the kernel's ``HAS_NV``)."""
    if n_vis is None:
        return valid
    vis = torch.arange(score.shape[-1], device=score.device)[None, :] < n_vis.reshape(-1, 1)
    return vis if valid is None else (valid & vis)


def _topk_entries_wide_kernel(s: torch.Tensor, k: int, valid, offset: int, flat, part: int,
                              n_vis: torch.Tensor | None = None):
    """`topk_entries_wide`'s two passes as launches of `_topk_entries_kernel`: the
    first over a ``(row, part)`` grid into an int64 candidate table ``[B, parts * k]``
    (a partial last part as a second launch at its own width), the second reading
    the scores through it. ``s`` fp32 ``[B, Kc]``; ``part`` a power
    of two, at most `TOPK_FLAT_MAX_KC`."""
    B, Kc = s.shape
    n = wide_parts(Kc, k, part)
    if n is None or part & (part - 1) or part > TOPK_FLAT_MAX_KC:
        raise ValueError(f"no two-pass selection for {Kc} entries, k={k}, part={part}")
    s = s if s.stride(-1) == 1 else s.contiguous()
    v = s if valid is None else (valid.view(torch.uint8) if valid.dtype == torch.bool else valid)
    cand = torch.empty((B, n * k), device=s.device, dtype=torch.int64)
    # the full parts in one launch; a partial last part in its own, at its own width:
    # at part width it would cost a whole part's lanes (65,536 tokens of context:
    # 20,480 entries, +60 % first-pass work, 497 -> 521 ms per 16,384-row chunk, B200)
    tail = Kc - (n - 1) * part
    launches = [(0, n, part)] if tail == part else (
        [(0, n - 1, part)] if n > 1 else []) + [(n - 1, 1, max(triton.next_power_of_2(tail),
                                                         triton.next_power_of_2(k), 32))]
    for p0, np_, blk in launches:
        _topk_entries_kernel[(B, np_)](
            s, v, cand, cand, cand, Kc, k, 0,
            s.stride(0), v.stride(0) if valid is not None else 0,
            v.stride(1) if valid is not None else 0, 0, cand.stride(0), cand.stride(0), s, 0, p0,
            s if n_vis is None else n_vis,
            HAS_VALID=valid is not None, HAS_FLAT=False, HAS_NV=n_vis is not None,
            KEEP_POS_INF=True, CAND=False,
            PART=part, BLOCK=blk, LOW=_low_bits(s), num_warps=_topk_flat_warps(blk, B))
    sel = torch.empty((B, k), device=s.device, dtype=torch.int64)
    ent = None if flat is None else torch.empty_like(sel)
    C = n * k
    BLOCK = max(triton.next_power_of_2(C), 32)
    _topk_entries_kernel[(B, 1)](
        s, s, sel if flat is None else flat, sel, sel if ent is None else ent, C, k, int(offset),
        s.stride(0), 0, 0, 0 if flat is None else flat.stride(0), sel.stride(0), sel.stride(0),
        cand, cand.stride(0), 0, s,
        HAS_VALID=False, HAS_FLAT=flat is not None, HAS_NV=False, KEEP_POS_INF=False, CAND=True,
        PART=BLOCK, BLOCK=BLOCK, LOW=_low_bits(s), num_warps=_topk_flat_warps(BLOCK, B))
    return sel, ent


def wide_topk_available() -> bool:
    """Whether `topk_flat_wide` can run here: the decode cluster op takes the lane
    (`decode_topk_route`, probed once), or FlashInfer's radix ``top_k`` with an index
    tie-break (0.6.13 and later) loads and runs. The import alone is not enough for
    FlashInfer: 0.6.13's prebuilt cu128 ``topk.so`` (flashinfer-jit-cache, as TND's
    package installs it) links ``libcudart.so.12``, which a CUDA 13 box lacks, so its
    first call raises. One call decides, once per process. A CUDA-graph capture cannot
    make that call, so it keeps the chain without deciding; the runner decides before
    it captures. (perf/v41-select-fused 6d4e484b.)"""
    global _WIDE_TOPK
    if _WIDE_TOPK is None:
        if not _HAS_TRITON or not torch.cuda.is_available():
            _WIDE_TOPK = False
        elif torch.cuda.is_current_stream_capturing():
            return False
        elif _decode_topk_ready(torch.device("cuda", torch.cuda.current_device())):
            _WIDE_TOPK = True
        else:
            try:
                _probe_wide_topk()
                _WIDE_TOPK = True
            except Exception as e:  # noqa: BLE001 -- any failure keeps the chain
                logger.warning("FlashInfer top_k cannot run here (%s); rows wider than %d "
                               "entries keep the selection chain", str(e)[:300], TOPK_FLAT_MAX_KC)
                _WIDE_TOPK = False
    return _WIDE_TOPK


def _probe_wide_topk() -> None:
    """`topk_flat_wide`'s FlashInfer call once, on one zero row one entry wider than
    `TOPK_FLAT_MAX_KC`; raises what that call raises."""
    from flashinfer import top_k
    from flashinfer.topk import TopKTieBreak
    s = torch.zeros(1, TOPK_FLAT_MAX_KC + 1, device="cuda", dtype=torch.bfloat16)
    top_k(s, 512, sorted=False, deterministic=True, tie_break=TopKTieBreak.SMALL)
    torch.cuda.synchronize()


_WIDE_TOPK: bool | None = None

# ---- the decode cluster top-k (csrc/models/v4_decode_topk.cu) ---------------------------------
# row G3: one launch per layer in place of FlashInfer's radix top_k
# the ``.long()`` copy and `_order_flat_kernel`.

DECODE_TOPK_ENV = "TND_V4_DECODE_TOPK"
DECODE_TOPK_CLUSTER_ENV = "TND_V4_DECODE_TOPK_CLUSTER"
DECODE_TOPK_MAX_K = 2048
_DECODE_TOPK_OP: list = []
_DECODE_TOPK_READY: dict = {}      # device index -> {cluster size: clusters it runs at once}


def decode_topk_op():
    """``torch.ops.tnd_paged.v4_decode_topk``, or None without a build that registers it."""
    if not _DECODE_TOPK_OP:
        op = None
        try:
            import tnd.sampler  # noqa: F401 -- loads libtnd_paged_cuda.so, the torch.ops library
            op = torch.ops.tnd_paged.v4_decode_topk
        except Exception:   # noqa: BLE001 -- no library, or a library without the op
            op = None
        _DECODE_TOPK_OP.append(op)
    return _DECODE_TOPK_OP[0]


def decode_topk_mode(env=None) -> str:
    """``TND_V4_DECODE_TOPK``: ``cluster`` (default) runs the wide decode lanes' top-k on
    the cluster op where it can; ``flashinfer`` keeps FlashInfer's radix top-k +
    `_order_flat_kernel`. Anything else raises, so a typo cannot serve the other arm."""
    env = os.environ if env is None else env
    v = (env.get(DECODE_TOPK_ENV) or "cluster").strip()
    if v not in ("cluster", "flashinfer"):
        raise ValueError(f"{DECODE_TOPK_ENV}={v!r}; expected cluster or flashinfer")
    return v


def decode_topk_route(dtype, k: int, Kc: int, capability, op_present: bool, max_cluster: int,
                      env=None) -> str:
    """``"cluster"`` when the cluster op takes a ``[B, Kc]`` score of ``dtype`` with ``k``
    picks on a GPU of ``capability`` (None: no CUDA device), else ``"flashinfer"``. The
    op needs a build that registers it, sm_90+ (thread-block clusters) with a cluster
    the device holds (``max_cluster`` >= 1), fp32 or bf16 scores, ``1 <= k <= 2,048``,
    ``k <= Kc < 2^24``, and the switch on (`decode_topk_mode`)."""
    ok = (op_present and capability is not None and capability[0] >= 9 and max_cluster >= 1
          and dtype in (torch.float32, torch.bfloat16) and 1 <= k <= DECODE_TOPK_MAX_K
          and k <= Kc < (1 << 24))
    return "cluster" if ok and decode_topk_mode(env) == "cluster" else "flashinfer"


#: Entries of the lane per CTA the cluster size aims at. 1x B200, 2026-11-22, CUDA graph of 20
#: calls, us a call (fp32; bf16 within 0.5 us), C = 1 / 2 / 4 / 8 / 16:
#:   4 x 51,200 of 65,536    17.5  14.8  13.1  13.5  15.8   (FlashInfer chain 14.8)
#:   4 x 120,000 of 131,072  28.5  20.7  16.3  15.6  18.0   (17.4)
#:   16 x 51,200 of 65,536   17.8  15.0  13.2  22.3  39.0   (21.4): 16 clusters of 8 are 2 waves
#:.
DECODE_TOPK_ENTRIES_PER_CTA = 12288


def decode_topk_cluster(B: int, Kc: int, clusters: dict, env=None) -> int:
    """CTAs per row of the cluster op for ``B`` rows of a ``Kc``-entry lane.
    ``clusters``: cluster size -> how many such clusters the device runs at once
    (`tnd_paged::v4_decode_topk_clusters`; a size it cannot hold maps to 0).
    ``TND_V4_DECODE_TOPK_CLUSTER`` when set (a power of two, lowered to the largest size the
    device holds); else the power of two nearest below ``Kc / 12,288`` (at most 8, at
    least 1), halved while the ``B`` rows outnumber the clusters of that size the device
    runs at once: a second wave of clusters costs more than the split saves."""
    env = os.environ if env is None else env
    held = [c for c in (16, 8, 4, 2) if clusters.get(c, 0) > 0] + [1]
    v = (env.get(DECODE_TOPK_CLUSTER_ENV) or "").strip()
    if v:
        c = int(v)
        if c < 1 or c & (c - 1):
            raise ValueError(f"{DECODE_TOPK_CLUSTER_ENV}={v!r}; expected a power of two >= 1")
        return next(h for h in held if h <= c)
    c = 1
    while c * 2 <= 8 and c * 2 * DECODE_TOPK_ENTRIES_PER_CTA <= Kc:
        c *= 2
    while c > 1 and (clusters.get(c, 0) < B):
        c //= 2
    return c


def _decode_topk_ready(device) -> bool:
    """Whether the cluster op runs on ``device``: present, sm_90+, and one call on a tiny
    row returns; records how many clusters of each size the device runs at once
    (decided once per device; never inside a capture)."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _DECODE_TOPK_READY:
        if torch.cuda.is_current_stream_capturing():
            return False
        op = decode_topk_op()
        held: dict = {}
        if op is not None and torch.cuda.get_device_capability(idx)[0] >= 9:
            try:
                like = torch.empty(1, device=torch.device("cuda", idx))
                held = {c: int(torch.ops.tnd_paged.v4_decode_topk_clusters(like, c))
                        for c in (1, 2, 4, 8, 16)}
                if torch.cuda.get_device_capability(idx)[0] == 12:
                    # consumer Blackwell: one CTA a row is fastest. RTX 5080, 4 x 51,200 fp32,
                    # graph of 20: C = 1 / 2 / 4 / 8 12.3 / 13.6 / 18.4 / 28.5 us a call
                    held = {1: held.get(1, 0)}
                s = torch.zeros(1, 2, device=like.device)
                out = torch.empty(1, 1, dtype=torch.int32, device=like.device)
                bt = torch.zeros(1, 1, dtype=torch.int32, device=like.device)
                op(s, None, bt, 4, 128, 32, out, 1, False)
                torch.cuda.synchronize(like.device)
            except Exception as e:  # noqa: BLE001 -- the FlashInfer chain stays
                logger.warning("V4 decode cluster top-k cannot run here (%s); wide lanes keep "
                               "FlashInfer's top_k", str(e)[:300])
                held = {}
        _DECODE_TOPK_READY[idx] = held
    return _DECODE_TOPK_READY[idx].get(1, 0) >= 1


def topk_flat_cluster(score: torch.Tensor, k: int, block_table: torch.Tensor, ratio: int,
                      block_size: int, entries_per_block: int,
                      n_vis: torch.Tensor | None = None) -> torch.Tensor:
    """`topk_flat_wide`'s contract in ONE launch (``tnd_paged::v4_decode_topk``): ``score``
    ``[B, Kc]`` fp32 or bf16 (unit column stride, any row stride; columns ``>= n_vis[b]``
    are never read, so no masking pass is needed; None: every column is visible) ->
    int32 ``[B, min(k, Kc)]`` flat ids into the attention arena of each row's top ``k``,
    in entry order, ``-1`` where the pick's score is infinite. Ties go to the lower
    entry, ``-0.0`` equals ``+0.0``. One thread-block cluster per row
    (`decode_topk_cluster`), launched with PDL when `tnd.kernels.pdl.pdl_on`. Static
    shapes, no host read after the first call on a device: capturable."""
    B, Kc = score.shape
    k = min(int(k), Kc)
    out = torch.empty((B, k), device=score.device, dtype=torch.int32)
    if B == 0 or k == 0:
        return out
    if score.stride(-1) != 1:
        score = score.contiguous()
    bt = block_table if block_table.stride(-1) == 1 else block_table.contiguous()
    nv = None if n_vis is None else n_vis.reshape(-1)
    idx = score.device.index if score.device.index is not None else torch.cuda.current_device()
    C = decode_topk_cluster(B, Kc, _DECODE_TOPK_READY.get(idx) or {})
    decode_topk_op()(score, nv, bt, int(ratio), int(block_size), int(entries_per_block), out, C,
                     _pdl.pdl_on(score.device))
    return out


def _wide_route(score: torch.Tensor, k: int) -> str:
    """`decode_topk_route` for this score on its device."""
    dev = score.device
    if dev.type != "cuda" or not _decode_topk_ready(dev):
        return "flashinfer"
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    return decode_topk_route(score.dtype, min(int(k), score.shape[1]), score.shape[1],
                             torch.cuda.get_device_capability(idx), True,
                             max((c for c, n in _DECODE_TOPK_READY[idx].items() if n > 0), default=0))


def topk_flat_wide(score: torch.Tensor, k: int, block_table: torch.Tensor, ratio: int,
                   block_size: int, entries_per_block: int,
                   n_vis: torch.Tensor | None = None) -> torch.Tensor:
    """`topk_flat_from_keys` for rows wider than `TOPK_FLAT_MAX_KC`, from the bf16 or
    fp32 score instead of the key: ``score`` ``[B, Kc]`` from `index_score_gathered(...,
    valid=, round_bf16=True, as_key=False)` (``-inf`` where masked, ``-0.0`` folded)
    -> int32 ``[B, k]`` flat ids, in entry order, ``-1`` where the pick's score is
    infinite. The same ids in the same places as `topk_flat_from_keys`.

    Where the decode cluster op takes the score (`decode_topk_route`, the default on
    sm_90+), it runs in one launch, `topk_flat_cluster`, and reads only the first
    ``n_vis[b]`` columns (None: the masked row). Otherwise FlashInfer's radix ``top_k``
    (multi-CTA per row, so one wide row does not wait on one SM) with
    ``TopKTieBreak.SMALL``: equal scores at the k-th place go to the lower entry, the
    key's tie rule. Its ordered form of a bf16 score is the score's bits, so ``-0.0``
    would rank below ``+0.0``; the score kernel folds it first. Then
    `_order_flat_kernel` puts the picks in entry order and addresses them; that route
    needs the score masked past ``n_vis`` (``n_vis`` is not read). B200, 32,768 entries,
    CUDA graph: ``top_k`` 25-29 us at 1-32 rows, against 207 us for the int64-key
    fallback (perf/v41-select-fused 6d4e484b)."""
    if not _HAS_TRITON or not score.is_cuda:
        raise RuntimeError("topk_flat_wide needs Triton and a CUDA tensor")
    if _wide_route(score, k) == "cluster":
        return topk_flat_cluster(score, k, block_table, ratio, block_size, entries_per_block, n_vis)
    from flashinfer import top_k
    from flashinfer.topk import TopKTieBreak
    B, Kc = score.shape
    k = min(int(k), Kc)
    out = torch.empty((B, k), device=score.device, dtype=torch.int32)
    if B == 0 or k == 0:
        return out
    vals, idx = top_k(score, k, sorted=False, deterministic=True, tie_break=TopKTieBreak.SMALL)
    bt = block_table if block_table.stride(-1) == 1 else block_table.contiguous()
    _order_flat_kernel[(B,)](
        idx, vals, bt, out, k, bt.shape[1], idx.stride(0), vals.stride(0), bt.stride(0), out.stride(0),
        RATIO=int(ratio), BLOCK_SIZE=int(block_size), EPB=int(entries_per_block),
        BLOCK=triton.next_power_of_2(k), **_pdl.kw(score.device))
    return out


if _HAS_TRITON:

    @triton.jit
    def _select_faults_kernel(valid_ptr, blk_ptr, keyed_ptr, over_ptr, out_ptr, N, Kc, B,
                              stride_vb, stride_bb, HAS_OVER: tl.constexpr, BLOCK: tl.constexpr,
                              BLOCK_B: tl.constexpr, PDL: tl.constexpr = False):
        """``out[0] += sum(valid & ~keyed[blocks])`` over a ``[B, Kc]`` plan, ``out[1] +=
        sum(over)`` (program 0): `count_select_faults`."""
        if PDL:            # before any load or store (`tnd.kernels.pdl`)
            gdc_wait()
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < N
        b = offs // Kc
        j = offs % Kc
        v = tl.load(valid_ptr + b * stride_vb + j, mask=m, other=0) != 0
        blk = tl.load(blk_ptr + b * stride_bb + j, mask=m & v, other=0)
        kd = tl.load(keyed_ptr + blk, mask=m & v, other=1) != 0
        miss = tl.sum((m & v & (kd == 0)).to(tl.int64), axis=0)
        tl.atomic_add(out_ptr, miss)
        if HAS_OVER:
            if pid == 0:
                ob = tl.arange(0, BLOCK_B)
                ov = tl.load(over_ptr + ob, mask=ob < B, other=0) != 0
                tl.atomic_add(out_ptr + 1, tl.sum(ov.to(tl.int64), axis=0))


def count_select_faults(valid: torch.Tensor, blocks: torch.Tensor, keyed: torch.Tensor,
                        overflow: torch.Tensor | None, faults: torch.Tensor) -> None:
    """Add, on the device, the plan's unkeyed scored entries to ``faults[0]`` (``valid``
    ``[B, Kc]`` bool, ``blocks`` ``[B, Kc]`` the entries' logical blocks, ``keyed``
    ``[num_blocks]`` bool) and the rows past the static width to ``faults[1]``
    (``overflow`` ``[B]`` bool or None): `V4PagedCompressor.note_select_faults` in one
    launch with atomic adds. The torch form (``(valid & ~keyed[blocks]).sum()``) is a
    multi-block reduce at 4 x 65,536 entries; its semaphore memset becomes a memset node
    in the selecting decode graph, and that graph's launch took 0.36 ms of host time
    against 0.016 ms for the 1-row graph, which has no such node (1x B200, 2026-11-21,
    census ``--launch-probe``; row H1)."""
    B, Kc = valid.shape
    N = B * Kc
    if N == 0:
        return
    valid = valid if valid.stride(-1) == 1 else valid.contiguous()
    blocks = blocks if blocks.stride(-1) == 1 else blocks.contiguous()
    BLOCK = 4096
    over = overflow.reshape(-1) if overflow is not None else valid
    _select_faults_kernel[(triton.cdiv(N, BLOCK),)](
        valid, blocks, keyed, over, faults, N, Kc, B, valid.stride(0), blocks.stride(0),
        HAS_OVER=overflow is not None, BLOCK=BLOCK, BLOCK_B=max(triton.next_power_of_2(B), 16),
        num_warps=8, **_pdl.kw(valid.device))


def select_flat_from_keys(top: torch.Tensor, block_table: torch.Tensor, ratio: int,
                          block_size: int, entries_per_block: int) -> torch.Tensor:
    """``top`` ``[B, k]`` int64 top-k keys (`index_score_gathered(..., valid=)` then
    ``topk``) -> int32 ``[B, k]`` flat ids into the attention arena, ``-1`` = none.
    One launch; the torch twin is `tnd.dsa_index.select_flat_ref`."""
    if not _HAS_TRITON or not top.is_cuda:
        raise RuntimeError("select_flat_from_keys needs Triton and a CUDA tensor")
    B, k = top.shape
    out = torch.empty((B, k), device=top.device, dtype=torch.int32)
    if B == 0 or k == 0:
        return out
    top = top if top.stride(-1) == 1 else top.contiguous()
    bt = block_table if block_table.stride(-1) == 1 else block_table.contiguous()
    _select_flat_kernel[(B,)](
        top, bt, out, k, bt.shape[1], top.stride(0), bt.stride(0), out.stride(0),
        RATIO=int(ratio), BLOCK_SIZE=int(block_size), EPB=int(entries_per_block),
        BLOCK=triton.next_power_of_2(k))
    return out


if _HAS_TRITON:

    @triton.jit
    def _mx4_gather_kernel(p_ptr, ids_ptr, out_ptr, N, stride_p,
                           EPB: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr,
                           OPAQUE: tl.constexpr = True):
        """Rows ``ids`` (flat ids into one layer's MXFP4 pages) as bf16 ``[N, D]``."""
        r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        ok = r < N
        ids = tl.load(ids_ptr + r, mask=ok, other=0).to(tl.int64)
        ok_id = ok & (ids >= 0)                    # a negative id reads nothing: row 0.0
        v = _mx4_tile(p_ptr, tl.where(ok_id, ids, 0), ok_id, stride_p, EPB, D, BLOCK, OPAQUE)
        tl.store(out_ptr + r.to(tl.int64)[:, None] * D + tl.arange(0, D)[None, :], v,
                 mask=ok[:, None])


def mx4_gather(pages: torch.Tensor, ids: torch.Tensor, entries_per_block: int,
               width: int) -> torch.Tensor:
    """bf16 ``[N, width]`` values of the MXFP4 entries ``ids`` (flat ids, any shape,
    flattened) of one layer's pages, in ONE launch with no temporaries: the bits
    `tnd.kv_storage.mx4_unpack_rows` gives (`_mx4_tile`). What a reader that needs a
    dense key table (the prompt paths' shared keys) takes instead of the torch unpack
    (45 kernels and ~14 bytes of fp32/int32 temporaries per value;
    )."""
    if not _HAS_TRITON or not pages.is_cuda:
        raise RuntimeError("mx4_gather needs Triton and a CUDA tensor")
    flat = ids.reshape(-1)
    flat = flat if flat.is_contiguous() else flat.contiguous()
    N = flat.numel()
    out = torch.empty((N, int(width)), device=pages.device, dtype=torch.bfloat16)
    if N:
        BLOCK = 32
        _mx4_gather_kernel[(triton.cdiv(N, BLOCK),)](
            pages, flat, out, N, pages.stride(0), EPB=int(entries_per_block), D=int(width),
            BLOCK=BLOCK, OPAQUE=OPAQUE, num_warps=4)
    return out


class Mx4Pages:
    """One layer of an MXFP4 key lane as `index_score_gathered` reads it in place:
    ``pages`` ``[num_blocks, P * (width/2 + width/32)]`` uint8 (DeepGEMM's fused page,
    `tnd.kernels.v4_index_dg`), flat id ``i`` = entry ``i % P`` of block ``i // P``.
    `V4PagedCompressor.entries_flat` of an MXFP4 lane carries the same three
    attributes; this class is the model-free form (the route-table timing)."""

    def __init__(self, pages: torch.Tensor, entries_per_block: int, width: int):
        self.mx4_pages = pages
        self.entries_per_block = int(entries_per_block)
        self.shape = (pages.shape[0] * self.entries_per_block, int(width))
        self.dtype = torch.uint8
        self.is_cuda = pages.is_cuda

    def __getitem__(self, ids):
        """The torch twin: unpack the entries ``ids`` names (CPU references)."""
        from tnd.kv_storage import mx4_unpack_rows
        ids = torch.as_tensor(ids).long()
        P, W = self.entries_per_block, self.shape[1]
        cb, sb = W // 2, W // 32
        b, e = (ids // P).reshape(-1), (ids % P).reshape(-1)
        page = self.mx4_pages
        codes = page[b.unsqueeze(1), (e * cb).unsqueeze(1) + torch.arange(cb, device=ids.device)]
        sc = page[b.unsqueeze(1), (P * cb + e * sb).unsqueeze(1) + torch.arange(sb, device=ids.device)]
        return mx4_unpack_rows(codes, sc, torch.bfloat16).reshape(*ids.shape, W)


def index_score_gathered(q: torch.Tensor, entries_flat: torch.Tensor, ids: torch.Tensor,
                         head_weights: torch.Tensor, block_k: int | None = None,
                         valid: torch.Tensor | None = None, round_bf16: bool = False,
                         as_key: bool = True) -> torch.Tensor:
    """``score[B, Kc] = sum_h relu(q[B, h] . E[ids[B, Kc]]) * hw[B, h]``, -inf on padding.
    ``round_bf16``: DeepSeek-V4.1's bf16 rounding points, bf16 result; with ``valid``,
    the key of that bf16 score, or with ``as_key=False`` the masked bf16 score with
    ``-0.0`` folded (`topk_flat_wide`'s input).

    The DECODE form of `index_score_fused`: every row has its own entry list
    (a flat id per planned entry, ``-1`` = padding), gathered inside the
    kernel from the arena table. q: ``[B, H, D]`` bf16; entries_flat:
    ``[N, D]`` bf16 (the arena, `V4PagedCompressor.entries_flat`); ids:
    ``[B, Kc]`` int64; head_weights ``[B, H]``. Returns fp32 ``[B, Kc]``.
    Static shapes, no host read: capturable.

    ``valid`` ``[B, Kc]`` bool (the plan's ``ent_valid``) switches on the KEY
    epilogue: the mask is applied inside, and the result is the int64
    `tnd.dsa_index.low_index_key` of each masked score, not the score. With
    ``round_bf16`` the key is of the bf16-rounded score (V4.1's selection, D2c).
    """
    if not _HAS_TRITON or not q.is_cuda:
        raise RuntimeError("index_score_gathered needs Triton and a CUDA tensor")
    B, H, D = q.shape
    Kc = ids.shape[1]
    if D & (D - 1) or D < 16:
        raise ValueError(f"D must be a power of two >= 16, got {D}")
    HP = max(16, 1 << (H - 1).bit_length())
    q = q if q.stride(-1) == 1 else q.contiguous()
    # An MXFP4 key lane read in place (`mx4_pages`)
    # the tile decodes the pages; no bf16 copy of the keys exists.
    pages = getattr(entries_flat, "mx4_pages", None)
    epb = 1
    if pages is not None:
        if D % 32 or entries_flat.shape[-1] != D:
            raise ValueError(f"MXFP4 keys of width {entries_flat.shape[-1]} for a {D}-wide query")
        e, epb = pages, int(entries_flat.entries_per_block)
        if e.stride(-1) != 1:
            raise ValueError("MXFP4 pages must be contiguous within a page")
    else:
        e = entries_flat if entries_flat.stride(-1) == 1 else entries_flat.contiguous()
        if e.dtype != q.dtype:
            e = e.to(q.dtype)
    ids = ids if ids.stride(-1) == 1 else ids.contiguous()
    hw = head_weights.to(torch.float32)
    hw = hw if hw.stride(-1) == 1 else hw.contiguous()
    mask = valid is not None
    key = mask and as_key
    # ROUND + KEY ( D2c): the key is built from the
    # bf16-rounded score held in fp32 (exact), so the top-k orders DeepSeek-V4.1's
    # bf16 scores and breaks ties by the lower entry.
    out = torch.empty((B, Kc), device=q.device,
                      dtype=torch.int64 if key else torch.bfloat16 if round_bf16 else torch.float32)
    if B == 0 or Kc == 0:
        return out
    v = ids
    if mask:
        v = valid.view(torch.uint8) if valid.dtype == torch.bool else valid
        v = v if v.stride(-1) == 1 else v.contiguous()
    # THE TILE. V4 (fp32 scores): 64 entries a program on 2 warps. B300, 64 heads x 128,
    # 4,096-entry lane, CUDA graph, us per call, 128 x 4 warps (the old tile) -> 64 x 2:
    # 128 rows 57.3 -> 30.9, 64 rows 30.7 -> 17.3, 16 rows 11.1 -> 7.0
    # (scratchpad bench_score2.py, 2026-11-04). The head sum runs in another order on 2
    # warps, so scores move in the last fp32 bit. ponytail: V4.1 (`round_bf16`) keeps
    # 128 x 4 until its own accuracy gate runs at 64 x 2.
    if block_k is None:
        block_k, warps = (128, 4) if round_bf16 else (64, 2)
    else:
        warps = 4
    grid = (B, triton.cdiv(Kc, block_k))
    _index_score_gather_kernel[grid](
        q, e, ids, hw, out, v, Kc,
        q.stride(0), q.stride(1), e.stride(0), ids.stride(0), hw.stride(0), out.stride(0),
        v.stride(0), H=H, HP=HP, D=D, BLOCK_K=block_k, KEY=key, ROUND=round_bf16, MASK=mask,
        MX4=pages is not None, EPB=epb, OPAQUE=OPAQUE, num_warps=warps)
    return out


def index_score_fused(q: torch.Tensor, keys: torch.Tensor,
                      head_weights: torch.Tensor,
                      block_b: int = 64, block_k: int = 64, round_bf16: bool = False) -> torch.Tensor:
    """``score[B, Kc] = sum_h relu(q[B, h] . keys) * hw[B, h]`` in one kernel.

    q: ``[B, H, D]`` bf16 (any strides on B/H, contiguous on D);
    keys: ``[Kc, D]`` bf16, contiguous on D; head_weights: ``[B, H]``.
    Returns fp32 ``[B, Kc]``, or bf16 with DeepSeek-V4.1's rounding points under
    ``round_bf16``. ``D`` must be a power of two >= 16.
    """
    if not _HAS_TRITON or not q.is_cuda:
        raise RuntimeError("index_score_fused needs Triton and a CUDA tensor")
    B, H, D = q.shape
    Kc = keys.shape[0]
    if D & (D - 1) or D < 16:
        raise ValueError(f"D must be a power of two >= 16, got {D}")
    q = q if q.stride(-1) == 1 else q.contiguous()
    keys = keys if keys.stride(-1) == 1 else keys.contiguous()
    hw = head_weights.to(torch.float32)
    hw = hw if hw.stride(-1) == 1 else hw.contiguous()
    out = torch.empty((B, Kc), device=q.device, dtype=torch.bfloat16 if round_bf16 else torch.float32)
    if B == 0 or Kc == 0:
        return out
    grid = (triton.cdiv(B, block_b), triton.cdiv(Kc, block_k))
    _index_score_kernel[grid](
        q, keys, hw, out, out, B, Kc,                    # valid_ptr unused (KEY=False)
        q.stride(0), q.stride(1), keys.stride(0), hw.stride(0), out.stride(0), 0, 0,
        H=H, D=D, BLOCK_B=block_b, BLOCK_K=block_k, KEY=False, ROUND=round_bf16)
    return out


@functools.lru_cache(maxsize=None)
def _sm_count(index: int) -> int:
    return torch.cuda.get_device_properties(index).multi_processor_count


def index_score_prompt(q: torch.Tensor, keys: torch.Tensor, head_weights: torch.Tensor,
                       n_vis: torch.Tensor | None = None, ratio: int = 0, q_offset: int = 0,
                       lengths: torch.Tensor | None = None) -> torch.Tensor:
    """The indexer score of a PROMPT step, every road's (`_index_score_prompt_kernel`):
    ``score[t, n] = sum_h relu(q[t, h] . k[n]) * hw[t, h]``, fp32 ``[rows, Kc]``,
    ``-inf`` where row ``t`` may not see entry ``n`` -- what `topk_entries` reads.

    keys ``[b, Kc, D]``, each sequence its own (road A, `index_select_prefill`),
    with q ``[b, s, H, D]``; or ``[Kc, D]``, one table every row scores (roads B
    and C, `tnd.dsa_index.select_blocks_shared_keys`), with q ``[rows, ..., H, D]``.
    bf16, heads contiguous in a row. head_weights: ``rows x H`` values, any shape.
    q may instead be the packed MXFP4 queries ``[..., H, MX4_ROW]`` uint8 that
    `index_query_prefill(mx4=True)` writes (sm_100+ only): the score then runs on
    the FP4 tensor cores (`tnd.kernels.v4_index_score_tc`).
    What a row sees, one of:
      * ``n_vis`` ``[rows]`` int: the count of leading entries it sees;
      * ``ratio > 0``: the prompt's causal rule, `tnd.dsa_index.causal_block_mask`
        -- entry ``e`` is visible to query ``s`` when ``e < (s + 1 + q_offset) //
        ratio`` and ``e < lengths[b] // ratio``, and a query at position
        ``s + q_offset >= lengths[b]`` sees nothing;
      * neither: every entry.

    Replaces road A's kernel (one program per token x 64-entry tile: each key
    tile loaded once per token, and the entries in the token's future scored
    then thrown away) and roads B/C's `index_score_fused` (each key tile reloads
    all 64 heads of its query rows: 8.6 GB per call at 8,192 rows x 4,096
    entries). B300, 64 heads x 128, CUDA graph, us per call, old -> new
    (benchmarks/bench_v4_prompt_score.py, 2026-10-20):

      rows   entries   road A (fresh prompt)   roads B/C (chunk at the end of its context)
      8,192  2,048     1,966 -> 173            597 -> 177
      8,192  3,300                             922 -> 316
      8,192  4,096                             1,132 -> 420
      2,048  512       133 -> 23
      2,048  4,096                             204 -> 122
      64     4,096                             32 -> 9

    On sm_100+ the score runs in `tnd.kernels.v4_index_score_tc` instead (same
    tiling, the epilogue rebuilt: head weights in registers, 4 FMA chains, the
    next MMA issued mid-epilogue), bf16 or -- with packed MXFP4 queries -- FP4.
    B300, us per call (benchmarks/bench_v4_score_tc.py, 2026-11-04), Triton ->
    bf16 -> FP4 (FP4 includes packing the keys):

      rows   entries   road A                  roads B/C
      8,192  2,048     171.0 -> 132.4 -> 118.0
      8,192  3,300                             307.3 -> 228.6 -> 198.8
      8,192  4,096                             389.6 -> 288.7 -> 251.6
      2,048  512       22.3 -> 17.6 -> 19.9

    Numerics: bf16 x bf16 products are exact in fp32; the sums over ``D`` and
    over heads run in another order than the torch reference's, so scores
    agree to fp32 rounding. Static shapes, no host read: capturable."""
    if not _HAS_TRITON or not q.is_cuda:
        raise RuntimeError("index_score_prompt needs Triton and a CUDA tensor")
    from tnd.kernels import v4_index_score_tc as tc
    mx4 = q.dtype == torch.uint8
    D = keys.shape[-1] if mx4 else q.shape[-1]
    H = q.shape[-2]
    if mx4 and (q.shape[-1] != tc.MX4_ROW or H != tc._H or D != tc._D
                or not tc.tc_supported(q.device.index or 0)):
        raise ValueError(f"packed MXFP4 queries need {tc._H} heads of {tc.MX4_ROW}-byte rows, "
                         f"keys of {tc._D} and sm_100+")
    # 2 rows x H heads is the MMA's N: past 256 (H > 128) Triton 3.6 gave wrong
    # scores on the B300 (rel. error 0.5 at 8 rows x 64 heads)
    if D & (D - 1) or D < 16 or H & (H - 1) or H > 128:
        raise ValueError(f"D must be a power of two >= 16 and H a power of two <= 128, "
                         f"got {D}, {H}")
    QW = q.shape[-1]                                   # D, or MX4_ROW bytes
    if keys.dim() == 3:
        b, Kc = keys.shape[0], keys.shape[1]
        q2 = q.reshape(b, -1, H, QW)
        S = q2.shape[1]
        q2 = q2.reshape(b * S, H, QW)
    else:
        b, Kc = 1, keys.shape[0]
        q2 = q.reshape(-1, H, QW)
        S = q2.shape[0]
    T = b * S
    if not mx4 and q2.dtype != torch.bfloat16:
        q2 = q2.to(torch.bfloat16)
    if not q2.is_contiguous():
        q2 = q2.contiguous()
    k = keys if keys.dtype == torch.bfloat16 else keys.to(torch.bfloat16)
    if k.stride(-1) != 1:
        k = k.contiguous()
    w = head_weights.reshape(T, H)
    if w.dtype != torch.float32 or w.stride(-1) != 1:
        w = w.float().contiguous()
    out = torch.empty((T, Kc), device=q.device, dtype=torch.float32)
    if T == 0 or Kc == 0:
        return out
    vis, nv, lens = 0, out, out
    if n_vis is not None:
        vis, nv = 1, n_vis.reshape(-1)
        if nv.numel() != T:
            raise ValueError(f"{T} rows but {nv.numel()} visible counts")
        nv = nv if nv.stride(0) == 1 else nv.contiguous()
    elif ratio > 0:
        vis = 2
        if lengths is not None:
            lens = torch.as_tensor(lengths, device=q.device)
            if lens.dtype != torch.int32 or not lens.is_contiguous():
                lens = lens.to(torch.int32).contiguous()
    if mx4 or (tc.tc_supported(q.device.index or 0) and H == tc._H and D == tc._D):
        # sm_100+: the tcgen05 kernel (bf16, or FP4 with packed queries)
        k3 = k if k.is_contiguous() else k.contiguous()
        return tc.index_score_tc(q2, k3, w, out, b, S, Kc, vis, nv, lens,
                                 vis == 2 and lengths is not None, q_offset, ratio)
    # BT = 2 rows x 64 heads = N 128, BN = 128 keys, 4 warps, 2 stages: the
    # fastest of a 1-8 rows x 64-128 keys x 4-8 warps x 2-3 stages sweep at
    # every measured width (and warp-specialised loops were 2-3x slower); two
    # programs fit on an SM. Under 2 programs per SM of rows, the entries are
    # split too, so a short chunk still fills the GPU.
    BT, BN = 2, 128
    row_progs = triton.cdiv(S, BT)
    tiles = triton.cdiv(Kc, BN)
    split = max(1, min(tiles, triton.cdiv(2 * _sm_count(q.device.index or 0), b * row_progs)))
    per = triton.cdiv(tiles, split)
    _index_score_prompt_kernel[(row_progs, triton.cdiv(tiles, per), b)](
        q2, k, w, nv, lens, out, S, Kc, int(q_offset), max(int(ratio), 1), per,
        q2.stride(0), k.stride(0) if keys.dim() == 3 else 0, k.stride(-2), w.stride(0),
        out.stride(0), H=H, D=D, BT=BT, BN=BN, VIS=vis, HAVE_LEN=vis == 2 and lengths is not None,
        num_warps=4, num_stages=2)
    return out


def index_key_fused(q: torch.Tensor, keys: torch.Tensor, head_weights: torch.Tensor,
                    valid: torch.Tensor, block_b: int = 64, block_k: int = 64) -> torch.Tensor:
    """`index_score_fused`, but each cell holds the int64 top-k key, not the score.

    ``key[b, n]`` equals `tnd.dsa_index.select_key_ref` applied to
    ``index_score_fused(q, keys, head_weights)`` and ``valid``, bit for bit: the
    same accumulation, then the key built from its fp32 bits in the epilogue.
    ``valid``: ``[B, Kc]`` bool, any strides (a broadcast row is fine); an
    entry where it is False is keyed as ``-inf``. Returns int64 ``[B, Kc]``.
    Static shapes, no host read: capturable.
    """
    if not _HAS_TRITON or not q.is_cuda:
        raise RuntimeError("index_key_fused needs Triton and a CUDA tensor")
    B, H, D = q.shape
    Kc = keys.shape[0]
    if D & (D - 1) or D < 16:
        raise ValueError(f"D must be a power of two >= 16, got {D}")
    if valid.dtype != torch.bool or tuple(valid.shape) != (B, Kc):
        raise ValueError(f"valid must be bool [{B}, {Kc}], got {valid.dtype} "
                         f"{tuple(valid.shape)}")
    q = q if q.stride(-1) == 1 else q.contiguous()
    keys = keys if keys.stride(-1) == 1 else keys.contiguous()
    hw = head_weights.to(torch.float32)
    hw = hw if hw.stride(-1) == 1 else hw.contiguous()
    v8 = valid.view(torch.uint8)                         # same bytes; Triton loads u8
    out = torch.empty((B, Kc), device=q.device, dtype=torch.int64)
    if B == 0 or Kc == 0:
        return out
    grid = (triton.cdiv(B, block_b), triton.cdiv(Kc, block_k))
    _index_score_kernel[grid](
        q, keys, hw, out, v8, B, Kc,
        q.stride(0), q.stride(1), keys.stride(0), hw.stride(0), out.stride(0),
        v8.stride(0), v8.stride(1),
        H=H, D=D, BLOCK_B=block_b, BLOCK_K=block_k, KEY=True, ROUND=False)
    return out


def select_finish(top_keys: torch.Tensor, top_idx: torch.Tensor,
                  flat: torch.Tensor | None = None, sel: torch.Tensor | None = None,
                  ent: torch.Tensor | None = None, block: int = 1024):
    """``topk``'s output on `index_key_fused` keys -> ``(sel, ent)`` in one launch.

    ``sel`` = ``top_idx``, or ``-1`` where the key's score is infinite (the
    sentinel `tnd.dsa_index.select_blocks_decode` writes from ``isinf``).
    ``ent`` = ``flat[sel]``, or ``-1`` (the arena-row lookup the chunk road made
    with ``torch.where``); None when ``flat`` is None. ``sel`` and ``ent`` may be
    given as contiguous int64 outputs (a row slice of a larger table). Twin:
    `tnd.dsa_index.select_finish_ref`. Static shapes, no host read: capturable.
    """
    if not _HAS_TRITON or not top_keys.is_cuda:
        raise RuntimeError("select_finish needs Triton and a CUDA tensor")
    if top_keys.shape != top_idx.shape:
        raise ValueError(f"keys {tuple(top_keys.shape)} and indices "
                         f"{tuple(top_idx.shape)} differ")
    top_keys = top_keys.contiguous()
    top_idx = top_idx.contiguous()
    sel = torch.empty_like(top_idx) if sel is None else sel
    if flat is not None and ent is None:
        ent = torch.empty_like(top_idx)
    for name, t in (("sel", sel), ("ent", ent)):
        if t is not None and (t.shape != top_idx.shape or t.dtype != torch.int64
                              or not t.is_contiguous()):
            raise ValueError(f"{name} must be contiguous int64 {tuple(top_idx.shape)}")
    n = top_keys.numel()
    if n == 0:
        return sel, ent
    _select_finish_kernel[(triton.cdiv(n, block),)](
        top_keys, top_idx, sel if flat is None else flat, sel,
        sel if ent is None else ent, n, 0 if flat is None else flat.stride(0),
        HAS_FLAT=flat is not None, BLOCK=block)
    return sel, ent


# ---- in-place readers this module provides (tnd.kv_spec) ----

def _mx4_reader_reason(device) -> str:
    """Why the MXFP4 in-place readers (`_mx4_tile` in the gathered score, `mx4_gather`)
    do not run on ``device``; "" when they do."""
    if not _HAS_TRITON:
        return "Triton is not importable"
    if device is None or device.type != "cuda":
        return f"device {device} is not CUDA"
    return ""


def _register_readers() -> None:
    from tnd.kv_spec import MXFP4, register_lane_reader
    # the gathered score over MXFP4 pages (`index_score_gathered(mx4_pages=)`)
    register_lane_reader("index_score", MXFP4, _mx4_reader_reason)
    # the prompt paths' dense table: one-kernel gather (`mx4_gather`)
    register_lane_reader("index_gather", MXFP4, _mx4_reader_reason)


_register_readers()
