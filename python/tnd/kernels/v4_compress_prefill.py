"""The V4 compressor's PREFILL as one Triton launch per arena per layer.

What the torch path does for a paged prefill (`V4Compressor.prefill_parts` +
`V4PagedCompressor.write_entries_prefill_batched` + `seed_prefill_batched`,
called from `V4Attention.forward` and `V4Indexer.forward`): pool every complete
window of ``ratio`` tokens into an entry with a per-dim softmax over the window's
slots (two half-windows for the overlapping ratio-4 layers), round to bf16,
RMSNorm, RoPE the tail dims at the entry's first position, for the indexer's
arena Hadamard-rotate and fp4-round, store the entry at its block, and seed the
still-open window's fp32 accumulators from the tail tokens. That is 60-80 small
kernels per arena per layer -- the "compressor + indexer prefill" region was
146 of a 128-token prefill's ~200 ms fixed cost (ladder v93 census).

Here one program per (sequence, entry) does all of it, reusing the decode step's
device functions (`_pool_update`, `_rope_all_pairs`, `_hadamard`,
`_fp4_round_trip` from `v4_decode_fused`), so the two paths round at the same
places. The wkv / wgate projections stay GEMMs on the caller's side.

Semantics, per program (b, j), with L = lengths[b], n_full = L // ratio:
  * j < S // ratio: entry j of the PADDED batch is pooled (pooling is block-local,
    so it equals a serial prefill's entry) and written to the dense output; it is
    stored in the arena only when j < n_full (pad windows never reach the cache).
  * j == n_full: the open window's accumulators (m, l, acc) are seeded from
    tokens [n_full * ratio, L) into the block of token L-1 -- both rings for the
    overlapping ratio, exactly as `seed_prefill_batched`. A per-request HCA ring
    (`V4PagedCompressor.ring_of`) gets them at the bank bound to that block.
  * overlapping ratio, j * ratio a block end strictly inside the prompt
    (0 < j * ratio < L): entry j's ring in the block of token j * ratio - 1 gets
    window j-1's first half ALONE -- `seed_prefill`'s per-block seed (PR #766),
    the open accumulator a prefix-cache suffix starting at that block end
    carries. It is the program's state after its first `_pool_range`, so the
    store costs no extra pooling.

A second entry point, `compressor_feed`, is the same work for SEGMENTS that start
anywhere -- chunk 2+ of a chunked prefill, a prefix-cache suffix, a decode row --
seeded from the fp32 ring the earlier tokens left. It replaces the torch chain
`V4PagedCompressor.feed_chunk` + `finish_entry` + `write_entries_at` behind
``TND_V4_FEED_FUSED=1``. Its torch twin
`compressor_feed_torch`, runs on the CPU and is what the tests pin to the serial
reference `V4PagedCompressor._feed_chunk_serial`.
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

_NEG_INF = float("-inf")

# The dtype of `compressor_feed`'s segment starts and lengths on every road: the eager
# chunk (`feed_segments`), the captured chunk (its 0-d ``p_dev`` / ``n_dev``) and the
# ragged step (`RaggedStep.start` / ``.len``). Before 2026-11-23 the eager chunk passed
# int32 and the captured chunk int64, so the variant the eager chunk needed was not
# the one the load-time captures compiled.
SEGMENT_DTYPE = torch.int64


def param_f32(t: torch.Tensor) -> torch.Tensor:
    """``t`` as fp32, for a kernel that reads an fp32 parameter (``ape`` here,
    FlashMLA's ``attn_sink`` in `v4_flashmla_prefill`). The loader casts every
    floating-point parameter to the model dtype (`model_loader.load_model`), so on
    the served model both are bf16 and ``.float()`` launched one cast per call: 62
    and 43 per 8,192-row chunk (census row 9,
    ).

    An `nn.Parameter` is converted once and the copy is kept on it (``_tnd_f32``),
    as `V4Gate._weight_f32` keeps the gate weight. The copy is rebuilt when the
    parameter's storage, version counter, device, dtype or shape changes: an
    in-place reload (`copy_` under `no_grad`, `load_state_dict`) bumps the version,
    and `.to()`, `_apply` and ``p.data = ...`` swap the storage. A write through
    ``p.data.copy_`` changes neither and is not seen. A CUDA graph captured earlier
    keeps reading the copy that existed at capture.

    Inside a CUDA-graph capture a missing copy is not built: the conversion runs
    as before, as a graph node, and nothing from the capture's pool is kept. Any
    other tensor is converted on every call. The values always equal ``t.float()``."""
    if t.dtype == torch.float32:
        return t
    if not isinstance(t, torch.nn.Parameter):
        return t.float()
    try:
        version = t._version
    except RuntimeError:                             # an inference tensor has no version counter
        version = None
    key = (t.data_ptr(), version, t.device, t.dtype, tuple(t.shape))
    hit = getattr(t, "_tnd_f32", None)
    if hit is not None and hit[0] == key:
        return hit[1]
    f = t.detach().float()
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return f
    t._tnd_f32 = (key, f)
    return f


if HAVE_TRITON:
    from tnd.kernels.v4_decode_fused import (_fp4_round_trip, _fp8_page_store, _fp8_round,
                                             _hadamard, _mx4_store, _pool_update,
                                             _real_freqs, _rope_all_pairs)

    @triton.jit
    def _finish_entry(a, l, j, nw_ptr, freqs_ptr, d,
                      W: tl.constexpr, RD: tl.constexpr, RATIO: tl.constexpr, EPS: tl.constexpr,
                      ROTATE: tl.constexpr, FP4_BLOCK: tl.constexpr, LOG2W: tl.constexpr,
                      HSCALE: tl.constexpr, FP8R: tl.constexpr = False, G: tl.constexpr = 64):
        """acc / l -> bf16 -> RMSNorm -> RoPE at position j * RATIO -> (Hadamard, fp4)
        or (``FP8R``, the reference's fp8 rounding of the non-rope dims). The decode
        kernel's chain, so prefill and decode entries round alike."""
        pos = l > 0
        ent = tl.where(pos, a / tl.where(pos, l, 1.0), 0.0)
        e = ent.to(tl.bfloat16).to(tl.float32)
        r = tl.rsqrt(tl.sum(e * e, axis=0) / W + EPS)
        e = (e * r * tl.load(nw_ptr + d).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        k = tl.arange(0, W // 2)
        is_tail = k >= (W - RD) // 2
        fk = tl.where(is_tail, k - (W - RD) // 2, 0)
        fpos = (j * RATIO).to(tl.int64) * (RD // 2) * 2
        cos = tl.where(is_tail, tl.load(freqs_ptr + fpos + fk * 2), 1.0)
        sin = tl.where(is_tail, tl.load(freqs_ptr + fpos + fk * 2 + 1), 0.0)
        e = _rope_all_pairs(e, cos, sin).to(tl.bfloat16).to(tl.float32)
        if ROTATE:
            e = (_hadamard(e, W, LOG2W) * HSCALE).to(tl.bfloat16).to(tl.float32)
            e = _fp4_round_trip(e, W, FP4_BLOCK).to(tl.bfloat16).to(tl.float32)
        if FP8R:
            e = _fp8_round(e, W, RD, G)
        return e

    @triton.jit
    def _pool_range(m, l, a, kv_ptr, sc_ptr, ape_ptr, kb, lo, hi, half, d,
                    stride_kvs, stride_ape, RATIO: tl.constexpr, TB: tl.constexpr):
        """Online-softmax pool of tokens [lo, hi) (one half of the projection at
        column offset `half`) into the per-dim state (m, l, a): `_pool_update`
        token by token, the decode step's own order, TB tokens unrolled per trip
        so their loads issue together.

        Every op is elementwise on the [W] state, so nothing crosses a warp. The
        [TB, W] tile this replaces reduced its TB rows across warps (Triton laid
        it out warpsPerCTA [4, 2]). For the ratio-4 W = 512 feed on sm_103 that
        compiled to 320 barriers, ~950 shared loads and 175 registers (one CTA
        per SM); this form compiles to 8 barriers and 100 registers. The old
        feed took 307 us per 8,192 tokens on a B300 (nsys pf_X, 2026-11-05)
        against 39 us for the W = 128 indexer lane."""
        for t0 in range(lo, hi, TB):
            for i in tl.static_range(TB):
                t = t0 + i
                ok = t < hi
                row = kb + t.to(tl.int64) * stride_kvs + half
                kv = tl.load(kv_ptr + row + d, mask=(d >= 0) & ok, other=0.0).to(tl.float32)
                sc = tl.load(sc_ptr + row + d, mask=(d >= 0) & ok, other=0.0).to(tl.float32)
                sc = sc + tl.load(ape_ptr + (t % RATIO).to(tl.int64) * stride_ape + half + d)
                m2, l2, a2 = _pool_update(m, l, a, kv, sc, False)
                # a token past `hi` leaves the state as it was, bit for bit
                m = tl.where(ok, m2, m)
                l = tl.where(ok, l2, l)
                a = tl.where(ok, a2, a)
        return m, l, a

    # The integers that change from step to step (lengths, segment counts, block-table widths)
    # are not specialised: Triton compiles a new variant per divisibility-by-16 / ==1 class
    # of every int argument, and those compiles landed inside served steps (16 new feed-kernel
    # variants during one EP4 session on 4x B300, 2026-11-05; under EP one rank's ~1-3 s
    # compile stalls the whole convoy and a long one tripped its 30 s round deadline).
    # The arena offsets (`base_m`, `base_e`, `base_x` = layer row x the arena's layer stride)
    # are typed int64 (tests/test_v4_arena_offset_types.py). Untyped, Triton passes an int
    # below 2**31 as i32 and a larger one as i64, and the type is part of the compile key, so
    # the probe's small pool and the served pool compiled different variants. 4x B300 EP4,
    # 2026-11-23: the served pool's ratio-4 entries arena (169,559 blocks) put `base_e` past
    # 2**31 from layer row 1, the load-time walk's pool (2,126 blocks) never did, and rank 1's
    # first eager mid-sequence chunk compiled three feed-kernel variants for 51 s while its
    # peers waited at the convoy's 30 s round deadline.
    @triton.jit(do_not_specialize=["S", "J_ENTRIES", "n_bt_cols", "stride_kvb", "stride_ob", "stride_bt"])
    def _compressor_prefill_kernel(
        m_ptr, l_ptr, acc_ptr, ent_ptr, out_ptr,                 # arenas, dense entries out
        kv_ptr, sc_ptr, ape_ptr, nw_ptr, freqs_ptr, len_ptr, bt_ptr, ring_ptr,
        base_m: tl.int64, base_e: tl.int64, S, J_ENTRIES, n_bt_cols, block_size,
        stride_kvb, stride_kvs, stride_ape,
        stride_mb, stride_mr, stride_eb, stride_eo, stride_ob, stride_oj, stride_bt,
        RATIO: tl.constexpr, W: tl.constexpr, RD: tl.constexpr, COFF: tl.constexpr,
        EPB: tl.constexpr, EPS: tl.constexpr, ROTATE: tl.constexpr, FP4_BLOCK: tl.constexpr,
        LOG2W: tl.constexpr, HSCALE: tl.constexpr, TB: tl.constexpr, RING: tl.constexpr,
        mx_ptr=None, base_x: tl.int64 = 0, stride_xb=0,
        MX4: tl.constexpr = False, STORE_ENT: tl.constexpr = True,
        FP8R: tl.constexpr = False, FP8P: tl.constexpr = False, G: tl.constexpr = 64,
        DS: tl.constexpr = 1, SROW: tl.constexpr = 8,
    ):
        # MX4 / STORE_ENT: the entry also (or, STORE_ENT False, only) goes to its
        # MXFP4 page at ``mx_ptr + base_x + block * stride_xb`` (a lane stored in
        # MXFP4, plan-2026-11-17 S2). FP8R / FP8P: the entry is rounded the
        # reference's way and (FP8P) stored in its FlashMLA V4 page at the same
        # address form (`v4_decode_fused.entry_store_args`); the dense output holds
        # the rounded value, which is what the page holds.
        # RING: the accumulators are a per-request HCA ring (`V4PagedCompressor`,
        # ``ring_slots``) and ``ring_ptr`` is its ``ring_of`` table; otherwise
        # ``ring_ptr`` is unread.
        #
        # J_ENTRIES (= S // RATIO) is a RUNTIME argument on purpose: as a constexpr
        # every distinct padded prompt length compiled a new kernel (~1 s each) --
        # invisible in fixed-length model-only runs, ruinous in a server where
        # each prefill group has its own length (2026-09-14: mixed steps 354 ->
        # 571 ms, TTFT p50 0.3 -> 1.6 s at c32).
        b = tl.program_id(0)
        j = tl.program_id(1)
        d = tl.arange(0, W)
        L = tl.load(len_ptr + b)
        n_full = L // RATIO
        cutoff = n_full * RATIO
        kb = b.to(tl.int64) * stride_kvb
        zero_i = j * 0                                    # a runtime 0 for `_pool_range` bounds
        HI: tl.constexpr = (COFF - 1) * W                 # column offset of the second half (0 when COFF == 1)

        # ---- a complete window of the padded batch: pool, finish, store -------------
        if j < J_ENTRIES:
            m = tl.zeros([W], dtype=tl.float32) + float("-inf")
            l = tl.zeros([W], dtype=tl.float32)
            a = tl.zeros([W], dtype=tl.float32)
            if COFF == 2:
                # the previous window's FIRST half feeds entry j (none before entry 0)
                m, l, a = _pool_range(m, l, a, kv_ptr, sc_ptr, ape_ptr, kb,
                                      tl.maximum(j - 1, 0) * RATIO, j * RATIO, zero_i, d,
                                      stride_kvs, stride_ape, RATIO, TB)
                # PER-BLOCK SEED (`seed_prefill`, PR #766 finding 4, part B): when
                # window j-1 ends a block strictly inside the prompt (j * RATIO is a
                # block end and j < n_full), entry j is that block's OPEN accumulator
                # -- window j-1's first half and nothing else, which is (m, l, a)
                # right here. Store it into the block of token j * RATIO - 1 at ring
                # j % 2, so a prefix-cache suffix starting there carries a full ring.
                # The last block's rings belong to the j == n_full branch below;
                # j < n_full keeps the two apart.
                if (j > 0) & (j < n_full) & ((j * RATIO) % block_size == 0):
                    colp = tl.minimum((j * RATIO) // block_size - 1, n_bt_cols - 1)
                    blkp = tl.load(bt_ptr + b.to(tl.int64) * stride_bt + colp)
                    bp = base_m + blkp.to(tl.int64) * stride_mb + (j % 2).to(tl.int64) * stride_mr
                    tl.store(m_ptr + bp + d, m); tl.store(l_ptr + bp + d, l); tl.store(acc_ptr + bp + d, a)
            m, l, a = _pool_range(m, l, a, kv_ptr, sc_ptr, ape_ptr, kb,
                                  j * RATIO, (j + 1) * RATIO, zero_i + HI, d,
                                  stride_kvs, stride_ape, RATIO, TB)
            e = _finish_entry(a, l, j, nw_ptr, freqs_ptr, d, W, RD, RATIO, EPS, ROTATE, FP4_BLOCK, LOG2W, HSCALE,
                              FP8R, G)
            tl.store(out_ptr + b.to(tl.int64) * stride_ob + j.to(tl.int64) * stride_oj + d, e.to(tl.bfloat16))
            if j < n_full:
                col = tl.minimum((j * RATIO) // block_size, n_bt_cols - 1)
                blk = tl.load(bt_ptr + b.to(tl.int64) * stride_bt + col)
                if STORE_ENT:
                    eb = base_e + blk.to(tl.int64) * stride_eb + (j % EPB).to(tl.int64) * stride_eo
                    tl.store(ent_ptr + eb + d, e.to(tl.bfloat16))
                if MX4:
                    _mx4_store(e, mx_ptr + base_x + blk.to(tl.int64) * stride_xb, j % EPB,
                               j >= 0, W, EPB)
                if FP8P:
                    _fp8_page_store(e, mx_ptr + base_x + blk.to(tl.int64) * stride_xb, j % EPB,
                                    j >= 0, W, RD, G, EPB, DS, SROW)

        # ---- the open window: seed the accumulators in the block of token L-1 ---------
        if j == n_full:
            last = tl.maximum(L - 1, 0)
            col = tl.minimum(last // block_size, n_bt_cols - 1)
            blk = tl.load(bt_ptr + b.to(tl.int64) * stride_bt + col)
            if RING:
                # the request's bank bound to that block (`ring_bind`); this program
                # is the row's only ring writer
                blk = tl.load(ring_ptr + blk)
            base_dst = base_m + blk.to(tl.int64) * stride_mb
            m = tl.zeros([W], dtype=tl.float32) + float("-inf")
            l = tl.zeros([W], dtype=tl.float32)
            a = tl.zeros([W], dtype=tl.float32)
            if COFF == 2:
                # ring j % 2: window j-1's first half, then the tail's second half
                m, l, a = _pool_range(m, l, a, kv_ptr, sc_ptr, ape_ptr, kb,
                                      tl.maximum(cutoff - RATIO, 0), cutoff, zero_i, d,
                                      stride_kvs, stride_ape, RATIO, TB)
                # the same per-block seed when the OPEN window starts at a block end
                # strictly inside the prompt (cutoff < L): entry j's ring in the block
                # of token cutoff - 1 gets window j-1's first half alone; the block of
                # token L-1 (below) gets it merged with the tail's second half.
                if (cutoff > 0) & (cutoff < L) & (cutoff % block_size == 0):
                    colp = tl.minimum(cutoff // block_size - 1, n_bt_cols - 1)
                    blkp = tl.load(bt_ptr + b.to(tl.int64) * stride_bt + colp)
                    bp = base_m + blkp.to(tl.int64) * stride_mb + (j % 2).to(tl.int64) * stride_mr
                    tl.store(m_ptr + bp + d, m); tl.store(l_ptr + bp + d, l); tl.store(acc_ptr + bp + d, a)
                m, l, a = _pool_range(m, l, a, kv_ptr, sc_ptr, ape_ptr, kb,
                                      cutoff, L, zero_i + HI, d, stride_kvs, stride_ape, RATIO, TB)
                rj = (j % 2).to(tl.int64) * stride_mr
                tl.store(m_ptr + base_dst + rj + d, m); tl.store(l_ptr + base_dst + rj + d, l); tl.store(acc_ptr + base_dst + rj + d, a)
                # ring (j+1) % 2: the tail's first half so far
                m = tl.zeros([W], dtype=tl.float32) + float("-inf")
                l = tl.zeros([W], dtype=tl.float32)
                a = tl.zeros([W], dtype=tl.float32)
                m, l, a = _pool_range(m, l, a, kv_ptr, sc_ptr, ape_ptr, kb,
                                      cutoff, L, zero_i, d, stride_kvs, stride_ape, RATIO, TB)
                rn = ((j + 1) % 2).to(tl.int64) * stride_mr
                tl.store(m_ptr + base_dst + rn + d, m); tl.store(l_ptr + base_dst + rn + d, l); tl.store(acc_ptr + base_dst + rn + d, a)
            else:
                m, l, a = _pool_range(m, l, a, kv_ptr, sc_ptr, ape_ptr, kb,
                                      cutoff, L, zero_i, d, stride_kvs, stride_ape, RATIO, TB)
                tl.store(m_ptr + base_dst + d, m); tl.store(l_ptr + base_dst + d, l); tl.store(acc_ptr + base_dst + d, a)


def _lane_store_args(comp, layer_row: int, rotate: bool, kernel: str,
                     fp8_round: bool = False, rd: int | None = None) -> dict:
    """The store arguments of a fused writer (`v4_decode_fused.entry_store_args`):
    bf16 entries for a native lane (rounded through fp8 under ``fp8_round``), MXFP4
    pages for a packed indexer lane, FlashMLA V4 pages for an FP8-page entry lane."""
    from tnd.kernels.v4_decode_fused import entry_store_args
    st = entry_store_args(comp, layer_row, rotate, kernel, fp8_round, rd)
    if st["mx"] is None:
        st["mx"] = st["ent"]            # an unread pointer argument
    return st


def _store_kwargs(st: dict) -> dict:
    return dict(mx_ptr=st["mx"], base_x=st["base_x"], stride_xb=st["stride_xb"],
                MX4=st["MX4"], STORE_ENT=st["STORE_ENT"], FP8R=st["FP8R"], FP8P=st["FP8P"],
                G=st["G"], DS=st["DS"], SROW=st["SROW"])


def compressor_prefill(comp, layer_row: int, block_table: torch.Tensor,
                       kv: torch.Tensor, score: torch.Tensor, ape: torch.Tensor,
                       norm_weight: torch.Tensor, eps: float, freqs_cis: torch.Tensor,
                       rd: int, rotate: bool, lengths: torch.Tensor | None,
                       fp4_block: int = 32, fp8_round: bool = False):
    """One launch: every complete entry of the padded batch pooled and finished, the
    complete ones of each sequence stored in ``comp``'s arena, the open window's
    accumulators seeded. Returns the dense entries ``[B, S // ratio, W]`` bf16, or
    None when no window is complete (the accumulators are still seeded).
    ``fp8_round``: round the entries through fp8 (the compressor's ``kv_fp8``); an
    FP8-page lane is always rounded, and the dense entries are the rounded ones.

    ``kv`` / ``score``: ``[B, S, coff * W]`` fp32 (the wkv / wgate projections);
    ``block_table``: ``[B, n]`` or ``[n]`` block ids; ``lengths``: ``[B]`` real
    lengths (None: every row is S long); ``freqs_cis``: the compressed-RoPE table
    ``[P, rd/2]`` complex64.
    """
    if not HAVE_TRITON or not kv.is_cuda:
        raise RuntimeError("compressor_prefill needs Triton and CUDA tensors")
    B, S, cw = kv.shape
    W = comp.width
    if cw != comp.coff * W:
        raise ValueError(f"kv is {cw} wide, expected coff({comp.coff}) * width({W})")
    if W & (W - 1):
        raise ValueError(f"compressor_prefill needs a power-of-two width, got {W}")
    if kv.dtype != score.dtype or kv.dtype not in (torch.float32, torch.bfloat16):
        kv = kv.float(); score = score.float()             # the kernel takes bf16 or fp32, alike for both
    if kv.stride(2) != 1 or score.stride(2) != 1 or kv.stride() != score.stride():
        kv = kv.contiguous(); score = score.contiguous()
    ratio = comp.ratio
    J = S // ratio
    dev = kv.device
    bt = block_table if block_table.dim() == 2 else block_table.unsqueeze(0)
    if bt.dtype != torch.int32 or not bt.is_contiguous():
        bt = bt.to(torch.int32).contiguous()               # no launch when the caller passes int32
    if bt.shape[0] != B:
        raise ValueError(f"block table has {bt.shape[0]} rows for {B} sequences")
    if lengths is None:
        lens = torch.full((B,), S, dtype=torch.int32, device=dev)
    else:
        lens = torch.as_tensor(lengths, device=dev)
        if lens.dtype != torch.int32 or not lens.is_contiguous():
            lens = lens.to(torch.int32).contiguous()
    freqs = _real_freqs(freqs_cis)
    ape = param_f32(ape)
    if not (comp.m.is_contiguous() and comp.entries.is_contiguous() and freqs.is_contiguous()):
        raise ValueError("compressor_prefill needs contiguous arenas and rope table")
    out = torch.empty((B, max(J, 1), W), dtype=torch.bfloat16, device=dev)
    ring = comp.ring_of
    st = _lane_store_args(comp, layer_row, rotate, "compressor_prefill", fp8_round, rd)
    ent, store_ent = st["ent"], st["STORE_ENT"]
    _compressor_prefill_kernel[(B, J + 1)](
        comp.m, comp.l, comp.acc, ent, out,
        kv, score, ape, norm_weight, freqs, lens, bt, bt if ring is None else ring,
        int(layer_row) * comp.m.stride(0), int(layer_row) * ent.stride(0) if store_ent else 0,
        S, J, bt.shape[1], comp.block_size,
        kv.stride(0), kv.stride(1), ape.stride(0),
        comp.m.stride(1), comp.m.stride(2),
        ent.stride(1) if store_ent else 0, ent.stride(2) if store_ent else 0,
        out.stride(0), out.stride(1), bt.stride(0),
        RATIO=ratio, W=W, RD=rd, COFF=comp.coff, EPB=comp.entries_per_block, EPS=eps,
        ROTATE=rotate, FP4_BLOCK=fp4_block, LOG2W=W.bit_length() - 1, HSCALE=W ** -0.5,
        TB=min(ratio, 16 if W <= 128 else 8), RING=ring is not None,
        **_store_kwargs(st),
        num_warps=8,
    )
    if J > 0:
        # Key coverage for the read guard (`V4PagedCompressor.indexer_coverage`):
        # the blocks the kernel stored entries into. Same arithmetic as the
        # kernel's store (`col = (j * ratio) // block_size`, j < n_full); pad
        # windows go to the trash block, so this is one device store with no
        # host read. On the indexer's arena this is what lets decode select
        # past index_topk over a fused prefill's keys.
        e = torch.arange(J, device=dev).view(1, J)
        n_full = (lens.long() // ratio).view(B, 1)
        col = ((e * ratio) // comp.block_size).clamp(max=bt.shape[1] - 1).expand(B, J)
        blocks = torch.gather(bt.long(), 1, col)
        if comp.trash_block is not None:
            blocks = torch.where(e < n_full, blocks, torch.full_like(blocks, comp.trash_block))
            comp._mark_indexer_keyed(blocks.reshape(-1))
        else:
            comp._mark_indexer_keyed(blocks[e < n_full])       # one host sync; callers pass a trash block
    return out if J > 0 else None


# ---- the segment feed: chunk 2+, prefix-cache suffixes, decode rows ---------------
#
# WHAT A SEGMENT IS. ``s`` consecutive tokens ``p .. p + s - 1`` of ONE sequence
# whose arenas already hold everything before ``p``. A launch takes ``n`` segments
# of ``n`` distinct sequences, their kv / score rows packed in order (segment i's
# rows follow segment i-1's). ``starts`` / ``lens`` live on the device, so a
# captured launch replays at any start. Two segments of ONE sequence in one launch
# would each read the accumulator the other writes: not allowed.
#
# THE STATE MACHINE, per segment (``r`` = ratio, ``bs`` = block size, ``end`` =
# p + s, window w = tokens [w*r, (w+1)*r)):
#   * entry j pools window j (non-overlap), or window j-1's FIRST-half columns then
#     window j's SECOND-half columns (overlap, ratio 4). It is OPENED at token
#     max(j-1, 0)*r (overlap) or j*r and CLOSES at token (j+1)*r - 1.
#   * an entry opened before p is CARRIED: its open accumulator sits in the ring of
#     the block holding token p-1, at slot j % coff. At most two are carried:
#     entry p//r (overlap: whenever p > 0; non-overlap: when p % r != 0) and, with
#     overlap and p % r != 0, entry p//r + 1. Every other entry starts at the
#     empty softmax (-inf, 0, 0).
#   * `state(j, e)` = the seed, then the segment's rows of entry j that sit before
#     token e, absorbed in order (first half, then second half).
#   * entries p//r .. end//r - 1 close in the segment: finish (RMSNorm, RoPE at
#     j*r, Hadamard + e2m1 on the indexer lane) and store at the block of token
#     j*r, slot j % (bs / r).
#   * every block the segment touches leaves with its ring as of its last token:
#     with e = min(block end, end), slot (e//r) % coff <- state(e//r, e) and, with
#     overlap, slot (e//r + 1) % 2 <- state(e//r + 1, e). That is the empty
#     softmax exactly when e % r == 0 (the slot of the entry that just closed),
#     which is `feed`'s CLEAR ON CLOSE; interior blocks get the per-block seed a
#     prefix-cache sharer carries (PR #766 finding 4).
#   * a per-request HCA ring (`V4PagedCompressor.ring_of`) is addressed through
#     the table, and only the last block's ring is stored -- at the request's
#     bank, which every block of the segment is bound to.
# `_feed_chunk_serial` produces the same arenas one block segment and one entry at
# a time; `tests/test_v4_feed_fused_kernel.py` pins the twin below to it.

def feed_fused_on() -> bool:
    """``TND_V4_FEED_FUSED`` routes a mid-sequence chunk's compressor feed
    (`V4Attention._feed_context`) through `compressor_feed`. DEFAULT ON since
    2026-10-13: c64 prompt tok/s 6,095 -> 7,589 on a B300 (+25 %), the largest
    single win of P1-P7. Arenas it cannot serve keep the torch feed
    (`feed_fused_ok`). ``TND_V4_FEED_FUSED=0`` turns it off."""
    return os.environ.get("TND_V4_FEED_FUSED", "1") == "1"


def _fused_store_ok(comp, module=None) -> bool:
    """The fused writers store native lanes, MXFP4 lanes and FP8-page lanes whose
    geometry has an fp8 tile (`v4_decode_fused.fp8_group`), and round a native lane
    through fp8 for a ``kv_fp8`` compressor (``module``) of such a geometry."""
    from tnd.kernels.v4_decode_fused import fp8_group
    packed = getattr(comp, "packed", None)
    if packed is not None and packed.format == "fp8_page":
        if (fp8_group(comp.width, packed.rope) is None
                or packed.rope_dtype != torch.bfloat16
                or packed.scale_row & (packed.scale_row - 1)):
            return False
        return module is None or not getattr(module, "rotate", False)
    if packed is not None and packed.format != "mxfp4":
        return False
    if module is not None and getattr(module, "kv_fp8", False):
        return (not getattr(module, "rotate", False)
                and fp8_group(comp.width, getattr(module, "rope_head_dim", 0)) is not None)
    return True


def feed_fused_ok(comp, module, kv: torch.Tensor, dtype: torch.dtype) -> bool:
    """`compressor_feed` applies: Triton and CUDA tensors, bf16 activations (the
    kernel rounds the finished entry through bf16 where the torch finisher rounds
    through the activation dtype), a lane the kernel stores (`_fused_store_ok`: the
    fp8 rounding of a ``kv_fp8`` compressor and FP8 pages included), a power-of-two
    width, contiguous arenas."""
    W = int(comp.width)
    return bool(HAVE_TRITON and kv.is_cuda and dtype == torch.bfloat16
                and _fused_store_ok(comp, module)
                and W > 0 and not (W & (W - 1))
                and comp.m.is_contiguous() and comp.entries.is_contiguous())


def feed_segments(p: int, s: int, block_row: torch.Tensor,
                  p_dev: torch.Tensor | None = None, n_dev: torch.Tensor | None = None):
    """``(starts [1], lens [1])`` on the device for ONE sequence's segment.

    ``p_dev`` (a captured chunk's 0-d start) is used as is, viewed to ``[1]``. A
    host start becomes a one-element fill: `torch.full` on CUDA is a kernel with the
    value as an argument, not a host-to-device copy, so neither form syncs.
    ``n_dev`` (a captured chunk replayed with padding, `_ChunkGraphs`): the segment's
    real row count as a 0-d device tensor; the rows after it are pads the kernel
    never feeds (``sum(lens) <= T``).

    Both are int64, the dtype of the captured chunk's ``p_dev`` / ``n_dev`` and of a
    ragged step's segment table, so `_segment_args` copies nothing on any road and
    the eager chunk launches the feed-kernel variant the load-time captures compiled."""
    dev = block_row.device
    starts = (p_dev.reshape(1) if p_dev is not None
              else torch.full((1,), int(p), dtype=SEGMENT_DTYPE, device=dev))
    lens = (n_dev.reshape(1) if n_dev is not None
            else torch.full((1,), int(s), dtype=SEGMENT_DTYPE, device=dev))
    return starts, lens


if HAVE_TRITON:

    @triton.jit
    def _seed(j, jlo, cm0, cl0, ca0, cm1, cl1, ca1):
        """Entry j's state at the segment's first token: the ring's carried state
        for entry jlo (cm0, cl0, ca0) or jlo + 1 (cm1, cl1, ca1), else the empty
        softmax. A carried state that does not exist was loaded as (-inf, 0, 0)."""
        is0 = j == jlo
        is1 = j == jlo + 1
        m = tl.where(is0, cm0, tl.where(is1, cm1, float("-inf")))
        l = tl.where(is0, cl0, tl.where(is1, cl1, 0.0))
        a = tl.where(is0, ca0, tl.where(is1, ca1, 0.0))
        return m, l, a

    @triton.jit
    def _entry_until(j, e, p, jlo, cm0, cl0, ca0, cm1, cl1, ca1,
                     kv_ptr, sc_ptr, ape_ptr, kb, d, stride_kvs, stride_ape,
                     RATIO: tl.constexpr, W: tl.constexpr, COFF: tl.constexpr,
                     TB: tl.constexpr):
        """`state(j, e)`: the seed, then the segment's rows of entry j before token
        e -- window j-1's first half and window j's second half with overlap,
        window j without. An empty range (entry 0's absent predecessor, a window
        not reached yet) pools nothing."""
        m, l, a = _seed(j, jlo, cm0, cl0, ca0, cm1, cl1, ca1)
        zero_i = j * 0
        if COFF == 2:
            m, l, a = _pool_range(m, l, a, kv_ptr, sc_ptr, ape_ptr, kb,
                                  tl.maximum((j - 1) * RATIO, p), tl.minimum(j * RATIO, e),
                                  zero_i, d, stride_kvs, stride_ape, RATIO, TB)
            m, l, a = _pool_range(m, l, a, kv_ptr, sc_ptr, ape_ptr, kb,
                                  tl.maximum(j * RATIO, p), tl.minimum((j + 1) * RATIO, e),
                                  zero_i + W, d, stride_kvs, stride_ape, RATIO, TB)
        else:
            m, l, a = _pool_range(m, l, a, kv_ptr, sc_ptr, ape_ptr, kb,
                                  tl.maximum(j * RATIO, p), tl.minimum((j + 1) * RATIO, e),
                                  zero_i, d, stride_kvs, stride_ape, RATIO, TB)
        return m, l, a

    @triton.jit
    def _close_store(l, a, j, ent_ptr, keyed_ptr, nw_ptr, freqs_ptr, bt_ptr, sb, base_e,
                     n_bt_cols, block_size, stride_eb, stride_eo, d,
                     W: tl.constexpr, RD: tl.constexpr, RATIO: tl.constexpr,
                     EPB: tl.constexpr, EPS: tl.constexpr, ROTATE: tl.constexpr,
                     FP4_BLOCK: tl.constexpr, LOG2W: tl.constexpr, HSCALE: tl.constexpr,
                     mx_ptr, base_x, stride_xb, MX4: tl.constexpr, STORE_ENT: tl.constexpr,
                     FP8R: tl.constexpr, FP8P: tl.constexpr, G: tl.constexpr,
                     DS: tl.constexpr, SROW: tl.constexpr):
        """Finish entry j (`_finish_entry`), store it at the block of token j*RATIO
        (as bf16, and/or in its MXFP4 page under ``MX4``), and mark that block's key
        coverage (`V4PagedCompressor.keyed`)."""
        e = _finish_entry(a, l, j, nw_ptr, freqs_ptr, d, W, RD, RATIO, EPS, ROTATE,
                          FP4_BLOCK, LOG2W, HSCALE, FP8R, G)
        col = tl.minimum((j * RATIO) // block_size, n_bt_cols - 1)
        blk = tl.load(bt_ptr + sb + col)
        if STORE_ENT:
            eb = base_e + blk.to(tl.int64) * stride_eb + (j % EPB).to(tl.int64) * stride_eo
            tl.store(ent_ptr + eb + d, e.to(ent_ptr.dtype.element_ty))
        if MX4:
            _mx4_store(e, mx_ptr + base_x + blk.to(tl.int64) * stride_xb, j % EPB, j >= 0, W, EPB)
        if FP8P:
            _fp8_page_store(e, mx_ptr + base_x + blk.to(tl.int64) * stride_xb, j % EPB, j >= 0,
                            W, RD, G, EPB, DS, SROW)
        tl.store(keyed_ptr + blk, (blk * 0 + 1).to(tl.uint8))

    @triton.jit
    def _store_ring(m_ptr, l_ptr, acc_ptr, rb, slot, m, l, a, d, stride_mr):
        """(m, l, acc) into ring ``slot`` of the block whose row offset is ``rb``."""
        o = rb + slot.to(tl.int64) * stride_mr
        tl.store(m_ptr + o + d, m)
        tl.store(l_ptr + o + d, l)
        tl.store(acc_ptr + o + d, a)

    # The integers that change from step to step (lengths, segment counts, block-table widths)
    # are not specialised: Triton compiles a new variant per divisibility-by-16 / ==1 class
    # of every int argument, and those compiles landed inside served steps (16 new feed-kernel
    # variants during one EP4 session on 4x B300, 2026-11-05; under EP one rank's ~1-3 s
    # compile stalls the whole convoy and a long one tripped its 30 s round deadline).
    # The arena offsets are typed int64, as in `_compressor_prefill_kernel` (2026-11-23: 51 s
    # of compiles in one served step). `start_ptr` / `len_ptr` are int64 on every road
    # (`_segment_args`): the eager chunk passed int32, the captured chunk int64.
    # The pointers the kernel reads one scalar at a time (`start_ptr`, `len_ptr`, `bt_ptr`,
    # `ring_ptr`) are not specialised on their 16-byte alignment either: it buys no wider
    # load, and where they point moves with the step (a ragged step's lengths sat 8 * N bytes
    # into its segment table; a chunk's block-table row is a view at row i). 2026-11-24: an
    # odd N compiled three variants, 21 s, inside served step 3193 on 3 of 4 EP4 ranks.
    @triton.jit(do_not_specialize=["n_seg", "n_bt_cols", "stride_bt", "start_ptr", "len_ptr",
                                   "bt_ptr", "ring_ptr"])
    def _compressor_feed_kernel(
        m_ptr, l_ptr, acc_ptr, ent_ptr, keyed_ptr,                # arenas
        kv_ptr, sc_ptr, ape_ptr, nw_ptr, freqs_ptr, start_ptr, len_ptr, bt_ptr, ring_ptr,
        n_seg, base_m: tl.int64, base_e: tl.int64, n_bt_cols, block_size,
        stride_kvs, stride_ape, stride_mb, stride_mr, stride_eb, stride_eo, stride_bt,
        RATIO: tl.constexpr, W: tl.constexpr, RD: tl.constexpr, COFF: tl.constexpr,
        EPB: tl.constexpr, EPS: tl.constexpr, ROTATE: tl.constexpr, FP4_BLOCK: tl.constexpr,
        LOG2W: tl.constexpr, HSCALE: tl.constexpr, TB: tl.constexpr, RING: tl.constexpr,
        mx_ptr=None, base_x: tl.int64 = 0, stride_xb=0,
        MX4: tl.constexpr = False, STORE_ENT: tl.constexpr = True,
        FP8R: tl.constexpr = False, FP8P: tl.constexpr = False, G: tl.constexpr = 64,
        DS: tl.constexpr = 1, SROW: tl.constexpr = 8,
    ):
        # MX4 / STORE_ENT / FP8R / FP8P: as in `_compressor_prefill_kernel` (`_close_store`).
        # Program (segment, k). Program k == 0 OWNS EVERY RING ACCESS THAT CAN CONFLICT:
        # it alone reads the carried state (the ring of the block of token p-1), closes
        # the carried entries, and writes the ring of the segment's first block -- which
        # IS the block of token p-1 when p is not block-aligned -- plus the second
        # block's when that block's state still holds a carried entry. Programs k >= 1
        # read no ring: each closes one entry that opened inside the segment, and
        # writes the ring of block k of the segment. So no program reads a ring
        # another program writes.
        #
        # RING (a per-request HCA ring, ``ring_ptr`` = `V4PagedCompressor.ring_of`;
        # unread otherwise): every block of the segment is bound to ONE address,
        # the request's bank. So the bank has ONE writer, the program of the
        # segment's last block (program 0 when the segment sits in one block), and
        # the other blocks' programs store no ring: an HCA entry never stays open
        # across a block end, so only the last block's state is live. Program 0
        # reads the carried state from the
        # slot's other bank, where `compressor_feed` copied the bank before the
        # launch, so its read never meets the writer's store.
        #
        # ONE grid dimension, cut by the segments' own lengths: segment i owns
        # ``len_i // RATIO + 2`` consecutive programs, k = 0 .. len_i // RATIO + 1 --
        # every k that closes an entry or writes a ring (k <= len_i // RATIO + 1; a
        # block holds at least one window, block_size >= RATIO). The old grid gave
        # EVERY segment T // RATIO + 2 programs: a step of 1 chunk and 56 decode rows
        # (8,248 rows) launched 57 x 2,064 programs for ~2,100 that work, and the
        # feed cost 23 ms of a 250 ms mixed step (nsys, B300, 2026-11-04). Each
        # program finds its segment by one scan of the n lengths; pid past the
        # last segment's programs returns.
        pid = tl.program_id(0)
        seg = pid * 0 - 1
        k = pid * 0
        row0 = pid * 0                                    # rows of the segments before seg
        acc_p = pid * 0                                   # programs of the segments before i
        acc_r = pid * 0                                   # rows of the segments before i
        for i in range(0, n_seg):
            li = tl.load(len_ptr + i).to(tl.int32)
            ni = tl.where(li > 0, li // RATIO + 2, 0)
            mine = (pid >= acc_p) & (pid < acc_p + ni)
            seg = tl.where(mine, i, seg)
            k = tl.where(mine, pid - acc_p, k)
            row0 = tl.where(mine, acc_r, row0)
            acc_p += ni
            acc_r += li
        if seg < 0:
            return
        s = tl.load(len_ptr + seg).to(tl.int32)
        p = tl.load(start_ptr + seg).to(tl.int32)
        d = tl.arange(0, W)
        end = p + s
        kb = (row0 - p).to(tl.int64) * stride_kvs       # row of token t: kb + t * stride
        sb = seg.to(tl.int64) * stride_bt
        jlo = p // RATIO
        nb0 = p // block_size                            # block-table column of token p
        n_blk = (end - 1) // block_size - nb0 + 1        # blocks the segment touches
        neg = tl.zeros([W], dtype=tl.float32) + float("-inf")
        zero = tl.zeros([W], dtype=tl.float32)
        if COFF == 2:
            c0 = (p > 0).to(tl.int32)                    # entry jlo carried
            c1 = ((p > 0) & (p % RATIO != 0)).to(tl.int32)   # entry jlo + 1 carried
            e1 = tl.minimum((nb0 + 2) * block_size, end)
            # the second block's state holds carried entry jlo + 1 (a head that ends
            # on the first block's end, then a tail shorter than a window): program 0
            take1 = ((c1 != 0) & (n_blk >= 2) & (e1 // RATIO == jlo + 1)).to(tl.int32)
        else:
            c0 = (p % RATIO != 0).to(tl.int32)
            c1 = c0 * 0
            take1 = c0 * 0
        if k == 0:
            if RING:
                # c0 (p % RATIO != 0) puts token p-1 in the block of p, the first block
                rp = base_m + (tl.load(ring_ptr + tl.load(bt_ptr + sb + tl.minimum(nb0, n_bt_cols - 1)))
                               ^ 1).to(tl.int64) * stride_mb
            else:
                colp = tl.minimum(tl.maximum(p - 1, 0) // block_size, n_bt_cols - 1)
                rp = base_m + tl.load(bt_ptr + sb + colp).to(tl.int64) * stride_mb
            mk0 = (d >= 0) & (c0 != 0)
            o0 = rp + (jlo % COFF).to(tl.int64) * stride_mr
            cm0 = tl.load(m_ptr + o0 + d, mask=mk0, other=float("-inf"))
            cl0 = tl.load(l_ptr + o0 + d, mask=mk0, other=0.0)
            ca0 = tl.load(acc_ptr + o0 + d, mask=mk0, other=0.0)
            if COFF == 2:
                mk1 = (d >= 0) & (c1 != 0)
                o1 = rp + ((jlo + 1) % 2).to(tl.int64) * stride_mr
                cm1 = tl.load(m_ptr + o1 + d, mask=mk1, other=float("-inf"))
                cl1 = tl.load(l_ptr + o1 + d, mask=mk1, other=0.0)
                ca1 = tl.load(acc_ptr + o1 + d, mask=mk1, other=0.0)
            else:
                cm1 = neg
                cl1 = zero
                ca1 = zero
            # the carried entries that close inside the segment
            if (c0 != 0) & ((jlo + 1) * RATIO <= end):
                mx, lx, ax = _entry_until(jlo, end, p, jlo, cm0, cl0, ca0, cm1, cl1, ca1,
                                          kv_ptr, sc_ptr, ape_ptr, kb, d, stride_kvs, stride_ape,
                                          RATIO, W, COFF, TB)
                _close_store(lx, ax, jlo, ent_ptr, keyed_ptr, nw_ptr, freqs_ptr, bt_ptr, sb,
                             base_e, n_bt_cols, block_size, stride_eb, stride_eo, d,
                             W, RD, RATIO, EPB, EPS, ROTATE, FP4_BLOCK, LOG2W, HSCALE,
                             mx_ptr, base_x, stride_xb, MX4, STORE_ENT, FP8R, FP8P, G, DS, SROW)
            if COFF == 2:
                if (c1 != 0) & ((jlo + 2) * RATIO <= end):
                    my, ly, ay = _entry_until(jlo + 1, end, p, jlo, cm0, cl0, ca0, cm1, cl1, ca1,
                                              kv_ptr, sc_ptr, ape_ptr, kb, d, stride_kvs,
                                              stride_ape, RATIO, W, COFF, TB)
                    _close_store(ly, ay, jlo + 1, ent_ptr, keyed_ptr, nw_ptr, freqs_ptr, bt_ptr,
                                 sb, base_e, n_bt_cols, block_size, stride_eb, stride_eo, d,
                                 W, RD, RATIO, EPB, EPS, ROTATE, FP4_BLOCK, LOG2W, HSCALE,
                             mx_ptr, base_x, stride_xb, MX4, STORE_ENT, FP8R, FP8P, G, DS, SROW)
            # the first block's ring as of min(its end, end), and the second
            # block's (stored only when `take1`), computed BEFORE any ring store
            e0 = tl.minimum((nb0 + 1) * block_size, end)
            ja = e0 // RATIO
            ma, la, aa = _entry_until(ja, e0, p, jlo, cm0, cl0, ca0, cm1, cl1, ca1,
                                      kv_ptr, sc_ptr, ape_ptr, kb, d, stride_kvs, stride_ape,
                                      RATIO, W, COFF, TB)
            if COFF == 2:
                mb, lb, ab = _entry_until(ja + 1, e0, p, jlo, cm0, cl0, ca0, cm1, cl1, ca1,
                                          kv_ptr, sc_ptr, ape_ptr, kb, d, stride_kvs, stride_ape,
                                          RATIO, W, COFF, TB)
                jb = e1 // RATIO
                mc, lc, ac = _entry_until(jb, e1, p, jlo, cm0, cl0, ca0, cm1, cl1, ca1,
                                          kv_ptr, sc_ptr, ape_ptr, kb, d, stride_kvs, stride_ape,
                                          RATIO, W, COFF, TB)
                md, ld, ad = _entry_until(jb + 1, e1, p, jlo, cm0, cl0, ca0, cm1, cl1, ca1,
                                          kv_ptr, sc_ptr, ape_ptr, kb, d, stride_kvs, stride_ape,
                                          RATIO, W, COFF, TB)
            # The carried loads were made by the CTA's threads in one layout and the
            # stores below may come from other threads: every load is performed
            # before any thread stores into the same ring (the block of token p-1
            # is the first block whenever p is not block-aligned).
            tl.debug_barrier()
            if RING:
                if n_blk == 1:
                    rr0 = base_m + tl.load(ring_ptr + tl.load(bt_ptr + sb + tl.minimum(nb0, n_bt_cols - 1))).to(tl.int64) * stride_mb
                    _store_ring(m_ptr, l_ptr, acc_ptr, rr0, ja % COFF, ma, la, aa, d, stride_mr)
            else:
                rb0 = base_m + tl.load(bt_ptr + sb + tl.minimum(nb0, n_bt_cols - 1)).to(tl.int64) * stride_mb
                _store_ring(m_ptr, l_ptr, acc_ptr, rb0, ja % COFF, ma, la, aa, d, stride_mr)
            if COFF == 2:
                _store_ring(m_ptr, l_ptr, acc_ptr, rb0, (ja + 1) % 2, mb, lb, ab, d, stride_mr)
                if take1 != 0:
                    rb1 = base_m + tl.load(bt_ptr + sb + tl.minimum(nb0 + 1, n_bt_cols - 1)).to(tl.int64) * stride_mb
                    _store_ring(m_ptr, l_ptr, acc_ptr, rb1, jb % 2, mc, lc, ac, d, stride_mr)
                    _store_ring(m_ptr, l_ptr, acc_ptr, rb1, (jb + 1) % 2, md, ld, ad, d, stride_mr)
        else:
            # one entry that opened inside the segment: every row it pools is here
            j = jlo + c0 + c1 + k - 1
            if (j + 1) * RATIO <= end:
                mx, lx, ax = _entry_until(j, end, p, jlo, neg, zero, zero, neg, zero, zero,
                                          kv_ptr, sc_ptr, ape_ptr, kb, d, stride_kvs, stride_ape,
                                          RATIO, W, COFF, TB)
                _close_store(lx, ax, j, ent_ptr, keyed_ptr, nw_ptr, freqs_ptr, bt_ptr, sb,
                             base_e, n_bt_cols, block_size, stride_eb, stride_eo, d,
                             W, RD, RATIO, EPB, EPS, ROTATE, FP4_BLOCK, LOG2W, HSCALE,
                             mx_ptr, base_x, stride_xb, MX4, STORE_ENT, FP8R, FP8P, G, DS, SROW)
            # the ring of the segment's block k (block 1 is program 0's when `take1`;
            # with RING only the last block's)
            if RING:
                wk = k == n_blk - 1
            else:
                wk = (k < n_blk) & ((k != 1) | (take1 == 0))
            if wk:
                ek = tl.minimum((nb0 + k + 1) * block_size, end)
                jk = ek // RATIO
                bk = tl.load(bt_ptr + sb + tl.minimum(nb0 + k, n_bt_cols - 1))
                if RING:
                    bk = tl.load(ring_ptr + bk)
                rbk = base_m + bk.to(tl.int64) * stride_mb
                mq, lq, aq = _entry_until(jk, ek, p, jlo, neg, zero, zero, neg, zero, zero,
                                          kv_ptr, sc_ptr, ape_ptr, kb, d, stride_kvs, stride_ape,
                                          RATIO, W, COFF, TB)
                _store_ring(m_ptr, l_ptr, acc_ptr, rbk, jk % COFF, mq, lq, aq, d, stride_mr)
                if COFF == 2:
                    mn, ln, an = _entry_until(jk + 1, ek, p, jlo, neg, zero, zero, neg, zero, zero,
                                              kv_ptr, sc_ptr, ape_ptr, kb, d, stride_kvs,
                                              stride_ape, RATIO, W, COFF, TB)
                    _store_ring(m_ptr, l_ptr, acc_ptr, rbk, (jk + 1) % 2, mn, ln, an, d, stride_mr)


def _segment_args(block_table: torch.Tensor, starts, lens):
    """Shape checks shared by the kernel and its twin: ``block_table`` ``[n, cols]``
    (or one row), ``starts`` / ``lens`` ``[n]`` integer tensors (a 0-d start is one
    segment). Returns ``starts`` / ``lens`` as `SEGMENT_DTYPE`: the same tensors when
    they already are (no copy, so nothing is added to a capture), a cast otherwise.
    One dtype on every road means one feed-kernel variant per lane: the pointer's
    element type is part of Triton's compile key."""
    bt = block_table if block_table.dim() == 2 else block_table.reshape(1, -1)
    starts = torch.as_tensor(starts).reshape(-1)
    lens = torch.as_tensor(lens).reshape(-1)
    n = bt.shape[0]
    if starts.numel() != n or lens.numel() != n:
        raise ValueError(f"{n} block-table rows but {starts.numel()} starts and "
                         f"{lens.numel()} lengths; one of each per segment")
    if starts.is_floating_point() or lens.is_floating_point():
        raise ValueError("segment starts and lengths must be integer tensors")
    return bt, starts.to(SEGMENT_DTYPE), lens.to(SEGMENT_DTYPE)


def compressor_feed(comp, layer_row: int, block_table: torch.Tensor,
                    starts: torch.Tensor, lens: torch.Tensor,
                    kv: torch.Tensor, score: torch.Tensor, ape: torch.Tensor,
                    norm_weight: torch.Tensor, eps: float, freqs_cis: torch.Tensor,
                    rd: int, rotate: bool, fp4_block: int = 32,
                    fp8_round: bool = False) -> None:
    """One launch: feed every segment into ``comp``'s arena at ``layer_row`` --
    close, finish and store the entries that close, leave every touched block's
    ring as `_feed_chunk_serial` would, mark the stored blocks' key coverage. See
    the state machine above `feed_fused_on`.

    ``kv`` / ``score``: ``[T, coff * W]`` bf16 or fp32 (the wkv / wgate
    projections, ``score`` without ``ape``; column slices of one GEMM output are
    taken as they are). Segment i's rows follow segment i-1's; ``sum(lens) <= T``.
    ``block_table``: ``[n, cols]`` (or one row), int32 or int64. ``starts`` /
    ``lens``: ``[n]`` device integer tensors, any integer dtype; another dtype than
    `SEGMENT_DTYPE` costs one cast each (`_segment_args`). ``freqs_cis``: the
    FULL compressed-RoPE table ``[P, rd/2]`` complex64, indexed at j * ratio. No
    host read: the grid is ``T // ratio + 2 * n`` programs, a bound on
    ``sum(len_i // ratio + 2)`` that comes from shapes; each segment takes its
    share in the kernel.
    """
    if not HAVE_TRITON or not kv.is_cuda:
        raise RuntimeError("compressor_feed needs Triton and CUDA tensors")
    W, r = comp.width, comp.ratio
    if kv.dim() != 2 or kv.shape != score.shape:
        raise ValueError(f"kv {tuple(kv.shape)} and score {tuple(score.shape)} must both be [T, coff*W]")
    T, cw = kv.shape
    if cw != comp.coff * W:
        raise ValueError(f"kv is {cw} wide, expected coff({comp.coff}) * width({W})")
    if W & (W - 1):
        raise ValueError(f"compressor_feed needs a power-of-two width, got {W}")
    bt, starts, lens = _segment_args(block_table, starts, lens)
    if bt.stride(1) != 1:
        bt = bt.contiguous()
    if not starts.is_contiguous():
        starts = starts.contiguous()
    if not lens.is_contiguous():
        lens = lens.contiguous()
    n = bt.shape[0]
    if n == 0 or T == 0:
        return
    if kv.dtype != score.dtype or kv.dtype not in (torch.float32, torch.bfloat16):
        kv = kv.float(); score = score.float()
    if kv.stride(1) != 1 or score.stride(1) != 1 or kv.stride(0) != score.stride(0):
        kv = kv.contiguous(); score = score.contiguous()
    freqs = _real_freqs(freqs_cis)
    ape = param_f32(ape)                             # census row 9: one copy per parameter
    if not (comp.m.is_contiguous() and comp.entries.is_contiguous() and freqs.is_contiguous()
            and ape.stride(1) == 1):
        raise ValueError("compressor_feed needs contiguous arenas, ape and rope table")
    ring = comp.ring_of
    if ring is not None:
        # A per-request bank is one address for every block of the segment:
        # program 0 reads the state carried in while the last block's
        # program stores the state left at the end. So the bank is copied to the
        # slot's other bank (free during the step) and the kernel reads the copy.
        # This layer row only; device ops on the device starts, so no host read
        # and capturable. A pad segment's start is never read by the kernel, hence
        # the clamp.
        col = (starts.long() // comp.block_size).clamp(0, bt.shape[1] - 1)
        bank = ring[bt.gather(1, col.view(-1, 1)).view(-1).long()]
        for buf in (comp.m, comp.l, comp.acc):
            rows = buf[int(layer_row)]
            rows.index_copy_(0, bank ^ 1, rows.index_select(0, bank))
    st = _lane_store_args(comp, layer_row, rotate, "compressor_feed", fp8_round, rd)
    ent, store_ent = st["ent"], st["STORE_ENT"]
    _compressor_feed_kernel[(T // r + 2 * n,)](
        comp.m, comp.l, comp.acc, ent, comp.keyed_bytes(),
        kv, score, ape, norm_weight, freqs, starts, lens, bt, bt if ring is None else ring, n,
        int(layer_row) * comp.m.stride(0), int(layer_row) * ent.stride(0) if store_ent else 0,
        bt.shape[1], comp.block_size,
        kv.stride(0), ape.stride(0), comp.m.stride(1), comp.m.stride(2),
        ent.stride(1) if store_ent else 0, ent.stride(2) if store_ent else 0, bt.stride(0),
        RATIO=r, W=W, RD=rd, COFF=comp.coff, EPB=comp.entries_per_block, EPS=eps,
        ROTATE=rotate, FP4_BLOCK=fp4_block, LOG2W=W.bit_length() - 1, HSCALE=W ** -0.5,
        TB=min(r, 16 if W <= 128 else 8), RING=ring is not None,
        **_store_kwargs(st),
        num_warps=8,
    )


def _merge(m0, l0, a0, m1, l1, a1):
    """Two online-softmax states -> one (`_absorb_many`'s non-reset rule)."""
    mm = torch.maximum(m0, m1)
    finite = torch.isfinite(mm)
    z = torch.zeros_like(mm)
    s0 = torch.where(finite, torch.exp(torch.where(finite, m0 - mm, mm)), z)
    s1 = torch.where(finite, torch.exp(torch.where(finite, m1 - mm, mm)), z)
    return mm, l0 * s0 + l1 * s1, a0 * s0 + a1 * s1


def finish_entries_torch(raw: torch.Tensor, js: torch.Tensor, ratio: int,
                         norm_weight: torch.Tensor, eps: float, freqs_cis: torch.Tensor,
                         rd: int, rotate: bool, fp4_block: int = 32,
                         dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """`V4Compressor.finish_entry` for raw entries ``[n, W]`` (fp32 ``acc / l``)
    of entry ids ``js``: round to ``dtype``, RMSNorm with ``norm_weight``, RoPE the
    last ``rd`` dims at position ``j * ratio``, and on a rotating (indexer) lane
    Hadamard + fp4. Returns ``[n, W]`` in ``dtype``. Same op order as the module,
    so with the module's own parameters the two are equal."""
    from tnd.models.deepseek_v4_attention import apply_rotary_emb
    h = raw.to(dtype).float()
    h = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + eps)
    e = (h * norm_weight).to(dtype).unsqueeze(1)                        # [n, 1, W]
    fe = freqs_cis[js.long() * ratio].unsqueeze(1)                      # [n, 1, rd/2]
    e = torch.cat([e[..., :-rd], apply_rotary_emb(e[..., -rd:], fe)], dim=-1)
    if rotate:
        from tnd.kernels.v4_rotate import rotate_activation
        from tnd.models.deepseek_v4_quant import fp4_act_quant
        e = fp4_act_quant(rotate_activation(e), fp4_block)
    return e.reshape(raw.shape[0], -1)


def compressor_feed_torch(comp, layer_row: int, block_table: torch.Tensor,
                          starts, lens, kv: torch.Tensor, score: torch.Tensor,
                          ape: torch.Tensor, norm_weight: torch.Tensor, eps: float,
                          freqs_cis: torch.Tensor, rd: int, rotate: bool,
                          fp4_block: int = 32, dtype: torch.dtype = torch.bfloat16,
                          finish=None) -> None:
    """The torch twin of `compressor_feed`: the same state machine (above
    `feed_fused_on`), vectorised over the entries and blocks of each segment, on
    any device. It is the CPU reference: it reads ``starts`` / ``lens`` back to the
    host and loops over segments.

    ``finish``: the model's finisher ``finish(raw [n, W], freqs [n, 1, rd/2],
    dtype) -> [n, 1, W]`` (`V4Compressor.finish_entry`); None finishes with
    `finish_entries_torch` from ``norm_weight`` / ``eps`` / ``rd`` / ``rotate``.
    """
    bt, starts, lens = _segment_args(block_table, starts, lens)
    p_list = [int(v) for v in starts.tolist()]
    s_list = [int(v) for v in lens.tolist()]
    if sum(max(v, 0) for v in s_list) > kv.shape[0]:
        raise ValueError(f"segments hold {sum(s_list)} rows, kv has {kv.shape[0]}")
    r = comp.ratio
    if finish is None:
        def fin(raw, js):
            return finish_entries_torch(raw, js, r, norm_weight, eps, freqs_cis, rd,
                                        rotate, fp4_block, dtype)
    else:
        def fin(raw, js):
            return finish(raw, freqs_cis[js * r].unsqueeze(1), dtype).reshape(raw.shape[0], -1)
    ape_f = ape.float()
    row0 = 0
    for seg, (p, s) in enumerate(zip(p_list, s_list)):
        if s <= 0:
            continue
        kv_s = kv[row0:row0 + s].float()
        sc_s = score[row0:row0 + s].float() + ape_f[(torch.arange(s, device=kv.device) + p) % r]
        row0 += s
        _feed_segment_torch(comp, layer_row, bt[seg], p, s, kv_s, sc_s, fin)


def _feed_segment_torch(comp, layer_row, bt_row, p, s, kv, sc, fin) -> None:
    """One segment of `compressor_feed_torch`. ``kv`` / ``sc`` ``[s, coff * W]``
    fp32, ``sc`` with ``ape`` added."""
    r, W, bs, coff = comp.ratio, comp.width, comp.block_size, comp.coff
    dev = kv.device
    end = p + s
    jlo = p // r
    overlap = coff == 2
    c0 = p > 0 if overlap else p % r != 0
    c1 = overlap and p > 0 and p % r != 0
    btl = bt_row.reshape(-1).long()
    cols = btl.numel()
    if (end - 1) // bs >= cols:
        raise IndexError(f"position {end - 1} needs block index {(end - 1) // bs} but the "
                         f"block table row has {cols} entries")
    # (`_ra`: the ring address of a block -- the block itself, or with a
    # per-request HCA ring the request's bank, `V4PagedCompressor.ring_bind`)
    prev = comp._ra(btl[min(max(p - 1, 0) // bs, cols - 1)])
    # THE CARRIED STATE, read before anything is written (the block of token p-1 is
    # the first block written whenever p is not block-aligned).
    seeds = {}
    if c0:
        seeds[jlo] = tuple(t[layer_row, prev, jlo % coff].clone()
                           for t in (comp.m, comp.l, comp.acc))
    if c1:
        seeds[jlo + 1] = tuple(t[layer_row, prev, (jlo + 1) % 2].clone()
                               for t in (comp.m, comp.l, comp.acc))
    ar = torch.arange(r, device=dev)

    def until(js, es):
        """`state(j, e)` for entries ``js`` [n] and cut tokens ``es`` [n]."""
        n = js.numel()
        m = torch.full((n, W), float("-inf"), device=dev)
        l = torch.zeros((n, W), device=dev)
        a = torch.zeros((n, W), device=dev)
        for jj, (sm, sl, sa) in seeds.items():
            hit = (js == jj).view(n, 1)
            m = torch.where(hit, sm, m)
            l = torch.where(hit, sl, l)
            a = torch.where(hit, sa, a)
        if overlap:
            parts = (((js - 1) * r, js * r, slice(0, W)), (js * r, (js + 1) * r, slice(W, 2 * W)))
        else:
            parts = ((js * r, (js + 1) * r, slice(0, W)),)
        for lo, hi, c in parts:
            lo = lo.clamp(min=p)
            hi = torch.minimum(hi, es)
            t = lo.view(n, 1) + ar.view(1, r)                             # every range sits in one window
            ok = (t < hi.view(n, 1)).unsqueeze(-1)                         # [n, r, 1]
            li = (t - p).clamp(0, s - 1)
            kw, sw = kv[li][..., c], sc[li][..., c]                        # [n, r, W]
            mb = torch.where(ok, sw, torch.full_like(sw, float("-inf"))).amax(dim=1)
            w = torch.where(ok & torch.isfinite(mb).unsqueeze(1),
                            torch.exp(sw - mb.unsqueeze(1)), torch.zeros_like(sw))
            lb = w.sum(dim=1)
            ab = (torch.where(ok, kw, torch.zeros_like(kw)) * w).sum(dim=1)
            m, l, a = _merge(m, l, a, mb, lb, ab)
        return m, l, a

    # entries jlo .. end//r - 1 close in the segment
    js = torch.arange(jlo, end // r, device=dev)
    if js.numel():
        _m, l, a = until(js, torch.full_like(js, end))
        raw = torch.where(l > 0, a / torch.where(l > 0, l, torch.ones_like(l)), torch.zeros_like(a))
        vec = fin(raw, js)
        blocks = btl[((js * r) // bs).clamp(max=cols - 1)]
        comp.entries[layer_row, blocks, js % comp.entries_per_block] = vec.to(comp.entries.dtype)
        comp._mark_indexer_keyed(blocks)
    # every touched block's ring as of min(its end, end)
    bi = torch.arange(p // bs, (end - 1) // bs + 1, device=dev)
    es = torch.clamp((bi + 1) * bs, max=end)
    ja = es // r
    blocks = comp._ra(btl[bi.clamp(max=cols - 1)])
    ring = [(ja, ja % coff)] + ([(ja + 1, (ja + 1) % 2)] if overlap else [])
    states = [(slot, until(jj, es)) for jj, slot in ring]
    # A per-request ring is one address for the segment's first and last block,
    # so only the last block's state is stored: the one open at the segment's end.
    keep = slice(-1, None) if comp.ring_of is not None else slice(None)
    for slot, (m, l, a) in states:
        comp.m[layer_row, blocks[keep], slot[keep]] = m[keep]
        comp.l[layer_row, blocks[keep], slot[keep]] = l[keep]
        comp.acc[layer_row, blocks[keep], slot[keep]] = a[keep]
