"""The indexer score on Blackwell's 5th-generation tensor cores (sm_100+): the prompt step's
(`index_score_tc`) and the selecting decode step's (`index_score_decode_tc`).

Same score as `tnd.kernels.v4_index_score.index_score_prompt`'s Triton kernel::

    score[t, n] = sum_h relu(q[t, h] . k[n]) * w[t, h]      (-inf where t may not see n)

`_score_tc_kernel` (Gluon): one program = 2 query rows x 64 heads (the MMA's N of
128) against a run of 128-key tiles (the MMA's M). The key tiles arrive by TMA two
tiles ahead. Each tile's product lands in one tensor-memory accumulator; the warps
read it into registers, issue the next tile's MMA into the same columns, and run the
epilogue (ReLU, head weight, head sum, mask, store) while the tensor core works.
What made it faster than the Triton kernel, measured on a B300 at 8,192 rows x
2,048 entries (us per call, CUDA graph): the head weights held in registers
instead of re-read from shared memory every tile (-35 us), the head sum split into
4 independent FMA chains (-11 us), the next MMA issued between the two rows'
epilogues.

Two operand formats, one kernel (``MX4``):
  * bf16 queries and keys (``tcgen05.mma kind::f16``): today's products, bit for bit.
  * MXFP4 (``kind::mxf4``, e2m1 values + one UE8M0 scale per 32): V4's indexer
    queries (`_index_query_kernel`) and compressed keys (`V4Compressor`,
    ``fp4_act_quant(rotate_activation(...))``) are already e2m1 values times a
    power-of-two scale per 32, stored as bf16. `mx4_pack` recovers codes and
    scales from those bf16 values without changing any value (the block maximum
    is 3, 4 or 6 times the scale, so the recomputed scale is the same or half of
    it and every value stays on the e2m1 grid). The tensor core forms the same
    products exactly and sums them in fp32: the scores differ from the bf16
    kernel's by fp32 summation order only. The queries come packed by the query
    kernel (`index_query_prefill(mx4=True)`, `MX4_ROW` bytes per (token, head));
    the keys are packed per call (`mx4_pack`, ~3.5 us for 4,096 entries).

The FP4 MMA is 4-6x the bf16 rate, but the kernel is bound by the epilogue's
CUDA-core work (2 instructions per (key, row, head)), so FP4 buys ~15 % over the
bf16 form, not 4x.
"""
from __future__ import annotations

import functools

import torch

from tnd.kernels import pdl as _pdl

try:
    import triton
    import triton.language as tl
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon.language.nvidia.blackwell import (
        TensorMemoryLayout, TensorMemoryScalesLayout, allocate_tensor_memory,
        get_tmem_reg_layout, mbarrier, tcgen05_mma, tcgen05_mma_scaled, tma)
    from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
    from tnd.kernels.v4_index_prefill import _e2m1x2

    @gluon.jit
    def gdc_wait():
        """``griddepcontrol.wait`` in a Gluon kernel (`tnd.kernels.pdl.gdc_wait`'s twin: a
        Gluon kernel cannot call a Triton one). A no-op in a kernel launched without PDL."""
        gl.inline_asm_elementwise("griddepcontrol.wait; // dummy $0", "=r", [], dtype=gl.int32,
                                  is_pure=False, pack=1)
    _HAS_GLUON = True
except Exception:  # pragma: no cover - no Triton / a Triton without Gluon's Blackwell API
    _HAS_GLUON = False

# a packed MXFP4 query row (one (token, head) of 128 values): 64 bytes of e2m1 codes,
# 4 UE8M0 scale bytes, 12 bytes of padding so a row is a multiple of 16 bytes (TMA)
MX4_ROW = 80
_H, _D, _BN = 64, 128, 128


@functools.lru_cache(maxsize=None)
def tc_supported(index: int) -> bool:
    """tcgen05 (block-scaled FP4 included) exists on the sm_100 family (B200, B300)
    only; every other GPU, sm_120 included, keeps the Triton kernel."""
    from tnd.kernels import sm100_family
    return _HAS_GLUON and sm100_family(index)


@functools.lru_cache(maxsize=None)
def _sm_count(index: int) -> int:
    return torch.cuda.get_device_properties(index).multi_processor_count


if _HAS_GLUON:

    # ``R`` (the step's row count) only bounds the row mask, constant along the contiguous
    # dim, so its ==1 / %16 classes buy nothing; specialised, each class compiled once more
    # inside a served step (2026-11-24, rank 1, step 3192).
    @triton.jit(do_not_specialize=["R"])
    def _mx4_pack_kernel(x_ptr, code_ptr, scale_ptr, R, stride_x, stride_c, stride_s,
                         D: tl.constexpr, BR: tl.constexpr):
        """bf16 rows on the fp4 grid -> e2m1 codes (2 per byte) + a UE8M0 scale per
        32: `fp4_act_quant`'s scale ``2^ceil(log2(amax / 6))``, recomputed."""
        r = tl.program_id(0) * BR + tl.arange(0, BR)
        ok = r < R
        r64 = r.to(tl.int64)
        x = tl.load(x_ptr + r64[:, None] * stride_x + tl.arange(0, D)[None, :],
                    mask=ok[:, None], other=0.0).to(tl.float32)
        xb = tl.reshape(x, (BR, D // 32, 32))
        amax = tl.maximum(tl.max(tl.abs(xb), axis=2), 6.0 * 1.1754943508222875e-38)
        e = tl.ceil(tl.log2(amax / 6.0))
        lo, hi = tl.split(tl.reshape(xb * (1.0 / tl.exp2(e))[:, :, None], (BR, D // 2, 2)))
        tl.store(code_ptr + r64[:, None] * stride_c + tl.arange(0, D // 2)[None, :],
                 _e2m1x2(lo, hi).to(tl.uint8), mask=ok[:, None])
        tl.store(scale_ptr + r64[:, None] * stride_s + tl.arange(0, D // 32)[None, :],
                 (e.to(tl.int32) + 127).to(tl.uint8), mask=ok[:, None])

    @gluon.jit
    def _head_sum(x, w, BN: gl.constexpr, H: gl.constexpr):
        """``sum_h relu(x[:, h]) * w[h]`` as 4 independent chains of H / 4 FMAs, then
        their sum: one chain of H dependent FMAs waits on the FMA latency."""
        p = gl.reshape(gl.maximum(x, 0.0) * w[None, :], [BN, 4, H // 4])
        return gl.convert_layout(gl.sum(gl.sum(p, axis=2), axis=1), gl.SliceLayout(1, x.type.layout))

    # The step's counts (``S`` rows, ``Kc`` entries, ``kc_rows``, ``q_offset``, the split's
    # ``tiles_per_split``, the score row stride ``stride_ot``) and the per-row lists
    # (``nv_ptr``, ``len_ptr``, row slices of a step's lists) are not specialised. Each is a
    # scalar in a loop bound, a mask or a row base; every store of the epilogue is one fp32 per
    # thread (the TMEM register layout gives a thread one key row), so a %16 class widens no
    # access. Specialised, a served step compiled anew on each class it brought: 24 compiles
    # in the measured cells of the 4x B300 EP4 run on 099c3bd64 (2026-11-24), ``S``, ``Kc``,
    # ``stride_ot``, ``nv_ptr`` and ``tiles_per_split == 1`` against the warm's classes.
    @gluon.jit(do_not_specialize=["nv_ptr", "len_ptr", "S", "Kc", "kc_rows", "q_offset",
                                  "tiles_per_split", "stride_ot"])
    def _score_tc_kernel(q_desc, qs_ptr, qs_stride, k_desc, ks_ptr, w_ptr, nv_ptr, len_ptr, out_ptr,
                         S, Kc, kc_rows, q_offset, ratio, tiles_per_split, stride_wt, stride_ot,
                         H: gl.constexpr, D: gl.constexpr, BN: gl.constexpr,
                         VIS: gl.constexpr, HAVE_LEN: gl.constexpr, MX4: gl.constexpr):
        """Program (i, j, b): query rows ``2i, 2i + 1`` of sequence ``b`` (the
        longest rows first) x key tiles ``j * tiles_per_split ...``. ``VIS``: 1 =
        per-row visible counts ``nv``, 2 = the causal rule (`causal_block_mask`), 0 =
        every entry. Tiles past what both rows see are written ``-inf`` unscored."""
        NW: gl.constexpr = gl.num_warps()
        NQ: gl.constexpr = 2 * H                   # 2 rows x H heads: the MMA's N
        DS: gl.constexpr = D // 32                 # UE8M0 scales per row (MX4)
        b = gl.program_id(2)
        s0 = (gl.num_programs(0) - 1 - gl.program_id(0)) * 2
        lo = gl.program_id(1) * tiles_per_split * BN
        end = gl.minimum(lo + tiles_per_split * BN, Kc)
        ok1 = s0 + 1 < S
        r0 = b * S + s0
        r1 = gl.where(ok1, r0 + 1, r0)
        if VIS == 1:
            nv0 = gl.load(nv_ptr + r0).to(gl.int32)
            nv1 = gl.load(nv_ptr + r1).to(gl.int32)
        elif VIS == 2:
            nv0 = (s0 + 1 + q_offset) // ratio
            nv1 = (s0 + 2 + q_offset) // ratio
            if HAVE_LEN:
                L = gl.load(len_ptr + b)
                nv0 = gl.where(s0 + q_offset < L, gl.minimum(nv0, L // ratio), 0)
                nv1 = gl.where(s0 + 1 + q_offset < L, gl.minimum(nv1, L // ratio), 0)
        else:
            nv0 = Kc
            nv1 = Kc
        nv0 = gl.minimum(nv0, Kc)
        nv1 = gl.where(ok1, gl.minimum(nv1, Kc), 0)
        hi = gl.minimum(gl.maximum(nv0, nv1), end)

        half_l: gl.constexpr = TensorMemoryLayout(block=(BN, H), col_stride=1)
        reg_l: gl.constexpr = get_tmem_reg_layout(gl.float32, (BN, H), half_l, NW)
        row_l: gl.constexpr = gl.SliceLayout(1, reg_l)
        n_ar = gl.arange(0, BN, layout=row_l)
        o0 = out_ptr + r0.to(gl.int64) * stride_ot
        o1 = out_ptr + r1.to(gl.int64) * stride_ot
        if hi > lo:
            n_tiles = gl.cdiv(hi - lo, BN)
            qrow = r0 * H
            krow = b * kc_rows + lo
            KW: gl.constexpr = D // 2 if MX4 else D          # bytes or elements per row
            q_smem = gl.allocate_shared_memory(q_desc.dtype, [NQ, KW], q_desc.layout)
            k_smem = gl.allocate_shared_memory(k_desc.dtype, [2, BN, KW], k_desc.layout)
            bars = gl.allocate_shared_memory(gl.int64, [4, 1], mbarrier.MBarrierLayout())
            for j in gl.static_range(4):        # 0, 1: key tile landed; 2: MMA done; 3: queries
                mbarrier.init(bars.index(j), count=1)
            mbarrier.expect(bars.index(3), q_desc.block_type.nbytes)
            tma.async_copy_global_to_shared(q_desc, [qrow, 0], bars.index(3), q_smem)
            mbarrier.expect(bars.index(0), k_desc.block_type.nbytes)
            tma.async_copy_global_to_shared(k_desc, [krow, 0], bars.index(0), k_smem.index(0))
            if n_tiles > 1:
                mbarrier.expect(bars.index(1), k_desc.block_type.nbytes)
                tma.async_copy_global_to_shared(k_desc, [krow + BN, 0], bars.index(1), k_smem.index(1))
            # ONE accumulator: 128 columns (+ 8 of scales) is a 256-column allocation,
            # so two programs share an SM
            acc_l: gl.constexpr = TensorMemoryLayout(block=(BN, NQ), col_stride=1)
            acc = allocate_tensor_memory(gl.float32, [BN, NQ], acc_l)
            if MX4:
                sc_blk: gl.constexpr = gl.BlockedLayout([1, DS], [32, 1], [NW, 1], [1, 0])
                sc_reg: gl.constexpr = get_tmem_reg_layout(gl.uint8, (BN, DS), TensorMemoryScalesLayout(), NW)
                sr = gl.arange(0, BN, layout=gl.SliceLayout(1, sc_blk))
                sd = gl.arange(0, DS, layout=gl.SliceLayout(0, sc_blk))
                qs = gl.load(qs_ptr + (qrow + sr)[:, None].to(gl.int64) * qs_stride + sd[None, :],
                             mask=(sr < gl.where(ok1, NQ, H))[:, None], other=0)
                qs_t = allocate_tensor_memory(gl.uint8, [NQ, DS], TensorMemoryScalesLayout(),
                                              gl.convert_layout(qs, sc_reg))
                ks_t = allocate_tensor_memory(gl.uint8, [BN, DS], TensorMemoryScalesLayout())
                ks = gl.load(ks_ptr + (krow + sr)[:, None].to(gl.int64) * DS + sd[None, :],
                             mask=(lo + sr < Kc)[:, None], other=0)
                ks_t.store(gl.convert_layout(ks, sc_reg))
                gl.thread_barrier()
            mbarrier.wait(bars.index(3), 0)
            mbarrier.wait(bars.index(0), 0)
            if MX4:
                tcgen05_mma_scaled(k_smem.index(0), q_smem.permute((1, 0)), acc, ks_t, qs_t,
                                   "e2m1", "e2m1", use_acc=False, mbarriers=[bars.index(2)])
                # the next tile's key scales, one iteration early (a global load's
                # latency would otherwise sit between two MMAs)
                ks_nxt = gl.load(ks_ptr + (krow + BN + sr)[:, None].to(gl.int64) * DS + sd[None, :],
                                 mask=(lo + BN + sr < Kc)[:, None], other=0)
            else:
                tcgen05_mma(k_smem.index(0), q_smem.permute((1, 0)), acc, use_acc=False,
                            mbarriers=[bars.index(2)])
            # the head weights stay in registers for the whole loop (re-read from
            # shared memory every tile they cost ~470 cycles of load latency a tile)
            h_ar = gl.arange(0, H, layout=gl.SliceLayout(0, reg_l))
            w0 = gl.load(w_ptr + r0.to(gl.int64) * stride_wt + h_ar)
            w1 = gl.load(w_ptr + r1.to(gl.int64) * stride_wt + h_ar)
            for i in range(n_tiles):
                buf = i % 2
                n = lo + i * BN + n_ar
                inb = n < Kc
                mbarrier.wait(bars.index(2), i & 1)               # MMA i landed
                x0 = acc.slice(0, H).load(reg_l)
                t0 = _head_sum(x0, w0, BN, H)
                gl.store(o0 + n, gl.where(n < nv0, t0, float("-inf")), mask=inb)
                x1 = acc.slice(H, H).load(reg_l)
                if i + 2 < n_tiles:             # key buffer `buf` is free: tile i+2
                    mbarrier.expect(bars.index(buf), k_desc.block_type.nbytes)
                    tma.async_copy_global_to_shared(k_desc, [krow + (i + 2) * BN, 0], bars.index(buf),
                                                    k_smem.index(buf))
                if i + 1 < n_tiles:
                    if MX4:
                        ks_t.store(gl.convert_layout(ks_nxt, sc_reg))
                    gl.thread_barrier()          # every warp has read its rows of tile i
                    mbarrier.wait(bars.index(1 - buf), ((i + 1) // 2) & 1)
                    if MX4:
                        tcgen05_mma_scaled(k_smem.index(1 - buf), q_smem.permute((1, 0)), acc, ks_t,
                                           qs_t, "e2m1", "e2m1", use_acc=False,
                                           mbarriers=[bars.index(2)])
                    else:
                        tcgen05_mma(k_smem.index(1 - buf), q_smem.permute((1, 0)), acc,
                                    use_acc=False, mbarriers=[bars.index(2)])
                if MX4:
                    nr = (i + 2) * BN + sr
                    ks_nxt = gl.load(ks_ptr + (krow + nr)[:, None].to(gl.int64) * DS + sd[None, :],
                                     mask=(lo + nr < Kc)[:, None], other=0)
                t1 = _head_sum(x1, w1, BN, H)
                gl.store(o1 + n, gl.where(n < nv1, t1, float("-inf")), mask=inb & ok1)
            for j in gl.static_range(4):
                mbarrier.invalidate(bars.index(j))
        ninf = gl.full([BN], float("-inf"), gl.float32, layout=row_l)
        for n0 in range(gl.maximum(lo, gl.cdiv(hi, BN) * BN), end, BN):
            n = n0 + n_ar
            inb = n < Kc
            gl.store(o0 + n, ninf, mask=inb)
            gl.store(o1 + n, ninf, mask=inb & ok1)


    @gluon.jit
    def _low_key(t, n, row_l: gl.constexpr, BN: gl.constexpr):
        """`tnd.dsa_index.low_index_key` of fp32 scores ``t`` at entries ``n``: the -0.0
        fold as a select, the order-preserving flip, the lower entry in the low word."""
        t = gl.where(t == 0.0, 0.0, t)
        bits = t.to(gl.int32, bitcast=True)
        bits = gl.where(bits < 0, bits ^ 0x7FFFFFFF, bits).to(gl.int64)
        lo = gl.full([BN], 4294967295, gl.int64, layout=row_l) - n.to(gl.int64)
        return (bits << 32) + lo

    @gluon.jit
    def _decode_gather(k_desc, x, bar, dst0, dst1, BN: gl.constexpr, DH: gl.constexpr):
        """One key tile: the ``BN`` arena rows ``x`` by TMA gather, as two half rows of
        ``DH`` bf16 (128 bytes, one swizzle row each)."""
        mbarrier.expect(bar, BN * DH * 4)
        tma.async_gather(k_desc, x, 0, bar, dst0)
        tma.async_gather(k_desc, x, DH, bar, dst1)

    # The lane width ``Kc``, the split count and the row strides that equal ``Kc`` change
    # with the step; ``ids_ptr`` / ``nv_ptr`` may be row slices of a step's plan. The id loads
    # are masked by the row's visible count (read from memory, so no %16 class reaches the
    # mask) and every store is one value per thread: no access widens on these classes. A
    # captured graph launches this kernel at power-of-two lane widths, an eager step at the
    # step's own width; specialised, the eager step compiled anew (099c3bd64 EP4 run: 7
    # compiles, both ``KEY`` forms). Unspecialised, the graphs' compiles serve it.
    @gluon.jit(do_not_specialize=["ids_ptr", "nv_ptr", "Kc", "n_split", "stride_ib",
                                  "stride_ob"])
    def _score_decode_tc_kernel(q_desc, k_desc, ids_ptr, nv_ptr, w_ptr, out_ptr, Kc, n_split,
                                stride_ib, stride_wb, stride_ob,
                                H: gl.constexpr, D: gl.constexpr, BN: gl.constexpr, NB: gl.constexpr,
                                KEY: gl.constexpr = True, PDL: tl.constexpr = False):
        """Program (b, split): decode row ``b``'s share of its visible key tiles.

        The row's ``[H, D]`` query sits in shared memory; key tile ``i`` (``BN``
        entries, gathered by flat id) is ``NB`` tiles ahead by TMA. Its product
        ``[BN, H]`` lands in one of two tensor-memory accumulators, so the MMA of
        tile ``i + 1`` runs while the warps run tile ``i``'s epilogue (ReLU, head
        weight, head sum, the int64 top-k key). Entries at or past ``nv[b]`` get the
        key of -inf; the splits share the row's tail past its last visible tile.
        ``KEY`` False: the fp32 score itself, ``-0.0`` folded to ``+0.0`` and ``-inf``
        at or past ``nv[b]`` (`topk_flat_wide`'s input, lanes wider than 16,384)."""
        if PDL:            # before any load or store (`tnd.kernels.pdl`)
            gdc_wait()
        NW: gl.constexpr = gl.num_warps()
        DH: gl.constexpr = D // 2
        b = gl.program_id(0)
        sp = gl.program_id(1)
        nv = gl.minimum(gl.load(nv_ptr + b).to(gl.int32), Kc)
        nt_real = gl.cdiv(nv, BN)
        per = gl.cdiv(nt_real, n_split)
        t_lo = sp * per
        t_hi = gl.minimum(t_lo + per, nt_real)
        acc_l: gl.constexpr = TensorMemoryLayout(block=(BN, H), col_stride=1)
        reg_l: gl.constexpr = get_tmem_reg_layout(gl.float32, (BN, H), acc_l, NW)
        row_l: gl.constexpr = gl.SliceLayout(1, reg_l)
        n_ar = gl.arange(0, BN, layout=row_l)
        orow = out_ptr + b.to(gl.int64) * stride_ob
        if t_hi > t_lo:
            n_tiles = t_hi - t_lo
            q_smem = gl.allocate_shared_memory(q_desc.dtype, [2, H, DH], q_desc.layout)
            k_smem = gl.allocate_shared_memory(k_desc.dtype, [2 * NB, BN, DH], k_desc.layout)
            kbar = gl.allocate_shared_memory(gl.int64, [NB, 1], mbarrier.MBarrierLayout())
            mbar = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
            qbar = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
            for j in gl.static_range(NB):
                mbarrier.init(kbar.index(j), count=1)
            for j in gl.static_range(2):
                mbarrier.init(mbar.index(j), count=1)
            mbarrier.init(qbar.index(0), count=1)
            mbarrier.expect(qbar.index(0), 2 * q_desc.block_type.nbytes)
            tma.async_copy_global_to_shared(q_desc, [b * H, 0], qbar.index(0), q_smem.index(0))
            tma.async_copy_global_to_shared(q_desc, [b * H, DH], qbar.index(0), q_smem.index(1))
            # the gather's row-id layout (4 ids a thread, as TMA gather4 takes them)
            id_l: gl.constexpr = gl.SliceLayout(0, gl.BlockedLayout([1, 4], [32, 1], [1, NW], [1, 0]))
            id_ar = gl.arange(0, BN, layout=id_l)
            irow = ids_ptr + b.to(gl.int64) * stride_ib
            for p in gl.static_range(NB):
                if p < n_tiles:
                    jp = (t_lo + p) * BN
                    xp = gl.load(irow + jp + id_ar, mask=jp + id_ar < nv, other=0).to(gl.int32)
                    _decode_gather(k_desc, xp, kbar.index(p), k_smem.index(2 * p),
                                   k_smem.index(2 * p + 1), BN, DH)
            # the ids of the next tile to gather, loaded one iteration before they are needed
            jn = (t_lo + NB) * BN
            x_pre = gl.load(irow + jn + id_ar, mask=jn + id_ar < nv, other=0).to(gl.int32)
            acc0 = allocate_tensor_memory(gl.float32, [BN, H], acc_l)
            acc1 = allocate_tensor_memory(gl.float32, [BN, H], acc_l)
            h_ar = gl.arange(0, H, layout=gl.SliceLayout(0, reg_l))
            w = gl.load(w_ptr + b.to(gl.int64) * stride_wb + h_ar)
            mbarrier.wait(qbar.index(0), 0)
            mbarrier.wait(kbar.index(0), 0)
            tcgen05_mma(k_smem.index(0), q_smem.index(0).permute((1, 0)), acc0, use_acc=False)
            tcgen05_mma(k_smem.index(1), q_smem.index(1).permute((1, 0)), acc0, use_acc=True,
                        mbarriers=[mbar.index(0)])
            for i in range(n_tiles):
                a = i % 2
                mbarrier.wait(mbar.index(a), (i // 2) & 1)      # MMA i done: its acc, its key buffer
                sb = i % NB
                if i + NB < n_tiles:
                    _decode_gather(k_desc, x_pre, kbar.index(sb), k_smem.index(2 * sb),
                                   k_smem.index(2 * sb + 1), BN, DH)
                    j1 = (t_lo + i + NB + 1) * BN
                    x_pre = gl.load(irow + j1 + id_ar, mask=j1 + id_ar < nv, other=0).to(gl.int32)
                if a == 0:
                    xa = acc0.load(reg_l)
                else:
                    xa = acc1.load(reg_l)
                gl.thread_barrier()                              # every warp has read acc a
                if i + 1 < n_tiles:
                    s1 = (i + 1) % NB
                    mbarrier.wait(kbar.index(s1), ((i + 1) // NB) & 1)
                    if a == 0:
                        tcgen05_mma(k_smem.index(2 * s1), q_smem.index(0).permute((1, 0)), acc1,
                                    use_acc=False)
                        tcgen05_mma(k_smem.index(2 * s1 + 1), q_smem.index(1).permute((1, 0)), acc1,
                                    use_acc=True, mbarriers=[mbar.index(1)])
                    else:
                        tcgen05_mma(k_smem.index(2 * s1), q_smem.index(0).permute((1, 0)), acc0,
                                    use_acc=False)
                        tcgen05_mma(k_smem.index(2 * s1 + 1), q_smem.index(1).permute((1, 0)), acc0,
                                    use_acc=True, mbarriers=[mbar.index(0)])
                t = _head_sum(xa, w, BN, H)
                n = (t_lo + i) * BN + n_ar
                t = gl.where(n < nv, t, float("-inf"))
                if KEY:
                    gl.store(orow + n, _low_key(t, n, row_l, BN), mask=n < Kc)
                else:
                    gl.store(orow + n, gl.where(t == 0.0, 0.0, t), mask=n < Kc)
            for j in gl.static_range(NB):
                mbarrier.invalidate(kbar.index(j))
            for j in gl.static_range(2):
                mbarrier.invalidate(mbar.index(j))
            mbarrier.invalidate(qbar.index(0))
        ninf = gl.full([BN], float("-inf"), gl.float32, layout=row_l)
        for tt in range(nt_real + sp, gl.cdiv(Kc, BN), n_split):
            n = tt * BN + n_ar
            if KEY:
                gl.store(orow + n, _low_key(ninf, n, row_l, BN), mask=n < Kc)
            else:
                gl.store(orow + n, ninf, mask=n < Kc)


def mx4_pack(x: torch.Tensor):
    """``x [..., D]`` bf16 whose rows are `fp4_act_quant` outputs (block 32) ->
    ``(codes [R, D/2], scales [R, D/32])`` uint8, ``R`` the rows of ``x``."""
    D = x.shape[-1]
    x2 = x.reshape(-1, D)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    R = x2.shape[0]
    codes = torch.empty((R, D // 2), device=x.device, dtype=torch.uint8)
    scales = torch.empty((R, D // 32), device=x.device, dtype=torch.uint8)
    if R:
        _mx4_pack_kernel[(triton.cdiv(R, 64),)](x2, codes, scales, R, x2.stride(0), D // 2, D // 32,
                                                 D=D, BR=64, num_warps=4)
    return codes, scales


def index_score_tc(q2: torch.Tensor, keys: torch.Tensor, w: torch.Tensor, out: torch.Tensor,
                   b: int, S: int, Kc: int, vis: int, nv: torch.Tensor, lens: torch.Tensor,
                   have_len: bool, q_offset: int, ratio: int) -> torch.Tensor:
    """`index_score_prompt`'s launch on sm_100+. ``q2``: ``[b*S, H, D]`` bf16, or the
    packed MXFP4 queries ``[b*S, H, MX4_ROW]`` uint8 (`index_query_prefill(mx4=True)`),
    which put the keys on the FP4 path too (packed here). ``keys`` ``[b, Kc, D]`` or
    ``[Kc, D]`` bf16, ``w`` ``[b*S, H]`` fp32, ``out`` ``[b*S, Kc]`` fp32."""
    T, H = q2.shape[0], q2.shape[1]
    mx4 = q2.dtype == torch.uint8
    D = keys.shape[-1]
    BN = _BN
    k2 = keys.reshape(-1, D)
    if mx4:
        kc, ks = mx4_pack(k2)                     # [b*Kc, D/2], [b*Kc, D/32]
        lay = gl.NVMMASharedLayout(swizzle_byte_width=64, element_bitwidth=8, rank=2)
        qf = q2.reshape(T * H, MX4_ROW)
        q_desc = TensorDescriptor(qf, [T * H, D // 2], [MX4_ROW, 1], [2 * H, D // 2], lay)
        qs, qs_stride = qf[:, D // 2:], MX4_ROW
        k_desc = TensorDescriptor.from_tensor(kc, [BN, D // 2], lay)
    else:
        lay = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2)
        k2 = k2 if k2.is_contiguous() else k2.contiguous()
        q_desc = TensorDescriptor.from_tensor(q2.reshape(T * H, D), [2 * H, D], lay)
        k_desc = TensorDescriptor.from_tensor(k2, [BN, D], lay)
        qs, qs_stride, ks = out, 0, out           # unread without MX4
    row_progs = triton.cdiv(S, 2)
    tiles = triton.cdiv(Kc, BN)
    split = max(1, min(tiles, triton.cdiv(2 * _sm_count(q2.device.index or 0), b * row_progs)))
    per = triton.cdiv(tiles, split)
    _score_tc_kernel[(row_progs, triton.cdiv(tiles, per), b)](
        q_desc, qs, qs_stride, k_desc, ks, w, nv, lens, out, S, Kc, Kc if keys.dim() == 3 else 0,
        int(q_offset), max(int(ratio), 1), per, w.stride(0), out.stride(0),
        H=H, D=D, BN=BN, VIS=vis, HAVE_LEN=have_len, MX4=mx4, num_warps=4)
    return out


def decode_tc_ok(q: torch.Tensor, entries_flat: torch.Tensor) -> bool:
    """Whether `index_score_decode_tc` takes this decode score: sm_100+, bf16 keys of
    128 dims (two 128-byte half rows), 16..256 heads in steps of 16."""
    H, D = q.shape[-2], q.shape[-1]
    # a packed lane read in place (`mx4_pages`) is not a bf16 table: never tcgen05's
    return (q.is_cuda and isinstance(entries_flat, torch.Tensor)
            and entries_flat.dtype == torch.bfloat16 and D == 128 and entries_flat.shape[-1] == D
            and H % 16 == 0 and 16 <= H <= 256 and tc_supported(q.device.index or 0))


def index_score_decode_tc(q: torch.Tensor, entries_flat: torch.Tensor, ids: torch.Tensor,
                          n_vis: torch.Tensor, head_weights: torch.Tensor,
                          as_key: bool = True) -> torch.Tensor:
    """The selecting decode step's indexer score on tcgen05: the int64 top-k keys
    `index_score_gathered(q, entries_flat, ids, head_weights, valid=arange(Kc) < n_vis)`
    returns, for `tnd.kernels.v4_index_score.topk_flat_from_keys`.

    ``q`` ``[B, H, D]`` bf16, ``entries_flat`` ``[N, D]`` bf16 (the lane's arena),
    ``ids`` ``[B, Kc]`` int64 flat ids, ``n_vis`` ``[B]`` (entry ``j`` of row ``b`` is
    visible when ``j < n_vis[b]``, the plan's ``n_comp``), ``head_weights`` ``[B, H]``.
    Static shapes, no host read: capturable.

    The Triton kernel ran tensor cores on 2 warps per 64-entry tile and read the keys
    at ~2.4 TB/s; here 4 warps take one row's run of 128-entry tiles, the keys come by
    TMA gather two tiles ahead, and two tensor-memory accumulators let the next MMA run
    under the epilogue. B300, 64 heads x 128, 4,096-entry lane, ~2,800 visible entries a
    row, CUDA graph, us per call, Triton 64 x 2 -> this kernel: 128 rows 38.0 -> 21.4,
    100 rows 24.0 -> 20.4, 64 rows 20.4 -> 11.9, 16 rows 7.2 -> 6.2, 1 row 3.5 -> 4.0
    (scratchpad bench_dec_tc.py, 2026-11-04). The values are on V4's fp4 grid, so the
    products are exact either way; the fp32 sums run in another order, so a score can
    move in its last bits (the top-512 sets equalled the Triton kernel's on every row
    of those cases).

    ``as_key=False``: the fp32 ``[B, Kc]`` score instead of the key, ``-inf`` at or past
    ``n_vis[b]``, ``-0.0`` folded -- what `index_score_gathered(..., valid=, as_key=False)`
    returns, for `topk_flat_wide` on lanes wider than `TOPK_FLAT_MAX_KC`. Those lanes
    took the Triton kernel until 2026-11-21: 0.61 ms of a 10.1 ms decode step at 4 rows x
    204,800 tokens on 1x B200 (21 CSA layers, `benchmarks/bench_v4_deep_census.py`),
    where 4 rows give it 4 x 1,024 programs of 2 warps that each re-read the row's query
    (row G1). Unmeasured on this kernel."""
    B, H, D = q.shape
    Kc = ids.shape[1]
    out = torch.empty((B, Kc), device=q.device, dtype=torch.int64 if as_key else torch.float32)
    if B == 0 or Kc == 0:
        return out
    lay = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2)
    q2 = q.reshape(B * H, D)
    q2 = q2 if q2.is_contiguous() else q2.contiguous()
    e = entries_flat if entries_flat.is_contiguous() else entries_flat.contiguous()
    q_desc = TensorDescriptor.from_tensor(q2, [H, D // 2], lay)
    k_desc = TensorDescriptor(e, list(e.shape), [D, 1], [1, D // 2], lay)
    ids = ids if ids.stride(-1) == 1 else ids.contiguous()
    hw = head_weights.to(torch.float32)
    hw = hw if hw.stride(-1) == 1 else hw.contiguous()
    nv = n_vis if n_vis.is_contiguous() else n_vis.contiguous()
    BN = _BN
    # Two programs fit an SM (80 KB of shared memory each). One wave: the rows' visible
    # tiles split over floor(2 * SMs / B) programs a row (128 rows: 2, 64: 4, 16: 18).
    split = max(1, min(triton.cdiv(Kc, BN), (2 * _sm_count(q.device.index or 0)) // B))
    _score_decode_tc_kernel[(B, split)](
        q_desc, k_desc, ids, nv, hw, out, Kc, split, ids.stride(0), hw.stride(0), out.stride(0),
        H=H, D=D, BN=BN, NB=2, KEY=bool(as_key), num_warps=4, **_pdl.kw(q.device))
    return out
