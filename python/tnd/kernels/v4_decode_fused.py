"""Fused kernels for the V4 decode step.

Every kernel here replaces a run of small torch ops in the decode path with ONE
launch. The torch ops stay in the model and are the reference: each kernel's test
runs both and compares. ``TND_V4_FUSED=0`` selects the torch path everywhere.

Numerics: each kernel repeats the torch path's casts (fp32 math, bf16 round-trips
where the torch code rounded), so the two agree to the last bit except where a
reduction's summation order differs (a sum over 4096 or 16384 fp32 values).
"""
from __future__ import annotations

import os

import os

import torch
from tnd.fp_bits import pow2_from_exponent  # 2**e without NVRTC (torch.exp2 is run-time compiled)

from tnd.kernels import pdl as _pdl

try:
    import triton
    import triton.language as tl
    from tnd.kernels.pdl import gdc_wait          # `if PDL: gdc_wait()` (phase P)
    HAVE_TRITON = True
except Exception:                                    # pragma: no cover
    HAVE_TRITON = False

# Triton's CPU interpreter (TRITON_INTERPRET=1 -- /kernel-preflight's gate 1,
# the one way this repo runs a Triton kernel without a GPU) cannot resolve
# libdevice.log1p: it silently returns None instead of raising, found via
# _gate_select_kernel's own sqrtsoftplus branch (tests/test_v4_decode_fused.py's
# GateSelectRawSoftmaxTest, which calls that branch directly -- its only other
# caller, MoeGlueTest, needs real CUDA and is skipped in that same container).
# _INTERP gates the one line that needs a substitute; every other kernel in
# this file is unaffected.
_INTERP = os.environ.get("TRITON_INTERPRET") == "1"

_NEG_INF = float("-inf")


def _ceil_div(n: int, block: int) -> int:
    """`triton.cdiv` without the import: `mx4_gather_swiglu` and
    `mx4_gather_swiglu_quant` are also called on a CPU-only host, by the dispatch
    tests in tests/test_v4_decode_fused.py, where Triton is absent."""
    return -(-n // block)


def fused_enabled() -> bool:
    return os.environ.get("TND_V4_FUSED", "1") == "1" and HAVE_TRITON


def prefill_fused_on() -> bool:
    """`TND_V4_FUSED_PREFILL` (default 1): the decode kernels (mHC step, q/kv/o
    paths) in the batched prefill too. Measured 2026-09-14 on a B300 (ladder v94):
    a 512-token prefill 314 -> 268 ms and 14,866 -> 11,083 launches, 2,048 tokens
    700 -> 454 ms, a ragged 23-prompt wave 1,774 -> 987 ms; served c32/64/128
    659/877/1,089 -> 736/1,132/1,391 gen tok/s. `0` keeps the torch prefill path,
    which stays the reference the tests compare against."""
    return fused_enabled() and os.environ.get("TND_V4_FUSED_PREFILL", "1") == "1"


def part_on(name: str) -> bool:
    """`TND_V4_FUSED_PARTS` narrows the fusion to a comma list of parts
    (comp, hc, qkvo, moe, ids) -- for bisecting a model-level mismatch. Default: all."""
    if not fused_enabled():
        return False
    parts = os.environ.get("TND_V4_FUSED_PARTS", "all")
    return parts == "all" or name in parts.split(",")


def fp8_group(width: int, rope: int) -> int | None:
    """The scale group ``G`` the fused compressor writers round and store an entry's
    fp8 dims with (`_fp8_round`, `_fp8_page_store`): 64, or the whole payload when it
    is narrower (`tnd.kv_spec.fp8_page_row_bytes`). None when the kernels cannot: a
    width that is not a power of two, no RoPE tail, a payload that does not split
    into power-of-two groups, or a tail that is not whole groups."""
    w, rd = int(width), int(rope)
    pay = w - rd
    if w <= 0 or w & (w - 1) or rd <= 0 or pay <= 0:
        return None
    g = pay if pay < 64 else 64
    if pay % g or g & (g - 1) or rd % g:
        return None
    return g


def entry_store_args(comp, layer_row: int, rotate: bool, kernel: str,
                     fp8_round: bool = False, rd: int | None = None) -> dict:
    """How a fused compressor writer stores a finished entry into ``comp``'s arena:
    the kernel arguments ``ent`` / ``mx`` / ``base_x`` / ``stride_xb`` (the entry
    pointer, and the page pointer with its layer offset and block stride) and the
    constexprs ``MX4`` / ``STORE_ENT`` / ``FP8R`` / ``FP8P`` / ``G`` / ``DS`` / ``SROW``.

    * native lane: bf16 entries (``STORE_ENT``); the indexer lane's MXFP4 copy too
      when it has one (``MX4``, filled by the caller);
    * MXFP4 lane (indexer keys, ``rotate``): MXFP4 pages only;
    * FP8-page lane (attention entries): FlashMLA V4 pages only (``FP8P``), the entry
      first rounded the reference's way (``FP8R``), so the page holds exactly the
      value the model attends;
    * ``fp8_round`` on a native lane (``TND_V4_KV_FP8=1``): bf16 entries, rounded.

    Raises NotImplementedError for a lane format or geometry no kernel stores; the
    gates (`v4_compress_prefill._fused_store_ok`) keep those callers on torch."""
    packed = getattr(comp, "packed", None)
    st = dict(ent=comp.entries, mx=None, base_x=0, stride_xb=0, MX4=False, STORE_ENT=True,
              FP8R=False, FP8P=False, G=64, DS=1, SROW=8)
    fmt = None if packed is None else packed.format
    need_round = bool(fp8_round) or fmt == "fp8_page"
    if need_round:
        if rotate:
            raise NotImplementedError(f"{kernel}: fp8 rounding of a rotating (indexer) lane")
        rope = int(packed.rope if fmt == "fp8_page" else rd if rd is not None else 0)
        g = fp8_group(comp.width, rope)
        if g is None:
            raise NotImplementedError(f"{kernel}: no fp8 tile for width {comp.width}, "
                                      f"rope {rope}")
        st.update(FP8R=True, G=g)
    if fmt is None:
        return st
    from tnd.kv_storage import count_fused_store
    data = packed.data
    if fmt == "mxfp4" and rotate:
        st.update(ent=data, mx=data, base_x=int(layer_row) * data.stride(0),
                  stride_xb=data.stride(1), MX4=True, STORE_ENT=False)
    elif fmt == "fp8_page" and not rotate:
        if packed.rope_dtype != torch.bfloat16 or packed.scale_row & (packed.scale_row - 1):
            raise NotImplementedError(f"{kernel}: an fp8 page with a {packed.rope_dtype} tail "
                                      f"or a {packed.scale_row}-byte scale row")
        st.update(ent=data, mx=data, base_x=int(layer_row) * data.stride(0),
                  stride_xb=data.stride(1), STORE_ENT=False, FP8P=True,
                  DS=packed.data_stride, SROW=packed.scale_row)
    else:
        raise NotImplementedError(f"{kernel}: a {fmt} lane has no fused store")
    count_fused_store(packed.name, kernel)
    return st


def _real_freqs(freqs_cis: torch.Tensor) -> torch.Tensor:
    """``[P, rd/2]`` complex -> ``[P, rd/2, 2]`` fp32 (cos, sin), a view."""
    if not freqs_cis.is_contiguous() or freqs_cis.dtype != torch.complex64:
        raise ValueError(f"rope table must be a contiguous complex64 [P, rd/2] tensor, got "
                         f"{freqs_cis.dtype} strides {freqs_cis.stride()}")
    return torch.view_as_real(freqs_cis)


if HAVE_TRITON:

    @triton.jit
    def _rope_all_pairs(x, cos, sin):
        """Rotate the interleaved pairs of a [N] fp32 vector with per-pair
        (cos, sin) of length N/2. Pairs that must not rotate get (1, 0)."""
        x2 = tl.reshape(x, (x.shape[0] // 2, 2))
        re, im = tl.split(x2)
        ore = re * cos - im * sin
        oim = re * sin + im * cos
        return tl.reshape(tl.join(ore, oim), (x.shape[0],))

    @triton.jit
    def _hadamard(y, D: tl.constexpr, LOG2D: tl.constexpr):
        """Walsh-Hadamard butterfly over a [D] fp32 vector, same op order as
        `tnd.kernels.v4_rotate.hadamard_transform` (a+b, a-b per pass)."""
        for i in tl.static_range(LOG2D):
            y3 = tl.reshape(y, (D // (2 << i), 2, 1 << i))
            y3 = tl.permute(y3, (0, 2, 1))          # [D/(2h), h, 2]
            a, b = tl.split(y3)
            y3 = tl.join(a + b, a - b)              # [D/(2h), h, 2]
            y3 = tl.permute(y3, (0, 2, 1))          # [D/(2h), 2, h]
            y = tl.reshape(y3, (D,))
        return y

    @triton.jit
    def _fp4_round_trip(x, D: tl.constexpr, FP4_BLOCK: tl.constexpr):
        """`deepseek_v4_quant.fp4_act_quant` on a [D] fp32 vector: power-of-two
        scale per FP4_BLOCK, e2m1 nearest with ties to even code."""
        xb = tl.reshape(x, (D // FP4_BLOCK, FP4_BLOCK))
        amax = tl.max(tl.abs(xb), axis=1)
        amax = tl.maximum(amax, 6.0 * 1.1754943508222875e-38)      # 6 * 2**-126
        scale = tl.exp2(tl.ceil(tl.log2(amax / 6.0)))
        v = tl.minimum(tl.maximum(xb / scale[:, None], -6.0), 6.0)
        mag = tl.abs(v)
        # nearest of {0, .5, 1, 1.5, 2, 3, 4, 6}; midpoints .25 .75 1.25 1.75 2.5 3.5 5
        # ties go to the EVEN code: 0, 1, 2, 4 (codes 0 2 4 6)
        q = tl.where(mag < 0.25, 0.0,
            tl.where(mag < 0.75, 0.5,
            tl.where(mag < 1.25, 1.0,
            tl.where(mag < 1.75, 1.5,
            tl.where(mag < 2.5, 2.0,
            tl.where(mag < 3.5, 3.0,
            tl.where(mag < 5.0, 4.0, 6.0)))))))
        q = tl.where(mag == 0.25, 0.0, q)
        q = tl.where(mag == 0.75, 1.0, q)
        q = tl.where(mag == 1.25, 1.0, q)
        q = tl.where(mag == 1.75, 2.0, q)
        q = tl.where(mag == 2.5, 2.0, q)
        q = tl.where(mag == 3.5, 4.0, q)
        q = tl.where(mag == 5.0, 4.0, q)
        q = tl.where(v < 0, -q, q)
        return tl.reshape(q * scale[:, None], (D,))

    @triton.jit
    def _fp4_round_trip_e4m3(x, D: tl.constexpr, FP4_BLOCK: tl.constexpr):
        """`deepseek_v4_quant.fp4_act_quant_e4m3` on a [D] fp32 vector (DeepSeek-V4.1's
        compressed entries): the scale is ``amax / 6`` rounded to e4m3 (not a power of
        two), ``amax`` floored at ``6 * 2**-9``; values to the e2m1 grid, ties to the
        even code, as `_fp4_round_trip`."""
        xb = tl.reshape(x, (D // FP4_BLOCK, FP4_BLOCK))
        amax = tl.max(tl.abs(xb), axis=1)
        amax = tl.maximum(amax, 6.0 * 0.001953125)                   # 6 * 2**-9
        # Correctly rounded divisions (`div_rn`): the scale is not a power of two,
        # so Triton's default fp32 `/` (an approximation) could land a value on the
        # other side of an e2m1 midpoint from torch's IEEE division.
        six = tl.full(amax.shape, 6.0, tl.float32)
        scale = tl.math.div_rn(amax, six).to(tl.float8e4nv).to(tl.float32)
        v = tl.math.div_rn(xb, tl.broadcast_to(scale[:, None], xb.shape))
        v = tl.minimum(tl.maximum(v, -6.0), 6.0)
        mag = tl.abs(v)
        q = tl.where(mag < 0.25, 0.0,
            tl.where(mag < 0.75, 0.5,
            tl.where(mag < 1.25, 1.0,
            tl.where(mag < 1.75, 1.5,
            tl.where(mag < 2.5, 2.0,
            tl.where(mag < 3.5, 3.0,
            tl.where(mag < 5.0, 4.0, 6.0)))))))
        q = tl.where(mag == 0.25, 0.0, q)
        q = tl.where(mag == 0.75, 1.0, q)
        q = tl.where(mag == 1.25, 1.0, q)
        q = tl.where(mag == 1.75, 2.0, q)
        q = tl.where(mag == 2.5, 2.0, q)
        q = tl.where(mag == 3.5, 4.0, q)
        q = tl.where(mag == 5.0, 4.0, q)
        q = tl.where(v < 0, -q, q)
        return tl.reshape(q * scale[:, None], (D,))

    @triton.jit
    def _mx4_codes(x, N: tl.constexpr, D: tl.constexpr):
        """``x`` ``[N, D]`` fp32 rows whose values are e2m1 codes times a power of
        two per 32 (`_fp4_round_trip`'s output) -> ``(codes [N, D/2], scales [N, D/32])``
        uint8: two codes a byte, the even dim in the low nibble, and the UE8M0 byte
        ``e + 127`` of each 32 (`tnd.kernels.v4_index_dg`'s page layout). sm_100+.

        ``e`` comes from the block maximum's bits, not from ``log2``: the smallest
        ``e`` with ``amax <= 6 * 2^e`` is ``E - 2`` when amax's mantissa is at most
        1.5 and ``E - 1`` above (``amax = 1.m * 2^E``). With it every value divided
        by ``2^e`` is again on the e2m1 grid (the block maximum lands on 4 or 6, and
        every code moves by the same power of two, staying <= 6), so the bytes hold
        the bf16 values exactly. ``amax`` is floored at ``6 * 2^-126`` as the round trip does."""
        xb = tl.reshape(x, (N, D // 32, 32))
        amax = tl.maximum(tl.max(tl.abs(xb), axis=2), 6.0 * 1.1754943508222875e-38)
        bits = amax.to(tl.int32, bitcast=True)
        ex = ((bits >> 23) & 0xFF) - 127
        ex = tl.where((bits & 0x7FFFFF) <= 0x400000, ex - 2, ex - 1)
        inv = ((127 - ex) << 23).to(tl.float32, bitcast=True)             # 2^-e, exact
        lo, hi = tl.split(tl.reshape(xb * inv[:, :, None], (N, D // 2, 2)))
        codes = tl.inline_asm_elementwise(
            "{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, $2, $1; cvt.u32.u8 $0, t; }",
            "=r,r,r", [lo, hi], dtype=tl.int32, is_pure=True, pack=1)
        return codes.to(tl.uint8), (ex + 127).to(tl.uint8)

    @triton.jit
    def _mx4_store(e, xb, off, ok, W: tl.constexpr, EPB: tl.constexpr):
        """Entry ``e`` ``[W]`` fp32 (values on the e2m1 grid times a power of two per
        32) into slot ``off`` of the MXFP4 page at ``xb``: codes at ``off * W/2``,
        scales at ``EPB * W/2 + off * W/32`` (`tnd.kernels.v4_index_dg`). ``ok``:
        store or not (a scalar bool)."""
        codes, sc = _mx4_codes(tl.reshape(e, (1, W)), 1, W)
        k2 = tl.arange(0, W // 2)[None, :]
        k32 = tl.arange(0, W // 32)[None, :]
        tl.store(xb + off.to(tl.int64) * (W // 2) + k2, codes, mask=(k2 >= 0) & ok)
        tl.store(xb + EPB * (W // 2) + off.to(tl.int64) * (W // 32) + k32, sc,
                 mask=(k32 >= 0) & ok)

    @triton.jit
    def _fp8_scale_exp(vb):
        """Per-row exponent of `act_quant_fp8_torch` for ``vb`` ``[NG, G]`` fp32:
        ``ceil(log2(max(amax, 1e-4) / 448))`` from the float's bits, so an exact power
        of two keeps its exponent (the window's PAGE branch uses the same rule)."""
        amax = tl.maximum(tl.max(tl.abs(vb), axis=1), 1e-4) * (1.0 / 448.0)
        bits = amax.to(tl.int32, bitcast=True)
        return ((bits >> 23) & 0xFF) - 127 + tl.where((bits & 0x7FFFFF) != 0, 1, 0)

    @triton.jit
    def _fp8_round(e, W: tl.constexpr, RD: tl.constexpr, G: tl.constexpr):
        """`V4Compressor._round_entry` on one entry ``e`` ``[W]`` fp32 that holds bf16
        values: the ``W - RD`` non-rope dims through `fp8_round_trip(x, G)` (the
        reference's ``act_quant(x, 64, ue8m0)``: e4m3 with a power-of-two scale per
        ``G``), back through bf16; the RoPE tail as it was. ``RD % G == 0``, so no
        group straddles the tail (the wrapper checks, `fp8_group`)."""
        eb = tl.reshape(e, (W // G, G))
        grp = tl.arange(0, W // G)
        sc = tl.exp2(_fp8_scale_exp(eb).to(tl.float32))[:, None]
        q = tl.minimum(tl.maximum(eb / sc, -448.0), 448.0).to(tl.float8e4nv).to(tl.float32)
        y = (q * sc).to(tl.bfloat16).to(tl.float32)
        y = tl.where((grp < (W - RD) // G)[:, None], y, eb)
        return tl.reshape(y, (W,))

    @triton.jit
    def _fp8_page_store(y, pg_ptr, off, ok, W: tl.constexpr, RD: tl.constexpr,
                        G: tl.constexpr, PROWS: tl.constexpr, DS: tl.constexpr,
                        SROW: tl.constexpr):
        """Entry ``y`` ``[W]`` fp32 (bf16 values, the non-rope dims already on the fp8
        grid: `_fp8_round`'s output) into row ``off`` of the FlashMLA V4 page at
        ``pg_ptr`` (uint8): the bytes `tnd.kv_storage.fp8_page_pack_rows(y)` gives.
        Data row at ``off * DS``: ``W - RD`` e4m3 bytes, then the RoPE tail as bf16;
        scale row at ``PROWS * DS + off * SROW``: one UE8M0 byte per ``G``, then zero
        pad bytes. ``ok``: store or not (a scalar bool)."""
        NS: tl.constexpr = (W - RD) // G
        yb = tl.reshape(y, (W // G, G))
        grp = tl.arange(0, W // G)
        ex = _fp8_scale_exp(yb)
        q = tl.minimum(tl.maximum(yb / tl.exp2(ex.to(tl.float32))[:, None], -448.0), 448.0)
        q8 = tl.reshape(q, (W,)).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        d = tl.arange(0, W)
        row = pg_ptr + off.to(tl.int64) * DS
        tl.store(row + d, q8, mask=(d < W - RD) & ok)
        rp = (row + (W - RD)).to(tl.pointer_type(tl.bfloat16))
        tl.store(rp + (d - (W - RD)), y.to(tl.bfloat16), mask=(d >= W - RD) & ok)
        srow = pg_ptr + PROWS * DS + off.to(tl.int64) * SROW
        tl.store(srow + grp, (ex + 127).to(tl.uint8), mask=(grp < NS) & ok)
        k = tl.arange(0, SROW)
        tl.store(srow + k, tl.zeros([SROW], dtype=tl.uint8), mask=(k >= NS) & ok)

    @triton.jit
    def _pool_update(m, l, acc, kv, sc, reset):
        """`V4PagedCompressor._update` on one ring's [W] state."""
        m = tl.where(reset, float("-inf"), m)
        l = tl.where(reset, 0.0, l)
        acc = tl.where(reset, 0.0, acc)
        m_new = tl.maximum(m, sc)
        finite = m_new != float("-inf")
        a = tl.where(finite, tl.exp(tl.where(finite, m - m_new, m_new)), 0.0)
        w = tl.where(finite, tl.exp(tl.where(finite, sc - m_new, m_new)), 0.0)
        return m_new, l * a + w, acc * a + kv * w

    @triton.jit
    def _shadow_or_arena(ar_ptr, ar_off, sh_ptr, sh_off, d, rej):
        """Row `d` from the shadow when `rej`, else from the arena (both masked
        loads, so neither address is read when it is not the chosen one)."""
        a = tl.load(ar_ptr + ar_off + d, mask=(d >= 0) & (rej == 0), other=0.0)
        s = tl.load(sh_ptr + sh_off + d, mask=(d >= 0) & (rej != 0), other=0.0)
        return tl.where(rej != 0, s, a)

    # The layer offsets into the arenas (`base_m`, `base_e`, `base_s`, `base_x`) are typed
    # int64: untyped, Triton compiles an i32 variant for the load-time probe's small pool and
    # an i64 one for the served pool, whose offsets pass 2**31 (as `_compressor_feed_kernel`
    # did in a served step on 4x B300 EP4, 2026-11-23; tests/test_v4_arena_offset_types.py).
    @triton.jit
    def _compressor_step_kernel(
        m_ptr, l_ptr, acc_ptr, ent_ptr,                       # arenas
        kv_ptr, sc_ptr, ape_ptr, nw_ptr, freqs_ptr,           # inputs
        slot_ptr, j_ptr, blk_ptr, src_ptr, first_ptr, closed_ptr, wblk_ptr, woff_ptr,
        shm_ptr, shl_ptr, shacc_ptr, sslot_ptr, rej_ptr,      # shadow (SHADOW only)
        base_m: tl.int64, base_e: tl.int64, n_rows,
        stride_mb, stride_mr,                                 # m/l/acc: [L, NB, COFF, W]
        base_s: tl.int64, stride_sb,                          # shadow: [L, NS, COFF, W] (its layer offset, slot stride)
        stride_eb, stride_eo,                                 # entries: [L, NB, EPB, W]
        stride_kv, stride_ape,
        mx_ptr, base_x: tl.int64, stride_xb,                  # MXFP4 pages: [L, NB, EPB * 68] (MX4 only)
        RATIO: tl.constexpr, W: tl.constexpr, RD: tl.constexpr, COFF: tl.constexpr,
        EPS: tl.constexpr, ROTATE: tl.constexpr, FP4_BLOCK: tl.constexpr,
        KV_IS_BF16: tl.constexpr, LOG2W: tl.constexpr, HSCALE: tl.constexpr,
        SHADOW: tl.constexpr, MX4: tl.constexpr = False, EPB: tl.constexpr = 1,
        STORE_ENT: tl.constexpr = True,
        FP8R: tl.constexpr = False, FP8P: tl.constexpr = False, G: tl.constexpr = 64,
        DS: tl.constexpr = 1, SROW: tl.constexpr = 8,
        PDL: tl.constexpr = False,
    ):
        # FP8R: the finished entry is rounded the reference's way (`_fp8_round`);
        # FP8P: it is stored in its FlashMLA V4 page at ``mx_ptr + base_x + block *
        # stride_xb`` (`_fp8_page_store`), not as bf16 (`entry_store_args`).
        if PDL:            # before any load or store (`tnd.kernels.pdl`)
            gdc_wait()
        b = tl.program_id(0)
        if b >= n_rows:
            return
        d = tl.arange(0, W)
        slot = tl.load(slot_ptr + b)
        j = tl.load(j_ptr + b)
        blk = tl.load(blk_ptr + b)
        src = tl.load(src_ptr + b)
        first = tl.load(first_ptr + b) != 0        # uint8 copies of the plan's bools
        closed = tl.load(closed_ptr + b) != 0
        wblk = tl.load(wblk_ptr + b)
        woff = tl.load(woff_ptr + b)

        # --- carry: the open accumulators follow the sequence into its new block
        # (src == blk when it did not move; then this is a read of what we write).
        # int64 addressing: `base_m` / `base_e` are the layer's offsets, computed
        # on the host as Python ints (layer * stride overflows int32 on the real
        # arenas: the window pool's layer stride is 134 M elements, x 42 layers).
        base_src = base_m + src.to(tl.int64) * stride_mb
        base_dst = base_m + blk.to(tl.int64) * stride_mb
        # --- SHADOW (speculative decoding, `V4PagedCompressor.alloc_shadow`): a
        # row whose previous speculative token was rejected takes its open
        # accumulators from its shadow row instead of the arena; every row
        # stores its post-update accumulators to its shadow row. The shadow is
        # [L, slots + 1, COFF, W]: the arena's [COFF, W] layout per row, but one
        # row per request slot, not per block, so its own layer offset `base_s`
        # and row stride `stride_sb`. Every shadow address below is base_sh
        # (+ stride_mr for ring 1) + d.
        if SHADOW:
            rej = tl.load(rej_ptr + b).to(tl.int32)
            base_sh = base_s + tl.load(sslot_ptr + b).to(tl.int64) * stride_sb
        else:
            rej = 0
            base_sh = base_src
        if COFF == 2:
            # ring 0 and ring 1
            if SHADOW:
                m0 = _shadow_or_arena(m_ptr, base_src, shm_ptr, base_sh, d, rej)
                l0 = _shadow_or_arena(l_ptr, base_src, shl_ptr, base_sh, d, rej)
                a0 = _shadow_or_arena(acc_ptr, base_src, shacc_ptr, base_sh, d, rej)
                m1 = _shadow_or_arena(m_ptr, base_src + stride_mr, shm_ptr, base_sh + stride_mr, d, rej)
                l1 = _shadow_or_arena(l_ptr, base_src + stride_mr, shl_ptr, base_sh + stride_mr, d, rej)
                a1 = _shadow_or_arena(acc_ptr, base_src + stride_mr, shacc_ptr, base_sh + stride_mr, d, rej)
            else:
                m0 = tl.load(m_ptr + base_src + d); l0 = tl.load(l_ptr + base_src + d); a0 = tl.load(acc_ptr + base_src + d)
                m1 = tl.load(m_ptr + base_src + stride_mr + d); l1 = tl.load(l_ptr + base_src + stride_mr + d); a1 = tl.load(acc_ptr + base_src + stride_mr + d)
            # score + ape[slot]; kv/score are [B, 2W]: [:W] feeds entry j+1, [W:] feeds entry j
            kb = b.to(tl.int64) * stride_kv
            kv_hi = tl.load(kv_ptr + kb + W + d); kv_lo = tl.load(kv_ptr + kb + d)
            sc_hi = tl.load(sc_ptr + kb + W + d); sc_lo = tl.load(sc_ptr + kb + d)
            if KV_IS_BF16:
                kv_hi = kv_hi.to(tl.float32); kv_lo = kv_lo.to(tl.float32)
                sc_hi = sc_hi.to(tl.float32); sc_lo = sc_lo.to(tl.float32)
            ab = slot.to(tl.int64) * stride_ape
            sc_hi = sc_hi + tl.load(ape_ptr + ab + W + d).to(tl.float32)
            sc_lo = sc_lo + tl.load(ape_ptr + ab + d).to(tl.float32)
            rj = j % 2
            # entry j (ring rj): reset only for entry 0's first token
            reset_j = first & (j == 0)
            mj = tl.where(rj == 0, m0, m1); lj = tl.where(rj == 0, l0, l1); aj = tl.where(rj == 0, a0, a1)
            mj, lj, aj = _pool_update(mj, lj, aj, kv_hi, sc_hi, reset_j)
            # entry j+1 (ring 1-rj): reset on the window's first token
            mn = tl.where(rj == 0, m1, m0); ln = tl.where(rj == 0, l1, l0); an = tl.where(rj == 0, a1, a0)
            mn, ln, an = _pool_update(mn, ln, an, kv_lo, sc_lo, first)
            # CLEAR ON CLOSE (2026-09-16): entry j's value goes to `entries` below;
            # its ring slot is dead until entry j+2 opens there (reset on open), so
            # store the empty softmax (-inf, 0, 0) -- what every seed path leaves in
            # a never-opened slot. A prefix-cache sharer carries the whole block
            # ring, so this is what makes full prefill == prefix + suffix byte for
            # byte (`V4PagedCompressor.feed_planned` is the torch twin). The closed
            # entry itself is finished from the pre-clear (lj, aj).
            mjs = tl.where(closed, float("-inf"), mj); ljs = tl.where(closed, 0.0, lj); ajs = tl.where(closed, 0.0, aj)
            m0 = tl.where(rj == 0, mjs, mn); l0 = tl.where(rj == 0, ljs, ln); a0 = tl.where(rj == 0, ajs, an)
            m1 = tl.where(rj == 0, mn, mjs); l1 = tl.where(rj == 0, ln, ljs); a1 = tl.where(rj == 0, an, ajs)
            tl.store(m_ptr + base_dst + d, m0); tl.store(l_ptr + base_dst + d, l0); tl.store(acc_ptr + base_dst + d, a0)
            tl.store(m_ptr + base_dst + stride_mr + d, m1); tl.store(l_ptr + base_dst + stride_mr + d, l1); tl.store(acc_ptr + base_dst + stride_mr + d, a1)
            if SHADOW:
                tl.store(shm_ptr + base_sh + d, m0); tl.store(shl_ptr + base_sh + d, l0); tl.store(shacc_ptr + base_sh + d, a0)
                tl.store(shm_ptr + base_sh + stride_mr + d, m1); tl.store(shl_ptr + base_sh + stride_mr + d, l1); tl.store(shacc_ptr + base_sh + stride_mr + d, a1)
            l_cl = lj; a_cl = aj
        else:
            if SHADOW:
                m0 = _shadow_or_arena(m_ptr, base_src, shm_ptr, base_sh, d, rej)
                l0 = _shadow_or_arena(l_ptr, base_src, shl_ptr, base_sh, d, rej)
                a0 = _shadow_or_arena(acc_ptr, base_src, shacc_ptr, base_sh, d, rej)
            else:
                m0 = tl.load(m_ptr + base_src + d); l0 = tl.load(l_ptr + base_src + d); a0 = tl.load(acc_ptr + base_src + d)
            kb = b.to(tl.int64) * stride_kv
            kv0 = tl.load(kv_ptr + kb + d); sc0 = tl.load(sc_ptr + kb + d)
            if KV_IS_BF16:
                kv0 = kv0.to(tl.float32); sc0 = sc0.to(tl.float32)
            sc0 = sc0 + tl.load(ape_ptr + slot.to(tl.int64) * stride_ape + d).to(tl.float32)
            m0, l0, a0 = _pool_update(m0, l0, a0, kv0, sc0, first)
            l_cl = l0; a_cl = a0
            # CLEAR ON CLOSE, as in the COFF == 2 branch: the ring holds the empty
            # softmax once its entry is finished
            m0 = tl.where(closed, float("-inf"), m0); l0 = tl.where(closed, 0.0, l0); a0 = tl.where(closed, 0.0, a0)
            tl.store(m_ptr + base_dst + d, m0); tl.store(l_ptr + base_dst + d, l0); tl.store(acc_ptr + base_dst + d, a0)
            if SHADOW:
                tl.store(shm_ptr + base_sh + d, m0); tl.store(shl_ptr + base_sh + d, l0); tl.store(shacc_ptr + base_sh + d, a0)

        # --- the closed entry: acc / l, then `finish_entry`
        pos = l_cl > 0
        ent = tl.where(pos, a_cl / tl.where(pos, l_cl, 1.0), 0.0)
        e = ent.to(tl.bfloat16).to(tl.float32)                     # `.to(dtype)` before the norm
        r = tl.rsqrt(tl.sum(e * e, axis=0) / W + EPS)
        e = (e * r * tl.load(nw_ptr + d).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        # RoPE on the last RD dims at position j * RATIO (the entry's first
        # token). Every pair is rotated; the head pairs get (cos, sin) = (1, 0),
        # which is exact in fp32, so only the tail changes.
        k = tl.arange(0, W // 2)
        is_tail = k >= (W - RD) // 2
        fk = tl.where(is_tail, k - (W - RD) // 2, 0)
        fpos = (j * RATIO).to(tl.int64) * (RD // 2) * 2
        cos = tl.where(is_tail, tl.load(freqs_ptr + fpos + fk * 2), 1.0)
        sin = tl.where(is_tail, tl.load(freqs_ptr + fpos + fk * 2 + 1), 0.0)
        e = _rope_all_pairs(e, cos, sin).to(tl.bfloat16).to(tl.float32)
        if ROTATE:
            # Hadamard rotation (orthonormal, fp32 butterfly, bf16 out) then fp4 round trip
            e = (_hadamard(e, W, LOG2W) * HSCALE).to(tl.bfloat16).to(tl.float32)
            e = _fp4_round_trip(e, W, FP4_BLOCK).to(tl.bfloat16).to(tl.float32)
        if FP8R:
            e = _fp8_round(e, W, RD, G)
        # --- masked write: only rows that closed store
        eb = base_e + wblk.to(tl.int64) * stride_eb + woff.to(tl.int64) * stride_eo
        if STORE_ENT:          # False: the lane is MXFP4 only (plan-2026-11-17 S2)
            tl.store(ent_ptr + eb + d, e.to(tl.bfloat16), mask=(d >= 0) & closed)
        if MX4:
            # the same entry's MXFP4 copy (`tnd.kernels.v4_index_dg`), in its page:
            # codes at slot * W/2, scales at EPB * W/2 + slot * W/32
            _mx4_store(e, mx_ptr + base_x + wblk.to(tl.int64) * stride_xb, woff, closed, W, EPB)
        if FP8P:
            _fp8_page_store(e, mx_ptr + base_x + wblk.to(tl.int64) * stride_xb, woff, closed,
                            W, RD, G, EPB, DS, SROW)


def _checked_shadow(comp) -> torch.Tensor:
    """``comp.shadow_m``, once it is laid out the way the kernel addresses it.

    The shadow (`V4PagedCompressor.alloc_shadow`) has one row per request slot,
    ``[L, slots + 1, coff, W]``; the arena has one per block, ``[L, blocks,
    coff, W]``. The kernel addresses a shadow row as ``layer offset + slot *
    row stride + ring * ring stride + lane``, with the shadow's own layer offset
    and row stride (`base_s`, `stride_sb`) and the ARENA's ring stride. This
    check keeps the shadow's row stride equal to the arena's too, so the two must agree on the
    layer count, the ring and lane dimensions, those strides and contiguity;
    the row count is free."""
    sh, ar = comp.shadow_m, comp.m
    if sh is None:
        raise RuntimeError("compressor_step(shadow=...) before comp.alloc_shadow()")
    got = (sh.dim(), sh.shape[0], tuple(sh.shape[2:]), sh.stride()[1:], sh.is_contiguous())
    want = (4, ar.shape[0], tuple(ar.shape[2:]), ar.stride()[1:], True)
    # m, l and acc share one address per row in the kernel, so one stride set
    if got != want or any(t.stride() != sh.stride() for t in (comp.shadow_l, comp.shadow_acc)):
        raise ValueError(
            f"the shadow {tuple(sh.shape)} strides {sh.stride()} must match the arena "
            f"{tuple(ar.shape)} strides {ar.stride()} in every dimension but the row "
            f"count (alloc_shadow)")
    return sh


def _shadow_args(comp, layer_row: int, plan: dict, shadow):
    """The kernel's shadow arguments: ``(m, l, acc, slot [B] int32, reject [B]
    uint8, layer offset)``, B the plan's rows. ``shadow`` None: the arena
    stands in for the pointers the kernel does not read.

    The slot values are not bounded here: they are a device tensor, and
    reading them back costs a sync. The model runner checks them against the
    slot space on the host, once per step (`model_runner.spec_slots_host`)."""
    if shadow is None:
        return comp.m, comp.l, comp.acc, plan["slot"], plan["slot"], 0
    sh = _checked_shadow(comp)
    B = int(plan["slot"].shape[0])
    sslot = torch.as_tensor(shadow[0], device=sh.device)
    rej = torch.as_tensor(shadow[1], device=sh.device)
    if (sslot.numel(), rej.numel()) != (B, B):
        raise ValueError(f"shadow slot/reject have {sslot.numel()}/{rej.numel()} rows for {B}")
    return (sh, comp.shadow_l, comp.shadow_acc, sslot.to(torch.int32).contiguous(),
            rej.to(torch.uint8).contiguous(), int(layer_row) * sh.stride(0))


def compressor_step(comp, layer_row: int, plan: dict, kv: torch.Tensor, score: torch.Tensor,
                    ape: torch.Tensor, norm_weight: torch.Tensor, eps: float,
                    freqs_cis: torch.Tensor, rd: int, rotate: bool, fp4_block: int = 32,
                    shadow=None, fp8_round: bool = False) -> None:
    """One launch for `carry_planned` + `feed_planned` + `finish_entry` + `write_planned`.

    ``comp`` is the `V4PagedCompressor`; ``kv``/``score`` are ``[B, coff*W]``
    (bf16 or fp32); ``freqs_cis`` the complex table ``[P, rd/2]``.
    ``shadow = (slot [B], reject [B] uint8)``: `V4PagedCompressor.feed_planned`'s
    shadow contract (speculative decoding); None keeps the kernel byte-identical
    to the plain step. ``fp8_round``: the compressor rounds its entries through fp8
    (``kv_fp8``, `V4Compressor._round_entry`); an FP8-page lane always does
    (`entry_store_args`).
    """
    B = kv.shape[0]
    shm, shl, shacc, sslot, rej, sh_base = _shadow_args(comp, layer_row, plan, shadow)
    sh_stride = shm.stride(1) if shadow is not None else 0
    W = comp.width
    freqs = _real_freqs(freqs_cis)
    if W & (W - 1):
        raise ValueError(f"compressor_step needs a power-of-two width, got {W}")
    st = entry_store_args(comp, layer_row, rotate, "compressor_step", fp8_round, rd)
    if not (freqs.is_contiguous() and comp.m.is_contiguous() and comp.entries.is_contiguous()):
        raise ValueError("compressor_step needs contiguous arenas and rope table")
    # Column slices of one GEMM output are fine: same row stride, unit column stride.
    if kv.stride(1) != 1 or score.stride(1) != 1 or kv.stride(0) != score.stride(0):
        kv = kv.contiguous(); score = score.contiguous()
    for k in ("slot", "j", "blk", "src", "first_u8", "closed_u8", "w_blocks", "w_offs"):
        if not plan[k].is_contiguous():
            raise ValueError(f"plan[{k!r}] must be contiguous (a strided view reads the wrong rows)")
    if kv.dtype != score.dtype:
        kv = kv.float(); score = score.float()
    # The indexer lane's MXFP4 pages (`tnd.kernels.v4_index_dg`), when it has them:
    # the closed key goes there in this launch too. Only the rotated (indexer) feed.
    # A packed lane (`comp.packed`, MXFP4 or FP8 pages): no bf16 entries to store;
    # the pages stand in for the entry pointer, which STORE_ENT=False leaves unread.
    if st["FP8P"]:
        mx = st["mx"]
    else:
        mx = getattr(comp, "mx4", None) if rotate else None
    ent = st["ent"]
    _compressor_step_kernel[(B,)](
        comp.m, comp.l, comp.acc, ent,
        kv, score, ape, norm_weight, freqs,
        plan["slot"], plan["j"], plan["blk"], plan["src"], plan["first_u8"], plan["closed_u8"],
        plan["w_blocks"], plan["w_offs"],
        shm, shl, shacc, sslot, rej,
        int(layer_row) * comp.m.stride(0), int(layer_row) * ent.stride(0), B,
        comp.m.stride(1), comp.m.stride(2),
        sh_base, sh_stride,
        ent.stride(1), ent.stride(2) if ent.dim() > 3 else 0,
        kv.stride(0), ape.stride(0),
        mx if mx is not None else comp.entries,
        int(layer_row) * mx.stride(0) if mx is not None else 0,
        mx.stride(1) if mx is not None else 0,
        RATIO=comp.ratio, W=W, RD=rd, COFF=comp.coff, EPS=eps, ROTATE=rotate,
        FP4_BLOCK=fp4_block, KV_IS_BF16=(kv.dtype == torch.bfloat16),
        LOG2W=W.bit_length() - 1, HSCALE=W ** -0.5,
        SHADOW=shadow is not None,
        MX4=mx is not None and not st["FP8P"], EPB=comp.entries_per_block,
        STORE_ENT=st["STORE_ENT"], FP8R=st["FP8R"], FP8P=st["FP8P"], G=st["G"],
        DS=st["DS"], SROW=st["SROW"],
        num_warps=4, **_pdl.kw(kv.device),
    )
    # The kernel stores the closed entries but not their key coverage, which
    # `write_planned` records on the torch path. Without it, a block first
    # written during decode reads as unkeyed, and decode refuses once the
    # sequence passes index_topk (deepseek_v4_attention.py KEY-COVERAGE
    # REFUSAL). V4-Flash 8xH200, 2026-09-24: "1 of 27702 closed blocks have
    # no persisted indexer keys".
    comp._mark_indexer_keyed_planned(plan)


# ---- step 3: the q / kv / o paths -------------------------------------------

if HAVE_TRITON:

    @triton.jit
    def _rms_weighted_kernel(x_ptr, w_ptr, out_ptr, n_rows, stride_x,
                             N: tl.constexpr, EPS: tl.constexpr, N_P2: tl.constexpr,
                             PDL: tl.constexpr = False):
        """`V4Attention._norm`: fp32 RMS over the row, times a weight, back to bf16.
        ``stride_x``: the input's row stride (a column slice of a wider GEMM output).
        ``N_P2``: the row's lanes rounded up to a power of two; lanes past ``N`` are
        masked (V4.1's q_norm is 1,280 wide; V4's widths are powers of two)."""
        if PDL:            # before any load or store (`tnd.kernels.pdl`)
            gdc_wait()
        b = tl.program_id(0)
        if b >= n_rows:
            return
        d = tl.arange(0, N_P2)
        m = d < N
        x = tl.load(x_ptr + b.to(tl.int64) * stride_x + d, mask=m, other=0.0).to(tl.float32)
        r = tl.rsqrt(tl.sum(x * x, axis=0) / N + EPS)
        w = tl.load(w_ptr + d, mask=m, other=0.0).to(tl.float32)
        tl.store(out_ptr + b.to(tl.int64) * N + d, (x * r * w).to(tl.bfloat16), mask=m)

    @triton.jit
    def _rms_weighted_mx_kernel(x_ptr, w_ptr, out_ptr, q_ptr, s_ptr, d_ptr, n_rows, stride_x, n_cb,
                                a_m, n_dg,
                                N: tl.constexpr, EPS: tl.constexpr, N_P2: tl.constexpr,
                                MX: tl.constexpr = True, DG: tl.constexpr = False,
                                PDL: tl.constexpr = False):
        """`_rms_weighted_kernel` plus the FP8 operand of its output, quantised as
        `v4_fp8_linear._act_quant_mx_kernel` and `deepgemm_ops._act_quant_dg_kernel` both
        quantise that bf16 row (the same e4m3 ``q`` ``[n_rows, N]``: one power-of-two scale
        per 128), with the scales in one or both layouts. ``MX``: one E8M0 byte per 32
        columns (the same byte over each 128) in cuBLASLt's swizzled tiles at ``s_ptr``;
        a pad row up to 128 writes 127 (2^0). ``DG``: DeepGEMM's packed UE8M0 words, byte
        ``g % 4`` of int32 ``(g // 4, row)`` at ``d_ptr`` (``n_dg`` word columns, ``a_m``
        rows); a pad row or pad group writes 0. One program per row of the padded rows."""
        if PDL:            # before any load or store (`tnd.kernels.pdl`)
            gdc_wait()
        b = tl.program_id(0)
        G: tl.constexpr = N_P2 // 128
        g = tl.arange(0, G)
        lane = tl.arange(0, 4)
        tile = ((b // 128) * n_cb + g).to(tl.int64)
        soff = (tile * 512 + (b % 32) * 16 + ((b % 128) // 32) * 4)[:, None] + lane[None, :]
        gok = (g * 128 < N)[:, None] & (lane >= 0)[None, :]
        doff = ((g // 4).to(tl.int64) * a_m + b) * 4 + g % 4
        dok = (g < n_dg * 4) & (b < a_m)
        if b >= n_rows:
            if MX:
                tl.store(s_ptr + soff, tl.full([G, 4], 127, tl.uint8), mask=gok)
            if DG:
                tl.store(d_ptr + doff, tl.zeros([G], tl.uint8), mask=dok)
            return
        d = tl.arange(0, N_P2)
        m = d < N
        x = tl.load(x_ptr + b.to(tl.int64) * stride_x + d, mask=m, other=0.0).to(tl.float32)
        r = tl.rsqrt(tl.sum(x * x, axis=0) / N + EPS)
        w = tl.load(w_ptr + d, mask=m, other=0.0).to(tl.float32)
        y = (x * r * w).to(tl.bfloat16)
        tl.store(out_ptr + b.to(tl.int64) * N + d, y, mask=m)
        # the quantisers read the bf16 row back
        yg = tl.reshape(y.to(tl.float32), (G, 128))
        amax = tl.maximum(tl.max(tl.abs(yg), axis=1), 1e-4) * (1.0 / 448.0)
        bits = amax.to(tl.int32, bitcast=True)
        e = ((bits >> 23) & 0xFF) - 127 + tl.where((bits & 0x7FFFFF) != 0, 1, 0)
        sc = tl.exp2(e.to(tl.float32))
        q = tl.minimum(tl.maximum(yg / sc[:, None], -448.0), 448.0)
        dd = tl.reshape(d, (G, 128))
        tl.store(q_ptr + b.to(tl.int64) * N + dd, q.to(tl.float8e4nv), mask=dd < N)
        if MX:
            byte = tl.broadcast_to((e + 127)[:, None], (G, 4)).to(tl.uint8)
            tl.store(s_ptr + soff, byte, mask=gok)
        if DG:
            tl.store(d_ptr + doff, tl.where(g * 128 < N, e + 127, 0).to(tl.uint8), mask=dok)

    @triton.jit
    def _rope_pairs_ref(re, im, cos, sin):
        """`apply_rotary_emb`'s complex multiply with its fused multiply-adds
        spelled out: ``fma(re, cos, -(im * sin))`` and ``fma(im, cos, re * sin)``,
        the contraction nvcc gives torch's ``a * c - b * d`` / ``a * d + b * c``.
        Written as ``re * cos - im * sin``, Triton picks the contraction per
        layout, so two kernels with the same source rounded differently (2 bf16
        ulps on ~1e-5 of the lanes, tests/test_v4_heads_rope_gpu.py); spelled
        out, every kernel and torch give the same bits."""
        return tl.fma(re, cos, -(im * sin)), tl.fma(im, cos, re * sin)

    @triton.jit
    def _heads_rope_one(x, cos, sin, HD: tl.constexpr, EPS: tl.constexpr, NORM: tl.constexpr):
        """`_heads_rope_kernel`'s arithmetic, op for op, on one loaded head ``x`` [HD]."""
        x = x.to(tl.float32)
        if NORM:
            r = tl.rsqrt(tl.sum(x * x, axis=0) / HD + EPS).to(tl.bfloat16).to(tl.float32)
            x = (x * r).to(tl.bfloat16).to(tl.float32)
        re, im = tl.split(tl.reshape(x, (HD // 2, 2)))
        ore, oim = _rope_pairs_ref(re, im, cos, sin)
        return tl.reshape(tl.join(ore, oim), (HD,)).to(tl.bfloat16)

    @triton.jit
    def _heads_rope_tail_kernel(x_ptr, freqs_ptr, pos_ptr, H, SXB, HP: tl.constexpr,
                                HD: tl.constexpr, RD: tl.constexpr, INVERSE: tl.constexpr):
        """`_heads_rope_kernel` without the norm, IN PLACE and on the rotated tail
        only: per row, the last RD dims of every head. Without the norm the other
        HD - RD dims pass through unchanged (cos 1, sin 0), so they are neither
        read nor written: 1/8 of the bytes at V4's 64 of 512. Same bits as the
        per-(row, head) kernel (`_rope_pairs_ref` in both). Grid (rows,);
        ``HP`` = H rounded up to a power of two, the heads past H masked."""
        b = tl.program_id(0)
        h = tl.arange(0, HP)
        j = tl.arange(0, RD)
        p = x_ptr + b.to(tl.int64) * SXB + h[:, None] * HD + (HD - RD) + j[None, :]
        m = h[:, None] < H
        x = tl.load(p, mask=m, other=0.0).to(tl.float32)
        pos = tl.load(pos_ptr + b).to(tl.int64)
        k = tl.arange(0, RD // 2)
        cos = tl.load(freqs_ptr + pos * RD + k * 2)[None, :]
        sin = tl.load(freqs_ptr + pos * RD + k * 2 + 1)[None, :]
        if INVERSE:
            sin = -sin
        re, im = tl.split(tl.reshape(x, (HP, RD // 2, 2)))
        ore, oim = _rope_pairs_ref(re, im, cos, sin)
        tl.store(p, tl.reshape(tl.join(ore, oim), (HP, RD)).to(tl.bfloat16), mask=m)

    @triton.jit
    def _heads_rope_kernel(x_ptr, out_ptr, freqs_ptr, pos_ptr, n_rows, H, SXB, SOB,
                           HD: tl.constexpr, RD: tl.constexpr, EPS: tl.constexpr,
                           NORM: tl.constexpr, INVERSE: tl.constexpr,
                           PDL: tl.constexpr = False):
        """Per (row, head): optional unweighted RMS (`rms_normalize`), then RoPE on
        the last RD dims at the row's position (`apply_rotary_emb`, conjugated
        when INVERSE)."""
        if PDL:            # before any load or store (`tnd.kernels.pdl`)
            gdc_wait()
        b = tl.program_id(0)
        h = tl.program_id(1)
        if b >= n_rows:
            return
        d = tl.arange(0, HD)
        # SXB / SOB: the row strides of x and out in elements (H * HD when
        # contiguous). A row may live inside a wider buffer: under TP the
        # query is written into the first H heads of FlashMLA's 64-head
        # buffer and the attention output read from the kernel's 64-head
        # output (P6 of plan-2026-10-26), with no copy on either side.
        xbase = b.to(tl.int64) * SXB + h * HD
        obase = b.to(tl.int64) * SOB + h * HD
        x = tl.load(x_ptr + xbase + d)
        pos = tl.load(pos_ptr + b).to(tl.int64)
        k = tl.arange(0, HD // 2)
        is_tail = k >= (HD - RD) // 2
        fk = tl.where(is_tail, k - (HD - RD) // 2, 0)
        fpos = pos * (RD // 2) * 2
        cos = tl.where(is_tail, tl.load(freqs_ptr + fpos + fk * 2), 1.0)
        sin = tl.where(is_tail, tl.load(freqs_ptr + fpos + fk * 2 + 1), 0.0)
        if INVERSE:
            sin = -sin
        # the same helper as the tiled kernel, so both compile the same arithmetic
        # (`x * rsqrt(mean(x^2) + eps).to(bf16)`: the scale rounded to bf16 first,
        # then a bf16 * bf16 product; the rotation on fp32 pairs)
        tl.store(out_ptr + obase + d, _heads_rope_one(x, cos, sin, HD, EPS, NORM))

    @triton.jit
    def _heads_rope_tiled_kernel(x_ptr, out_ptr, freqs_ptr, pos_ptr, H, SXB, SOB,
                                 HD: tl.constexpr, RD: tl.constexpr, EPS: tl.constexpr,
                                 NORM: tl.constexpr, INVERSE: tl.constexpr, HPP: tl.constexpr):
        """`_heads_rope_kernel` for HPP heads of one row per program, grid
        (rows, H / HPP). The row's cos/sin are loaded once for all HPP heads.
        Heads move in groups of four, and a group is loaded before the group
        ahead of it is stored, so up to eight heads' loads are in flight.

        The per-(row, head) kernel keeps one head (1 KiB) in flight per 128
        threads: 0.35 ms for 8,192 rows x 64 heads x 512 on a B300, about
        3 TB/s.

        Bit-identical to `_heads_rope_kernel`: each head stays its own [HD]
        vector at num_warps=4, the shape and layout that kernel has, so the RMS
        sum runs in the same order. One [HPP, HD] tile would get another
        layout from Triton, and with it another summation order."""
        b = tl.program_id(0)
        hb = tl.program_id(1)
        d = tl.arange(0, HD)
        # SXB / SOB: row strides of x and out (see `_heads_rope_kernel`)
        p = x_ptr + b.to(tl.int64) * SXB + hb * HPP * HD + d
        q = out_ptr + b.to(tl.int64) * SOB + hb * HPP * HD + d
        a0 = tl.load(p)
        a1 = tl.load(p + HD)
        a2 = tl.load(p + 2 * HD)
        a3 = tl.load(p + 3 * HD)
        pos = tl.load(pos_ptr + b).to(tl.int64)
        k = tl.arange(0, HD // 2)
        is_tail = k >= (HD - RD) // 2
        fk = tl.where(is_tail, k - (HD - RD) // 2, 0)
        fpos = pos * (RD // 2) * 2
        cos = tl.where(is_tail, tl.load(freqs_ptr + fpos + fk * 2), 1.0)
        sin = tl.where(is_tail, tl.load(freqs_ptr + fpos + fk * 2 + 1), 0.0)
        if INVERSE:
            sin = -sin
        for g in tl.static_range(1, HPP // 4):
            n0 = tl.load(p + (4 * g) * HD)
            n1 = tl.load(p + (4 * g + 1) * HD)
            n2 = tl.load(p + (4 * g + 2) * HD)
            n3 = tl.load(p + (4 * g + 3) * HD)
            o = q + (4 * g - 4) * HD
            tl.store(o, _heads_rope_one(a0, cos, sin, HD, EPS, NORM))
            tl.store(o + HD, _heads_rope_one(a1, cos, sin, HD, EPS, NORM))
            tl.store(o + 2 * HD, _heads_rope_one(a2, cos, sin, HD, EPS, NORM))
            tl.store(o + 3 * HD, _heads_rope_one(a3, cos, sin, HD, EPS, NORM))
            a0 = n0
            a1 = n1
            a2 = n2
            a3 = n3
        o = q + (HPP - 4) * HD
        tl.store(o, _heads_rope_one(a0, cos, sin, HD, EPS, NORM))
        tl.store(o + HD, _heads_rope_one(a1, cos, sin, HD, EPS, NORM))
        tl.store(o + 2 * HD, _heads_rope_one(a2, cos, sin, HD, EPS, NORM))
        tl.store(o + 3 * HD, _heads_rope_one(a3, cos, sin, HD, EPS, NORM))

    # `pool_base`, `sc_base`, `rope_base` (layer x the arena's layer stride) are typed int64
    # for the reason `_compressor_step_kernel` gives: one variant whatever the pool's size.
    @triton.jit
    def _norm_rope_write_kernel(x_ptr, w_ptr, freqs_ptr, pos_ptr, slot_ptr, pool_ptr, out_ptr,
                                sc_ptr, rope_ptr,
                                n_rows, pool_base: tl.int64, trash, stride_ps, stride_x,
                                sc_base: tl.int64, stride_ss, rope_base: tl.int64, stride_rs,
                                HD: tl.constexpr, RD: tl.constexpr, EPS: tl.constexpr,
                                WRITE_OUT: tl.constexpr, FP8: tl.constexpr,
                                SB: tl.constexpr, WHOLE: tl.constexpr,
                                PAGE: tl.constexpr = False, PROWS: tl.constexpr = 1,
                                PBYTES=0, DS: tl.constexpr = 1, SROW: tl.constexpr = 8,
                                PDL: tl.constexpr = False):
        """The kv path: weighted RMS, RoPE on the tail, write into the window pool
        at `slots[b]` (-1 goes to the trash bin) -- `_norm` + `apply_rotary_emb`
        + `V4PagedWindow.write` in one launch.

        With ``FP8`` the store quantises: the non-rope dims go to the fp8 payload
        with one E8M0 exponent per ``SB`` lanes, and the rotated tail is stored
        bf16 in its own arena. ``WRITE_OUT`` still emits the UNQUANTISED bf16 kv,
        because prefill attends that table directly and must not pay the arena's
        rounding twice.

        ``WHOLE`` is DeepSeek-V4.1's window (`V41WindowStore`): the whole row, tail
        included, first rounded through fp8 with a power-of-two scale per ``SB``
        lanes (`fp8_round_trip`: ``amax`` floored at 1e-4, ``clamp(-448, 448)``),
        then that bf16 value quantised again for the arena (`quant_window`: no
        floor, an all-zero group gets scale byte 127) -- the two steps the torch
        chain takes, so the bytes match it bit for bit. ``WRITE_OUT`` emits the
        round-tripped bf16 kv, which is what the arena holds and what the chain
        attends. No rope arena."""
        if PDL:            # before any load or store (`tnd.kernels.pdl`)
            gdc_wait()
        b = tl.program_id(0)
        if b >= n_rows:
            return
        d = tl.arange(0, HD)
        x = tl.load(x_ptr + b.to(tl.int64) * stride_x + d).to(tl.float32)
        r = tl.rsqrt(tl.sum(x * x, axis=0) / HD + EPS)
        x = (x * r * tl.load(w_ptr + d).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        pos = tl.load(pos_ptr + b).to(tl.int64)
        k = tl.arange(0, HD // 2)
        is_tail = k >= (HD - RD) // 2
        fk = tl.where(is_tail, k - (HD - RD) // 2, 0)
        fpos = pos * (RD // 2) * 2
        cos = tl.where(is_tail, tl.load(freqs_ptr + fpos + fk * 2), 1.0)
        sin = tl.where(is_tail, tl.load(freqs_ptr + fpos + fk * 2 + 1), 0.0)
        y = _rope_all_pairs(x, cos, sin).to(tl.bfloat16)
        s = tl.load(slot_ptr + b).to(tl.int64)
        s = tl.where(s >= 0, s, trash)
        # `pool_base` = layer * pool.stride(0), a host int64 (5.6e9 on the real pool)
        if WHOLE:
            yb = tl.reshape(y.to(tl.float32), (HD // SB, SB))
            blk = tl.arange(0, HD // SB)
            # step 1, `act_quant_fp8_torch`: s = 2^ceil(log2(max(amax, 1e-4) / 448))
            # from the float's bits, clamp(x / s, -448, 448) through e4m3, back
            amax = tl.maximum(tl.max(tl.abs(yb), axis=1), 1e-4) * (1.0 / 448.0)
            bits = amax.to(tl.int32, bitcast=True)
            e = ((bits >> 23) & 0xFF) - 127 + tl.where((bits & 0x7FFFFF) != 0, 1, 0)
            sc1 = tl.exp2(e.to(tl.float32))[:, None]
            q1 = tl.minimum(tl.maximum(yb / sc1, -448.0), 448.0).to(tl.float8e4nv).to(tl.float32)
            rt = (q1 * sc1).to(tl.bfloat16)                      # fp8_round_trip returns bf16
            # step 2, `quant_window` on the bf16 round trip: ceil(log2(amax / 448)) with
            # no floor; an all-zero group keeps scale byte 127 (e = 0)
            g = rt.to(tl.float32)
            amax2 = tl.max(tl.abs(g), axis=1) * (1.0 / 448.0)
            bits2 = amax2.to(tl.int32, bitcast=True)
            e2 = ((bits2 >> 23) & 0xFF) - 127 + tl.where((bits2 & 0x7FFFFF) != 0, 1, 0)
            e2 = tl.where(amax2 > 0, e2, 0)
            e2 = tl.minimum(tl.maximum(e2, -126), 127)
            q2 = (g / tl.exp2(e2.to(tl.float32))[:, None]).to(tl.float8e4nv)
            tl.store(pool_ptr + pool_base + s * stride_ps + d, tl.reshape(q2, (HD,)))
            tl.store(sc_ptr + sc_base + s * stride_ss + blk, (e2 + 127).to(tl.uint8))
            if WRITE_OUT:
                tl.store(out_ptr + b.to(tl.int64) * HD + d, tl.reshape(rt, (HD,)))
        elif PAGE:
            # FlashMLA's V4 page (plan-2026-11-17 S2 lane 3): slot s is row s % PROWS
            # of page s // PROWS. Data row at row * DS: the e4m3 payload, then the
            # bf16 RoPE tail; scale row at PROWS * DS + row * SROW. Same quantiser as
            # the FP8 branch below. pool_ptr: an fp8 view of the page bytes, sc_ptr
            # the uint8 view, rope_ptr the bf16 view.
            yb = tl.reshape(y.to(tl.float32), (HD // SB, SB))
            blk = tl.arange(0, HD // SB)
            is_pay = blk < (HD - RD) // SB
            amax = tl.maximum(tl.max(tl.abs(yb), axis=1), 1e-4) * (1.0 / 448.0)
            bits = amax.to(tl.int32, bitcast=True)
            e = ((bits >> 23) & 0xFF) - 127 + tl.where((bits & 0x7FFFFF) != 0, 1, 0)
            q = tl.minimum(tl.maximum(yb / tl.exp2(e.to(tl.float32))[:, None],
                                      -448.0), 448.0)
            pg = s // PROWS
            rw = s % PROWS
            base = pool_base + pg * PBYTES + rw * DS
            tl.store(pool_ptr + base + d, tl.reshape(q, (HD,)).to(tl.float8e4nv),
                     mask=d < HD - RD)
            tl.store(sc_ptr + pool_base + pg * PBYTES + PROWS * DS + rw * SROW + blk,
                     (e + 127).to(tl.uint8), mask=is_pay)
            tl.store(rope_ptr + (base + (HD - RD)) // 2 + (d - (HD - RD)), y,
                     mask=d >= HD - RD)
            if WRITE_OUT:
                # Round through e4m3 FIRST: the store below keeps `q` as
                # float8e4nv, so an unrounded `q` here hands prefill a bf16
                # value the arena does not hold (3 mantissa bits, up to ~6 %).
                qq = q.to(tl.float8e4nv).to(tl.float32)
                dq = tl.reshape(qq * tl.exp2(e.to(tl.float32))[:, None], (HD,))
                tl.store(out_ptr + b.to(tl.int64) * HD + d,
                         tl.where(d < HD - RD, dq, y.to(tl.float32)).to(tl.bfloat16))
        elif FP8:
            # Quantise the bf16 value, not the fp32 one, so this matches
            # `V4PagedWindow.quant` (which sees a bf16 kv) bit for bit.
            yb = tl.reshape(y.to(tl.float32), (HD // SB, SB))
            blk = tl.arange(0, HD // SB)
            is_pay = blk < (HD - RD) // SB
            amax = tl.maximum(tl.max(tl.abs(yb), axis=1), 1e-4) * (1.0 / 448.0)
            # ceil(log2(amax)) from the bits, as `_act_quant_kernel` does, so an
            # exact power of two rounds to itself and the twin agrees.
            bits = amax.to(tl.int32, bitcast=True)
            e = ((bits >> 23) & 0xFF) - 127 + tl.where((bits & 0x7FFFFF) != 0, 1, 0)
            q = tl.minimum(tl.maximum(yb / tl.exp2(e.to(tl.float32))[:, None],
                                      -448.0), 448.0)
            tl.store(pool_ptr + pool_base + s * stride_ps + d,
                     tl.reshape(q, (HD,)).to(tl.float8e4nv), mask=d < HD - RD)
            tl.store(sc_ptr + sc_base + s * stride_ss + blk,
                     (e + 127).to(tl.uint8), mask=is_pay)
            tl.store(rope_ptr + rope_base + s * stride_rs + (d - (HD - RD)), y,
                     mask=d >= HD - RD)
            if WRITE_OUT:
                # THE TABLE MUST BE WHAT THE ARENA HOLDS. Prefill attends this
                # table directly; decode attends the arena. If the table stayed
                # unquantised, one token would be attended in bf16 while it was
                # in the prompt and in fp8 forever after -- the model would
                # disagree with itself across the prefill/decode boundary.
                # Round through e4m3 FIRST: the store below keeps `q` as
                # float8e4nv, so an unrounded `q` here hands prefill a bf16
                # value the arena does not hold (3 mantissa bits, up to ~6 %).
                qq = q.to(tl.float8e4nv).to(tl.float32)
                dq = tl.reshape(qq * tl.exp2(e.to(tl.float32))[:, None], (HD,))
                tl.store(out_ptr + b.to(tl.int64) * HD + d,
                         tl.where(d < HD - RD, dq, y.to(tl.float32)).to(tl.bfloat16))
        else:
            tl.store(pool_ptr + pool_base + s * stride_ps + d, y)
            if WRITE_OUT:                               # prefill keeps kv as a table too
                tl.store(out_ptr + b.to(tl.int64) * HD + d, y)


def rms_weighted(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """`_norm(x, weight)` for a bf16 ``[..., N]`` tensor, one launch. ``N`` need not
    be a power of two (the lanes past it are masked)."""
    N = x.shape[-1]
    xf = x.reshape(-1, N)
    if xf.stride(1) != 1:
        xf = xf.contiguous()
    out = torch.empty(xf.shape, device=x.device, dtype=x.dtype)
    _rms_weighted_kernel[(xf.shape[0],)](xf, weight, out, xf.shape[0], xf.stride(0),
                                         N=N, EPS=eps, N_P2=triton.next_power_of_2(N), num_warps=4,
                                         **_pdl.kw(x.device))
    return out.reshape(x.shape)


def rms_weighted_mx(x: torch.Tensor, weight: torch.Tensor, eps: float, mx: bool = True,
                    dg: bool = False):
    """`rms_weighted` and the FP8 operand of its output in ONE launch: returns ``(out, op)``,
    ``out`` the bf16 ``[..., N]`` `rms_weighted` gives and ``op`` a
    `tnd.kernels.v4_fp8_linear.FP8Operand`: ``q`` (e4m3 ``[M, N]``, one power-of-two scale
    per 128), ``mx`` what `act_quant_mxfp8(out, 128)` gives as scales (flat uint8,
    ``ceil(M/128)*128 * ceil(N/128)*4`` bytes, pad bytes included; None without ``mx``)
    and ``dg`` what `deepgemm_ops.act_quant_fp8_dg(out)` gives as scales (int32
    ``[M, ceil(N/512)]``, M-major; None without ``dg``), bit for bit. ``N`` a multiple of
    128. The q path of a decode step hands ``op`` to every FP8 GEMM that reads ``qr``
    (``wq_b`` and the indexer's ``wq_b``, MXFP8 or DeepGEMM), so none launches its own
    quantiser ( row M3)."""
    from tnd.kernels.v4_fp8_linear import FP8Operand
    N = x.shape[-1]
    if N % 128:
        raise ValueError(f"rms_weighted_mx needs N % 128 == 0, got {N}")
    if not (mx or dg):
        raise ValueError("rms_weighted_mx: ask for mx, dg or both")
    xf = x.reshape(-1, N)
    if xf.stride(1) != 1:
        xf = xf.contiguous()
    M = xf.shape[0]
    n_cb = N // 128
    m_pad = -(-M // 128) * 128
    a_m = -(-M // 4) * 4
    n_dg = -(-n_cb // 4)
    out = torch.empty(xf.shape, device=x.device, dtype=x.dtype)
    q = torch.empty((M, N), dtype=torch.float8_e4m3fn, device=x.device)
    s = torch.empty((m_pad * n_cb * 4,), dtype=torch.uint8, device=x.device) if mx else None
    store = torch.empty((n_dg, a_m), dtype=torch.int32, device=x.device) if dg else None
    if M:
        _rms_weighted_mx_kernel[(m_pad if mx else a_m,)](
            xf, weight, out, q, s if mx else q, store.view(torch.uint8) if dg else q, M, xf.stride(0),
            n_cb, a_m, n_dg, N=N, EPS=eps, N_P2=triton.next_power_of_2(N), MX=bool(mx), DG=bool(dg),
            num_warps=4, **_pdl.kw(x.device))
    return out.reshape(x.shape), FP8Operand(q, s, store.t()[:M] if dg else None)


#: `heads_rope` launches the row-tiled kernel from this many rows up. Every
#: decode step stays below it (capture buckets end at 128 rows, EP pads decode
#: to max_num_seqs <= 256, MTP verify doubles that), so decode launches
#: `_heads_rope_kernel` as before.
HEADS_ROPE_TILED_MIN_ROWS = 1024
#: Heads per program in the tiled kernel when the head count allows it, else 4.
HEADS_ROPE_TILE_HEADS = 16


def use_tiled_rope(rows: int, heads: int) -> bool:
    """Whether `heads_rope` takes `_heads_rope_tiled_kernel` for ``rows`` x ``heads``:
    at least `HEADS_ROPE_TILED_MIN_ROWS` rows. The tiled kernel moves heads four at
    a time, so ``heads`` must be a multiple of 4. It was behind ``TND_V4_ROPE_TILED``
    (off) from 2026-11-02 because Triton contracted its rotation into other fused
    multiply-adds than the per-row kernel's (2 ulps, moved the greedy text); both
    now spell them out (`_rope_pairs_ref`) and give the same bits, so no switch."""
    return rows >= HEADS_ROPE_TILED_MIN_ROWS and heads % 4 == 0


def mx4_act_fused_on() -> bool:
    """`TND_V4_MX4_ACT_FUSED`: the mx4 route's SwiGLU epilogue writes the w2 GEMM's
    MXFP4 activation operands itself (`_mx4_gather_swiglu_quant_kernel`), so
    `mx4_rows` is not launched for `h` -- one launch less per MoE layer (fusion 1/5,
    ). ``0`` keeps the unfused pair
    which is the reference the tests compare against. Default OFF until a bench
    session measures the delta on the gate metric."""
    return os.environ.get("TND_V4_MX4_ACT_FUSED", "0") == "1"


# ---- the warp-per-head CUDA kernels (csrc/models/v4_heads_rope.cu) ------------------------------
# row 1: `_heads_rope_kernel` (the q path's per-head RMS + RoPE)
# and `_heads_rope_fp8_dg(_tiled)_kernel` (the o path's de-rotation + FP8) as one warp per (row,
# head), 8 heads a CTA, the same bits (tests/test_v4_heads_rope_cuda_gpu.py).

#: ``0`` keeps the Triton kernels (the A/B arm and the fallback); ``1`` or unset takes the CUDA
#: kernels wherever `heads_cuda_route` allows them. Anything else raises.
HEADS_CUDA_ENV = "TND_V4_HEADS_CUDA"
#: the one geometry the CUDA kernels are written for (DeepSeek-V4-Flash and -Pro)
HEADS_CUDA_HD, HEADS_CUDA_RD = 512, 64
_HEADS_OPS: list = []


def heads_cuda_ops():
    """``(v4_heads_norm_rope, v4_heads_rope_fp8_dg)`` from ``torch.ops.tnd_paged``, or None
    without a build that registers them."""
    if not _HEADS_OPS:
        ops = None
        try:
            import tnd.sampler  # noqa: F401 -- loads libtnd_paged_cuda.so, the torch.ops library
            ops = (torch.ops.tnd_paged.v4_heads_norm_rope, torch.ops.tnd_paged.v4_heads_rope_fp8_dg)
        except Exception:   # noqa: BLE001 -- no library, or a library without the ops
            ops = None
        _HEADS_OPS.append(ops)
    return _HEADS_OPS[0]


def heads_cuda_requested(env=None) -> bool:
    env = os.environ if env is None else env
    v = (env.get(HEADS_CUDA_ENV) or "1").strip()
    if v not in ("0", "1"):
        raise ValueError(f"{HEADS_CUDA_ENV}={v!r}; expected 0 or 1")
    return v == "1"


def heads_cuda_route(head_dim: int, rd: int, op_present: bool, aligned: bool, env=None) -> bool:
    """Whether a `heads_rope` / `heads_rope_fp8_dg` call MAY take the CUDA kernel: the op is in
    the build, the head is 512 dims with a 64-dim RoPE tail, and every tensor it reads or writes
    in vectors is aligned (``aligned``: the caller checks data pointers and row strides).
    `TND_V4_HEADS_CUDA` = 0 keeps the Triton kernels. Where it may, `heads_kernel` picks the
    faster of the two at the call's row count."""
    return (op_present and head_dim == HEADS_CUDA_HD and rd == HEADS_CUDA_RD and aligned
            and heads_cuda_requested(env))


#: `tnd.kernels.route_table` ops: the q path (RMS + RoPE), the bf16 o path (de-rotation alone)
#: and the FP8 o path (de-rotation + quantisation for DeepGEMM's wo_a)
HEADS_OP_NORM, HEADS_OP_PLAIN, HEADS_OP_FP8 = "v4.heads_rope.norm", "v4.heads_rope.plain", "v4.heads_rope.fp8_dg"
#: before a table exists (a test, a CPU-calibrated start, a failed measurement): the CUDA kernel up to
#: this many rows, where it measured faster on 1x B200 for the q path; the Triton kernel above
HEADS_FALLBACK_CUDA_MAX_ROWS = 256


def heads_kernel(op: str, rows: int) -> str:
    """``"cuda"`` or ``"triton"`` for one call of ``op`` at ``rows`` rows that `heads_cuda_route`
    allows: the table measured at load (`calibrate_heads`), else the fallback bound."""
    from tnd.kernels import route_table as rt
    return rt.pick(op, rows, "cuda" if rows <= HEADS_FALLBACK_CUDA_MAX_ROWS else "triton")


def calibrate_heads(H: int, HD: int, rd: int, device, rows=None, eps: float = 1e-6) -> dict:
    """Time the CUDA and the Triton kernels of the three `heads_*` ops at ``rows`` (default
    `route_table.ROWS` up to 4,096: larger steps take the 4,096 choice, and their inputs would
    take GiBs at load) and install the tables `heads_kernel` reads. Same bits either way
    (tests/test_v4_heads_rope_cuda_gpu.py), so only speed is chosen. Returns ``{op: {rows:
    {route: us}}}``; ``{}`` when the CUDA kernels cannot run here."""
    from tnd.kernels import route_table as rt
    ops = heads_cuda_ops()
    if ops is None or HD != HEADS_CUDA_HD or rd != HEADS_CUDA_RD or not heads_cuda_requested():
        return {}
    rows = tuple(r for r in rt.ROWS if r <= 4096) if rows is None else tuple(rows)
    dev = torch.device(device)
    P = 4096
    t = torch.arange(P, dtype=torch.float32)
    inv = 1.0 / (10000.0 ** (torch.arange(0, rd, 2, dtype=torch.float32) / rd))
    freqs = torch.polar(torch.ones(P, rd // 2), torch.outer(t, inv)).to(dev)
    fr = _real_freqs(freqs)
    pdl = bool(_pdl.kw(dev))
    data: dict[int, tuple] = {}

    def inputs(B):
        if B not in data:
            data.clear()                       # one size's buffers at a time
            g = torch.Generator(device=dev).manual_seed(B)
            x = torch.randn(B, H, HD, device=dev, generator=g).to(torch.bfloat16)
            pos = torch.randint(0, P, (B,), device=dev, generator=g)
            a_m = -(-B // 4) * 4
            data[B] = (x, pos, torch.empty_like(x),
                       torch.empty((B, H * HD), dtype=torch.float8_e4m3fn, device=dev),
                       torch.empty((H, a_m), dtype=torch.int32, device=dev))
        return data[B]

    def cuda_rope(norm, inverse):
        def make(B):
            x, pos, out, _q, _s = inputs(B)
            return lambda: ops[0](x, out, fr, pos, float(eps), norm, inverse, pdl)
        return make

    def triton_rope(norm, inverse):
        def make(B):
            x, pos, out, _q, _s = inputs(B)
            return lambda: heads_rope(x, freqs, pos, rd, eps, norm=norm, inverse=inverse,
                                      tiled=use_tiled_rope(B, H), out=out)
        return make

    def cuda_fp8(B):
        x, pos, _o, q, s = inputs(B)
        return lambda: ops[1](x, q, s, fr, pos, True, pdl)

    def triton_fp8(B):
        x, pos, _o, _q, _s = inputs(B)
        th = rope_fp8_tile_heads(B, H)
        return lambda: heads_rope_fp8_dg(x, freqs, pos, rd, inverse=True, tile_heads=th, tiled=th > 1)

    out = {}
    with torch.inference_mode():
        out[HEADS_OP_NORM] = rt.calibrate(HEADS_OP_NORM, {"cuda": cuda_rope(True, False),
                                                          "triton": triton_rope(True, False)}, rows)
        out[HEADS_OP_PLAIN] = rt.calibrate(HEADS_OP_PLAIN, {"cuda": cuda_rope(False, True),
                                                            "triton": triton_rope(False, True)}, rows)
        out[HEADS_OP_FP8] = rt.calibrate(HEADS_OP_FP8, {"cuda": cuda_fp8, "triton": triton_fp8}, rows)
    data.clear()
    return out


def _vec_ok(t: torch.Tensor, align: int, row_mult: int) -> bool:
    """``t``'s data pointer is ``align``-byte aligned and its row stride a multiple of
    ``row_mult`` elements: the CUDA kernels' vector loads and stores need both."""
    return t.data_ptr() % align == 0 and t.stride(0) % row_mult == 0


def _pos_ok(positions: torch.Tensor, rows: int, device) -> bool:
    """The CUDA kernels read ``positions`` as a contiguous int32 / int64 ``[rows]`` on the device."""
    return (positions.dim() == 1 and positions.shape[0] == rows and positions.is_contiguous()
            and positions.device == device and positions.dtype in (torch.int32, torch.int64))


def heads_rope(x: torch.Tensor, freqs_cis: torch.Tensor, positions: torch.Tensor, rd: int,
               eps: float = 1e-6, norm: bool = False, inverse: bool = False,
               tiled: bool | None = None, out: torch.Tensor | None = None) -> torch.Tensor:
    """``x`` ``[B, H, HD]`` bf16 -> same shape: optional per-head `rms_normalize`,
    then RoPE on the last ``rd`` dims at ``positions[b]`` (de-rotation when ``inverse``).
    ``tiled``: None picks the kernel (`heads_cuda_route`, then `use_tiled_rope`); True /
    False forces the row-tiled / the per-(row, head) Triton kernel (the GPU tests compare
    them with the CUDA kernel)."""
    B, H, HD = x.shape
    if HD & (HD - 1):
        raise ValueError(f"heads_rope needs a power-of-two head dim, got {HD}")
    forced = tiled is not None
    if tiled is None:
        tiled = use_tiled_rope(B, H)
    elif tiled and H % 4:
        raise ValueError(f"the tiled heads_rope moves heads four at a time, got {H} heads")
    # A row-strided x (each head contiguous, heads HD apart, rows any stride)
    # is read in place: under TP the attention output is the first H heads of
    # FlashMLA's [T, 64, HD] output (P6 of plan-2026-10-26). ``out`` likewise:
    # the query is written into the first H heads of the padded buffer.
    if x.stride(2) != 1 or x.stride(1) != HD:
        x = x.contiguous()
    if out is None:
        out = torch.empty((B, H, HD), dtype=x.dtype, device=x.device)
    elif tuple(out.shape) != (B, H, HD) or out.stride(2) != 1 or out.stride(1) != HD \
            or out.dtype != x.dtype:
        raise ValueError("heads_rope: `out` must be [B, H, HD] with contiguous heads, "
                         f"{x.dtype}; got {tuple(out.shape)} strides {out.stride()} {out.dtype}")
    sxb, sob = x.stride(0), out.stride(0)
    if not forced and B and x.dtype == torch.bfloat16:
        ops = heads_cuda_ops()
        if heads_cuda_route(HD, rd, ops is not None,
                            _vec_ok(x, 16, 8) and _vec_ok(out, 16, 8)
                            and _pos_ok(positions, B, x.device)
                            and freqs_cis.data_ptr() % 16 == 0) \
                and heads_kernel(HEADS_OP_NORM if norm else HEADS_OP_PLAIN, B) == "cuda":
            ops[0](x, out, _real_freqs(freqs_cis), positions, float(eps), bool(norm), bool(inverse),
                   bool(_pdl.kw(x.device)))
            return out
    if tiled:
        hpp = HEADS_ROPE_TILE_HEADS if H % HEADS_ROPE_TILE_HEADS == 0 else 4
        # num_warps=4 as below: the bit-identity depends on it (kernel docstring)
        _heads_rope_tiled_kernel[(B, H // hpp)](x, out, _real_freqs(freqs_cis), positions, H,
                                                sxb, sob,
                                                HD=HD, RD=rd, EPS=eps, NORM=norm,
                                                INVERSE=inverse, HPP=hpp, num_warps=4)
        return out
    _heads_rope_kernel[(B, H)](x, out, _real_freqs(freqs_cis), positions, B, H, sxb, sob,
                               HD=HD, RD=rd, EPS=eps, NORM=norm, INVERSE=inverse, num_warps=4,
                               **_pdl.kw(x.device))
    return out


def heads_rope_tail_(x: torch.Tensor, freqs_cis: torch.Tensor, positions: torch.Tensor,
                     rd: int, inverse: bool = False) -> torch.Tensor:
    """`heads_rope(x, ..., norm=False)` IN PLACE: rotates the last ``rd`` dims of
    every head of ``x`` ``[B, H, HD]`` bf16 and returns ``x``. The other dims are
    not touched, so the call moves ``rd / HD`` of `heads_rope`'s bytes. Same
    values as `heads_rope` (tests/test_v4_heads_rope_gpu.py). ``x``'s heads must be
    contiguous; its rows may have any stride (a view into a wider buffer)."""
    B, H, HD = x.shape
    if x.stride(2) != 1 or x.stride(1) != HD or x.dtype != torch.bfloat16 or rd & (rd - 1):
        raise ValueError(f"heads_rope_tail_: needs bf16 [B, H, HD] with contiguous heads and a "
                         f"power-of-two rd; got {x.dtype} strides {x.stride()} rd={rd}")
    if B:
        _heads_rope_tail_kernel[(B,)](x, _real_freqs(freqs_cis), positions, H, x.stride(0),
                                      HP=triton.next_power_of_2(H), HD=HD, RD=rd,
                                      INVERSE=inverse, num_warps=4)
    return x


# ``n_rows`` (the step's rows), ``A_M`` (the rows rounded up to 4: the scale store's column
# stride) and ``pos_ptr`` (a step's positions, read one per program) change with the step.
# ``n_rows`` only bounds the rows; ``A_M`` scales the address of the 4-byte scale groups, which
# stay 4-byte aligned in every class (``A_M`` is a multiple of 4); the position is one load. No
# class of theirs widens an access. Specialised, a served step whose row count fell in another
# %16 class than the load's compiled the tiled kernel anew (4x B300 EP4, arm E: the 099c3bd64
# build with 1c3058c56's Python; ``HPP`` 4, ``n_rows`` not 16-divisible, once each on 3 ranks).
# ``HPP`` and ``INVERSE`` stay compile-time: `tnd.kernels.v4_variant_warm` compiles each one a
# served step can reach.
# (Spelled out in each decorator: tests/test_v4_served_key_cover.py reads it from the source.)


if HAVE_TRITON:

    @triton.jit(do_not_specialize=["n_rows", "A_M", "pos_ptr"])
    def _heads_rope_fp8_dg_kernel(x_ptr, q_ptr, s_ptr, freqs_ptr, pos_ptr, n_rows, H, A_M,
                                  HD: tl.constexpr, RD: tl.constexpr, INVERSE: tl.constexpr, PDL: tl.constexpr = False):
        """`_heads_rope_kernel` (NORM off) whose output goes straight to FP8 for DeepGEMM.

        One program per (row, head), as `_heads_rope_kernel`. The rotated head is
        rounded to bf16 -- the bytes `heads_rope` would store -- and then quantised
        exactly as `deepgemm_ops._act_quant_dg_kernel` quantises a bf16 row: one
        power-of-two scale per 128 values (``2^ceil(log2(max(amax, 1e-4) / 448))``).
        Values go to ``q`` ``[rows, H*HD]`` e4m3; each scale byte ``e + 127`` goes to
        its byte of DeepGEMM's packed word, ``s_ptr`` being the int32 store
        ``[H*HD/512, A_M]`` viewed as bytes (group ``k`` of row ``b`` -> word
        ``(k // 4, b)``, byte ``k % 4``). Rows ``n_rows .. A_M - 1`` only write zero
        scale bytes, so every byte of the store is defined without a memset.

        Equal byte for byte to ``act_quant_fp8_dg(heads_rope(x, ..., inverse=INVERSE)
        .reshape(rows, -1))``: the rotation is elementwise, so its bf16 result does
        not depend on the program's layout, and the quantisation is the same ops.
        It reads the bf16 head once and writes 1 + 1/128 bytes per value, where the
        two-kernel path writes bf16 and reads it back."""
        if PDL:            # before any load or store (`tnd.kernels.pdl`)
            gdc_wait()
        b = tl.program_id(0)
        h = tl.program_id(1)
        G: tl.constexpr = HD // 128
        gidx = h * G + tl.arange(0, G)
        sbyte = (gidx // 4).to(tl.int64) * A_M * 4 + gidx % 4
        if b >= n_rows:
            tl.store(s_ptr + sbyte + b.to(tl.int64) * 4, tl.zeros((G,), dtype=tl.uint8))
            return
        d = tl.arange(0, HD)
        base = (b.to(tl.int64) * H + h) * HD
        x = tl.load(x_ptr + base + d).to(tl.float32)
        pos = tl.load(pos_ptr + b).to(tl.int64)
        k = tl.arange(0, HD // 2)
        is_tail = k >= (HD - RD) // 2
        fk = tl.where(is_tail, k - (HD - RD) // 2, 0)
        fpos = pos * (RD // 2) * 2
        cos = tl.where(is_tail, tl.load(freqs_ptr + fpos + fk * 2), 1.0)
        sin = tl.where(is_tail, tl.load(freqs_ptr + fpos + fk * 2 + 1), 0.0)
        if INVERSE:
            sin = -sin
        y = _rope_all_pairs(x, cos, sin).to(tl.bfloat16).to(tl.float32)
        y2 = tl.reshape(y, (G, 128))
        amax = tl.maximum(tl.max(tl.abs(y2), axis=1), 1e-4) * (1.0 / 448.0)
        bits = amax.to(tl.int32, bitcast=True)
        e = ((bits >> 23) & 0xFF) - 127 + tl.where((bits & 0x7FFFFF) != 0, 1, 0)
        sc = tl.exp2(e.to(tl.float32))
        q = tl.minimum(tl.maximum(y2 / sc[:, None], -448.0), 448.0)
        offs = tl.arange(0, G)[:, None] * 128 + tl.arange(0, 128)[None, :]
        tl.store(q_ptr + base + offs, q.to(tl.float8e4nv))
        tl.store(s_ptr + sbyte + b.to(tl.int64) * 4, (e + 127).to(tl.uint8))


if HAVE_TRITON:

    @triton.jit(do_not_specialize=["n_rows", "A_M", "pos_ptr"])
    def _heads_rope_fp8_dg_tiled_kernel(x_ptr, q_ptr, s_ptr, freqs_ptr, pos_ptr, n_rows, H, A_M,
                                        HD: tl.constexpr, RD: tl.constexpr, INVERSE: tl.constexpr,
                                        HPP: tl.constexpr):
        """`_heads_rope_fp8_dg_kernel` for HPP heads of one row per program, grid
        (A_M, H / HPP): one [HPP, HD] tile in, one [HPP, HD] e4m3 tile and HPP*HD/128
        scale bytes out. Same per-value arithmetic (the rotation is elementwise, the
        amax a max), so the same bytes; HPP times the work per program."""
        b = tl.program_id(0)
        hb = tl.program_id(1)
        G: tl.constexpr = HD // 128
        gidx = hb * (HPP * G) + tl.arange(0, HPP * G)
        sbyte = (gidx // 4).to(tl.int64) * A_M * 4 + gidx % 4
        if b >= n_rows:
            tl.store(s_ptr + sbyte + b.to(tl.int64) * 4, tl.zeros((HPP * G,), dtype=tl.uint8))
            return
        base = (b.to(tl.int64) * H + hb * HPP) * HD
        offs = tl.arange(0, HPP)[:, None] * HD + tl.arange(0, HD)[None, :]
        x = tl.load(x_ptr + base + offs).to(tl.float32)                       # [HPP, HD]
        pos = tl.load(pos_ptr + b).to(tl.int64)
        k = tl.arange(0, HD // 2)
        is_tail = k >= (HD - RD) // 2
        fk = tl.where(is_tail, k - (HD - RD) // 2, 0)
        fpos = pos * (RD // 2) * 2
        cos = tl.where(is_tail, tl.load(freqs_ptr + fpos + fk * 2), 1.0)
        sin = tl.where(is_tail, tl.load(freqs_ptr + fpos + fk * 2 + 1), 0.0)
        if INVERSE:
            sin = -sin
        re, im = tl.split(tl.reshape(x, (HPP, HD // 2, 2)))
        ore = re * cos[None, :] - im * sin[None, :]
        oim = re * sin[None, :] + im * cos[None, :]
        y = tl.reshape(tl.join(ore, oim), (HPP, HD)).to(tl.bfloat16).to(tl.float32)
        y2 = tl.reshape(y, (HPP * G, 128))
        amax = tl.maximum(tl.max(tl.abs(y2), axis=1), 1e-4) * (1.0 / 448.0)
        bits = amax.to(tl.int32, bitcast=True)
        e = ((bits >> 23) & 0xFF) - 127 + tl.where((bits & 0x7FFFFF) != 0, 1, 0)
        sc = tl.exp2(e.to(tl.float32))
        q = tl.minimum(tl.maximum(y2 / sc[:, None], -448.0), 448.0)
        qoffs = tl.arange(0, HPP * G)[:, None] * 128 + tl.arange(0, 128)[None, :]
        tl.store(q_ptr + base + qoffs, q.to(tl.float8e4nv))
        tl.store(s_ptr + sbyte + b.to(tl.int64) * 4, (e + 127).to(tl.uint8))


def rope_fp8_tile_heads(rows: int, heads: int) -> int:
    """Heads per program for `heads_rope_fp8_dg`; 1 = the per-(row, head) kernel.
    Measured on 1xB200 (64 heads x 512, 2026-10-26, µs per call): 1 row 2.00 /
    2.29 / 2.54 / 2.98 for 1 / 4 / 8 / 16 heads; 64 rows 5.59 / 3.76 / 3.80 / 3.90;
    1,024 rows 59.83 / 31.49 / 28.15 / 24.88; 8,192 rows 480.32 / 238.78 / 210.30 /
    181.10 (heads_rope alone: 301.93). From 256 rows the launch takes 8 heads at 2 warps
    (`_rope_fp8_warps`): 1xB300, us per call, 16 heads x 8 warps -> 8 heads x 2 warps:
    512 rows 12.2 -> 11.4, 1,024 23.6 -> 21.4, 4,096 89.3 -> 76.0, 8,192 176.0 -> 149.5,
    9,600 205.0 -> 174.1, same bytes (runs/M2_q/rope_fp8_cfg.py, 2026-11-04). Below 256
    rows every configuration timed ~7 us (launch-bound)."""
    for hpp, min_rows in ((8, 256), (4, 8)):
        if rows >= min_rows and heads % hpp == 0:
            return hpp
    return 1


def _rope_fp8_warps(tile_heads: int) -> int:
    """Warps per program of the tiled `heads_rope_fp8_dg` kernel: 2 at 8 heads (the B300 sweep
    in `rope_fp8_tile_heads`), else the 8 it always had."""
    return 2 if tile_heads == 8 else 8


def heads_rope_fp8_dg(x: torch.Tensor, freqs_cis: torch.Tensor, positions: torch.Tensor,
                      rd: int, inverse: bool = True, tiled: bool | None = None,
                      tile_heads: int | None = None):
    """`heads_rope` (no norm) fused with `deepgemm_ops.act_quant_fp8_dg`: ``x``
    ``[B, H, HD]`` bf16 -> (e4m3 ``[B, H*HD]``, int32 ``[B, H*HD/512]`` M-major with
    column stride ``align(B, 4)``), the activation layout DeepGEMM's sm_100 FP8
    kernels read. Byte-identical to the two kernels in sequence; one launch.
    For V4's `wo_a` input ( P2): viewed as
    ``[B, 8, 4096]`` and ``[B, 8, 8]`` it feeds ``deep_gemm.fp8_einsum("bhr,hdr->bhd")``."""
    if not (HAVE_TRITON and x.is_cuda):
        raise ValueError("heads_rope_fp8_dg is a CUDA kernel; the reference is "
                         "deepgemm_ops.act_quant_fp8_dg_torch(heads_rope(...).reshape(B, -1))")
    B, H, HD = x.shape
    if HD & (HD - 1) or HD % 128:
        raise ValueError(f"heads_rope_fp8_dg needs a power-of-two head dim divisible by 128, got {HD}")
    if (H * HD) % 512:
        raise ValueError(f"H*HD={H * HD} must be a multiple of 512 (whole packed scale words)")
    x = x.contiguous()
    K, a_m = H * HD, -(-B // 4) * 4
    q = torch.empty((B, K), dtype=torch.float8_e4m3fn, device=x.device)
    store = torch.empty((K // 512, a_m), dtype=torch.int32, device=x.device)
    if tiled is None and tile_heads is None and a_m:
        ops = heads_cuda_ops()
        if heads_cuda_route(HD, rd, ops is not None,
                            x.data_ptr() % 16 == 0 and _pos_ok(positions, B, x.device)
                            and freqs_cis.data_ptr() % 16 == 0) \
                and heads_kernel(HEADS_OP_FP8, B) == "cuda":
            ops[1](x, q, store, _real_freqs(freqs_cis), positions, bool(inverse), bool(_pdl.kw(x.device)))
            return q, store.t()[:B]
    if tile_heads is None:
        tile_heads = rope_fp8_tile_heads(B, H) if tiled is None else 16 if H % 16 == 0 else 4
    if tiled is None:
        tiled = tile_heads > 1
    if tiled and H % tile_heads:
        raise ValueError(f"the tiled kernel moves {tile_heads} heads per program, got {H} heads")
    if a_m and tiled:
        _heads_rope_fp8_dg_tiled_kernel[(a_m, H // tile_heads)](
            x, q, store.view(torch.uint8), _real_freqs(freqs_cis), positions, B, H, a_m,
            HD=HD, RD=rd, INVERSE=inverse, HPP=tile_heads, num_warps=_rope_fp8_warps(tile_heads))
    elif a_m:
        _heads_rope_fp8_dg_kernel[(a_m, H)](x, q, store.view(torch.uint8), _real_freqs(freqs_cis),
                                           positions, B, H, a_m, HD=HD, RD=rd,
                                           INVERSE=inverse, num_warps=4, **_pdl.kw(x.device))
    return q, store.t()[:B]


def norm_rope_write(x: torch.Tensor, weight: torch.Tensor, eps: float, freqs_cis: torch.Tensor,
                    positions: torch.Tensor, window, layer: int, slots: torch.Tensor, rd: int,
                    return_kv: bool = False):
    """The kv path in one launch; writes into ``window.pool[layer]``. With
    ``return_kv`` the rotated kv ``[B, HD]`` bf16 is also returned (prefill attends
    the prompt's own kv as a table)."""
    B, HD = x.shape
    if x.stride(1) != 1:
        x = x.contiguous()
    # Window planes: a block's slot
    # becomes its plane's row. Without planes `store_slots` returns `slots`.
    store = getattr(window, "store_slots", None)
    if store is not None:
        slots = store(slots)
    pool = window.pool
    page = getattr(window, "page", None)
    if page is not None:
        # FP8 pages: three views of the page bytes (payload, scale, RoPE)
        from tnd.kv_storage import count_fused_store
        count_fused_store("window", "norm_rope_write")
        pg8 = pool.view(torch.float8_e4m3fn)
        pbf = pool.view(torch.bfloat16)
        out = (torch.empty(B, HD, device=x.device, dtype=torch.bfloat16) if return_kv
               else pbf)
        pay = HD - rd
        _norm_rope_write_kernel[(B,)](x, weight, _real_freqs(freqs_cis), positions, slots, pg8,
                                      out, pool, pbf,
                                      B, int(layer) * pool.stride(0), int(window.trash), 0,
                                      x.stride(0), 0, 0, 0, 0,
                                      HD=HD, RD=rd, EPS=eps, WRITE_OUT=return_kv, FP8=False,
                                      SB=pay if pay < 64 else 64, WHOLE=False,
                                      PAGE=True, PROWS=page.entries_per_block,
                                      PBYTES=page.page_bytes, DS=page.data_stride,
                                      SROW=page.scale_row, num_warps=4, **_pdl.kw(x.device))
        return out if return_kv else None
    fp8 = bool(getattr(window, "fp8", False))
    # The dummy `out_ptr` must be a bf16 tensor even when nothing is written to
    # it: an fp8 `pool` would give the (dead) store branch an fp8 element type.
    dummy = window.rope if fp8 else pool
    out = torch.empty(B, HD, device=x.device, dtype=torch.bfloat16) if return_kv else dummy
    sc = window.scale if fp8 else pool
    rope = window.rope if fp8 else pool
    _norm_rope_write_kernel[(B,)](x, weight, _real_freqs(freqs_cis), positions, slots, pool, out,
                                  sc, rope,
                                  B, int(layer) * pool.stride(0), int(window.trash), pool.stride(1),
                                  x.stride(0),
                                  int(layer) * sc.stride(0), sc.stride(1),
                                  int(layer) * rope.stride(0), rope.stride(1),
                                  HD=HD, RD=rd, EPS=eps, WRITE_OUT=return_kv, FP8=fp8,
                                  SB=int(getattr(window, "scale_block", 64)), WHOLE=False,
                                  num_warps=4, **_pdl.kw(x.device))
    return out if return_kv else None


def norm_rope_write_v41(x: torch.Tensor, weight: torch.Tensor, eps: float, freqs_cis: torch.Tensor,
                        positions: torch.Tensor, store, layer: int, slots: torch.Tensor,
                        rd: int) -> torch.Tensor:
    """DeepSeek-V4.1's kv path in one launch ( row 2)
    `V41RMSNorm` + `_rope_tail` + `fp8_round_trip(kv, 32)` + `V41WindowStore.write`.
    ``x`` ``[T, HD]`` bf16 (any row stride), ``positions`` ``[T]`` on the device,
    ``slots`` ``[T]`` (-1 = the trash slot). Writes ``store.vals[layer]`` /
    ``store.scales[layer]`` and returns the round-tripped bf16 kv ``[T, HD]``, the
    row the attention table holds. Same kernel as `norm_rope_write` (``WHOLE``)."""
    T, HD = x.shape
    if x.stride(1) != 1:
        x = x.contiguous()
    pos = positions.reshape(-1)
    if pos.numel() != T or slots.numel() != T:
        raise ValueError(f"{T} rows, {pos.numel()} positions, {slots.numel()} slots")
    if pos.device != x.device:
        raise ValueError(f"positions on {pos.device}, kv on {x.device}")
    vals, scales = store.vals, store.scales
    SB = HD // scales.shape[-1]
    out = torch.empty(T, HD, device=x.device, dtype=torch.bfloat16)
    _norm_rope_write_kernel[(T,)](x, weight, _real_freqs(freqs_cis), pos.contiguous(),
                                  slots.contiguous(), vals, out, scales, out,
                                  T, int(layer) * vals.stride(0), int(store.trash), vals.stride(1),
                                  x.stride(0),
                                  int(layer) * scales.stride(0), scales.stride(1), 0, 0,
                                  HD=HD, RD=rd, EPS=eps, WRITE_OUT=True, FP8=False,
                                  SB=SB, WHOLE=True, num_warps=4, **_pdl.kw(x.device))
    return out


def norm_rope_write_v41_torch(x: torch.Tensor, weight: torch.Tensor, eps: float,
                              freqs_rows: torch.Tensor, rd: int):
    """The CPU twin of `norm_rope_write_v41`, in the kernel's order and with its
    bits-based ``ceil(log2)`` for both scales: returns ``(kv bf16 [T, HD], fp8
    values [T, HD], scale bytes [T, HD/32])``. ``freqs_rows`` is the complex RoPE row
    of each token ``[T, rd/2]`` (the gathered table, as the torch chain takes it)."""
    from tnd.models.deepseek_v41_layers import rope
    T, HD = x.shape
    h = x.float()
    h = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + eps)
    y = (weight.float() * h).to(torch.bfloat16)                          # V41RMSNorm
    y = torch.cat([y[..., :-rd], rope(y[..., -rd:].view(1, T, rd), freqs_rows.view(1, T, -1))[0]],
                  dim=-1)                                                # _rope_tail
    SB = 32
    yb = y.float().reshape(T, HD // SB, SB)

    def ceil_log2_bits(v):
        bits = v.contiguous().view(torch.int32)
        return ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    amax = yb.abs().amax(-1, keepdim=True).clamp(min=1e-4) * (1.0 / 448.0)
    sc1 = pow2_from_exponent(ceil_log2_bits(amax))
    q1 = (yb / sc1).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    rt = (q1 * sc1).reshape(T, HD).to(torch.bfloat16)                   # fp8_round_trip
    g = rt.float().reshape(T, HD // SB, SB)
    amax2 = g.abs().amax(-1, keepdim=True) * (1.0 / 448.0)
    e2 = ceil_log2_bits(amax2)
    e2 = torch.where(amax2 > 0, e2, torch.zeros_like(e2)).clamp(-126, 127)
    q2 = (g / pow2_from_exponent(e2)).to(torch.float8_e4m3fn)           # quant_window
    return rt, q2.reshape(T, HD), (e2 + 127).to(torch.uint8).reshape(T, HD // SB)


# ---- step 4: the MoE glue ---------------------------------------------------

if HAVE_TRITON:
    from triton.language.extra import libdevice as _libdevice

    @triton.jit
    def _gate_select_kernel(s_ptr, bias_ptr, hash_ptr, w_ptr, i_ptr, n_rows,
                            E: tl.constexpr, E_PAD: tl.constexpr, K: tl.constexpr,
                            HASH: tl.constexpr, ROUTE_SCALE: tl.constexpr,
                            RAW_SOFTMAX: tl.constexpr = False,
                            HAS_BIAS: tl.constexpr = True,
                            INTERP: tl.constexpr = False):
        """`V4Gate.forward` after its GEMM: scores -> a selection score, top-K (or
        the hash table's ids), gather, normalise.

        Two selection/normalise pairs, chosen by ``RAW_SOFTMAX`` (one row per
        program either way; this is the shared shape, not two kernels):

        * ``RAW_SOFTMAX=False`` (``sqrtsoftplus``, V4's own gate): the
          selection score is ``sqrt(softplus(s)) [+ bias]``; the gathered
          value is the UNBIASED ``sqrt(softplus(s))``; the K gathered values
          are linearly summed and divided by their sum, times
          ``route_scale``. This is V4's original behaviour, unchanged.
        * ``RAW_SOFTMAX=True`` (gpt-oss top-4, Qwen3-MoE top-8 -- plan G1b,
          ): the selection score is the raw logit ``s`` itself
          (``+ bias`` only when ``HAS_BIAS``; gpt-oss and Qwen3-MoE route with
          no bias); the gathered value is that same raw logit; the K
          gathered values are softmaxed (not linearly summed), matching
          gpt-oss's own `route_top_k` (`python/tnd/models/gpt_oss.py`) and,
          algebraically, Qwen3-MoE's "softmax all experts, top-k, renormalise"
          (`tests/test_v4_gate_select_raw_softmax.py` proves the equivalence
          and checks both against this kernel). ``route_scale`` plays no
          part here; callers pass 1.0.

        ``E_PAD`` is ``E`` rounded up to a power of two (`tl.arange` needs one;
        DeepSeek-V4.1 has 384 experts). Lanes ``e >= E`` read nothing and get
        a selection score of -inf, so top-K never picks them.

        Tie-breaking is `tl.argmax`'s own, unspecified by Triton and not
        claimed to match `torch.topk`'s (also unspecified -- empirically not
        "lowest index wins": `tests/test_v4_gate_select_raw_softmax.py`)."""
        b = tl.program_id(0)
        if b >= n_rows:
            return
        e = tl.arange(0, E_PAD)
        real = e < E
        s = tl.load(s_ptr + b * E + e, mask=real, other=0.0)
        if RAW_SOFTMAX:
            orig = tl.where(real, s, 0.0)
        else:
            # F.softplus: log1p(exp(x)), x itself above the threshold 20.
            # INTERP substitutes log(1+x) for log1p(x): libdevice.log1p is
            # unresolved under the CPU interpreter (see _INTERP's definition
            # above). Identical in exact arithmetic; differs only in float
            # precision for exp(s) very close to 0 (s very negative), where
            # softplus(s) is itself near 0 either way -- inconsequential for
            # which expert a selection score of that magnitude would ever
            # select. Real hardware keeps libdevice.log1p, unchanged.
            if INTERP:
                exp_s = tl.exp(s)
                softplus = tl.where(s > 20.0, s, tl.log(1.0 + exp_s))
            else:
                softplus = tl.where(s > 20.0, s, _libdevice.log1p(tl.exp(s)))
            orig = tl.sqrt(softplus)
            orig = tl.where(real, orig, 0.0)
        if HASH:
            sel = orig * 0.0 - 1.0
        else:
            if HAS_BIAS:
                sel = orig + tl.load(bias_ptr + e, mask=real, other=0.0).to(tl.float32)
            else:
                sel = orig
            sel = tl.where(real, sel, float("-inf"))
        wsum = 0.0
        wmax = float("-inf")
        for k in tl.static_range(K):
            if HASH:
                idx = tl.load(hash_ptr + b * K + k).to(tl.int32)
            else:
                idx = tl.argmax(sel, axis=0).to(tl.int32)
                sel = tl.where(e == idx, float("-inf"), sel)
            w = tl.sum(tl.where(e == idx, orig, 0.0), axis=0)
            wsum += w
            wmax = tl.maximum(wmax, w)
            tl.store(w_ptr + b * K + k, w)
            tl.store(i_ptr + b * K + k, idx.to(tl.int64))
        if RAW_SOFTMAX:
            esum = 0.0
            for k in tl.static_range(K):      # pass 1: exp(w - max), and its sum
                w = tl.load(w_ptr + b * K + k)
                ew = tl.exp(w - wmax)
                tl.store(w_ptr + b * K + k, ew)
                esum += ew
            for k in tl.static_range(K):      # pass 2: normalise
                ew = tl.load(w_ptr + b * K + k)
                tl.store(w_ptr + b * K + k, ew / esum)
        else:
            for k in tl.static_range(K):      # K = 6 is not a power of two: no arange
                w = tl.load(w_ptr + b * K + k)
                tl.store(w_ptr + b * K + k, w / wsum * ROUTE_SCALE)

    @triton.jit
    def _route_prep_kernel(ids_ptr, w_ptr, ids_out, w_out, n, E, FILL, BLOCK: tl.constexpr):
        """`fi_mask_sentinel(ids.to(int32), weights.float(), E)` in one launch: the id
        is cast first, as the torch chain casts it, then an id outside [0, E) becomes
        FILL at weight +0.0."""
        o = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = o < n
        i = tl.load(ids_ptr + o, mask=m, other=0).to(tl.int32)
        w = tl.load(w_ptr + o, mask=m, other=0.0).to(tl.float32)
        live = (i >= 0) & (i < E)
        tl.store(ids_out + o, tl.where(live, i, FILL), mask=m)
        tl.store(w_out + o, tl.where(live, w, 0.0), mask=m)

    @triton.jit
    def _swiglu_kernel(g_ptr, u_ptr, out_ptr, n_rows, stride_g, stride_u,
                       N: tl.constexpr, LIMIT: tl.constexpr, BLOCK: tl.constexpr):
        """`V4Expert.forward`'s middle: clamp (up both sides, gate from above),
        silu(gate) * up, in fp32 from bf16 GEMM outputs, back to bf16. ``gate`` and
        ``up`` may be the two column halves of one GEMM output (row strides)."""
        r = tl.program_id(0)
        c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        m = c < N
        g = tl.load(g_ptr + r.to(tl.int64) * stride_g + c, mask=m, other=0.0).to(tl.float32)
        u = tl.load(u_ptr + r.to(tl.int64) * stride_u + c, mask=m, other=0.0).to(tl.float32)
        if LIMIT > 0:
            u = tl.minimum(tl.maximum(u, -LIMIT), LIMIT)
            g = tl.minimum(g, LIMIT)
        h = g * tl.sigmoid(g) * u
        tl.store(out_ptr + r.to(tl.int64) * N + c, h.to(tl.bfloat16), mask=m)

    @triton.jit
    def _mx4_gather_swiglu_kernel(y_ptr, row_ptr, out_ptr, P, stride_y,
                                  I: tl.constexpr, TERMS: tl.constexpr, LIMIT: tl.constexpr,
                                  BLOCK_I: tl.constexpr, INTERLEAVE64: tl.constexpr):
        """grouped_mx4's epilogue for w1|w3 fused with SwiGLU: pair p reads its
        TERMS rows of y (`[R*TERMS, 2I]` bf16), sums them in fp32, splits gate|up,
        clamps, silu(gate)*up -> `[P, I]` bf16. A pad pair (row -1) writes zeros."""
        p = tl.program_id(0)
        c = tl.program_id(1) * BLOCK_I + tl.arange(0, BLOCK_I)
        m = c < I
        row = tl.load(row_ptr + p).to(tl.int64)
        g = tl.zeros((BLOCK_I,), dtype=tl.float32)
        u = tl.zeros((BLOCK_I,), dtype=tl.float32)
        if INTERLEAVE64:
            # w13 rows in 64-blocks (up block j, gate block j): output col c reads
            # up at 128 j + r and gate at 128 j + 64 + r, j = c // 64, r = c % 64
            cu = (c // 64) * 128 + (c % 64)
            cg = cu + 64
        else:
            cg = c
            cu = I + c
        for t in tl.static_range(TERMS):
            base = (row * TERMS + t) * stride_y
            g += tl.load(y_ptr + base + cg, mask=m & (row >= 0), other=0.0).to(tl.float32)
            u += tl.load(y_ptr + base + cu, mask=m & (row >= 0), other=0.0).to(tl.float32)
        if LIMIT > 0:
            u = tl.minimum(tl.maximum(u, -LIMIT), LIMIT)
            g = tl.minimum(g, LIMIT)
        h = g * tl.sigmoid(g) * u
        tl.store(out_ptr + p * I + c, h.to(tl.bfloat16), mask=m)

    @triton.jit
    def _mx4_gather_swiglu_quant_kernel(y_ptr, row_ptr, a_ptr, s_ptr, P, stride_y, stride_a, n_cb,
                                        I: tl.constexpr, TERMS: tl.constexpr, LIMIT: tl.constexpr,
                                        BLOCK_I: tl.constexpr, INTERLEAVE64: tl.constexpr):
        """`_mx4_gather_swiglu_kernel` and `_mx4_rows_kernel` in ONE launch (fusion
        1/5): pair p reads its TERMS
        rows of y (`[R*TERMS, 2I]` bf16), sums them in fp32, splits gate|up, clamps,
        takes silu(gate)*up and rounds to bf16 -- then quantises that bf16 row to
        MXFP4 in TERMS residual terms straight into the packed nibbles and the
        blocked E8M0 scale tile `grouped_mx4_y_act` feeds the w2 GEMM. The bf16 row
        is never written: nothing on this route reads it. A pad pair (row -1)
        writes nothing. The quantiser is `_mx4_rows_kernel`'s op for op, on the same
        bf16 h, so the bytes are the same ones `mx4_rows` would write."""
        p = tl.program_id(0)
        kb = tl.program_id(1) * (BLOCK_I // 32)
        c = tl.program_id(1) * BLOCK_I + tl.arange(0, BLOCK_I)
        m = c < I
        row = tl.load(row_ptr + p).to(tl.int64)
        g = tl.zeros((BLOCK_I,), dtype=tl.float32)
        u = tl.zeros((BLOCK_I,), dtype=tl.float32)
        if INTERLEAVE64:
            # w13 rows in 64-blocks (up block j, gate block j): output col c reads
            # up at 128 j + r and gate at 128 j + 64 + r, j = c // 64, r = c % 64
            cu = (c // 64) * 128 + (c % 64)
            cg = cu + 64
        else:
            cg = c
            cu = I + c
        for t in tl.static_range(TERMS):
            base = (row * TERMS + t) * stride_y
            g += tl.load(y_ptr + base + cg, mask=m & (row >= 0), other=0.0).to(tl.float32)
            u += tl.load(y_ptr + base + cu, mask=m & (row >= 0), other=0.0).to(tl.float32)
        if LIMIT > 0:
            u = tl.minimum(tl.maximum(u, -LIMIT), LIMIT)
            g = tl.minimum(g, LIMIT)
        h = (g * tl.sigmoid(g) * u).to(tl.bfloat16).to(tl.float32)
        NSC: tl.constexpr = BLOCK_I // 32
        resid = tl.reshape(h, (NSC, 32))
        for term in tl.static_range(TERMS):
            amax = tl.maximum(tl.max(tl.abs(resid), axis=1), 6.0 * 1.1754943508222875e-38)   # [NSC]
            # e = ceil(log2(amax / 6)) from the float bits
            a6 = amax * (1.0 / 6.0)
            bits = a6.to(tl.int32, bitcast=True)
            e = ((bits >> 23) & 0xFF) - 127 + tl.where((bits & 0x7FFFFF) != 0, 1, 0)
            sc = tl.exp2(e.to(tl.float32))
            v = tl.minimum(tl.maximum(resid / sc[:, None], -6.0), 6.0)
            mag = tl.abs(v)
            # nearest e2m1 magnitude {0,.5,1,1.5,2,3,4,6}; midpoints .25,.75,1.25,1.75,2.5,3.5,5;
            # a tie goes to the EVEN code (the reference's `round_to_e2m1`): up at .75, 1.75, 3.5
            code = (tl.where(mag > 0.25, 1, 0) + tl.where(mag >= 0.75, 1, 0) + tl.where(mag > 1.25, 1, 0)
                    + tl.where(mag >= 1.75, 1, 0) + tl.where(mag > 2.5, 1, 0) + tl.where(mag >= 3.5, 1, 0)
                    + tl.where(mag > 5.0, 1, 0))
            qmag = tl.where(code == 0, 0.0, tl.where(code == 1, 0.5, tl.where(code == 2, 1.0, tl.where(
                code == 3, 1.5, tl.where(code == 4, 2.0, tl.where(code == 5, 3.0, tl.where(code == 6, 4.0, 6.0)))))))
            q = tl.where(v < 0, -qmag, qmag)
            nib = (code + tl.where(v < 0, 8, 0)).to(tl.int32)                  # [NSC, 32]
            nib2 = tl.reshape(tl.reshape(nib, (BLOCK_I,)), (BLOCK_I // 2, 2))
            # pack: byte b = k=2b (low) | k=2b+1 (high)
            lo = tl.sum(nib2 * tl.reshape(tl.where(tl.arange(0, 2) == 0, 1, 0), (1, 2)), axis=1)
            hi = tl.sum(nib2 * tl.reshape(tl.where(tl.arange(0, 2) == 1, 1, 0), (1, 2)), axis=1)
            byte = (lo | (hi << 4)).to(tl.uint8)
            arow = row * TERMS + term
            offs_b = tl.program_id(1) * (BLOCK_I // 2) + tl.arange(0, BLOCK_I // 2)
            tl.store(a_ptr + arow * stride_a + offs_b, byte, mask=(offs_b < I // 2) & (row >= 0))
            # scale bytes in the blocked layout: block (row//128, c//4), inner (row%32)*16 + ((row%128)//32)*4 + c%4
            cs = kb + tl.arange(0, NSC)
            sbyte = tl.where(row >= 0, e + 127, 127).to(tl.uint8)
            soff = (((arow // 128) * n_cb + cs // 4) * 512 + (arow % 32) * 16
                    + ((arow % 128) // 32) * 4 + (cs % 4))
            tl.store(s_ptr + soff, sbyte, mask=(cs < I // 32) & (row >= 0))
            resid = resid - q * sc[:, None]

    @triton.jit
    def _mx4_gather_wsum_kernel(y_ptr, row_ptr, w_ptr, out_ptr, T, stride_y,
                                D: tl.constexpr, S: tl.constexpr, TERMS: tl.constexpr,
                                BLOCK_D: tl.constexpr):
        """grouped_mx4's epilogue for w2 fused with the routing weights: token t
        sums, over its S pairs, weights[t, s] * (sum of the pair's TERMS rows of
        y `[R*TERMS, D]` bf16) -> `[T, D]` fp32."""
        t = tl.program_id(0)
        c = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
        m = c < D
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for s in tl.static_range(S):
            row = tl.load(row_ptr + t * S + s).to(tl.int64)
            v = tl.zeros((BLOCK_D,), dtype=tl.float32)
            for k in tl.static_range(TERMS):
                base = (row * TERMS + k) * stride_y
                v += tl.load(y_ptr + base + c, mask=m & (row >= 0), other=0.0).to(tl.float32)
            acc += v * tl.load(w_ptr + t * S + s)
        tl.store(out_ptr + t * D + c, acc, mask=m)


def gate_select(scores: torch.Tensor, bias, topk: int, route_scale: float,
                hash_ids: torch.Tensor | None = None, *, raw_softmax: bool = False):
    """``scores`` ``[T, E]`` fp32 (the gate GEMM's output) -> ``(weights [T, K] fp32,
    indices [T, K] int64)``.

    ``raw_softmax=False`` (default): the `sqrtsoftplus` gate -- V4's own, unchanged.
    ``bias=None`` here keeps V4's existing convention of passing ``scores`` itself as
    a throwaway (but VALID) pointer; the kernel never reads it when ``HASH``.

    ``raw_softmax=True`` (plan G1b): top-K of the raw logits, softmax over
    those K -- gpt-oss (K=4) and, algebraically, Qwen3-MoE (K=8) -- see
    _gate_select_kernel's docstring. ``bias=None`` means no bias (gpt-oss and
    Qwen3-MoE route without one): a real zero buffer is passed, because
    ``HAS_BIAS=False`` in this mode makes the kernel never read it regardless, but a
    Triton kernel argument must still be a valid pointer, and ``scores`` is the one
    already in hand. ``route_scale`` and ``hash_ids`` play no part in this mode;
    pass ``route_scale=1.0`` and leave ``hash_ids`` unset."""
    T, E = scores.shape
    if E < 1 or topk > E:
        raise ValueError(f"gate_select needs 1 <= topk <= E, got topk={topk}, E={E}")
    if raw_softmax and hash_ids is not None:
        raise ValueError("gate_select: raw_softmax and hash_ids are mutually exclusive")
    scores = scores.contiguous()
    w = torch.empty(T, topk, device=scores.device, dtype=torch.float32)
    idx = torch.empty(T, topk, device=scores.device, dtype=torch.int64)
    use_hash = hash_ids is not None
    has_bias = bias is not None
    _gate_select_kernel[(T,)](scores, bias if has_bias else scores,
                              hash_ids.contiguous() if use_hash else idx, w, idx, T,
                              E=E, E_PAD=triton.next_power_of_2(E), K=topk, HASH=use_hash,
                              ROUTE_SCALE=float(route_scale), RAW_SOFTMAX=raw_softmax,
                              HAS_BIAS=has_bias, INTERP=_INTERP, num_warps=4)
    return w, idx


def route_prep(expert_ids: torch.Tensor, weights: torch.Tensor, n_experts: int,
               fill: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """The routing a FlashInfer MoE kernel takes, in one launch: ``expert_ids``
    ``[T, S]`` (int64 or int32) -> contiguous int32, ``weights`` -> contiguous fp32,
    and every id outside ``[0, n_experts)`` -> ``fill`` at weight 0. With ``fill`` 0
    the twin is ``fi_mask_sentinel(ids.to(int32), weights.float(), n_experts)``
    (`deepseek_v4_stacked_experts`): 8 launches for the gate's int64 ids and fp32
    weights, with a bit-identical result."""
    if not expert_ids.is_cuda:
        raise ValueError("route_prep is a CUDA kernel; the torch twin is fi_mask_sentinel")
    if expert_ids.shape != weights.shape:
        raise ValueError(f"ids {tuple(expert_ids.shape)} and weights {tuple(weights.shape)} differ")
    ids = expert_ids.contiguous()
    w = weights.contiguous()
    out_i = torch.empty(ids.shape, dtype=torch.int32, device=ids.device)
    out_w = torch.empty(w.shape, dtype=torch.float32, device=ids.device)
    n = ids.numel()
    if n:
        BLOCK = 1024
        _route_prep_kernel[(triton.cdiv(n, BLOCK),)](ids, w, out_i, out_w, n, int(n_experts),
                                                     int(fill), BLOCK=BLOCK, num_warps=4)
    return out_i, out_w


def swiglu(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    """``silu(clamp(gate)) * clamp(up)`` for two bf16 ``[..., N]`` tensors, bf16 out.
    Column halves of one GEMM output pass without a copy."""
    N = gate.shape[-1]
    g = gate.reshape(-1, N); u = up.reshape(-1, N)
    if g.stride(1) != 1:
        g = g.contiguous()
    if u.stride(1) != 1:
        u = u.contiguous()
    out = torch.empty(g.shape, device=g.device, dtype=torch.bfloat16)
    BLOCK = 1024
    _swiglu_kernel[(g.shape[0], triton.cdiv(N, BLOCK))](
        g, u, out, g.shape[0], g.stride(0), u.stride(0), N=N, LIMIT=float(limit), BLOCK=BLOCK,
        num_warps=4)
    return out.reshape(gate.shape)


def mx4_gather_swiglu(y: torch.Tensor, row_of: torch.Tensor, inter: int, terms: int,
                      limit: float, interleave64: bool = False) -> torch.Tensor:
    """``y`` ``[R*terms, 2*inter]`` bf16 from the w1|w3 grouped GEMM -> ``[P, inter]`` bf16.
    ``interleave64``: the w13 rows are 64-row blocks alternating (up, gate)
    (`V4StackedExperts.w13_interleave64`) instead of gate | up halves."""
    P = row_of.numel()
    out = torch.empty(P, inter, device=y.device, dtype=torch.bfloat16)
    BLOCK_I = 1024
    _mx4_gather_swiglu_kernel[(P, _ceil_div(inter, BLOCK_I))](
        y, row_of, out, P, y.stride(0), I=inter, TERMS=terms, LIMIT=float(limit),
        BLOCK_I=BLOCK_I, INTERLEAVE64=bool(interleave64), num_warps=4)
    return out


def mx4_gather_swiglu_quant(y: torch.Tensor, row_of: torch.Tensor, inter: int, terms: int,
                            limit: float, R: int, interleave64: bool = False):
    """`mx4_gather_swiglu` with the w2 GEMM's MXFP4 act-quant folded into its launch
    (fusion 1/5). ``y``
    ``[R*terms, 2*inter]`` bf16 -> the operands `grouped_mx4_y_act` takes for the w2
    grouped GEMM: packed nibbles ``[R*terms, inter/2]`` uint8 and the blocked E8M0
    scales ``[round_up(R*terms, 128), round_up(inter/32, 4)]`` uint8 -- the same two
    tensors `mx4_rows(mx4_gather_swiglu(...), row_of, R, 1, terms)` returns, byte
    for byte, in one launch instead of two. The bf16 `h` is not returned: only the
    quantiser read it."""
    P = row_of.numel()
    rows = R * terms
    n_cb = -(-(inter // 32) // 4)
    rb = -(-rows // 128)
    a = torch.empty((rows, inter // 2), dtype=torch.uint8, device=y.device)
    if inter % 128 == 0:
        sblk = torch.empty((rb * 128 * n_cb * 4,), dtype=torch.uint8, device=y.device)
    else:
        sblk = torch.full((rb * 128 * n_cb * 4,), 127, dtype=torch.uint8, device=y.device)
    BLOCK_I = 1024
    grid = (P, _ceil_div(inter, BLOCK_I))
    _mx4_gather_swiglu_quant_kernel[grid](
        y, row_of, a, sblk, P, y.stride(0), a.stride(0), n_cb,
        I=inter, TERMS=terms, LIMIT=float(limit), BLOCK_I=BLOCK_I,
        INTERLEAVE64=bool(interleave64), num_warps=4)
    return a, sblk.view(rb * 128, n_cb * 4)


def mx4_gather_wsum(y: torch.Tensor, row_of: torch.Tensor, weights: torch.Tensor,
                    terms: int) -> torch.Tensor:
    """``y`` ``[R*terms, D]`` bf16 from the w2 grouped GEMM, ``weights`` ``[T, S]`` fp32
    -> ``[T, D]`` fp32, the routed experts' output."""
    T, S = weights.shape
    D = y.shape[1]
    out = torch.empty(T, D, device=y.device, dtype=torch.float32)
    BLOCK_D = 1024
    _mx4_gather_wsum_kernel[(T, triton.cdiv(D, BLOCK_D))](
        y, row_of, weights.contiguous().float(), out, T, y.stride(0),
        D=D, S=S, TERMS=terms, BLOCK_D=BLOCK_D, num_warps=4)
    return out


# ---- step 7: one GEMM per layer for the projections that read the same input --

def concat_linears(mods: list) -> torch.Tensor | None:
    """Join the weights of ``mods`` (plain `nn.Linear`, same in_features, same dtype)
    into ONE ``[sum(out), in]`` buffer and re-point each module's ``.weight`` to its
    row slice, so memory is not duplicated and every other path still sees the
    same module. Returns the buffer, or None when a module is not a plain
    bf16/fp16/fp32 `nn.Linear` (the fp8 block linear keeps its own bytes)."""
    import torch.nn as nn
    ws = []
    for m in mods:
        if type(m) is not nn.Linear or m.bias is not None or not m.weight.is_floating_point():
            return None
        ws.append(m.weight)
    if len({(w.shape[1], w.dtype, w.device) for w in ws}) != 1:
        return None
    cat = torch.cat([w.detach() for w in ws], dim=0).contiguous()
    off = 0
    with torch.no_grad():
        for m, w in zip(mods, ws):
            n = w.shape[0]
            m.weight = nn.Parameter(cat[off:off + n], requires_grad=False)
            off += n
    return cat


def concat_fp8_linears(mods: list):
    """The fp8 twin of `concat_linears`: join `Fp8BlockLinear` modules (same
    in_features, block and GEMM; every out_features a multiple of the block, so
    each module's scale rows are whole rows of the joint grid) into ONE
    `Fp8BlockLinear` whose weight bytes ``[sum(out), in]`` and scale grid
    ``[sum(out)/block, in/block]`` are the concatenations. Each module's
    ``.weight`` and ``.scale`` are re-pointed to their row slices, so memory is
    not duplicated and every other path still sees the same module.

    Returns the joint layer -- a plain object the caller keeps, not a registered
    submodule, so the state dict does not change -- or None when a module does
    not qualify (a bf16 `nn.Linear`, a mismatch, a row count off the block).
    """
    from tnd.models.deepseek_v4_fp8_linear import Fp8BlockLinear
    if not mods or any(type(m) is not Fp8BlockLinear for m in mods):
        return None
    keys = {(m.in_features, m.block, m.gemm, m.weight.device) for m in mods}
    if len(keys) != 1:
        return None
    block = mods[0].block
    if any(m.out_features % block for m in mods):
        return None
    w_cat = torch.cat([m.weight.detach() for m in mods], dim=0).contiguous()
    s_cat = torch.cat([m.scale.detach() for m in mods], dim=0).contiguous()
    w_off = s_off = 0
    with torch.no_grad():
        for m in mods:
            n, nb = m.weight.shape[0], m.scale.shape[0]
            m.weight = w_cat[w_off:w_off + n]
            m.scale = s_cat[s_off:s_off + nb]
            w_off += n
            s_off += nb
    return Fp8BlockLinear.from_bytes(w_cat, s_cat, block, gemm=mods[0].gemm)


class SplitProjection:
    """The joint input projection's output when it is two GEMMs.

    Columns ``[0, split)`` live in ``head`` and ``[split, total)`` in ``tail``.
    A consumer reads its columns as it reads one GEMM's output, ``proj[:, lo:hi]``,
    and gets a view of the GEMM that holds them; a range that crosses ``split``
    raises, because no consumer's columns span the two GEMMs.
    """

    __slots__ = ("head", "tail", "split")

    def __init__(self, head: torch.Tensor, tail: torch.Tensor, split: int):
        self.head, self.tail, self.split = head, tail, split

    def __getitem__(self, idx):
        rows, cols = idx
        lo, hi = cols.start, cols.stop
        if hi <= self.split:
            return self.head[rows, lo:hi]
        if lo >= self.split:
            return self.tail[rows, lo - self.split:hi - self.split]
        raise IndexError(f"columns [{lo}, {hi}) cross the split at {self.split}")
