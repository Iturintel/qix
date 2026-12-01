"""The lightning indexer's PREFILL selection in two Triton launches per CSA layer.

The torch chain (`V4Indexer.forward` → `build_dsa_index`) per layer: RoPE the tail
of every query head (complex view, cat), Hadamard-rotate and fp4-round the query,
`einsum("bshd,btd->bsht")` against the indexer's compressed entries -- a
``[b, s, 64, K]`` fp32 intermediate -- relu, head weights, head sum, the causal
block mask, top-k, the -1 sentinel. Some 25 small kernels and copies per layer;
with the compressor fused (v95) this chain owned 61 of a short prefill's 140
launches per layer.

Here:
  * `_index_query_kernel`, tiles of (token, head) rows: RoPE at the token's
    position, bf16, the Hadamard as a matrix product with the +-1 matrix on the
    tensor core, the orthonormal scale, bf16, and the fp4 round trip. The
    position is ``start_pos + s`` (`index_query_prefill`, the fresh prefill) or
    read from a device tensor, one per row (`index_query_rows`, chunk 2+ and
    the decode step: a captured graph's positions exist only on the device). It
    replaced a kernel with one program per (token, head) and a 7-pass fp32
    butterfly; B300, us per call (benchmarks/bench_v4_index_query.py,
    2026-10-20): 8,192 tokens 500 -> 90, 2,048 124 -> 26, 256 17.2 -> 7.5, 64
    5.8 -> 4.6. Numerics: the tensor core sums the 128 terms in another order
    than the butterfly, so a sum within an fp32 ulp of a bf16 midpoint can round
    apart and carry through the fp4 round. Measured against
    `fp4_act_quant(rotate_activation(...))`: 0 of 67M elements differ at 8,192
    tokens, on random queries and on queries made with layer 2's real weights;
    1 of 33.5M in tests/test_v4_index_prefill_fused.py's 2 x 2,048 tokens.
  * the scores, `tnd.kernels.v4_index_score.index_score_prompt` (the tiled kernel
    every prompt road shares): the 64 heads' dot products against the entries on
    the tensor core, relu, head weights, head sum, and the visibility mask
    (`causal_block_mask` with `lengths`) as ``-inf`` -- no ``[b, s, 64, K]``
    tensor is ever materialised, and an entry tile in the future of every query
    of a block is written ``-inf`` without being scored. It replaced a kernel
    with one program per (token, tile of 64 entries), 1,966 -> 173 us per call
    at 8,192 tokens x 2,048 entries (B300). Tensor parallelism (``reduce``,
    ``rows`` or ``span``) still scores with that kernel, `_index_score_kernel`
    here: the tiled kernel has not run under it.
  * top-k on the ``[b*s, K]`` scores with ties to the lower index
    (`tnd.dsa_index.topk_low_index`), then the sentinel: an entry whose score
    is ``-inf`` was not visible, exactly `select_blocks`' rule. On one GPU with
    ``TND_V4_INDEX_KERNEL`` on (the default) this is one launch,
    `tnd.kernels.v4_index_score.topk_entries`, and the ids come in entry order.
"""
from __future__ import annotations

import functools
import os

import torch

from tnd.kernels import pdl as _pdl

try:
    import triton
    import triton.language as tl
    from tnd.kernels.pdl import gdc_wait          # `if PDL: gdc_wait()` (phase P)
    HAVE_TRITON = True
except Exception:                                    # pragma: no cover
    HAVE_TRITON = False

from tnd.kernels.v4_decode_fused import _real_freqs   # plain torch: no Triton needed

if HAVE_TRITON:
    from triton.language.extra import libdevice as _libdevice
    from tnd.kernels.v4_decode_fused import (_fp4_round_trip, _fp4_round_trip_e4m3, _hadamard,
                                             _rope_all_pairs)

    @triton.jit
    def _hadamard_signs(j, i):
        """Entry ``(j, i)`` of the Hadamard butterfly as a matrix, ``(-1) **
        popcount(i & j)`` (Sylvester order: what `v4_rotate.hadamard_transform`'s
        ``a + b, a - b`` passes compute), written as bf16 bits: sign | 1.0."""
        bits = ((_libdevice.popc(j & i) << 15) & 0x8000) | 0x3F80
        return bits.to(tl.int16).to(tl.bfloat16, bitcast=True)

    @triton.jit
    def _e2m1_round(v, HW: tl.constexpr):
        """`v4_decode_fused._fp4_round_trip`'s rounding of an already scaled ``v``:
        the nearest of +-{0, .5, 1, 1.5, 2, 3, 4, 6}, ties to the even code,
        clamped at 6. ``HW`` (sm_100+): the e2m1 convert and back, two
        instructions per pair. Else ``rint`` at the grid's spacing (0.5 below 2,
        1 below 4, 2 above), whose ties-to-even land on the even codes: the same
        values as the 15-select chain."""
        if HW:
            return tl.inline_asm_elementwise(
                """{
                .reg .b8 t;
                cvt.rn.satfinite.e2m1x2.f32 t, $2, $1;
                cvt.rn.f16x2.e2m1x2 $0, t;
                }""",
                "=r,r,r", [v], dtype=tl.float16, is_pure=True, pack=2).to(tl.float32)
        v = tl.minimum(tl.maximum(v, -6.0), 6.0)
        mag = tl.abs(v)
        q = tl.where(mag < 2.0, _libdevice.rint(mag * 2.0) * 0.5,
                     tl.where(mag < 4.0, _libdevice.rint(mag), _libdevice.rint(mag * 0.5) * 2.0))
        return tl.where(v < 0, -q, q)

    @triton.jit
    def _e2m1x2(lo, hi):
        """One byte of two e2m1 codes, ``lo`` in bits 0-3 (the tensor core's K order):
        `_e2m1_round`'s HW convert (nearest, ties to the even code), kept as codes."""
        return tl.inline_asm_elementwise(
            "{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, $2, $1; cvt.u32.u8 $0, t; }",
            "=r,r,r", [lo, hi], dtype=tl.int32, is_pure=True, pack=1)

    @triton.jit
    def _query_tile(q_ptr, freqs_ptr, pos_ptr, start_pos, S, n_rows, stride_qt, tile,
                    HD: tl.constexpr, RD: tl.constexpr, H: tl.constexpr,
                    HAVE_POS: tl.constexpr, BLOCK: tl.constexpr):
        """Row tile ``tile``: the raw queries ``[BLOCK, HD]`` bf16 and, aligned with
        them, the RoPE table row at each row's position ``[BLOCK, HD]`` fp32 --
        (cos, sin) interleaved under the tail RD dims, (1, 0) under the rest. The
        position is the row's own, read on the device (`index_query_rows`), or
        start_pos + s shared by every row of the padded batch (a pad row's query
        is masked downstream)."""
        r = tile * BLOCK + tl.arange(0, BLOCK)
        ok = r < n_rows
        t = (r // H).to(tl.int64)
        d = tl.arange(0, HD)
        x = tl.load(q_ptr + t[:, None] * stride_qt + (r % H)[:, None] * HD + d[None, :],
                    mask=ok[:, None], other=0.0)
        if HAVE_POS:
            pos = tl.load(pos_ptr + t, mask=ok, other=0).to(tl.int64)
        else:
            pos = start_pos + t % S
        f = tl.load(freqs_ptr + pos[:, None] * RD + (d - (HD - RD))[None, :],
                    mask=ok[:, None] & (d >= HD - RD)[None, :],
                    other=tl.where(d % 2 == 0, 1.0, 0.0)[None, :])
        return x, f

    @triton.jit
    def _index_query_kernel(q_ptr, out_ptr, freqs_ptr, pos_ptr, start_pos, S, n_rows,
                            stride_qt, stride_ot, sc_ptr, stride_st,
                            HD: tl.constexpr, RD: tl.constexpr, H: tl.constexpr,
                            HSCALE: tl.constexpr, FP4_BLOCK: tl.constexpr,
                            HAVE_POS: tl.constexpr, BLOCK: tl.constexpr, FP4_HW: tl.constexpr,
                            MX4: tl.constexpr = False, PDL: tl.constexpr = False):
        """Tiles of ``BLOCK`` (token, head) rows, flat row ``r = t * H + h``.
        ``MX4`` (sm_100+): row ``r`` is written packed, ``stride_ot`` bytes at
        ``out + r * stride_ot``: the HD / 2 e2m1 code bytes, then the UE8M0 scale
        bytes (`v4_index_score_tc.MX4_ROW`) -- the same values as the bf16 form,
        a quarter of the bytes, and what the FP4 score kernel reads. The scale bytes
        go to ``sc_ptr + r * stride_st``: inside the row (``out + HD / 2``, the same
        stride) or a tensor of their own (DeepGEMM's ``q_sf``, `index_query_rows`).
        Persistent: program ``p`` takes tiles ``p, p + P, ...`` and issues tile
        ``i + P``'s loads before it computes tile ``i``.

        The Hadamard is ``y = x @ M`` on the tensor core, ``M`` the +-1 matrix
        (built once per program): the interleaved RoPE pairs split into the even
        dims ``re`` and the odd dims ``im``, so ``y = re @ M[0::2] + im @ M[1::2]``
        and nothing is shuffled back. The bf16 x (+-1) products are exact, the
        sums fp32, in another order than the butterfly's."""
        if PDL:            # before any load or store (`tnd.kernels.pdl`)
            gdc_wait()
        d = tl.arange(0, HD)
        k = tl.arange(0, HD // 2)
        m_re = _hadamard_signs(2 * k[:, None], d[None, :])
        m_im = _hadamard_signs(2 * k[:, None] + 1, d[None, :])
        step = tl.num_programs(0)
        x, f = _query_tile(q_ptr, freqs_ptr, pos_ptr, start_pos, S, n_rows, stride_qt,
                           tl.program_id(0), HD, RD, H, HAVE_POS, BLOCK)
        # num_stages=1: Triton's own pipelining of this loop (3 stages, warp
        # specialised) measured 5x slower than the hand-issued prefetch
        for tile in tl.range(tl.program_id(0), tl.cdiv(n_rows, BLOCK), step, num_stages=1):
            x_next, f_next = _query_tile(q_ptr, freqs_ptr, pos_ptr, start_pos, S, n_rows,
                                         stride_qt, tile + step, HD, RD, H, HAVE_POS, BLOCK)
            re, im = tl.split(tl.reshape(x.to(tl.float32), (BLOCK, HD // 2, 2)))
            cos, sin = tl.split(tl.reshape(f, (BLOCK, HD // 2, 2)))
            # the FMAs of torch's complex multiply (`apply_rotary_emb`), spelled
            # out: left to the compiler, ``re * cos - im * sin`` contracted the
            # other way here and 257 of 67M elements rounded one bf16 ulp apart
            y = tl.dot(tl.fma(re, cos, -(im * sin)).to(tl.bfloat16), m_re)
            y = tl.dot(tl.fma(im, cos, re * sin).to(tl.bfloat16), m_im, y)
            y = (y * HSCALE).to(tl.bfloat16).to(tl.float32)
            # the fp4 round trip, `_fp4_round_trip` per FP4_BLOCK values; the
            # scale is a power of two, so * (1 / scale) is the same as / scale
            yb = tl.reshape(y, (BLOCK, HD // FP4_BLOCK, FP4_BLOCK))
            amax = tl.maximum(tl.max(tl.abs(yb), axis=2), 6.0 * 1.1754943508222875e-38)
            e = tl.ceil(tl.log2(amax / 6.0))
            scale = tl.exp2(e)
            r = tile * BLOCK + tl.arange(0, BLOCK)
            if MX4:
                lo, hi = tl.split(tl.reshape(yb * (1.0 / scale)[:, :, None], (BLOCK, HD // 2, 2)))
                o = out_ptr + r.to(tl.int64)[:, None] * stride_ot
                tl.store(o + tl.arange(0, HD // 2)[None, :], _e2m1x2(lo, hi).to(tl.uint8),
                         mask=(r < n_rows)[:, None])
                tl.store(sc_ptr + r.to(tl.int64)[:, None] * stride_st
                         + tl.arange(0, HD // FP4_BLOCK)[None, :],
                         (e.to(tl.int32) + 127).to(tl.uint8), mask=(r < n_rows)[:, None])
            else:
                y = _e2m1_round(yb * (1.0 / scale)[:, :, None], FP4_HW) * scale[:, :, None]
                tl.store(out_ptr + (r // H).to(tl.int64)[:, None] * stride_ot + (r % H)[:, None] * HD
                         + d[None, :], tl.reshape(y, (BLOCK, HD)).to(tl.bfloat16),
                         mask=(r < n_rows)[:, None])
            x, f = x_next, f_next

    @triton.jit
    def _index_query_row_kernel(q_ptr, out_ptr, freqs_ptr, pos_ptr, dst_ptr, start_pos, S,
                            stride_qt, stride_ot,
                            HD: tl.constexpr, RD: tl.constexpr, H: tl.constexpr,
                            LOG2D: tl.constexpr, HSCALE: tl.constexpr, FP4_BLOCK: tl.constexpr,
                            HAVE_POS: tl.constexpr, HADAMARD: tl.constexpr,
                            E4M3: tl.constexpr, SCATTER: tl.constexpr):
        # One program per (token, head): DeepSeek-V4.1's forms of the query
        # (`index_query_rows` with hadamard=False, e4m3_scale or dst); V4's form
        # takes the tiled `_index_query_kernel` above.
        # HADAMARD: V4 rotates the query (Hadamard, scaled) before the fp4 round
        # trip; DeepSeek-V4.1 does not (`V41Indexer.queries`: RoPE tail, then fp4).
        # E4M3: the fp4 scale is amax/6 rounded to e4m3 (V4.1's compressed entries,
        # `fp4_act_quant_e4m3`) instead of a power of two. SCATTER: row t is written
        # at out row dst[t] (an arena's flat row) instead of row t.
        t = tl.program_id(0)                       # flat token row b * S + s
        h = tl.program_id(1)
        d = tl.arange(0, HD)
        q = tl.load(q_ptr + t.to(tl.int64) * stride_qt + h * HD + d).to(tl.float32)
        # RoPE on the tail RD dims at the token's position: the row's own, read on
        # the device (`index_query_rows`), or start_pos + s shared by every row of
        # the padded batch (a pad row's query is masked downstream)
        if HAVE_POS:
            pos = tl.load(pos_ptr + t)
        else:
            pos = start_pos + (t % S)
        k = tl.arange(0, HD // 2)
        is_tail = k >= (HD - RD) // 2
        fk = tl.where(is_tail, k - (HD - RD) // 2, 0)
        fpos = pos.to(tl.int64) * (RD // 2) * 2
        cos = tl.where(is_tail, tl.load(freqs_ptr + fpos + fk * 2), 1.0)
        sin = tl.where(is_tail, tl.load(freqs_ptr + fpos + fk * 2 + 1), 0.0)
        q = _rope_all_pairs(q, cos, sin).to(tl.bfloat16).to(tl.float32)
        if HADAMARD:
            q = (_hadamard(q, HD, LOG2D) * HSCALE).to(tl.bfloat16).to(tl.float32)
        if E4M3:
            q = _fp4_round_trip_e4m3(q, HD, FP4_BLOCK)
        else:
            q = _fp4_round_trip(q, HD, FP4_BLOCK)
        if SCATTER:
            row = tl.load(dst_ptr + t).to(tl.int64)
        else:
            row = t.to(tl.int64)
        tl.store(out_ptr + row * stride_ot + h * HD + d, q.to(tl.bfloat16))

    @triton.jit
    def _index_score_kernel(q_ptr, e_ptr, w_ptr, len_ptr, out_ptr,
                            S, K, q_offset, ratio, row0,
                            stride_qt, stride_eb, stride_ek, stride_wt, stride_ot,
                            HD: tl.constexpr, H: tl.constexpr, BLOCK_T: tl.constexpr,
                            HAVE_LEN: tl.constexpr):
        # `row0`: the flat row this program's row 0 stands at. 0 for a whole
        # batch; this rank's first row under tensor parallelism (P1 of
        # plan-2026-10-26: each rank scores its own rows with every head), when
        # q / w / out hold only the local rows but b and s come from the global row.
        r = tl.program_id(0)                       # local row: q, w and out
        t = r + row0                               # flat token row b * S + s
        tile = tl.program_id(1)
        b = t // S
        s_idx = t % S
        hh = tl.arange(0, H)
        d = tl.arange(0, HD)
        e_idx = tile * BLOCK_T + tl.arange(0, BLOCK_T)
        e_ok = e_idx < K
        Q = tl.load(q_ptr + r.to(tl.int64) * stride_qt + hh[:, None] * HD + d[None, :])           # [H, HD] bf16
        E = tl.load(e_ptr + b.to(tl.int64) * stride_eb + e_idx[:, None].to(tl.int64) * stride_ek + d[None, :],
                    mask=e_ok[:, None], other=0.0)                                                # [BLOCK_T, HD] bf16
        sc = tl.dot(Q, tl.trans(E))                                                               # [H, BLOCK_T] fp32
        w = tl.load(w_ptr + r.to(tl.int64) * stride_wt + hh)                                       # [H] fp32
        sc = tl.sum(tl.maximum(sc, 0.0) * w[:, None], axis=0)                                     # [BLOCK_T]
        # visibility: block e < (s + 1 + q_offset) // ratio, e < L // ratio, s < L
        vis = (s_idx + 1 + q_offset) // ratio
        if HAVE_LEN:
            L = tl.load(len_ptr + b)
            vis = tl.minimum(vis, L // ratio)
            vis = tl.where(s_idx < L, vis, 0)
        keep = e_ok & (e_idx < vis)
        sc = tl.where(keep, sc, float("-inf"))
        tl.store(out_ptr + r.to(tl.int64) * stride_ot + e_idx, sc, mask=e_ok)


@functools.lru_cache(maxsize=None)
def _query_launch(index: int) -> tuple[int, bool]:
    """``(programs, fp4 in hardware)`` for `_index_query_kernel` on device
    ``index``. Two programs per SM: on a B300 a third does not fit beside them
    (each holds its tensor-core accumulator and operands in tensor memory), and
    a grid of three per SM measured 25 % slower. The e2m1 convert needs sm_100+."""
    p = torch.cuda.get_device_properties(index)
    return 2 * p.multi_processor_count, p.major >= 10


def query_block(n: int, progs: int, env=None) -> int:
    """Rows per tile of `_index_query_kernel` for ``n`` (token, head) rows on a grid of at
    most ``progs`` programs: 64 from ``32 * progs`` rows, 32 from ``8 * progs``, else 16
    (``tl.dot``'s smallest M), so a small decode batch spreads over more SMs.
    ``TND_V4_QUERY_BLOCK_MIN=32`` keeps the tiles of 32 (the A/B arm)."""
    env = os.environ if env is None else env
    if n >= 32 * progs:
        return 64
    floor = 32 if (env.get("TND_V4_QUERY_BLOCK_MIN") or "16").strip() == "32" else 16
    return 32 if n >= 8 * progs else floor


def _launch_query(q2, out, freqs, pos, start_pos: int, S: int, n_heads: int, head_dim: int,
                  rope_dim: int, fp4_block: int, have_pos: bool, mx4: bool = False,
                  sc: torch.Tensor | None = None):
    """`_index_query_kernel` over ``q2``'s ``T * n_heads`` rows. Tiles of 64 rows,
    or of 32 when 64-row tiles would leave SMs idle (a decode batch: 64 tokens
    6.4 -> 4.4 us per call on a B300), or of 16 below ``8 * programs`` rows (a
    decode step of up to 36 tokens at 64 heads: 4 rows gave 8 programs of 32 rows,
    6.9 us on 1x B200 row Q). ``mx4``: ``out``
    ``[T * n_heads, row bytes]`` uint8; the scale bytes follow the codes in the row,
    or go to ``sc`` ``[T * n_heads, head_dim / fp4_block]`` uint8 when given."""
    if head_dim & (head_dim - 1):
        raise ValueError(f"index head_dim must be a power of two, got {head_dim}")
    progs, hw = _query_launch(q2.device.index or 0)
    n = q2.shape[0] * n_heads
    block = query_block(n, progs)
    if not mx4:
        sc, stride_st = out, 0                       # unread
    elif sc is None:
        sc, stride_st = out[:, head_dim // 2:], out.shape[-1]
    else:
        stride_st = sc.stride(0)
    _index_query_kernel[(max(1, min(-(-n // block), progs)),)](
        q2, out, freqs, pos, int(start_pos), S, n, q2.stride(0),
        out.shape[-1] if mx4 else out.stride(0), sc, stride_st,
        HD=head_dim, RD=rope_dim, H=n_heads, HSCALE=head_dim ** -0.5, FP4_BLOCK=fp4_block,
        HAVE_POS=have_pos, BLOCK=block, FP4_HW=hw, MX4=mx4, num_warps=4, **_pdl.kw(q2.device))


def index_query_prefill(q_raw: torch.Tensor, freqs_cis: torch.Tensor, start_pos: int,
                        n_heads: int, head_dim: int, rope_dim: int, fp4_block: int = 32,
                        mx4: bool = False):
    """``q_raw`` ``[b, s, n_heads * head_dim]`` bf16 (the `wq_b` output) →
    ``[b, s, n_heads, head_dim]`` bf16: RoPE'd tail, Hadamard-rotated, fp4-rounded.
    ``mx4`` (sm_100+, head_dim 128, block 32): the same values packed as MXFP4,
    ``[b, s, n_heads, MX4_ROW]`` uint8, for `index_score_prompt`'s FP4 path."""
    b, s, _ = q_raw.shape
    q2 = q_raw.reshape(b * s, n_heads * head_dim)
    if not q2.is_contiguous():
        q2 = q2.contiguous()
    if mx4:
        from tnd.kernels.v4_index_score_tc import MX4_ROW
        if head_dim != 2 * (MX4_ROW - 16) or fp4_block != 32:
            raise ValueError(f"mx4 queries need head_dim 128 and fp4 block 32, got {head_dim}, {fp4_block}")
        out = torch.empty((b * s * n_heads, MX4_ROW), device=q2.device, dtype=torch.uint8)
    else:
        out = torch.empty_like(q2)
    # `q2` stands in for the positions pointer: HAVE_POS=False never reads it
    _launch_query(q2, out, _real_freqs(freqs_cis), q2, start_pos, s, n_heads, head_dim,
                  rope_dim, fp4_block, False, mx4=mx4)
    return out.view(b, s, n_heads, out.shape[-1] if mx4 else head_dim)


# ---- the warp-per-(token, head) CUDA query (csrc/models/v4_index_query.cu) ----------------------
# row 2: RoPE + Hadamard + FP4 round trip of V4's indexer query, and
# the head weights' scale and fp32 cast, in one launch. It gives the torch chain's bits (the butterfly in
# the reference's order); `_index_query_kernel` (the Hadamard on the tensor core) differs from that chain
# on ~1 value in 10^7.

#: ``0`` keeps `_index_query_kernel` and the head weights' own two launches (the A/B arm and the
#: fallback); ``1`` or unset takes the CUDA query where `index_query_cuda_route` allows it.
INDEX_QUERY_CUDA_ENV = "TND_V4_INDEX_QUERY_CUDA"
_INDEX_QUERY_OP: list = []


def index_query_cuda_op():
    """``torch.ops.tnd_paged.v4_index_query``, or None without a build that registers it."""
    if not _INDEX_QUERY_OP:
        op = None
        try:
            import tnd.sampler  # noqa: F401 -- loads libtnd_paged_cuda.so, the torch.ops library
            op = torch.ops.tnd_paged.v4_index_query
        except Exception:   # noqa: BLE001 -- no library, or a library without the op
            op = None
        _INDEX_QUERY_OP.append(op)
    return _INDEX_QUERY_OP[0]


def index_query_cuda_route(head_dim: int, rope_dim: int, fp4_block: int, op_present: bool,
                           aligned: bool, mx4: bool = False, env=None) -> bool:
    """Whether V4's indexer query takes the CUDA kernel: the op is in the build, head 128 with
    a 64-dim RoPE tail and FP4 blocks of 32 (V4-Flash, V4-Pro), the bf16 form (the MXFP4 form of
    the DeepGEMM score stays on `_index_query_kernel`), and aligned rows (``aligned``: the caller
    checks pointers and strides). ``TND_V4_INDEX_QUERY_CUDA=0`` keeps the Triton kernel. No
    per-size choice: the CUDA kernel measured faster at every row count from 1 to 16,384 tokens
    (1x B200, plan §4.1), so the Triton kernel is the fallback."""
    env = os.environ if env is None else env
    v = (env.get(INDEX_QUERY_CUDA_ENV) or "1").strip()
    if v not in ("0", "1"):
        raise ValueError(f"{INDEX_QUERY_CUDA_ENV}={v!r}; expected 0 or 1")
    return (v == "1" and op_present and not mx4 and head_dim == 128 and rope_dim == 64
            and fp4_block == 32 and aligned)


#: `tnd.kernels.route_table` ops: the query alone (`index_query_rows`, every road) and the decode
#: query with the head weights folded in (`V4Indexer.decode_query(hw_raw=)`), whose Triton side
#: is `_index_query_kernel` plus the weights' scale and cast (two torch launches)
INDEX_QUERY_OP, INDEX_QUERY_OP_HW = "v4.index_query", "v4.index_query.hw"
#: before a table exists: the CUDA query up to this many rows (1x B200: 2.4 against 3.1 us at 4
#: rows, even at 128, 7.7 against 6.4 at 256), `_index_query_kernel` above
INDEX_QUERY_FALLBACK_CUDA_MAX_ROWS = 128


def index_query_kernel(op: str, rows: int) -> str:
    """``"cuda"`` or ``"triton"`` for one call of ``op`` at ``rows`` tokens that
    `index_query_cuda_route` allows: the table measured at load (`calibrate_index_query`), else
    the fallback bound."""
    from tnd.kernels import route_table as rt
    return rt.pick(op, rows, "cuda" if rows <= INDEX_QUERY_FALLBACK_CUDA_MAX_ROWS else "triton")


def calibrate_index_query(n_heads: int, head_dim: int, rope_dim: int, fp4_block: int, device,
                          rows=None, hw_scale: float = 1.0) -> dict:
    """Time the CUDA query and `_index_query_kernel` (alone, and with the head weights' scale and
    cast beside it) at ``rows`` tokens (default `route_table.ROWS` up to 4,096) and install the
    tables `index_query_kernel` reads. ``{}`` when the CUDA query cannot run here. The two give
    the torch chain's values (the Triton kernel up to its tensor-core summation order, 0 of
    33.5M values apart in tests/test_v4_index_query_cuda_gpu.py), so only speed is chosen."""
    from tnd.kernels import route_table as rt
    op = index_query_cuda_op()
    if not index_query_cuda_route(head_dim, rope_dim, fp4_block, op is not None, True):
        return {}
    rows = tuple(r for r in rt.ROWS if r <= 4096) if rows is None else tuple(rows)
    dev = torch.device(device)
    P = 4096
    t = torch.arange(P, dtype=torch.float32)
    inv = 1.0 / (10000.0 ** (torch.arange(0, rope_dim, 2, dtype=torch.float32) / rope_dim))
    freqs = torch.polar(torch.ones(P, rope_dim // 2), torch.outer(t, inv)).to(dev)
    fr = _real_freqs(freqs)
    pdl = bool(_pdl.kw(dev))
    data: dict[int, tuple] = {}

    def inputs(T):
        if T not in data:
            data.clear()
            g = torch.Generator(device=dev).manual_seed(T)
            q = torch.randn(T, n_heads * head_dim, device=dev, generator=g).to(torch.bfloat16)
            pos = torch.randint(0, P, (T,), device=dev, generator=g)
            hw_raw = torch.randn(T, n_heads, device=dev, generator=g).to(torch.bfloat16)
            data[T] = (q, pos, hw_raw, torch.empty(T, n_heads, head_dim, device=dev, dtype=torch.bfloat16),
                       torch.empty(T, n_heads, device=dev), torch.empty_like(q))
        return data[T]

    def cuda(with_hw):
        def make(T):
            q, pos, hw_raw, out, hw, _t = inputs(T)
            if with_hw:
                return lambda: op(q, out, fr, pos, hw_raw, hw, float(hw_scale), pdl)
            return lambda: op(q, out, fr, pos, None, None, 1.0, pdl)
        return make

    def triton(with_hw):
        def make(T):
            q, pos, hw_raw, _o, _hw, tri = inputs(T)
            if with_hw:
                def run():
                    _launch_query(q, tri, fr, pos, 0, 1, n_heads, head_dim, rope_dim, fp4_block, True)
                    return (hw_raw * hw_scale).float()
                return run
            return lambda: _launch_query(q, tri, fr, pos, 0, 1, n_heads, head_dim, rope_dim, fp4_block, True)
        return make

    out = {}
    with torch.inference_mode():
        out[INDEX_QUERY_OP] = rt.calibrate(INDEX_QUERY_OP, {"cuda": cuda(False), "triton": triton(False)}, rows)
        out[INDEX_QUERY_OP_HW] = rt.calibrate(INDEX_QUERY_OP_HW, {"cuda": cuda(True), "triton": triton(True)},
                                              rows)
    data.clear()
    return out


def index_query_cuda(q_raw: torch.Tensor, freqs_cis: torch.Tensor, positions: torch.Tensor,
                     n_heads: int, head_dim: int, rope_dim: int, fp4_block: int = 32,
                     hw_raw: torch.Tensor | None = None, hw_scale: float = 1.0):
    """`index_query_rows` (V4's form) on the CUDA kernel, or None where `index_query_cuda_route`
    refuses: ``q_raw`` ``[T, n_heads * head_dim]`` bf16 -> ``([T, n_heads, head_dim]`` bf16, hw)``.
    ``hw_raw`` ``[T, n_heads]`` bf16 (``weights_proj(x)``, unscaled) gives ``hw`` ``[T, n_heads]``
    fp32 = ``(hw_raw * hw_scale).float()`` from the same launch; without it ``hw`` is None."""
    if not (q_raw.is_cuda and q_raw.dtype == torch.bfloat16 and q_raw.dim() == 2):
        return None
    T = q_raw.shape[0]
    pos = positions.reshape(-1)
    aligned = (q_raw.stride(1) == 1 and q_raw.stride(0) % 4 == 0 and q_raw.data_ptr() % 8 == 0
               and q_raw.shape[1] == n_heads * head_dim and pos.is_contiguous() and pos.numel() == T
               and pos.device == q_raw.device and pos.dtype in (torch.int32, torch.int64)
               and freqs_cis.data_ptr() % 16 == 0)
    if hw_raw is not None:
        hw_raw = hw_raw.reshape(T, -1) if hw_raw.dim() != 2 else hw_raw
        aligned = (aligned and hw_raw.dtype == torch.bfloat16 and hw_raw.shape == (T, n_heads)
                   and hw_raw.stride(1) == 1 and hw_raw.device == q_raw.device)
    op = index_query_cuda_op()
    if not index_query_cuda_route(head_dim, rope_dim, fp4_block, op is not None, aligned):
        return None
    if index_query_kernel(INDEX_QUERY_OP_HW if hw_raw is not None else INDEX_QUERY_OP, T) != "cuda":
        return None
    out = torch.empty((T, n_heads, head_dim), device=q_raw.device, dtype=torch.bfloat16)
    hw = (torch.empty((T, n_heads), device=q_raw.device, dtype=torch.float32)
          if hw_raw is not None else None)
    op(q_raw, out, _real_freqs(freqs_cis), pos, hw_raw, hw, float(hw_scale), bool(_pdl.kw(q_raw.device)))
    return out, hw


def index_query_rows(q_raw: torch.Tensor, freqs_cis: torch.Tensor, positions: torch.Tensor,
                     n_heads: int, head_dim: int, rope_dim: int, fp4_block: int = 32,
                     hadamard: bool = True, e4m3_scale: bool = False,
                     dst: torch.Tensor | None = None, out: torch.Tensor | None = None,
                     mx4: bool = False):
    """`index_query_prefill` with ONE POSITION PER ROW, read on the device:
    ``q_raw`` ``[T, n_heads * head_dim]`` bf16 (any row stride), ``positions``
    ``[T]`` -> ``[T, n_heads, head_dim]`` bf16. One launch for what
    `V4Indexer.decode_query`'s torch chain does in ~73 (DEC-1 R1). No host
    int in the launch, so a captured graph (decode, `_ChunkGraphs`) replays
    it at whatever positions the tensor holds. ``hadamard=False`` skips V4's
    Hadamard rotation (DeepSeek-V4.1's indexer: RoPE tail, then the fp4 round trip).
    ``e4m3_scale``: the fp4 scale is ``amax / 6`` rounded to e4m3 (V4.1's compressed
    entries, `fp4_act_quant_e4m3`, block 16). ``dst`` ``[T]`` int64 with ``out``
    ``[N, n_heads * head_dim]`` bf16: row ``t`` is written into ``out[dst[t]]`` (an
    arena's flat row; every id must be a real row) and None is returned.
    ``mx4`` (V4's form, sm_100+): the same values as DeepGEMM's MXFP4 query,
    ``(codes [T, n_heads, head_dim / 2] uint8, scales [T, n_heads] int32)`` -- the
    4 UE8M0 bytes of a head as one little-endian int32 (`tnd.kernels.v4_index_dg`).

    V4's form (Hadamard, power-of-two scale, no ``dst``) runs the tiled
    `_index_query_kernel`; V4.1's forms run `_index_query_row_kernel`, one
    program per (token, head), as measured with it."""
    if not (HAVE_TRITON and q_raw.is_cuda):
        raise RuntimeError("index_query_rows needs Triton and a CUDA tensor")
    if positions.device != q_raw.device:
        # the kernel dereferences the pointer on the device: a host tensor would
        # be an illegal address, where `freqs_cis[positions]` took one
        raise ValueError(f"positions on {positions.device}, queries on {q_raw.device}")
    q2 = q_raw if q_raw.stride(1) == 1 else q_raw.contiguous()
    pos = positions.reshape(-1).contiguous()
    T = q2.shape[0]
    if pos.numel() != T:
        raise ValueError(f"{T} query rows but {pos.numel()} positions")
    scatter = dst is not None
    if mx4:
        if not hadamard or e4m3_scale or scatter or fp4_block != 32 or head_dim != 128:
            raise ValueError("mx4 queries are V4's form: Hadamard, power-of-two scale, block 32")
        codes = torch.empty((T * n_heads, head_dim // 2), device=q2.device, dtype=torch.uint8)
        sc = torch.empty((T * n_heads, head_dim // fp4_block), device=q2.device, dtype=torch.uint8)
        _launch_query(q2, codes, _real_freqs(freqs_cis), pos, 0, 1, n_heads, head_dim, rope_dim,
                      fp4_block, True, mx4=True, sc=sc)
        return codes.view(T, n_heads, head_dim // 2), sc.view(torch.int32).view(T, n_heads)
    if hadamard and not e4m3_scale and not scatter:
        r = index_query_cuda(q2, freqs_cis, pos, n_heads, head_dim, rope_dim, fp4_block)
        if r is not None:
            return r[0]
        out = torch.empty((T, n_heads * head_dim), device=q2.device, dtype=q2.dtype)
        _launch_query(q2, out, _real_freqs(freqs_cis), pos, 0, 1, n_heads, head_dim, rope_dim,
                      fp4_block, True)
        return out.view(T, n_heads, head_dim)
    if head_dim & (head_dim - 1):
        raise ValueError(f"index head_dim must be a power of two, got {head_dim}")
    if scatter:
        if out is None or out.dim() != 2 or out.shape[1] != n_heads * head_dim or out.stride(1) != 1:
            raise ValueError("dst needs out [N, n_heads * head_dim] bf16, contiguous on its last dim")
        d = dst.reshape(-1)
        if d.numel() != T:
            raise ValueError(f"{T} rows but {d.numel()} destinations")
        d = d.to(torch.int64).contiguous()
    else:
        out = torch.empty((T, n_heads * head_dim), device=q2.device, dtype=q2.dtype)
        d = pos                                   # unread when SCATTER is False
    _index_query_row_kernel[(T, n_heads)](
        q2, out, _real_freqs(freqs_cis), pos, d, 0, 1, q2.stride(0), out.stride(0),
        HD=head_dim, RD=rope_dim, H=n_heads, LOG2D=head_dim.bit_length() - 1,
        HSCALE=head_dim ** -0.5, FP4_BLOCK=fp4_block, HAVE_POS=True, HADAMARD=hadamard,
        E4M3=e4m3_scale, SCATTER=scatter, num_warps=4)
    if scatter:
        return None
    return out.view(T, n_heads, head_dim)


class RowSpan:
    """This rank's rows of a flat row set of ``M`` rows, split rank-major in
    equal pieces of ``per = ceil(M / world)`` rows (P1 of
    ). The last rank's piece can
    be short or empty; every rank still contributes ``per`` rows to the
    all-gather (padded with ``-1`` ids), which keeps the collective's row
    count equal on every rank and the gathered order rank-major.

    Independent of `deepseek_v4_seqpar.ShardCtx`'s split of the stream: the
    two need not agree, only the gather order matters here."""

    __slots__ = ("M", "world", "rank", "per", "lo", "hi")

    def __init__(self, M: int, world: int, rank: int):
        self.M = int(M)
        self.world = int(world)
        self.rank = int(rank)
        self.per = -(-self.M // self.world) if self.world > 0 else self.M
        self.lo = min(self.M, self.rank * self.per)
        self.hi = min(self.M, self.lo + self.per)

    @property
    def n(self) -> int:
        """Real rows on this rank."""
        return self.hi - self.lo


def gather_rows_local(rows, span: RowSpan, local: torch.Tensor, width: int,
                      device=None) -> torch.Tensor:
    """This rank's ``[span.n, width]`` int64 ids -> every rank's ``[span.M, width]``
    int64 ids, through one `all_gather_rows` of int32. Pads this rank's piece
    to ``span.per`` rows with ``-1`` first; the pad rows are sliced off after
    the gather and never read. ``rows``: a `deepseek_v4_seqpar.SeqPar` (its
    ``group`` and ``all_gather_rows``)."""
    dev = local.device if local is not None and local.numel() else device
    piece = torch.full((span.per, width), -1, dtype=torch.int32, device=dev)
    if local is not None and span.n > 0:
        piece[:span.n] = local.to(torch.int32)
    full = rows.all_gather_rows(rows.group, piece.contiguous())           # [world * per, width]
    return full[:span.M].long()


def index_select_prefill(q4: torch.Tensor, idx_kv: torch.Tensor, head_weights: torch.Tensor,
                         index_topk: int, ratio: int, offset: int,
                         lengths: torch.Tensor | None, q_offset: int = 0,
                         reduce=None, rows=None, span: RowSpan | None = None,
                         s: int | None = None) -> torch.Tensor:
    """`build_dsa_index` for a prefill (causal mask + sentinel): ``q4`` ``[b, s, H, HD]``
    bf16 (from `index_query_prefill`), ``idx_kv`` ``[b, K, HD]`` bf16, ``head_weights``
    ``[b, s, H]`` fp32 (already scaled). Returns ``[b, s, k]`` int64 block ids with
    ``-1`` where nothing is visible, ``k = min(index_topk, K)``. Each row's ids are
    in entry order under `topk_entries` (one GPU, the default), score order
    otherwise; every consumer (`prefill_index_lists`, `sparse_attn_2src`,
    FlashMLA's `combine_indices`, `sparse_attn`) masks each ``-1`` on its own.

    ``reduce`` sums this rank's partial head scores across the TP group before
    the top-k (an all-reduce). ``rows`` (a `deepseek_v4_seqpar.SeqPar`, T4)
    does the same sum as a REDUCE-SCATTER instead, so each rank holds the
    complete score for ``T/N`` rows, takes the top-k on those rows alone and
    all-gathers the ids. Pass one or the other, never both: with ``rows`` the
    caller passes ``reduce=None``.

    ``span`` (with ``rows`` and ``s``; P1 of plan-2026-10-26): ``q4`` and
    ``head_weights`` hold only THIS RANK's rows, ``[span.n, H, HD]`` and
    ``[span.n, H]``, scored with every head, so no score crosses the group:
    the kernel reads ``b`` and ``s`` from the global row ``span.lo + i``, the
    top-k runs on the local rows and the ``[span.per, k]`` int32 ids are
    all-gathered (`gather_rows_local`). ``idx_kv`` is still every sequence's
    entries (replicated). Returns the full ``[b, s, k]`` on every rank."""
    if span is not None:
        if rows is None or s is None:
            raise ValueError("index_select_prefill: `span` needs `rows` and `s`")
        n, H, HD = q4.shape
        b = span.M // int(s)
    else:
        b, s, H, HD = q4.shape
        n = b * s
    K = idx_kv.shape[1]
    k = min(index_topk, K)
    dev = q4.device
    if k <= 0:
        return torch.full((b, s, 0), -1, dtype=torch.long, device=dev)
    from tnd.models.deepseek_v4_regions import region as _rg
    from tnd.dsa_index import _index_kernel_on, topk_low_index
    if q4.dtype == torch.uint8 and (reduce is not None or rows is not None):
        raise ValueError("packed MXFP4 queries score on one GPU only (`index_score_prompt`)")
    if reduce is None and rows is None:
        # One GPU: the tiled prompt kernel (`index_score_prompt`). Tensor
        # parallelism keeps `_index_score_kernel` below: the prompt kernel and
        # `topk_entries` have not run under it.
        from tnd.kernels.v4_index_score import index_score_prompt
        with _rg("indexer: score + reduce"):
            scores = index_score_prompt(q4, idx_kv, head_weights.reshape(b, s, H), ratio=ratio,
                                        q_offset=q_offset, lengths=lengths)
        with _rg("indexer: topk"):
            if _index_kernel_on():
                # One launch for the top-k, the sentinel and the offset, ids in
                # entry order (`topk_entries`). The -1s still trail: what a row
                # cannot see is a suffix of the entries, and the -inf ties go to
                # the lowest of them.
                from tnd.kernels.v4_index_score import topk_entries
                return topk_entries(scores, k, offset=offset)[0].view(b, s, k)
            # Ties to the lower index, the rule every indexer selection in the
            # engine shares (`tnd.dsa_index.topk_low_index`); `select_blocks`
            # does the same.
            vals, idxs = topk_low_index(scores, k)
            out = torch.where(torch.isinf(vals), torch.full_like(idxs, -1), idxs + int(offset))
        return out.view(b, s, k)
    if span is not None and n == 0:
        # An empty piece (M < world * per on the last rank): nothing to score;
        # this rank's part of the gather is all pad.
        with _rg("indexer: topk"):
            return gather_rows_local(rows, span, None, k, device=dev).view(b, s, k)
    q2 = q4.reshape(n, H * HD)
    if not q2.is_contiguous():
        q2 = q2.contiguous()
    e = idx_kv if idx_kv.dtype == torch.bfloat16 else idx_kv.to(torch.bfloat16)
    if not e.is_contiguous():
        e = e.contiguous()
    w = head_weights.reshape(n, H)
    if w.dtype != torch.float32 or not w.is_contiguous():
        w = w.float().contiguous()
    scores = torch.empty((n, K), dtype=torch.float32, device=dev)
    have_len = lengths is not None
    if have_len:
        lens = torch.as_tensor(lengths, device=dev)
        if lens.dtype != torch.int32 or not lens.is_contiguous():
            lens = lens.to(torch.int32).contiguous()
    else:
        lens = torch.zeros(1, dtype=torch.int32, device=dev)
    BLOCK_T = 64 if K >= 64 else 32 if K >= 32 else 16
    with _rg("indexer: score + reduce"):
        _index_score_kernel[(n, triton.cdiv(K, BLOCK_T))](
            q2, e, w, lens, scores, int(s), K, int(q_offset), int(ratio),
            int(span.lo) if span is not None else 0,
            q2.stride(0), e.stride(0), e.stride(1), w.stride(0), scores.stride(0),
            HD=HD, H=H, BLOCK_T=BLOCK_T, HAVE_LEN=have_len, num_warps=4)
        if reduce is not None:
            scores = reduce(scores)      # tensor parallelism: the heads' partial sums, summed
    # Ties to the lower index, the rule every indexer selection in the engine
    # shares (`tnd.dsa_index.topk_low_index`); `select_blocks` does the same.
    if span is not None:
        with _rg("indexer: topk"):
            vals, idxs = topk_low_index(scores, k)
            local = torch.where(torch.isinf(vals), torch.full_like(idxs, -1), idxs + int(offset))
            return gather_rows_local(rows, span, local, k).view(b, s, k)
    if rows is not None:
        return _select_rows_parallel(scores, rows, k, offset, b, s)
    with _rg("indexer: topk"):
        vals, idxs = topk_low_index(scores, k)
        out = torch.where(torch.isinf(vals), torch.full_like(idxs, -1), idxs + int(offset))
    return out.view(b, s, k)


def index_scores_rows_torch(q: torch.Tensor, idx_kv: torch.Tensor, head_weights: torch.Tensor,
                            span: RowSpan, s: int, ratio: int, q_offset: int = 0,
                            lengths: torch.Tensor | None = None) -> torch.Tensor:
    """Torch twin of `_index_score_kernel` on this rank's rows: ``q``
    ``[span.n, H, HD]`` (any float dtype), ``idx_kv`` ``[b, K, HD]``,
    ``head_weights`` ``[span.n, H]`` -> the masked fp32 score ``[span.n, K]``,
    ``-inf`` where the entry is not visible to the row. The CPU rig's and the
    reference's form of the rows path; the same arithmetic as
    `tnd.dsa_index.index_scores` + `causal_block_mask`, row by row."""
    n = span.n
    K = idx_kv.shape[1]
    if n == 0:
        return torch.empty((0, K), dtype=torch.float32, device=idx_kv.device)
    g = torch.arange(span.lo, span.hi, device=idx_kv.device)
    bb = g // int(s)
    ss = g % int(s)
    kv = idx_kv.float()[bb]                                             # [n, K, HD]
    per_head = torch.einsum("nhd,nkd->nhk", q.float(), kv)              # [n, H, K]
    scores = (per_head.relu() * head_weights.float().unsqueeze(-1)).sum(1)   # [n, K]
    vis = (ss + 1 + int(q_offset)) // int(ratio)
    if lengths is not None:
        L = torch.as_tensor(lengths, device=idx_kv.device).long()[bb]
        vis = torch.minimum(vis, L // int(ratio))
        vis = torch.where(ss < L, vis, torch.zeros_like(vis))
    e = torch.arange(K, device=idx_kv.device).view(1, K)
    return torch.where(e < vis.view(n, 1), scores, torch.full_like(scores, float("-inf")))


def index_select_rows_torch(q: torch.Tensor, idx_kv: torch.Tensor, head_weights: torch.Tensor,
                            index_topk: int, ratio: int, offset: int,
                            lengths: torch.Tensor | None, span: RowSpan, rows, s: int,
                            q_offset: int = 0) -> torch.Tensor:
    """`index_select_prefill`'s rows path without Triton: score this rank's
    rows (`index_scores_rows_torch`), top-k with ties to the lower index, the
    ``-1`` sentinel, one all-gather of the ids. Returns ``[b, s, k]`` on every
    rank, the same ids `build_dsa_index` returns for the whole batch."""
    from tnd.dsa_index import topk_low_index
    K = idx_kv.shape[1]
    k = min(index_topk, K)
    b = span.M // int(s)
    if k <= 0:
        return torch.full((b, s, 0), -1, dtype=torch.long, device=idx_kv.device)
    if span.n == 0:
        return gather_rows_local(rows, span, None, k, device=idx_kv.device).view(b, s, k)
    scores = index_scores_rows_torch(q, idx_kv, head_weights, span, s, ratio, q_offset, lengths)
    vals, idxs = topk_low_index(scores, k)
    local = torch.where(torch.isinf(vals), torch.full_like(idxs, -1), idxs + int(offset))
    return gather_rows_local(rows, span, local, k).view(b, s, k)


def select_rows_shared_keys(rows, q: torch.Tensor, keys: torch.Tensor,
                            head_weights: torch.Tensor, valid: torch.Tensor,
                            index_topk: int, flat: torch.Tensor | None = None):
    """`tnd.dsa_index.select_blocks_shared_keys` with the ROWS split over the
    TP group (P1 of plan-2026-10-26): every rank holds all the heads, scores
    its ``RowSpan`` of the ``B`` rows against the one key set, and the
    ``[per, k]`` ids (and the arena rows when ``flat`` is given) are
    all-gathered. Same answer as the whole-batch call on every rank, no score
    on the wire. ``q`` ``[B, 1, H, d]``, ``keys`` ``[Kc, d]``, ``head_weights``
    ``[B, 1, H]``, ``valid`` ``[B, Kc]``; returns ``[B, k]`` or ``(sel, ent_flat)``."""
    from tnd.dsa_index import select_blocks_shared_keys
    B = int(q.shape[0])
    Kc = int(keys.shape[0])
    k = min(int(index_topk), Kc)
    span = RowSpan(B, rows.world, rows.rank)
    if span.n > 0:
        got = select_blocks_shared_keys(q[span.lo:span.hi], keys, head_weights[span.lo:span.hi],
                                        valid[span.lo:span.hi], index_topk, flat=flat, tp=True)
        sel_l, ent_l = got if flat is not None else (got, None)
        if int(sel_l.shape[1]) != k:
            raise RuntimeError(f"select_rows_shared_keys: this rank selected {sel_l.shape[1]} "
                               f"ids per row, the group pads to {k}")
    else:
        sel_l = ent_l = None
    sel = gather_rows_local(rows, span, sel_l, k, device=q.device)
    if flat is None:
        return sel
    ent = gather_rows_local(rows, span, ent_l, k, device=q.device)
    return sel, ent


def _select_rows_parallel(scores: torch.Tensor, rows, k: int, offset: int,
                          b: int, s: int) -> torch.Tensor:
    """T4: the partial score ``[M, K]`` -> the full ``[b, s, k]`` ids, with the
    sum taken as a reduce-scatter and the top-k run on this rank's rows only.

    ``M = b*s`` pads up to a multiple of the world with ZERO rows. A pad row
    sums to zero rather than ``-inf``, so its top-k returns real ids -- they
    are sliced off after the gather and never read. The ids travel back as
    int32: a block id is far below 2^31 and the gather is half the bytes.
    """
    from tnd.dsa_index import topk_low_index
    from tnd.models.deepseek_v4_regions import region as _rg
    n = rows.world
    M, K = scores.shape
    m_pad = ((M + n - 1) // n) * n
    with _rg("indexer: score + reduce"):
        flat = scores
        if m_pad != M:
            flat = torch.cat([flat, flat.new_zeros(m_pad - M, K)], 0)
        local = rows.reduce_scatter_sum(rows.group, flat.contiguous())   # [M/n, K] complete
    with _rg("indexer: topk"):
        vals, idxs = topk_low_index(local, k)
        out = torch.where(torch.isinf(vals), torch.full_like(idxs, -1),
                          idxs + int(offset)).to(torch.int32)
        full = rows.all_gather_rows(rows.group, out.contiguous())        # [m_pad, k]
    return full[:M].long().view(b, s, k)
