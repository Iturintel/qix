"""mHC in two launches per half-layer (step 2).

The torch path (`tnd.kernels.mhc`) spends ~28 launches per half-layer:
`hc_post` (5) then `hc_pre` (an fp32 copy of the stream, a GEMM, the Sinkhorn
kernel, the weighted reduce) and the block's RMSNorm. Here:

* `_hc_post_pre_kernel` -- grid (rows, NSPLIT). Each program owns a slice of the
  hidden dim for ALL `hc` copies: it applies `hc_post` for that slice (writes the
  new stream), and accumulates that slice's part of the next `hc_pre`: the sum of
  squares and the 24 mix logits. Partials go to `[rows, NSPLIT, 24]`.
* `_hc_reduce_norm_kernel` -- grid (rows,). Sums the partials, applies the
  1/rms, runs Sinkhorn (the same arithmetic as `v4_sinkhorn`), reduces the copies
  with `pre`, applies the weighted RMSNorm, and writes `post`/`comb` for the next
  `hc_post`.

Casts follow the torch path exactly: the new stream is rounded to bf16 before it
feeds the mix logits; the reduced row is rounded to bf16 before the norm.

THE TILED PAIR. `_hc_post_pre_kernel` reloads its
24 x (D / NSPLIT) slice of `hc_fn` once per ROW: a 2,048-row prefill chunk at
D = 4096 runs 16,384 programs and reads ~1.6 GB of `hc_fn` through L2 per call,
against 64 MB of stream. A B300 profile charged it 26.3 ms per chunk. So, for
batches of `TILED_MIN_ROWS` rows or more and only under ``TND_V4_MHC_TILED=1``:

* `_hc_post_pre_tiled_kernel` -- grid (cdiv(rows, BLOCK_M), NSPLIT). One program
  owns BLOCK_M rows x one hidden slice. It walks the slice BLOCK_K columns at a
  time, applies `hc_post`, and adds the mix logits with `tl.dot`, so it reads the
  `hc_fn` slice once for BLOCK_M rows. Same partials layout as above.
* `_hc_reduce_norm_tiled_kernel` -- grid (cdiv(rows, BLOCK_R),). The same
  arithmetic as `_hc_reduce_norm_kernel` for BLOCK_R rows: Sinkhorn on a
  [BLOCK_R, hc, hc] tile, then the reduce + RMSNorm in BLOCK_DR-column steps
  (pass 1 stores the bf16 row into `out`, pass 2 rescales it in place).

The rounding points are the same as the row kernels': the stream is rounded to
bf16 before it feeds the logits, and every sum is fp32. The mix logits come from
an fp32 `tl.dot` with TF32 off, whatever `hc_fn`'s dtype; a bf16 x bf16
tensor-core dot was 55x the fp32 reference's own noise on a B300. Only the
summation order differs.
`hc_step_tiled_torch` repeats the tiled arithmetic in torch for the CPU tests.

THE MIX DOT (M1). The fp32 dot with TF32 off
runs on the CUDA cores, not the tensor cores: on 4x B300 the tiled kernel took
105.5 ms of an 8,192-row chunk's 530 ms (87 calls, 1.2 ms each) where its memory
traffic is ~0.1 ms. `TND_V4_MHC_DOT` (or `hc_step(dot=...)`) picks how the 24
logits are summed, so a B300 run can measure speed and error side by side:
* ``ieee`` (default): fp32 operands, TF32 off. The reference's precision.
* ``tf32``: TF32 tensor cores, the accumulator inside the MMA. The precision of
  DeepSeek's own kernel: the mHC paper stores the projection in tfloat32 and
  DeepGEMM ships the step as ``tf32_hc_prenorm_gemm``.
* ``tf32-split``: TF32 tensor cores, each ``BLOCK_K`` partial added in fp32
  outside the MMA, so the long sum is rounded to nearest, not inside the MMA.
* ``bf16``: bf16 tensor cores, accumulator inside the MMA (the first tiled
  kernel; 5.2e-5 from the reference, 55x its noise).
* ``bf16-split``: bf16 tensor cores, partials added outside the MMA.
The stream feeding the dot is bf16 and the loader's `hc_fn` is bf16, so every
product is exact in bf16 and in TF32; the modes differ only in how the products
are summed. A bf16 mode with an fp32 `hc_fn` takes ``tf32-split`` instead (a bf16
operand would round the weights). `TND_V4_MHC_BLOCK_M` and `TND_V4_MHC_WARPS` set
the tile height and warps of the tiled post+pre kernel.

V4.1 (row 1). The same kernels serve
DeepSeek-V4.1-Flash, which differs in three ways:
* hidden size 5,120 is not a power of two: `nsplit_for` picks 10 splits of 512
  columns (V4's 4,096 keeps 8 of 512), and the row reduce kernel walks the row
  `BLOCK_DR` columns a step like the tiled one (one step of the whole row when D
  is a power of two, so V4's arithmetic is unchanged);
* the reduce uses the PREVIOUS sublayer's `pre` and hands its own forward
  (reference `Block.forward`): `hc_step_chained(..., pre_in)` returns `pre_out` as
  a fifth value and the reduce kernels take `pre_in` under the `PRE_IN` constexpr;
* its loader keeps `hc_fn` fp32, so the tiled dot's default `bf16` resolves to
  `tf32-split` (`resolve_dot`); the row kernels sum fp32 products either way.

THE TILE KNOBS (C1). On a 4x B200 a 2,048-row V4.1
chunk charged `_hc_post_pre_tiled_kernel` 0.27 ms per launch (21.3 of a 122 ms
chunk) and `_hc_reduce_norm_tiled_kernel` 0.065 ms, against ~0.03 ms of bytes
for the pair: the post+pre kernel chains 8 dots of [BLOCK_M, 64] x [64, 32] per
copy per split, and the reduce runs 8 rows per program in 256-column steps. So
besides `BLOCK_M` / warps the launch takes `BLOCK_K` (the dot's K width:
`TND_V4_MHC_BLOCK_K`, 64 / 128 / 256) and the reduce its `BLOCK_R` rows and
`BLOCK_DR` columns (`TND_V4_MHC_BLOCK_R`, `TND_V4_MHC_BLOCK_DR`); `calibrate_tile`
sweeps them per hidden size and pins the fastest (`_TILE_CHOICE`,
`_REDUCE_CHOICE`). The twins take the same ``block_k`` / ``block_dr``, so a test
compares a kernel with the twin of the same tile; `BLOCK_R` changes no sum.

THE CUDA STEP. ``tnd_paged::v4_mhc_step``
(`csrc/models/v4_mhc_step.cu`) runs the same step in two launches: post + the mix
logits on bf16 ``mma.sync`` with cp.async-staged chunks, then Sinkhorn + reduce +
RMSNorm. Same rounding points and fp32 expressions as the tiled pair (the new
stream is bit-equal); only the long fp32 sums run in another order. On a B300
(2026-11-04, CUDA graphs, per call) it took 0.180 ms at 8,192 rows against the
tiled pair's 0.317 and vLLM 0.30's DeepGEMM path's 0.205. `calibrate_cuda` times
it against the Triton kernels at load and takes it from the smallest row count
where it wins by `CUDA_MARGIN` at every larger size (`_CUDA_FROM`); V4's bf16
``hc_fn`` and the ``bf16`` dot only (V4.1's fp32 ``hc_fn`` and every other dot
mode keep the Triton kernels).
"""
from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger(__name__)

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:                                    # pragma: no cover
    HAVE_TRITON = False

NSPLIT = 8
TILED_MIN_ROWS = 64     # the tiled pair runs from this many rows up (decode buckets below keep the row kernels)
BLOCK_M = 32            # rows per program, tiled post+pre (tl.dot needs >= 16)
BLOCK_K = 64            # hidden columns per tl.dot step inside one split
BLOCK_R = 8             # rows per program, tiled reduce+norm (2,048 rows -> 256 programs)
BLOCK_DR = 256          # hidden columns per step, tiled reduce+norm


def mhc_tiled_on() -> bool:
    """`TND_V4_MHC_TILED`: the tiled mHC pair for batches of `TILED_MIN_ROWS`
    rows or more. DEFAULT ON since 2026-10-13: same arithmetic as the row
    kernels, +1.5 % alone at c64 and part of the measured best configuration
    (P2-P7 together: +46 %). ``TND_V4_MHC_TILED=0`` keeps the row kernels."""
    return os.environ.get("TND_V4_MHC_TILED", "1") == "1"


# THE MEASURED SWITCH (`calibrate_tiled`, run at model load): per hidden size D, the
# smallest row count from which the tiled pair beat the row kernels at every larger size
# measured. Without a measurement (a CPU build) `TILED_MIN_ROWS` stands. 2026-10-16,
# 1xB300 V4-Flash decode at 13.4k context: the fixed 64 cost 8.5 ms per 64-row step
# (hc_pre+norm 1.4 ms at 32 rows -> 8.5 ms at 64), a quarter of the 28.4 ms forward.
_TILED_FROM: dict[int, int] = {}
CALIBRATE_ROWS = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)

# THE CUDA STEP's switch (`calibrate_cuda`, run at model load after the tile calibration):
# per hidden size D, the smallest measured row count from which `v4_mhc_step` beat the
# Triton kernels by `CUDA_MARGIN` at every larger size. Unmeasured: never. A margin, as
# for the tiles (`TILE_MARGIN`), because the two paths sum in different orders: a switch
# point that a few percent of timing noise could move would change served text between
# restarts.
_CUDA_FROM: dict[int, int] = {}
CUDA_MARGIN = 0.10
_CUDA_OP: list = []
_F32: dict = {}          # (data_ptr, dtype) of a non-fp32 hc_scale / hc_base -> its fp32 copy, made once


def _f32(t):
    if t.dtype == torch.float32 and t.is_contiguous():
        return t
    key = (t.data_ptr(), t.dtype, t.numel())
    if key not in _F32:
        _F32[key] = t.float().contiguous()
    return _F32[key]


def cuda_step_op():
    """``torch.ops.tnd_paged.v4_mhc_step``, or None without a build that registers it."""
    if not _CUDA_OP:
        op = None
        try:
            import tnd.sampler  # noqa: F401 -- loads libtnd_paged_cuda.so, the torch.ops library
            op = torch.ops.tnd_paged.v4_mhc_step
        except Exception:   # noqa: BLE001 -- no library, or a library without the op
            op = None
        _CUDA_OP.append(op)
    return _CUDA_OP[0]


def cuda_eligible(fn_dtype, D: int, hc: int, mix: int) -> bool:
    """Whether the CUDA step computes what `hc_step` would: V4's shapes, a bf16 `hc_fn`,
    the default ``bf16`` dot and a split width of 512."""
    return (cuda_step_op() is not None and fn_dtype == torch.bfloat16 and hc == 4
            and mix == 24 and D % 512 == 0 and D // 512 <= 8 and mhc_dot() == "bf16")


def _hc_step_cuda(x, res, post, comb, hc_fn, hc_scale, hc_base, sinkhorn_iters,
                  norm_eps, hc_eps, norm_weight):
    """`hc_step` on the CUDA op: ``res`` is ``[B, 4, D]`` bf16 contiguous. Returns the
    `_hc_step_impl` 5-tuple flattened to ``B`` rows."""
    B, HC, D = res.shape
    dev = res.device
    do_post = x is not None
    stream = torch.empty_like(res) if do_post else res
    out = torch.empty(B, D, device=dev, dtype=torch.bfloat16)
    post2 = torch.empty(B, HC, device=dev, dtype=torch.float32)
    comb2 = torch.empty(B, HC, HC, device=dev, dtype=torch.float32)
    pre2 = torch.empty(B, HC, device=dev, dtype=torch.float32)
    nsplit = D // 512
    pmix = torch.empty(B, nsplit, 24, device=dev, dtype=torch.float32)
    psq = torch.empty(B, nsplit, device=dev, dtype=torch.float32)
    if do_post:
        xin = x.reshape(B, D).contiguous()
        post_c = post.reshape(B, HC).contiguous()
        comb_c = comb.reshape(B, HC, HC).contiguous()
    else:
        xin, post_c, comb_c = res, post2, comb2          # unused
    cuda_step_op()(xin, res, post_c, comb_c, hc_fn, _f32(hc_scale), _f32(hc_base), norm_weight, stream,
                   out, post2, comb2, pre2, pmix, psq, do_post, int(sinkhorn_iters),
                   float(norm_eps), float(hc_eps))
    return stream, out, post2, comb2, pre2


# THE SMALL-ROW PAIR. ``tnd_paged::v4_mhc_step_small``
# (`csrc/models/v4_mhc_step.cu`): up to 64 rows, the post + mix partials over rows x splits x logit
# tiles CTAs, then one CTA a row in which warp 0 runs Sinkhorn while the other warps form y and the
# norm. Both launch with PDL when `tnd.kernels.pdl` is on. At 4 rows on 1x B200 DeepGEMM's
# `mega_mhc` took 14.4 us a call in the served graph and SGLang's TileLang pair 10.1; the CUDA step's
# 64-row-tile pair 12.1 (its one-thread Sinkhorn alone 10 us). `calibrate_small` (at load, after
# `calibrate_dg`) times it against the route `hc_step` takes without it at `SMALL_CALIBRATE_ROWS`
# and keeps, per size, whether it is `SMALL_MARGIN` faster (`_SMALL_TABLE`, `small_takes`).
_SMALL_TABLE: dict[int, tuple] = {}
SMALL_ROWS = 64                              # kSmallMaxRows in the .cu
SMALL_CALIBRATE_ROWS = (1, 4, 8, 16, 32, 64)
SMALL_MARGIN = 0.10
_SMALL_OP: list = []


def small_step_op():
    """``torch.ops.tnd_paged.v4_mhc_step_small``, or None without a build that registers it."""
    if not _SMALL_OP:
        op = None
        try:
            import tnd.sampler  # noqa: F401 -- loads libtnd_paged_cuda.so, the torch.ops library
            op = torch.ops.tnd_paged.v4_mhc_step_small
        except Exception:   # noqa: BLE001 -- no library, or a library without the op
            op = None
        _SMALL_OP.append(op)
    return _SMALL_OP[0]


def small_eligible(fn_dtype, D: int, hc: int, mix: int) -> bool:
    """Whether the small-row pair computes what `hc_step` would: V4's shapes (hc 4, 24 logits,
    D 2,048 or 4,096), a bf16 `hc_fn` and the default ``bf16`` dot."""
    return (small_step_op() is not None and fn_dtype == torch.bfloat16 and hc == 4 and mix == 24
            and D in (2048, 4096) and mhc_dot() == "bf16")


def small_takes(D: int, B: int) -> bool:
    """Whether a step of ``B`` rows at hidden size ``D`` runs on the small-row pair: the measured
    choice of the smallest calibrated size at or above ``B``; never above `SMALL_ROWS` or
    without a table."""
    table = _SMALL_TABLE.get(D)
    if not table or B > SMALL_ROWS or B <= 0:
        return False
    for rows, wins in table:
        if B <= rows:
            return bool(wins)
    return False


def _pdl(dev) -> bool:
    """Whether the small-row pair launches with PDL (`tnd.kernels.pdl.pdl_on`)."""
    try:
        from tnd.kernels.pdl import pdl_on
        return bool(pdl_on(dev))
    except Exception:  # noqa: BLE001 -- no PDL: plain launches
        return False


def _hc_step_small(x, res, post, comb, hc_fn, hc_scale, hc_base, sinkhorn_iters,
                   norm_eps, hc_eps, norm_weight):
    """`hc_step` on the small-row pair: ``res`` ``[B, 4, D]`` bf16, B <= `SMALL_ROWS`. Returns the
    `_hc_step_impl` 5-tuple flattened to ``B`` rows."""
    B, HC, D = res.shape
    dev = res.device
    res = res.contiguous()
    do_post = x is not None
    stream = torch.empty_like(res) if do_post else res
    out = torch.empty(B, D, device=dev, dtype=torch.bfloat16)
    post2 = torch.empty(B, HC, device=dev, dtype=torch.float32)
    comb2 = torch.empty(B, HC, HC, device=dev, dtype=torch.float32)
    pre2 = torch.empty(B, HC, device=dev, dtype=torch.float32)
    nsplit = D // 512
    pmix = torch.empty(B, nsplit, 24, device=dev, dtype=torch.float32)
    psq = torch.empty(B, nsplit, device=dev, dtype=torch.float32)
    if do_post:
        xin = x.reshape(B, D).contiguous()
        post_c = post.reshape(B, HC).float().contiguous()
        comb_c = comb.reshape(B, HC, HC).float().contiguous()
    else:
        xin, post_c, comb_c = res, post2, comb2          # unused
    small_step_op()(xin, res, post_c, comb_c, hc_fn, _f32(hc_scale), _f32(hc_base), norm_weight,
                    stream, out, post2, comb2, pre2, pmix, psq, do_post, int(sinkhorn_iters),
                    float(norm_eps), float(hc_eps), _pdl(dev))
    return stream, out, post2, comb2, pre2


def calibrate_small(hc_fn, hc_scale, hc_base, hc_mult: int, sinkhorn_iters: int,
                    norm_eps: float, hc_eps: float, norm_weight, rows=SMALL_CALIBRATE_ROWS,
                    margin: float | None = None) -> dict:
    """Time the post+pre step on the small-row pair and on the route `hc_step` takes without it
    (after `calibrate_tiled`, `calibrate_cuda` and `calibrate_dg`: `mega_mhc` where it takes) at
    each of ``rows``; set `_SMALL_TABLE` for this hidden size: per measured size, whether the
    pair is ``margin`` (`SMALL_MARGIN`) faster. Returns ``{rows: (route_ms, small_ms)}``, ``{}``
    when the pair is not eligible. Kept in the startup cache."""
    from tnd import startup_cache as sc
    D = hc_fn.shape[1] // hc_mult
    args = (hc_fn, hc_scale, hc_base, hc_mult, sinkhorn_iters, norm_eps, hc_eps, norm_weight)
    if (not hc_fn.is_cuda or not small_eligible(hc_fn.dtype, D, hc_mult, hc_fn.shape[0])
            or os.environ.get("TND_V4_MHC_SMALL", "1") == "0"):     # the A/B arm: never measured
        _SMALL_TABLE.pop(D, None)
        return {}

    def decode(js):
        _SMALL_TABLE[D] = tuple((int(r), bool(w)) for r, w in js.get("table") or ())
        if not _SMALL_TABLE[D]:
            _SMALL_TABLE.pop(D, None)
        return _table_in(js["out"])
    return sc.measured(
        "v4_mhc_small", _cache_inputs(*args, rows=[int(b) for b in rows], margin=margin,
                                      pdl=_pdl(hc_fn.device)),
        lambda: _measure_small(*args, rows=rows, margin=margin), code=_cache_code(),
        encode=lambda out: {"out": _table_out(out),
                            "table": [[r, w] for r, w in _SMALL_TABLE.get(D, ())]},
        decode=decode, device=hc_fn.device, describe=f"D={D}")


def _measure_small(hc_fn, hc_scale, hc_base, hc_mult: int, sinkhorn_iters: int,
                   norm_eps: float, hc_eps: float, norm_weight, rows=SMALL_CALIBRATE_ROWS,
                   margin: float | None = None) -> dict:
    """`calibrate_small`'s measurement."""
    D = hc_fn.shape[1] // hc_mult
    margin = SMALL_MARGIN if margin is None else margin
    _SMALL_TABLE.pop(D, None)
    if not hc_fn.is_cuda or not small_eligible(hc_fn.dtype, D, hc_mult, hc_fn.shape[0]):
        return {}
    dev = hc_fn.device

    def cell(B):
        g = torch.Generator(device=dev).manual_seed(B)
        stream = torch.randn(B, hc_mult, D, device=dev, dtype=torch.bfloat16, generator=g)
        x = torch.randn(B, D, device=dev, dtype=torch.bfloat16, generator=g)
        post = torch.rand(B, hc_mult, device=dev, dtype=torch.float32, generator=g)
        comb = torch.rand(B, hc_mult, hc_mult, device=dev, dtype=torch.float32, generator=g)
        return _time_pair_ms(
            lambda: hc_step(x, stream, post, comb, hc_fn, hc_scale, hc_base, hc_mult,
                            sinkhorn_iters, norm_eps, hc_eps, norm_weight),
            lambda: _hc_step_small(x, stream, post, comb, hc_fn, hc_scale, hc_base,
                                   sinkhorn_iters, norm_eps, hc_eps, norm_weight))

    out = {B: cell(B) for B in rows if B <= SMALL_ROWS}
    wins = _wins_by_size(out, margin, cell)
    _SMALL_TABLE[D] = tuple(sorted(wins.items()))
    return out


# THE STARTUP CACHE. Each calibration below is a function of
# the GPU model, the software, the layer's shapes and the choices made before it (`calibrate_cuda`
# times `hc_step` with the tiled switch and tile already set), so `tnd.startup_cache` keeps its
# result on disk: a later start installs the same table without timing anything.
_CACHE_CODE = (__file__, "tnd.kernels.pdl", "tnd.kernels.v4_sinkhorn", "tnd.sampler",
               "tnd.libtnd_paged_cuda")


def _cache_code():
    """The files whose bytes key the mHC entries: this module, the kernels `hc_step` launches
    and the compiled library that holds the CUDA step."""
    import tnd
    root = os.path.dirname(os.path.abspath(tnd.__file__))
    libs = [os.path.join(root, f) for f in sorted(os.listdir(root))
            if f.startswith(("libtnd_paged_cuda", "_paged_cuda")) and f.endswith(".so")]
    return [c for c in _CACHE_CODE if not c.startswith("tnd.lib")] + libs


def _cache_inputs(hc_fn, hc_scale, hc_base, hc_mult, sinkhorn_iters, norm_eps, hc_eps,
                  norm_weight, **extra) -> dict:
    """What one mHC calibration's result depends on besides the GPU and the code: the layer's
    shapes, its scalars, the dot mode, and the choices already made for this hidden size."""
    D = hc_fn.shape[1] // hc_mult

    def sig(t):
        return None if t is None else [list(t.shape), str(t.dtype)]
    return dict(D=D, hc_mult=int(hc_mult), sinkhorn_iters=int(sinkhorn_iters),
                norm_eps=float(norm_eps), hc_eps=float(hc_eps), hc_fn=sig(hc_fn),
                hc_scale=sig(hc_scale), hc_base=sig(hc_base), norm_weight=sig(norm_weight),
                dot=mhc_dot(), state=_state_of(D), **extra)


def _state_of(D: int) -> dict:
    """Every measured mHC choice for hidden size ``D`` (JSON values)."""
    return {"tiled_from": _TILED_FROM.get(D),
            "tile": {f: list(v) for (d, f), v in sorted(_TILE_CHOICE.items()) if d == D},
            "reduce": list(_REDUCE_CHOICE[D]) if D in _REDUCE_CHOICE else None,
            "cuda_from": _CUDA_FROM.get(D), "dg_upto": _DG_UPTO.get(D),
            "dg_table": [list(e) for e in _DG_TABLE[D]] if D in _DG_TABLE else None,
            "dg_sms": list(_DG_SMS[D]) if D in _DG_SMS else None,
            "small_table": [list(e) for e in _SMALL_TABLE[D]] if D in _SMALL_TABLE else None}


def _table_out(out: dict) -> dict:
    """``{rows: (a, b)}`` as JSON (``{"rows": [a, b]}``)."""
    return {str(int(b)): [float(x) for x in v] for b, v in out.items()}


def _table_in(js: dict) -> dict:
    return {int(b): tuple(float(x) for x in v) for b, v in js.items()}


def calibrate_cuda(hc_fn, hc_scale, hc_base, hc_mult: int, sinkhorn_iters: int,
                   norm_eps: float, hc_eps: float, norm_weight, rows=CALIBRATE_ROWS,
                   margin: float | None = None) -> dict:
    """Time one step on the CUDA op and on the Triton kernels `hc_step` takes without it
    (the measured tiled switch and tile), post+pre and pre-only forms summed, at each of
    ``rows``; set `_CUDA_FROM` for this hidden size: the smallest measured size from which
    the CUDA step is `CUDA_MARGIN` faster at every larger size, never when it is not at the
    largest. Both forms run once here, before any graph capture. Returns
    ``{rows: (triton_ms, cuda_ms)}``, or ``{}`` when the step is not eligible.
    Kept in the startup cache (`tnd.startup_cache`): a hit sets `_CUDA_FROM` from the entry
    and runs each form once, as the measurement would have."""
    from tnd import startup_cache as sc
    D = hc_fn.shape[1] // hc_mult
    args = (hc_fn, hc_scale, hc_base, hc_mult, sinkhorn_iters, norm_eps, hc_eps, norm_weight)
    if not cuda_eligible(hc_fn.dtype, D, hc_mult, hc_fn.shape[0]):
        _CUDA_FROM.pop(D, None)
        return {}

    def decode(js):
        _CUDA_FROM[D] = int(js["from"])
        return _table_in(js["out"])

    def run_once(_):
        # the measurement ran both forms once before any capture; so does a hit
        dev = hc_fn.device
        B = int(min(rows))
        st = torch.zeros(B, hc_mult, D, device=dev, dtype=torch.bfloat16)
        xx = torch.zeros(B, D, device=dev, dtype=torch.bfloat16)
        po = torch.ones(B, hc_mult, device=dev, dtype=torch.float32)
        co = torch.full((B, hc_mult, hc_mult), 1.0 / hc_mult, device=dev, dtype=torch.float32)
        for x in (xx, None):
            _hc_step_cuda(x, st, po, co, hc_fn, hc_scale, hc_base, sinkhorn_iters, norm_eps,
                          hc_eps, norm_weight)
    return sc.measured(
        "v4_mhc_cuda", _cache_inputs(*args, rows=[int(b) for b in rows], margin=margin),
        lambda: _measure_cuda(*args, rows=rows, margin=margin), code=_cache_code(),
        encode=lambda out: {"out": _table_out(out), "from": _CUDA_FROM.get(D)},
        decode=decode, on_hit=run_once, device=hc_fn.device, describe=f"D={D}")


def _measure_cuda(hc_fn, hc_scale, hc_base, hc_mult: int, sinkhorn_iters: int,
                  norm_eps: float, hc_eps: float, norm_weight, rows=CALIBRATE_ROWS,
                  margin: float | None = None) -> dict:
    """`calibrate_cuda`'s measurement."""
    D = hc_fn.shape[1] // hc_mult
    if margin is None:
        margin = CUDA_MARGIN
    _CUDA_FROM.pop(D, None)
    if not cuda_eligible(hc_fn.dtype, D, hc_mult, hc_fn.shape[0]):
        return {}
    dev = hc_fn.device

    def cell(B):
        g = torch.Generator(device=dev).manual_seed(B)
        stream = torch.randn(B, hc_mult, D, device=dev, dtype=torch.bfloat16, generator=g)
        x = torch.randn(B, D, device=dev, dtype=torch.bfloat16, generator=g)
        post = torch.rand(B, hc_mult, device=dev, dtype=torch.float32, generator=g)
        comb = torch.rand(B, hc_mult, hc_mult, device=dev, dtype=torch.float32, generator=g)
        tri = cu = 0.0
        for xx in (x, None):
            a, b = _time_pair_ms(
                lambda xx=xx: hc_step(xx, stream, post, comb, hc_fn, hc_scale, hc_base, hc_mult,
                                      sinkhorn_iters, norm_eps, hc_eps, norm_weight),
                lambda xx=xx: _hc_step_cuda(xx, stream, post, comb, hc_fn, hc_scale, hc_base,
                                            sinkhorn_iters, norm_eps, hc_eps, norm_weight))
            tri, cu = tri + a, cu + b
        return tri, cu

    out = {B: cell(B) for B in rows}
    frm = _range_from(out, margin, cell)
    _CUDA_FROM[D] = frm
    return out


# THE DEEPGEMM STEP (lane M, 2026-11-04): DeepGEMM's `mega_mhc` (one persistent kernel,
# TF32 mix dot, fp32 hc_fn) as a third route for the post+pre step, where it beats the two
# routes above. B300, CUDA graphs, per call (runs/M_k/mhc_gate.json): 64 rows 18.0 -> 12.3 us,
# 128 rows 28.0 -> 13.1, 256 rows 34.5 -> 14.7 (the CUDA step's floor), 2,048 rows 51.8 -> 49.8,
# 8,192 rows 180.8 -> 177.9. y within bf16 rounding of the same fp64 reference as the Triton
# and CUDA steps (rel 1.7e-3 each). `calibrate_dg` (run at load after `calibrate_cuda`) sets
# `_DG_UPTO`: the largest measured row count up to which mega_mhc wins by `DG_MARGIN` at every
# size. The kernel keeps a barrier buffer per CUDA stream, made on the stream's first call and
# impossible to make inside a capture, so a capture on a stream where it never ran eagerly
# keeps the other routes (`_DG_PRIMED`; `prime_dg_stream`).
_DG_UPTO: dict[int, int] = {}
DG_MARGIN = 0.10
# `_DG_TABLE`: per hidden size, every measured row count with the route it takes
# (``((rows, mega_mhc wins by DG_MARGIN), ...)``, sorted). `dg_takes` reads it at dispatch:
# a batch takes the choice of the smallest measured size at or above it. Until 2026-11-23
# the dispatch read one bound (`_DG_UPTO`, "wins at EVERY size up to here"): on 4x B300 the
# 16-row cell won by 8 %, under the 10 % margin, so mega_mhc was off at every size although it
# was 1.5-2.4x faster from 32 to 1,024 rows (0.013 against 0.029 ms at 128 rows).
# `_DG_UPTO` stays the largest winning size (the warm-up's and the SM-grid probe's range).
_DG_TABLE: dict[int, tuple] = {}


def dg_takes(D: int, B: int) -> bool:
    """Whether a post+pre step of ``B`` rows at hidden size ``D`` runs on `mega_mhc`: the
    measured choice of the smallest calibrated size at or above ``B`` (the largest one's
    choice above the table). Without a table for ``D`` the single bound `_DG_UPTO` decides,
    as before (tests and callers that set it directly)."""
    table = _DG_TABLE.get(D)
    if not table:
        return 0 < B <= _DG_UPTO.get(D, 0)
    for rows, wins in table:
        if B <= rows:
            return bool(wins)
    return bool(table[-1][1])


def clear_dg() -> None:
    """Forget every mega_mhc choice: the other routes serve every size."""
    _DG_UPTO.clear()
    _DG_TABLE.clear()
_DG_PRIMED: set[int] = set()
_DG_MOD: list = []
_POST_SCALE = 2.0            # V4: post = 2 * sigmoid(.)

# THE GRID OF mega_mhc AT DECODE SIZES ( row M4). DeepGEMM
# launches mega_mhc on every SM (`deep_gemm.get_num_sms()`), but at a few rows only 64 of them
# get a hidden-dim split (V4: 4,096 / 64); the rest only join its barriers. On 96 SMs the same 64
# splits run, so the result is the same bits, and the call is shorter. 1x B200, CUDA graph of 20
# calls, us a call, 148 / 96 SMs: 1 row 11.36 / 10.99, 4 rows 12.48 / 11.55, 8 rows 12.89 / 11.97,
# 16 rows 13.01 / 12.05, 32 rows 12.72 / 12.41; at 64 SMs 12.68 (4 rows), below 64 the splits and
# the bits change. `calibrate_dg_sms` (at load, inside `calibrate_dg`) measures DeepGEMM's grid
# against two thirds of it and keeps the smaller one up to the largest size where it is
# `DG_SMS_MARGIN` faster over all sizes (CUDA-graph timing) and gives the same bits. ``TND_V4_MHC_DG_SMS``: ``0`` keeps
# DeepGEMM's grid; a number forces it (at sizes up to `DG_SMS_MAX_ROWS`).
_DG_SMS: dict[int, tuple[int, int]] = {}      # D -> (SM count, up to this many rows)
DG_SMS_MAX_ROWS = 32
DG_SMS_MARGIN = 0.01
DG_SMS_MIN = 64                 # V4's 64 hidden-dim splits: fewer SMs change them and the bits


def dg_sms_for(D: int, rows: int) -> int | None:
    """The SM count `mega_mhc` runs on for ``rows`` rows of hidden size ``D``, or None for
    DeepGEMM's own (`calibrate_dg_sms`, ``TND_V4_MHC_DG_SMS``)."""
    env = (os.environ.get("TND_V4_MHC_DG_SMS") or "").strip()
    if env == "0" or rows > DG_SMS_MAX_ROWS:
        return None
    if env:
        return int(env)
    got = _DG_SMS.get(D)
    return got[0] if got is not None and rows <= got[1] else None


class dg_num_sms:
    """``with dg_num_sms(n):`` DeepGEMM's SM count is ``n`` inside (None: unchanged). DeepGEMM
    keeps one global count, read when a kernel is launched (or captured), so only the call
    inside sees it."""

    def __init__(self, n):
        self.n, self.prev = n, None

    def __enter__(self):
        if self.n is not None:
            mod = dg_mhc_module()
            self.prev = mod.get_num_sms()
            mod.set_num_sms(int(self.n))
        return self

    def __exit__(self, *exc):
        if self.n is not None:
            dg_mhc_module().set_num_sms(self.prev)
        return False


def _bf16(t):
    """``t`` as bf16 contiguous; a non-bf16 one is converted once (cached like `_f32`)."""
    if t.dtype == torch.bfloat16 and t.is_contiguous():
        return t
    key = (t.data_ptr(), t.dtype, t.numel(), "bf16")
    if key not in _F32:
        _F32[key] = t.to(torch.bfloat16).contiguous()
    return _F32[key]


def dg_mhc_module():
    """``deep_gemm`` when its `mega_mhc` runs here (sm_100 family), else None."""
    if not _DG_MOD:
        mod = None
        try:
            if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10:
                import deep_gemm
                mod = deep_gemm if hasattr(deep_gemm, "mega_mhc") else None
        except Exception:   # noqa: BLE001 -- no DeepGEMM: the other routes stay
            mod = None
        _DG_MOD.append(mod)
    return _DG_MOD[0]


def _hc_step_dg(x, res, post, comb, hc_fn, hc_scale, hc_base, sinkhorn_iters, norm_eps,
                hc_eps, norm_weight, sms="auto"):
    """`hc_step` (post + pre) on DeepGEMM's `mega_mhc`, ``res`` ``[B, 4, D]`` bf16. Returns the
    `_hc_step_impl` 5-tuple (pre None), or None when the current stream is being captured
    and mega_mhc never ran on it eagerly. ``sms``: the SM count to launch on; ``"auto"`` the
    calibrated one for this size (`dg_sms_for`), None whatever DeepGEMM holds now."""
    s = torch.cuda.current_stream().cuda_stream
    if torch.cuda.is_current_stream_capturing():
        if s not in _DG_PRIMED:
            return None
    else:
        _DG_PRIMED.add(s)
    B, HC, D = res.shape
    dev = res.device
    stream = torch.empty_like(res)
    out = torch.empty(B, D, device=dev, dtype=torch.bfloat16)
    post2 = torch.empty(B, HC, 1, device=dev, dtype=torch.float32)
    comb2 = torch.empty(B, HC, HC, device=dev, dtype=torch.float32)
    with dg_num_sms(dg_sms_for(D, B) if sms == "auto" else None):
        dg_mhc_module().mega_mhc(
            x.reshape(B, D).contiguous(), res.contiguous(), None,
            post.reshape(B, HC, 1).float().contiguous(), comb.reshape(B, HC, HC).float().contiguous(),
            _f32(hc_fn), _f32(hc_scale), _f32(hc_base), HC, norm_eps, hc_eps, _POST_SCALE, hc_eps,
            int(sinkhorn_iters), _bf16(norm_weight), norm_eps, 1.0, stream, None, post2, comb2,
            y_bf16=out)
    return stream, out, post2.view(B, HC), comb2, None


def prime_dg_stream(stream, hc_fn, hc_scale, hc_base, hc_mult, sinkhorn_iters, norm_eps, hc_eps,
                    norm_weight) -> None:
    """One eager 1-row `mega_mhc` on ``stream``, so a later capture there may use it."""
    if dg_mhc_module() is None:
        return
    D = hc_fn.shape[1] // hc_mult
    dev = hc_fn.device
    x = torch.zeros(1, D, dtype=torch.bfloat16, device=dev)
    res = torch.zeros(1, hc_mult, D, dtype=torch.bfloat16, device=dev)
    post = torch.ones(1, hc_mult, dtype=torch.float32, device=dev)
    comb = torch.full((1, hc_mult, hc_mult), 1.0 / hc_mult, dtype=torch.float32, device=dev)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _hc_step_dg(x, res, post, comb, hc_fn, hc_scale, hc_base, sinkhorn_iters, norm_eps, hc_eps,
                    norm_weight)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize(dev)


def calibrate_dg(hc_fn, hc_scale, hc_base, hc_mult: int, sinkhorn_iters: int,
                 norm_eps: float, hc_eps: float, norm_weight, rows=CALIBRATE_ROWS,
                 margin: float | None = None) -> dict:
    """Time the post+pre step on `mega_mhc` and on the route `hc_step` takes without it (after
    `calibrate_tiled` / `calibrate_cuda`) at each of ``rows``; set `_DG_TABLE` for this hidden
    size: at each measured size, whether mega_mhc is `DG_MARGIN` faster there (`dg_takes`), and
    `_DG_UPTO`: the largest size where it is (0 at none). Returns ``{rows: (tnd_ms, dg_ms)}``, ``{}`` without
    DeepGEMM's mega_mhc or for a hidden size it does not take. Kept in the startup cache with
    the smaller grid (`_DG_SMS`) `calibrate_dg_sms` chose; the caller's per-size warm-up and
    stream prime run either way."""
    from tnd import startup_cache as sc
    D = hc_fn.shape[1] // hc_mult
    args = (hc_fn, hc_scale, hc_base, hc_mult, sinkhorn_iters, norm_eps, hc_eps, norm_weight)
    if dg_mhc_module() is None or hc_mult != 4 or D % 1024 or not hc_fn.is_cuda:
        _DG_UPTO.pop(D, None)
        _DG_TABLE.pop(D, None)
        return {}

    def decode(js):
        _DG_UPTO[D] = int(js["upto"])
        _DG_TABLE[D] = tuple((int(r), bool(w)) for r, w in js.get("table") or ())
        if not _DG_TABLE[D]:
            _DG_TABLE.pop(D, None)
        _DG_SMS.pop(D, None)
        if js.get("sms"):
            _DG_SMS[D] = (int(js["sms"][0]), int(js["sms"][1]))
        return _table_in(js["out"])
    return sc.measured(
        "v4_mhc_dg", _cache_inputs(*args, rows=[int(b) for b in rows], margin=margin,
                                   sms=int(dg_mhc_module().get_num_sms())),
        lambda: _measure_dg(*args, rows=rows, margin=margin), code=_cache_code(),
        encode=lambda out: {"out": _table_out(out), "upto": _DG_UPTO.get(D, 0),
                            "table": [[r, w] for r, w in _DG_TABLE.get(D, ())],
                            "sms": list(_DG_SMS[D]) if D in _DG_SMS else None},
        decode=decode, device=hc_fn.device, describe=f"D={D}")


def _measure_dg(hc_fn, hc_scale, hc_base, hc_mult: int, sinkhorn_iters: int,
                norm_eps: float, hc_eps: float, norm_weight, rows=CALIBRATE_ROWS,
                margin: float | None = None) -> dict:
    """`calibrate_dg`'s measurement."""
    D = hc_fn.shape[1] // hc_mult
    margin = DG_MARGIN if margin is None else margin
    _DG_UPTO.pop(D, None)
    _DG_TABLE.pop(D, None)
    if dg_mhc_module() is None or hc_mult != 4 or D % 1024 or not hc_fn.is_cuda:
        return {}
    dev = hc_fn.device

    def cell(B):
        g = torch.Generator(device=dev).manual_seed(B)
        stream = torch.randn(B, hc_mult, D, device=dev, dtype=torch.bfloat16, generator=g)
        x = torch.randn(B, D, device=dev, dtype=torch.bfloat16, generator=g)
        post = torch.rand(B, hc_mult, device=dev, dtype=torch.float32, generator=g)
        comb = torch.rand(B, hc_mult, hc_mult, device=dev, dtype=torch.float32, generator=g)
        return _time_pair_ms(
            lambda: hc_step(x, stream, post, comb, hc_fn, hc_scale, hc_base, hc_mult,
                            sinkhorn_iters, norm_eps, hc_eps, norm_weight),
            lambda: _hc_step_dg(x, stream, post, comb, hc_fn, hc_scale, hc_base,
                                sinkhorn_iters, norm_eps, hc_eps, norm_weight))

    out = {B: cell(B) for B in rows}
    wins = _wins_by_size(out, margin, cell)
    _DG_TABLE[D] = tuple(sorted(wins.items()))
    upto = max((B for B, w in wins.items() if w), default=0)
    _DG_UPTO[D] = upto
    if upto:
        try:
            calibrate_dg_sms(hc_fn, hc_scale, hc_base, hc_mult, sinkhorn_iters, norm_eps, hc_eps,
                             norm_weight)
        except Exception as e:  # noqa: BLE001 -- DeepGEMM's own grid stays; the route stays
            _DG_SMS.pop(D, None)
            logger.warning("V4 mHC: the smaller mega_mhc grid was not calibrated (%s); DeepGEMM's "
                           "own grid stays", str(e)[:300])
    return out


def _graph_pair_ms(fa, fb, calls: int = 10, reps: int = 3) -> tuple:
    """Device ms per call of ``fa`` and of ``fb``, each captured ``calls`` times in one CUDA
    graph on a side stream and replayed ``reps`` times in turns (the fastest replay counts).
    A single event-timed `mega_mhc` call at decode sizes is ~11 us, close to its launch
    overhead, and an eager comparison of two grids picked the smaller grid on 3 of 13 B200
    starts; graph replays tell them apart (microbenchmark, row M4)."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    graphs = []
    with torch.cuda.stream(s):
        fa()
        fb()                                     # eager on `s`: primes its mega_mhc barriers
    for f in (fa, fb):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            for _ in range(calls):
                f()
        graphs.append(g)
    torch.cuda.current_stream().wait_stream(s)
    best = [float("inf"), float("inf")]
    for _ in range(max(1, reps)):
        for i, g in enumerate(graphs):
            best[i] = min(best[i], _sample_ms(g.replay) / calls)
    return best[0], best[1]


def dg_sms_range(out: dict, same: bool, margin: float | None = None) -> int:
    """Up to how many rows the smaller `mega_mhc` grid serves, from ``{rows: (full_ms,
    small_ms)}``: every measured size (at most `DG_SMS_MAX_ROWS`) when the bits are the same
    and the smaller grid's total over the sizes is ``margin`` (`DG_SMS_MARGIN`) faster, else 0.
    A total, not every size: the per-call gain is 1.5-6 %, and a per-size rule stopped at a
    noisy size (a census start used 96 SMs at 1 row and 148 at 4, 1x B200)."""
    margin = DG_SMS_MARGIN if margin is None else margin
    if not same or not out:
        return 0
    full = sum(t[0] for t in out.values())
    small = sum(t[1] for t in out.values())
    return max(out) if small <= (1.0 - margin) * full else 0


def calibrate_dg_sms(hc_fn, hc_scale, hc_base, hc_mult: int, sinkhorn_iters: int,
                     norm_eps: float, hc_eps: float, norm_weight,
                     rows=(1, 2, 4, 8, 16, 32)) -> dict:
    """Time `mega_mhc` on DeepGEMM's grid and on two thirds of it (rounded down to 16, at
    least `DG_SMS_MIN`) at each of ``rows`` up to `DG_SMS_MAX_ROWS`; keep the smaller grid
    (`_DG_SMS`) up to the largest size where it is `DG_SMS_MARGIN` faster at every size and
    returns the same bits as the full grid. Returns ``{rows: (full_ms, small_ms)}``, ``{}``
    when no smaller grid is tried."""
    D = hc_fn.shape[1] // hc_mult
    _DG_SMS.pop(D, None)
    mod = dg_mhc_module()
    if mod is None or not hasattr(mod, "set_num_sms"):
        return {}
    full = int(mod.get_num_sms())
    small = (full * 2 // 3) // 16 * 16
    if small < DG_SMS_MIN or small >= full:
        return {}
    dev = hc_fn.device
    same = True

    def cell(B):
        nonlocal same
        g = torch.Generator(device=dev).manual_seed(B + 17)
        stream = torch.randn(B, hc_mult, D, device=dev, dtype=torch.bfloat16, generator=g)
        x = torch.randn(B, D, device=dev, dtype=torch.bfloat16, generator=g)
        post = torch.rand(B, hc_mult, device=dev, dtype=torch.float32, generator=g)
        comb = torch.rand(B, hc_mult, hc_mult, device=dev, dtype=torch.float32, generator=g)

        def run(n):
            with dg_num_sms(n):
                return _hc_step_dg(x, stream, post, comb, hc_fn, hc_scale, hc_base,
                                   sinkhorn_iters, norm_eps, hc_eps, norm_weight, sms=None)
        a, b = run(full), run(small)
        same = same and all(torch.equal(u, v) for u, v in zip(a[:4], b[:4]))
        return _graph_pair_ms(lambda: run(full), lambda: run(small))

    out = {B: cell(B) for B in rows if B <= DG_SMS_MAX_ROWS}
    upto = dg_sms_range(out, same)
    if upto:
        _DG_SMS[D] = (small, upto)
    logger.info("V4 mHC: mega_mhc on %d of %d SMs up to %d rows (same bits: %s; ms per call full/small "
                "by rows: %s)", small, full, upto if same else 0, same,
                ", ".join(f"{B}:{t[0] * 1e3:.2f}/{t[1] * 1e3:.2f}us" for B, t in sorted(out.items())))
    return out


def nsplit_for(D: int) -> int:
    """How many splits of the hidden dim the post+pre kernels run: `NSPLIT` (8) when
    ``D`` is a power of two (V4: 512 columns each at 4,096), else the count that
    makes each split the largest power of two dividing ``D``, at most 512 (V4.1:
    5,120 -> 10 x 512). A split must be at least 16 columns."""
    if D <= 0:
        raise ValueError(f"D={D}")
    if D & (D - 1) == 0:
        return NSPLIT
    bd = min(D & -D, 512)                  # the largest power of two dividing D
    if bd < 16:
        raise ValueError(f"D={D}: the largest power of two dividing it is {bd}; the mHC "
                         "kernels need splits of at least 16 columns")
    return D // bd


def split_width(D: int, nsplit: int) -> int:
    """Columns per split, checked: ``D`` divisible by ``nsplit`` into a power of two."""
    if D % nsplit:
        raise ValueError(f"D={D} is not divisible by nsplit={nsplit}")
    bd = D // nsplit
    if bd & (bd - 1):
        raise ValueError(f"D / nsplit = {D} / {nsplit} = {bd} must be a power of two")
    return bd


def row_block(D: int) -> int:
    """Columns per step of the ROW reduce kernel: the whole row when ``D`` is a power
    of two up to 4,096 (one step: V4's arithmetic as before), else the largest
    power of two dividing ``D`` capped at 1,024 (V4.1: 5 steps of 1,024)."""
    if D & (D - 1) == 0 and D <= 4096:
        return D
    return min(D & -D, 1024)


def use_tiled(B: int, D: int, nsplit: int | None = None) -> bool:
    """Whether `hc_step` takes the tiled pair for ``B`` rows of hidden size ``D``.
    A split narrower than 16 columns cannot feed `tl.dot`, so it keeps the row kernels."""
    if nsplit is None:
        nsplit = nsplit_for(D)
    return B >= _TILED_FROM.get(D, TILED_MIN_ROWS) and D // nsplit >= 16 and mhc_tiled_on()


# HOW A LOAD-TIME CHOICE IS TIMED. A call here is 40-80 us of device time, measured between two
# CUDA events, so the host's time to launch it is inside the number. Anything else that is busy
# on the node while a server loads (other servers reading their weights) only ever ADDS time to a
# sample, in bursts longer than one size's samples. Three rules follow:
#   - a time is the FASTEST of its samples, not the median (`_time_ms`);
#   - two routes compared against each other are sampled in turns, a, b, a, b, so a burst
#     slows both (`_time_pair_ms`);
#   - a size that loses is measured once more before it ends a range (`_range_upto`,
#     `_range_from`): one slow sample must not turn a route off for every size.
# Measured 2026-11-17 on 4x B200, one server per GPU, 18 identical starts with the median of
# five back-to-back samples per route: `calibrate_dg` chose 1,024 rows 13 times, 2,048 twice,
# 256, 128 and "no rows" once each. The start with no rows replayed every decode graph of 16+
# rows 0.9-1.0 ms slower (16 rows: 8.71 against 7.77 ms; mega_mhc 0.043 ms against 0.062 ms per
# step, 43 layers) and served 16 clients at 683 against 737 out tok/s.
TIME_REPS = 9


#: Calls in one timed sample (`_sample_ms`): enough back-to-back work that the pre-roll, not the
#: host, sets when it starts.
SAMPLE_CALLS = 8


def _sample_ms(fn) -> float:
    """Device ms of one ``fn()``: ``SAMPLE_CALLS`` calls back to back behind a pre-roll that
    holds the stream until the host has enqueued them all (`tnd.gpu_timing.gpu_ms`), so host
    launch gaps do not enter it. Until 2026-11-23 one call between two events: on a 4x B300
    start under a throttled CPU quota that read the mHC step 5-7x slow and turned `mega_mhc` off
    ."""
    from tnd.gpu_timing import gpu_ms
    return gpu_ms(fn, SAMPLE_CALLS, warm=False).ms


def _time_ms(fn, reps: int = TIME_REPS) -> float:
    """Device ms of one ``fn()``: the fastest of ``reps`` timed calls after one untimed call
    (CUDA events)."""
    fn()
    return min(_sample_ms(fn) for _ in range(max(1, reps)))


def _time_pair_ms(fa, fb, reps: int = TIME_REPS) -> tuple:
    """Device ms of ``fa()`` and of ``fb()``: the fastest of ``reps`` timed calls each, taken
    in turns (a, b, a, b, ...) after one untimed call of each."""
    fa()
    fb()
    a = b = float("inf")
    for _ in range(max(1, reps)):
        a = min(a, _sample_ms(fa))
        b = min(b, _sample_ms(fb))
    return a, b


def _wins(pair, margin: float) -> bool:
    """Whether the second route of ``(first_ms, second_ms)`` is ``margin`` faster."""
    return pair[1] <= (1.0 - margin) * pair[0]


def _second_look(out: dict, B: int, again) -> None:
    """Measure size ``B`` again (``again(B) -> (first_ms, second_ms)``) and keep each route's
    faster time in ``out``."""
    t = again(B)
    out[B] = (min(out[B][0], t[0]), min(out[B][1], t[1]))


def _wins_by_size(out: dict, margin: float, again=None) -> dict:
    """``{rows: True when the second route of out[rows] wins by margin}`` for every measured
    size; a size that loses is measured once more (``again``) before its choice is kept, as in
    `_range_upto`. Each size keeps its own choice: one close size never decides another's."""
    wins = {}
    for B in sorted(out):
        if not _wins(out[B], margin) and again is not None:
            _second_look(out, B, again)
        wins[B] = _wins(out[B], margin)
    return wins


def _range_upto(out: dict, margin: float, again=None) -> int:
    """The largest measured size up to which the second route of ``out`` (``{rows:
    (first_ms, second_ms)}``) wins by ``margin`` at every size; 0 when it does not at the
    smallest. A size that loses is measured once more (``again``) before it ends the range."""
    upto = 0
    for B in sorted(out):
        if not _wins(out[B], margin) and again is not None:
            _second_look(out, B, again)
        if not _wins(out[B], margin):
            break
        upto = B
    return upto


def _range_from(out: dict, margin: float, again=None) -> int:
    """The smallest measured size from which the second route of ``out`` wins by ``margin``
    at every larger size; ``1 << 62`` (never) when it does not at the largest. A size that
    loses is measured once more (``again``) before it ends the range."""
    frm = 1 << 62
    for B in sorted(out, reverse=True):
        if not _wins(out[B], margin) and again is not None:
            _second_look(out, B, again)
        if not _wins(out[B], margin):
            break
        frm = B
    return frm


def calibrate_tiled(hc_fn, hc_scale, hc_base, hc_mult: int, sinkhorn_iters: int,
                    norm_eps: float, hc_eps: float, norm_weight,
                    rows=CALIBRATE_ROWS) -> dict:
    """Time one `hc_step` (post + pre + norm) with the row kernels and with the tiled
    pair at each of ``rows``, on one layer's real parameters, and set the switch for
    this hidden size (`_TILED_FROM`): the smallest measured size from which the tiled
    pair is faster at every larger size measured; never when it does not win at the
    largest. Returns ``{rows: (row_ms, tiled_ms)}``. Kept in the startup cache."""
    from tnd import startup_cache as sc
    D = hc_fn.shape[1] // hc_mult
    args = (hc_fn, hc_scale, hc_base, hc_mult, sinkhorn_iters, norm_eps, hc_eps, norm_weight)

    def decode(js):
        _TILED_FROM[D] = int(js["from"])
        return _table_in(js["out"])
    return sc.measured(
        "v4_mhc_tiled", _cache_inputs(*args, rows=[int(b) for b in rows]),
        lambda: _measure_tiled(*args, rows=rows), code=_cache_code(),
        encode=lambda out: {"out": _table_out(out), "from": _TILED_FROM.get(D)},
        decode=decode, device=hc_fn.device, describe=f"D={D}")


def _measure_tiled(hc_fn, hc_scale, hc_base, hc_mult: int, sinkhorn_iters: int,
                   norm_eps: float, hc_eps: float, norm_weight,
                   rows=CALIBRATE_ROWS) -> dict:
    """`calibrate_tiled`'s measurement."""
    D = hc_fn.shape[1] // hc_mult
    dev = hc_fn.device
    out = {}
    for B in rows:
        g = torch.Generator(device=dev).manual_seed(B)
        stream = torch.randn(B, hc_mult, D, device=dev, dtype=torch.bfloat16, generator=g)
        x = torch.randn(B, D, device=dev, dtype=torch.bfloat16, generator=g)
        post = torch.rand(B, hc_mult, device=dev, dtype=torch.float32, generator=g)
        comb = torch.rand(B, hc_mult, hc_mult, device=dev, dtype=torch.float32, generator=g)
        out[B] = tuple(_time_ms(
            lambda t=t: hc_step(x, stream, post, comb, hc_fn, hc_scale, hc_base, hc_mult,
                                sinkhorn_iters, norm_eps, hc_eps, norm_weight, tiled=t),
            reps=5) for t in (False, True))
    frm = 1 << 62
    for B in sorted(out, reverse=True):
        if out[B][1] >= out[B][0]:
            break
        frm = B
    _TILED_FROM[D] = frm
    return out


# The mix dot's modes (see the module docstring), as the kernel's DOT constexpr.
DOT_MODES = {"ieee": 0, "bf16": 1, "bf16-split": 2, "tf32-split": 3, "tf32": 4}
BF16_DOTS = ("bf16", "bf16-split")
BLOCK_M_CHOICES = (16, 32, 64, 128)     # tl.dot needs >= 16 rows
WARPS_CHOICES = (1, 2, 4, 8, 16)
TILED_WARPS = 4
BLOCK_K_CHOICES = (64, 128, 256)        # the tiled post+pre dot's K width (capped at the split width)
BLOCK_R_CHOICES = (8, 16, 32)           # rows per program, tiled reduce+norm
BLOCK_DR_CHOICES = (256, 512, 1024)     # columns per step, tiled reduce+norm (capped at D)


def mhc_dot() -> str:
    """`TND_V4_MHC_DOT`: how the tiled pre sums its mix logits; ``bf16`` when unset.
    bf16 is the dot every GPU-validated V4 number was measured with (2026-10-13/14,
    1xB300: contract +33-34 %, greedy 8/8, GSM8K-1319 96.59 %); #870's fp32 TF32-off
    dot (``ieee``) is ~105 of 530 ms per 8,192-row chunk (#872) and is opt-in.
    Any name outside `DOT_MODES` raises, so a typo cannot silently pick a mode."""
    name = os.environ.get("TND_V4_MHC_DOT", "").strip() or "bf16"
    if name not in DOT_MODES:
        raise ValueError(f"TND_V4_MHC_DOT={name!r}; expected one of {sorted(DOT_MODES)}")
    return name


def resolve_dot(name: str, fn_dtype) -> int:
    """The kernel's DOT code for mode ``name`` with an `hc_fn` of ``fn_dtype``. A
    bf16 mode needs a bf16 `hc_fn` (its operand would round fp32 weights); with
    any other dtype it takes ``tf32-split``."""
    if name not in DOT_MODES:
        raise ValueError(f"mHC dot {name!r}; expected one of {sorted(DOT_MODES)}")
    if name in BF16_DOTS and fn_dtype != torch.bfloat16:
        name = "tf32-split"
    return DOT_MODES[name]


def _choice(name: str, raw, choices, default: int) -> int:
    if raw is None or (isinstance(raw, str) and raw.strip() == ""):
        return default
    try:
        v = int(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{name}={raw!r}; expected one of {choices}") from None
    if v not in choices:
        raise ValueError(f"{name}={raw!r}; expected one of {choices}")
    return v


# THE MEASURED TILE (F2 of): per (hidden size D
# form), the `(BLOCK_M, num_warps)` that timed fastest at the largest
# calibration row counts (`calibrate_tile`, run at model load after
# `calibrate_tiled`). The env flags and the explicit arguments override it;
# without a measurement the fixed 32 rows x 4 warps stand.
#
# The FORM is which halves the call runs: "post_pre" (42 of a 43-layer step's
# calls), "pre_only" (the step's first layer, `x=None`), "post_only" (the last
# half-layer, `hc_fn=None`). The grids differ because the kernel's PRE-only
# form faults with `misaligned address` at BLOCK_M = 64 and every form runs
# out of shared memory at 128 (2026-10-27, B200, `gpu_check_mhc_tile.py`, every
# row count, both warp counts), while POST+PRE at 64 x 8 timed 0.175 / 0.369 ms
# at 2,048 / 8,192 rows against the fixed tile's 0.282 / 0.766. A tile is only
# offered to a form it has been shown to run.
_TILE_CHOICE: dict[tuple[int, str], tuple[int, int, int]] = {}   # (D, form) -> (BLOCK_M, warps, BLOCK_K)
_REDUCE_CHOICE: dict[int, tuple[int, int]] = {}                  # D -> (BLOCK_R, BLOCK_DR)
TILE_CALIBRATE_ROWS = (2048, 8192)
TILE_GRIDS = {
    "post_pre": ((32, 4), (32, 8), (64, 4), (64, 8)),
    "pre_only": ((16, 4), (16, 8), (32, 4), (32, 8)),
    "post_only": ((16, 4), (16, 8), (32, 4), (32, 8)),
}
TILE_FORMS = tuple(TILE_GRIDS)


def calibrate_tile(hc_fn, hc_scale, hc_base, hc_mult: int, sinkhorn_iters: int,
                   norm_eps: float, hc_eps: float, norm_weight,
                   rows=TILE_CALIBRATE_ROWS, forms=TILE_FORMS, block_ks=(BLOCK_K,),
                   reduce_tiles=None, margin: float | None = None) -> dict:
    """Time the tiled `hc_step` in each ``form`` at every tile of that form's
    `TILE_GRIDS` entry x every `BLOCK_K` of ``block_ks`` (capped at the split width)
    at each of ``rows``, and pin the triple with the least summed time in
    `_TILE_CHOICE[(D, form)]` when it beats the fixed tile by `TILE_MARGIN`
    (`_pick_tile`; else the fixed tile stays). ``block_ks`` defaults to the fixed 64: on a B200 at
    D = 5,120 (2026-11-01 sweep) K 128 / 256 were no faster for post+pre and
    pre-only and only 7 us faster for post-only, and a wider K sums more of the
    mix dot inside the MMA (0.56 % of x_normed off by > 1 ulp against the row
    kernels at K 256, 0.2 % at 64); pass `BLOCK_K_CHOICES` to sweep it. Then, with the "post_pre" choice, time every reduce
    tile ``(BLOCK_R, BLOCK_DR)`` of ``reduce_tiles`` (default: `BLOCK_R_CHOICES` x
    `BLOCK_DR_CHOICES`) and pin the fastest in `_REDUCE_CHOICE[D]` (the same margin). Returns
    ``{form: {(bm, w, bk): [ms per row count]}, "reduce": {(br, bdr): [...]}}``.
    ``reduce_tiles=()`` skips the reduce sweep; ``margin`` (default `TILE_MARGIN`)
    is how much faster a measured tile must be to replace the fixed one, ``0.0``
    for develop's plain argmin (V4-Flash without `TND_V4_MHC_TILE_SWEEP`). A
    tile that fails to compile is skipped; a tile that faults the device cannot
    be caught, which is why the grids hold only tiles shown to run their form.
    Kept in the startup cache: a hit pins the same tiles from the entry."""
    from tnd import startup_cache as sc
    D = hc_fn.shape[1] // hc_mult
    args = (hc_fn, hc_scale, hc_base, hc_mult, sinkhorn_iters, norm_eps, hc_eps, norm_weight)
    kw = dict(rows=rows, forms=forms, block_ks=block_ks, reduce_tiles=reduce_tiles, margin=margin)

    def encode(out):
        return {"out": {f: [[list(k), [float(x) for x in v]] for k, v in res.items()]
                        for f, res in out.items()},
                "tile": {f: list(_TILE_CHOICE[(D, f)]) for f in forms if (D, f) in _TILE_CHOICE},
                "reduce": list(_REDUCE_CHOICE[D]) if D in _REDUCE_CHOICE else None}

    def decode(js):
        for f in forms:
            _TILE_CHOICE.pop((D, f), None)
        for f, k in js["tile"].items():
            _TILE_CHOICE[(D, f)] = tuple(int(v) for v in k)
        _REDUCE_CHOICE.pop(D, None)
        if js.get("reduce"):
            _REDUCE_CHOICE[D] = tuple(int(v) for v in js["reduce"])
        return {f: {tuple(int(v) for v in k): [float(x) for x in ms] for k, ms in res}
                for f, res in js["out"].items()}
    return sc.measured(
        "v4_mhc_tile", _cache_inputs(*args, rows=[int(b) for b in rows], forms=list(forms),
                                     block_ks=[int(k) for k in block_ks],
                                     reduce_tiles=None if reduce_tiles is None else
                                     [list(t) for t in reduce_tiles], margin=margin,
                                     grids={f: TILE_GRIDS[f] for f in forms}),
        lambda: _measure_tile(*args, **kw), code=_cache_code(), encode=encode, decode=decode,
        device=hc_fn.device, describe=f"D={D}")


def _measure_tile(hc_fn, hc_scale, hc_base, hc_mult: int, sinkhorn_iters: int,
                  norm_eps: float, hc_eps: float, norm_weight,
                  rows=TILE_CALIBRATE_ROWS, forms=TILE_FORMS, block_ks=(BLOCK_K,),
                  reduce_tiles=None, margin: float | None = None) -> dict:
    """`calibrate_tile`'s measurement."""
    D = hc_fn.shape[1] // hc_mult
    dev = hc_fn.device
    bd = D // nsplit_for(D)
    out: dict = {}
    data = {}
    for B in rows:
        g = torch.Generator(device=dev).manual_seed(B)
        data[B] = (torch.randn(B, D, device=dev, dtype=torch.bfloat16, generator=g),
                   torch.randn(B, hc_mult, D, device=dev, dtype=torch.bfloat16, generator=g),
                   torch.rand(B, hc_mult, device=dev, dtype=torch.float32, generator=g),
                   torch.rand(B, hc_mult, hc_mult, device=dev, dtype=torch.float32, generator=g))

    def timed(form, bm, w, bk, br, bdr):
        ms = []
        for B in rows:
            x, stream, post, comb = data[B]
            xx = None if form == "pre_only" else x
            fn = None if form == "post_only" else hc_fn
            ms.append(_time_ms(
                lambda: hc_step(xx, stream, post, comb, fn, hc_scale, hc_base, hc_mult,
                                sinkhorn_iters, norm_eps, hc_eps, norm_weight,
                                tiled=True, block_m=bm, num_warps=w, block_k=bk,
                                block_r=br, block_dr=bdr), reps=5))
        return ms

    bks = sorted({min(int(k), bd) for k in block_ks})
    for form in forms:
        res: dict = {}
        for bm, w in TILE_GRIDS[form]:
            for bk in bks:
                try:
                    res[(bm, w, bk)] = timed(form, bm, w, bk, None, None)
                except Exception:  # noqa: BLE001 -- a tile the compiler refuses is not a choice
                    continue
        if res:
            _TILE_CHOICE[(D, form)] = _pick_tile(res, (BLOCK_M, TILED_WARPS, min(BLOCK_K, bd)), margin)
        out[form] = res
    if "post_pre" in forms and (D, "post_pre") in _TILE_CHOICE:
        bm, w, bk = _TILE_CHOICE[(D, "post_pre")]
        tiles = reduce_tiles if reduce_tiles is not None else \
            [(br, bdr) for br in BLOCK_R_CHOICES for bdr in BLOCK_DR_CHOICES if bdr <= D and D % bdr == 0]
        res = {}
        for br, bdr in tiles:
            try:
                res[(br, bdr)] = timed("post_pre", bm, w, bk, br, bdr)
            except Exception:  # noqa: BLE001
                continue
        if res:
            _REDUCE_CHOICE[D] = _pick_tile(res, (BLOCK_R, min(BLOCK_DR, D)), margin)
        out["reduce"] = res
    return out


# A measured tile replaces the fixed one only when its summed time is this much
# lower. Two tiles within a few percent of each other are a coin toss between
# runs (B200, D = 5,120, 2026-11-02: the reduce came out (16, 1024) in one server
# and (8, 512) in the next, 0.216 vs 0.208 ms), and a different tile is a
# different fp32 summation order, so the served text changed between the two
# runs of one build on one box. The post+pre tile's win (64x8 against 32x4:
# 0.23 against 0.38 ms) is far past the margin and is kept.
TILE_MARGIN = 0.10


def _pick_tile(res: dict, default: tuple, margin: float | None = None) -> tuple:
    """The key of ``res`` (tile -> [ms per row count]) with the least summed time,
    unless ``default`` is in ``res`` and the best is not at least ``margin``
    (default `TILE_MARGIN`) faster than it: then ``default``. Deterministic where
    the measurement is not; ``margin=0.0`` is the plain argmin."""
    if margin is None:
        margin = TILE_MARGIN
    best = min(res, key=lambda k: sum(res[k]))
    if default in res and sum(res[best]) > (1.0 - margin) * sum(res[default]):
        return default
    return best


def tiled_launch(block_m: int | None = None, num_warps: int | None = None,
                 D: int | None = None, form: str = "post_pre",
                 block_k: int | None = None) -> tuple[int, int, int]:
    """``(BLOCK_M, num_warps, BLOCK_K)`` of the tiled post+pre kernel: the arguments
    when given, else `TND_V4_MHC_BLOCK_M` / `TND_V4_MHC_WARPS` / `TND_V4_MHC_BLOCK_K`,
    else the measured choice for hidden size ``D`` in this ``form``
    (`calibrate_tile`), else 32 rows, 4 warps and K 64. The caller caps ``BLOCK_K``
    at the split width."""
    measured = _TILE_CHOICE.get((D, form)) if D is not None else None
    bm_default = measured[0] if measured else BLOCK_M
    w_default = measured[1] if measured else TILED_WARPS
    bk_default = measured[2] if measured and len(measured) > 2 else BLOCK_K
    bm = _choice("block_m", block_m, BLOCK_M_CHOICES, BLOCK_M) if block_m is not None else \
        _choice("TND_V4_MHC_BLOCK_M", os.environ.get("TND_V4_MHC_BLOCK_M"), BLOCK_M_CHOICES, bm_default)
    w = _choice("num_warps", num_warps, WARPS_CHOICES, TILED_WARPS) if num_warps is not None else \
        _choice("TND_V4_MHC_WARPS", os.environ.get("TND_V4_MHC_WARPS"), WARPS_CHOICES, w_default)
    bk = _choice("block_k", block_k, BLOCK_K_CHOICES, BLOCK_K) if block_k is not None else \
        _choice("TND_V4_MHC_BLOCK_K", os.environ.get("TND_V4_MHC_BLOCK_K"), BLOCK_K_CHOICES, bk_default)
    return bm, w, bk


def reduce_launch(D: int | None = None, block_r: int | None = None,
                  block_dr: int | None = None) -> tuple[int, int]:
    """``(BLOCK_R, BLOCK_DR)`` of the tiled reduce+norm kernel: the arguments when
    given, else `TND_V4_MHC_BLOCK_R` / `TND_V4_MHC_BLOCK_DR`, else the measured
    choice for ``D`` (`calibrate_tile`), else 8 rows and 256 columns. The caller
    caps ``BLOCK_DR`` at ``D``."""
    measured = _REDUCE_CHOICE.get(D) if D is not None else None
    br_default = measured[0] if measured else BLOCK_R
    bdr_default = measured[1] if measured else BLOCK_DR
    br = _choice("block_r", block_r, BLOCK_R_CHOICES, BLOCK_R) if block_r is not None else \
        _choice("TND_V4_MHC_BLOCK_R", os.environ.get("TND_V4_MHC_BLOCK_R"), BLOCK_R_CHOICES, br_default)
    bdr = _choice("block_dr", block_dr, BLOCK_DR_CHOICES, BLOCK_DR) if block_dr is not None else \
        _choice("TND_V4_MHC_BLOCK_DR", os.environ.get("TND_V4_MHC_BLOCK_DR"), BLOCK_DR_CHOICES, bdr_default)
    return br, bdr


# ``n_rows`` (the step's rows) is not specialised in the four mHC kernels: the row kernels
# compare it with the program's row, the tiled ones mask rows with it (dim 0), and every load or
# store is vectorised along the hidden dim (dim 1), so its class widens no access. Specialised,
# a served step whose row count fell in another class than the load's (16-divisible decode
# buckets) compiled anew: arm H, 4x B300 EP4 (the integrated tree with 463f56a02), the
# pre-only row pair once on 2 ranks; the same keys in the tnd_rep4 / tnd_ep4_padrow runs.
# The forms (post, pre, both) and the tile stay compile-time: `tnd.kernels.v4_variant_warm`
# launches each form of each pair.

if HAVE_TRITON:

    @triton.jit(do_not_specialize=["n_rows"])
    def _hc_post_pre_kernel(
        x_ptr, res_ptr, post_ptr, comb_ptr, fn_ptr,
        stream_ptr, pmix_ptr, psq_ptr,
        n_rows,
        D: tl.constexpr, HC: tl.constexpr, MIX: tl.constexpr,
        BLOCK_D: tl.constexpr, POST: tl.constexpr, PRE: tl.constexpr,
        MIX_P2: tl.constexpr,
    ):
        b = tl.program_id(0)
        s = tl.program_id(1)
        if b >= n_rows:
            return
        d = s * BLOCK_D + tl.arange(0, BLOCK_D)
        mrow = tl.arange(0, MIX_P2)                 # MIX = 24 is not a power of two
        mmask = mrow < MIX
        HD: tl.constexpr = HC * D
        res_base = res_ptr + b * HD
        # the hc copies of this slice, as fp32
        r0 = tl.load(res_base + 0 * D + d).to(tl.float32)
        r1 = tl.load(res_base + 1 * D + d).to(tl.float32)
        r2 = tl.load(res_base + 2 * D + d).to(tl.float32)
        r3 = tl.load(res_base + 3 * D + d).to(tl.float32)
        if POST:
            x = tl.load(x_ptr + b * D + d).to(tl.float32)
            # new_k = post[k] * x + sum_j comb[j, k] * res_j      (column contraction)
            cb = comb_ptr + b * HC * HC
            for k in tl.static_range(HC):
                pk = tl.load(post_ptr + b * HC + k)
                nk = (pk * x
                      + tl.load(cb + 0 * HC + k) * r0 + tl.load(cb + 1 * HC + k) * r1
                      + tl.load(cb + 2 * HC + k) * r2 + tl.load(cb + 3 * HC + k) * r3)
                nk = nk.to(tl.bfloat16)
                tl.store(stream_ptr + b * HD + k * D + d, nk)
                if k == 0:
                    n0 = nk.to(tl.float32)
                elif k == 1:
                    n1 = nk.to(tl.float32)
                elif k == 2:
                    n2 = nk.to(tl.float32)
                else:
                    n3 = nk.to(tl.float32)
            r0 = n0; r1 = n1; r2 = n2; r3 = n3
        if PRE:
            sq = tl.sum(r0 * r0, axis=0) + tl.sum(r1 * r1, axis=0) + tl.sum(r2 * r2, axis=0) + tl.sum(r3 * r3, axis=0)
            f0 = tl.load(fn_ptr + mrow[:, None] * HD + 0 * D + d[None, :], mask=mmask[:, None], other=0.0).to(tl.float32)
            mix = tl.sum(f0 * r0[None, :], axis=1)
            f1 = tl.load(fn_ptr + mrow[:, None] * HD + 1 * D + d[None, :], mask=mmask[:, None], other=0.0).to(tl.float32)
            mix += tl.sum(f1 * r1[None, :], axis=1)
            f2 = tl.load(fn_ptr + mrow[:, None] * HD + 2 * D + d[None, :], mask=mmask[:, None], other=0.0).to(tl.float32)
            mix += tl.sum(f2 * r2[None, :], axis=1)
            f3 = tl.load(fn_ptr + mrow[:, None] * HD + 3 * D + d[None, :], mask=mmask[:, None], other=0.0).to(tl.float32)
            mix += tl.sum(f3 * r3[None, :], axis=1)
            nsplit = tl.num_programs(1)
            tl.store(pmix_ptr + (b * nsplit + s) * MIX + mrow, mix, mask=mmask)
            tl.store(psq_ptr + b * nsplit + s, sq)

    @triton.jit(do_not_specialize=["n_rows"])
    def _hc_reduce_norm_kernel(
        stream_ptr, pmix_ptr, psq_ptr, scale_ptr, base_ptr, nw_ptr, pre_in_ptr,
        out_ptr, post_ptr, comb_ptr, pre_out_ptr,
        n_rows, nsplit,
        D: tl.constexpr, HC: tl.constexpr, MIX: tl.constexpr, NSPLIT_P2: tl.constexpr,
        ITERS: tl.constexpr, NORM_EPS: tl.constexpr, HC_EPS: tl.constexpr,
        MIX_P2: tl.constexpr, BLOCK_DR: tl.constexpr, PRE_IN: tl.constexpr,
    ):
        b = tl.program_id(0)
        if b >= n_rows:
            return
        HD: tl.constexpr = HC * D
        # --- gather the partials
        sp = tl.arange(0, NSPLIT_P2)
        smask = sp < nsplit
        sq = tl.sum(tl.load(psq_ptr + b * nsplit + sp, mask=smask, other=0.0), axis=0)
        mrow = tl.arange(0, MIX_P2)
        mmask = mrow < MIX
        mixes = tl.sum(tl.load(pmix_ptr + (b * nsplit + sp)[:, None] * MIX + mrow[None, :],
                               mask=smask[:, None] & mmask[None, :], other=0.0), axis=0)
        rs = tl.rsqrt(sq / HD + NORM_EPS)
        mixes = mixes * rs
        # --- split + Sinkhorn (transcribed from v4_sinkhorn._hc_split_sinkhorn_kernel)
        h = tl.arange(0, HC)
        s0 = tl.load(scale_ptr + 0).to(tl.float32)
        s1 = tl.load(scale_ptr + 1).to(tl.float32)
        s2 = tl.load(scale_ptr + 2).to(tl.float32)
        m_pre = tl.sum(tl.where(mrow[None, :] == h[:, None], mixes[None, :], 0.0), axis=1)
        m_post = tl.sum(tl.where(mrow[None, :] == (HC + h)[:, None], mixes[None, :], 0.0), axis=1)
        pre = tl.sigmoid(m_pre * s0 + tl.load(base_ptr + h).to(tl.float32)) + HC_EPS
        post = 2.0 * tl.sigmoid(m_post * s1 + tl.load(base_ptr + HC + h).to(tl.float32))
        off = 2 * HC + h[:, None] * HC + h[None, :]
        m_comb = tl.sum(tl.where(mrow[None, None, :] == off[:, :, None], mixes[None, None, :], 0.0), axis=2)
        c = m_comb * s2 + tl.load(base_ptr + off).to(tl.float32)
        c = c - tl.max(c, axis=1)[:, None]
        c = tl.exp(c)
        c = c / tl.sum(c, axis=1)[:, None]
        c = c + HC_EPS
        c = c / (tl.sum(c, axis=0)[None, :] + HC_EPS)
        for _ in tl.static_range(ITERS - 1):
            c = c / (tl.sum(c, axis=1)[:, None] + HC_EPS)
            c = c / (tl.sum(c, axis=0)[None, :] + HC_EPS)
        tl.store(post_ptr + b * HC + h, post)
        tl.store(comb_ptr + b * HC * HC + off - 2 * HC, c)
        tl.store(pre_out_ptr + b * HC + h, pre)
        if PRE_IN:
            # V4.1's order: the collapse uses the previous sublayer's `pre`
            pre = tl.load(pre_in_ptr + b * HC + h).to(tl.float32)
        # --- reduce the copies with `pre`, then the weighted RMSNorm, BLOCK_DR
        # columns a step (one step of the whole row for V4's 4,096)
        sb = stream_ptr + b * HD
        ob = out_ptr + b * D
        p0 = tl.sum(tl.where(h == 0, pre, 0.0), axis=0)
        p1 = tl.sum(tl.where(h == 1, pre, 0.0), axis=0)
        p2 = tl.sum(tl.where(h == 2, pre, 0.0), axis=0)
        p3 = tl.sum(tl.where(h == 3, pre, 0.0), axis=0)
        ss = tl.zeros([1], dtype=tl.float32)
        for d0 in tl.static_range(0, D, BLOCK_DR):
            d = d0 + tl.arange(0, BLOCK_DR)
            y = (p0 * tl.load(sb + 0 * D + d).to(tl.float32)
                 + p1 * tl.load(sb + 1 * D + d).to(tl.float32)
                 + p2 * tl.load(sb + 2 * D + d).to(tl.float32)
                 + p3 * tl.load(sb + 3 * D + d).to(tl.float32))
            yb = y.to(tl.bfloat16)                           # hc_pre returns bf16
            yf = yb.to(tl.float32)
            ss += tl.sum(yf * yf, axis=0)
            tl.store(ob + d, yb)                             # pass 1: the bf16 row
        r = tl.rsqrt(ss / D + NORM_EPS)
        # pass 2 reads what pass 1 stored, possibly from another thread of this
        # program: the barrier makes those global stores visible to the whole block
        tl.debug_barrier()
        for d0 in tl.static_range(0, D, BLOCK_DR):
            d = d0 + tl.arange(0, BLOCK_DR)
            yf = tl.load(ob + d).to(tl.float32)
            out = (yf * r * tl.load(nw_ptr + d).to(tl.float32)).to(tl.bfloat16)
            tl.store(ob + d, out)

    @triton.jit(do_not_specialize=["one", "n_rows"])
    def _hc_post_pre_tiled_kernel(
        x_ptr, res_ptr, post_ptr, comb_ptr, fn_ptr,
        stream_ptr, pmix_ptr, psq_ptr,
        n_rows, one,
        D: tl.constexpr, HC: tl.constexpr, MIX: tl.constexpr,
        BLOCK_D: tl.constexpr, POST: tl.constexpr, PRE: tl.constexpr,
        MIX_P2: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
        DOT: tl.constexpr,
    ):
        rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        s = tl.program_id(1)
        rmask = rows < n_rows                       # rows past the end load zeros, store nothing
        rows = rows.to(tl.int64)
        rm2 = rmask[:, None]
        HD: tl.constexpr = HC * D
        mcol = tl.arange(0, MIX_P2)                 # MIX = 24 is not a power of two
        mmask = mcol < MIX
        res_rows = res_ptr + rows[:, None] * HD
        sq = tl.zeros([BLOCK_M], dtype=tl.float32)
        mix = tl.zeros([BLOCK_M, MIX_P2], dtype=tl.float32)
        for k0 in range(0, BLOCK_D, BLOCK_K):
            d = s * BLOCK_D + k0 + tl.arange(0, BLOCK_K)
            if POST:
                # the hc copies of this [BLOCK_M, BLOCK_K] tile, as fp32
                r0 = tl.load(res_rows + 0 * D + d[None, :], mask=rm2, other=0.0).to(tl.float32)
                r1 = tl.load(res_rows + 1 * D + d[None, :], mask=rm2, other=0.0).to(tl.float32)
                r2 = tl.load(res_rows + 2 * D + d[None, :], mask=rm2, other=0.0).to(tl.float32)
                r3 = tl.load(res_rows + 3 * D + d[None, :], mask=rm2, other=0.0).to(tl.float32)
                x = tl.load(x_ptr + rows[:, None] * D + d[None, :], mask=rm2, other=0.0).to(tl.float32)
            for k in tl.static_range(HC):
                if POST:
                    # new_k = post[k] * x + sum_j comb[j, k] * res_j  (column contraction),
                    # the row kernel's expression, one row per tile row
                    cb = comb_ptr + rows * (HC * HC)
                    pk = tl.load(post_ptr + rows * HC + k, mask=rmask, other=0.0)
                    nk = (pk[:, None] * x
                          + tl.load(cb + 0 * HC + k, mask=rmask, other=0.0)[:, None] * r0
                          + tl.load(cb + 1 * HC + k, mask=rmask, other=0.0)[:, None] * r1
                          + tl.load(cb + 2 * HC + k, mask=rmask, other=0.0)[:, None] * r2
                          + tl.load(cb + 3 * HC + k, mask=rmask, other=0.0)[:, None] * r3)
                    nk = nk.to(tl.bfloat16)
                    tl.store(stream_ptr + rows[:, None] * HD + k * D + d[None, :], nk, mask=rm2)
                else:
                    nk = tl.load(res_rows + k * D + d[None, :], mask=rm2, other=0.0)
                if PRE:
                    nf = nk.to(tl.float32)
                    sq += tl.sum(nf * nf, axis=1)
                    # the hc_fn columns of copy k for this tile: read once for BLOCK_M rows
                    f = tl.load(fn_ptr + mcol[:, None] * HD + k * D + d[None, :],
                                mask=mmask[:, None], other=0.0)
                    # DOT picks how the products are summed (module docstring). The
                    # "-split" modes add each partial through `one` (a runtime 1.0),
                    # so the add stays an fp32 add outside the MMA: Triton folds a
                    # plain `acc + dot` into the MMA's own accumulator.
                    if DOT == 0:      # ieee: fp32 operands, TF32 off (CUDA cores)
                        mix += tl.dot(nf, tl.trans(f.to(tl.float32)), allow_tf32=False)
                    elif DOT == 1:    # bf16 tensor cores, accumulator inside the MMA
                        mix += tl.dot(nk.to(tl.bfloat16), tl.trans(f.to(tl.bfloat16)))
                    elif DOT == 2:    # bf16 tensor cores, partial added outside
                        part = tl.dot(nk.to(tl.bfloat16), tl.trans(f.to(tl.bfloat16)))
                        mix = mix + part * one
                    elif DOT == 3:    # TF32 tensor cores, partial added outside
                        part = tl.dot(nf, tl.trans(f.to(tl.float32)), input_precision="tf32")
                        mix = mix + part * one
                    else:             # TF32 tensor cores, accumulator inside the MMA
                        mix += tl.dot(nf, tl.trans(f.to(tl.float32)), input_precision="tf32")
        if PRE:
            nsplit = tl.num_programs(1)
            part = rows * nsplit + s
            tl.store(psq_ptr + part, sq, mask=rmask)
            tl.store(pmix_ptr + part[:, None] * MIX + mcol[None, :], mix,
                     mask=rm2 & mmask[None, :])

    @triton.jit(do_not_specialize=["n_rows"])
    def _hc_reduce_norm_tiled_kernel(
        stream_ptr, pmix_ptr, psq_ptr, scale_ptr, base_ptr, nw_ptr, pre_in_ptr,
        out_ptr, post_ptr, comb_ptr, pre_out_ptr,
        n_rows, nsplit,
        D: tl.constexpr, HC: tl.constexpr, MIX: tl.constexpr, NSPLIT_P2: tl.constexpr,
        ITERS: tl.constexpr, NORM_EPS: tl.constexpr, HC_EPS: tl.constexpr,
        BLOCK_R: tl.constexpr, BLOCK_DR: tl.constexpr, PRE_IN: tl.constexpr,
    ):
        rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
        rmask = rows < n_rows
        rows = rows.to(tl.int64)
        rm2 = rmask[:, None]
        HD: tl.constexpr = HC * D
        # --- gather the partials: [BLOCK_R, NSPLIT_P2(, cols)] summed over the splits
        sp = tl.arange(0, NSPLIT_P2)
        part = rows[:, None] * nsplit + sp[None, :]
        pmask = rm2 & (sp < nsplit)[None, :]
        sq = tl.sum(tl.load(psq_ptr + part, mask=pmask, other=0.0), axis=1)
        rs = tl.rsqrt(sq / HD + NORM_EPS)
        h = tl.arange(0, HC)
        hh = tl.arange(0, HC * HC)
        pcol = pmix_ptr + part[:, :, None] * MIX
        pm3 = pmask[:, :, None]
        m_pre = tl.sum(tl.load(pcol + h[None, None, :], mask=pm3, other=0.0), axis=1) * rs[:, None]
        m_post = tl.sum(tl.load(pcol + HC + h[None, None, :], mask=pm3, other=0.0), axis=1) * rs[:, None]
        m_comb = tl.sum(tl.load(pcol + 2 * HC + hh[None, None, :], mask=pm3, other=0.0), axis=1) * rs[:, None]
        # --- split + Sinkhorn, the row kernel's arithmetic on [BLOCK_R, hc, hc]:
        # c[r, j, k], j the row, k the column; a row pass sums axis 2, a column pass axis 1
        s0 = tl.load(scale_ptr + 0).to(tl.float32)
        s1 = tl.load(scale_ptr + 1).to(tl.float32)
        s2 = tl.load(scale_ptr + 2).to(tl.float32)
        pre = tl.sigmoid(m_pre * s0 + tl.load(base_ptr + h).to(tl.float32)[None, :]) + HC_EPS
        post = 2.0 * tl.sigmoid(m_post * s1 + tl.load(base_ptr + HC + h).to(tl.float32)[None, :])
        c = m_comb * s2 + tl.load(base_ptr + 2 * HC + hh).to(tl.float32)[None, :]
        c = tl.reshape(c, (BLOCK_R, HC, HC))
        c = c - tl.max(c, axis=2)[:, :, None]
        c = tl.exp(c)
        c = c / tl.sum(c, axis=2)[:, :, None]
        c = c + HC_EPS
        c = c / (tl.sum(c, axis=1)[:, None, :] + HC_EPS)
        for _ in tl.static_range(ITERS - 1):
            c = c / (tl.sum(c, axis=2)[:, :, None] + HC_EPS)
            c = c / (tl.sum(c, axis=1)[:, None, :] + HC_EPS)
        tl.store(post_ptr + rows[:, None] * HC + h[None, :], post, mask=rm2)
        tl.store(comb_ptr + rows[:, None, None] * (HC * HC) + h[None, :, None] * HC + h[None, None, :],
                 c, mask=rmask[:, None, None])
        tl.store(pre_out_ptr + rows[:, None] * HC + h[None, :], pre, mask=rm2)
        if PRE_IN:
            # V4.1's order: the collapse uses the previous sublayer's `pre`
            pre = tl.load(pre_in_ptr + rows[:, None] * HC + h[None, :], mask=rm2, other=0.0).to(tl.float32)
        # --- reduce the copies with `pre`, then the weighted RMSNorm, BLOCK_DR columns a step
        p0 = tl.sum(tl.where(h[None, :] == 0, pre, 0.0), axis=1)
        p1 = tl.sum(tl.where(h[None, :] == 1, pre, 0.0), axis=1)
        p2 = tl.sum(tl.where(h[None, :] == 2, pre, 0.0), axis=1)
        p3 = tl.sum(tl.where(h[None, :] == 3, pre, 0.0), axis=1)
        srow = stream_ptr + rows[:, None] * HD
        orow = out_ptr + rows[:, None] * D
        ss = tl.zeros([BLOCK_R], dtype=tl.float32)
        for d0 in range(0, D, BLOCK_DR):
            d = d0 + tl.arange(0, BLOCK_DR)[None, :]
            y = (p0[:, None] * tl.load(srow + 0 * D + d, mask=rm2, other=0.0).to(tl.float32)
                 + p1[:, None] * tl.load(srow + 1 * D + d, mask=rm2, other=0.0).to(tl.float32)
                 + p2[:, None] * tl.load(srow + 2 * D + d, mask=rm2, other=0.0).to(tl.float32)
                 + p3[:, None] * tl.load(srow + 3 * D + d, mask=rm2, other=0.0).to(tl.float32))
            yb = y.to(tl.bfloat16)                           # hc_pre returns bf16
            yf = yb.to(tl.float32)
            ss += tl.sum(yf * yf, axis=1)
            tl.store(orow + d, yb, mask=rm2)                 # pass 1: the bf16 row
        r = tl.rsqrt(ss / D + NORM_EPS)
        # pass 2 reads what pass 1 stored, possibly from another thread of this
        # program: the barrier makes those global stores visible to the whole block
        tl.debug_barrier()
        for d0 in range(0, D, BLOCK_DR):
            d = d0 + tl.arange(0, BLOCK_DR)[None, :]
            yf = tl.load(orow + d, mask=rm2, other=0.0).to(tl.float32)
            out = (yf * r[:, None] * tl.load(nw_ptr + d).to(tl.float32)).to(tl.bfloat16)
            tl.store(orow + d, out, mask=rm2)


def hc_step(x, residual, post, comb, hc_fn, hc_scale, hc_base, hc_mult: int,
            sinkhorn_iters: int, norm_eps: float, hc_eps: float, norm_weight,
            nsplit: int | None = None, tiled: bool | None = None, dot: str | None = None,
            block_m: int | None = None, num_warps: int | None = None,
            block_k: int | None = None, block_r: int | None = None,
            block_dr: int | None = None):
    """`hc_post(x, residual, post, comb)` then `hc_pre` + weighted RMSNorm on the result.

    ``x=None``: no post (the stream IS `residual`; the step's first layer).
    ``hc_fn=None``: no pre (the step's last half); returns ``(stream, None, None, None)``.
    ``nsplit``: None picks `nsplit_for(D)`.
    ``tiled``: None picks the kernels with `use_tiled`; True / False forces the
    tiled pair / the row kernels (the tests compare the two at any row count).
    ``dot``, ``block_m``, ``num_warps``, ``block_k``: the tiled kernel's mix-dot mode
    and tile (None reads `TND_V4_MHC_DOT` / `TND_V4_MHC_BLOCK_M` / `TND_V4_MHC_WARPS` /
    `TND_V4_MHC_BLOCK_K`, else the measured choice); ``block_r``, ``block_dr``: the
    tiled reduce's tile (`reduce_launch`).
    Returns ``(stream [B, hc, D] bf16, x_normed [B, D] bf16, post [B, hc], comb [B, hc, hc])``.
    The reduce uses the `pre` this call computes (V4's order).
    """
    return _hc_step_impl(x, residual, post, comb, hc_fn, hc_scale, hc_base, hc_mult,
                         sinkhorn_iters, norm_eps, hc_eps, norm_weight, None, nsplit,
                         tiled, dot, block_m, num_warps, block_k, block_r, block_dr)[:4]


def hc_step_chained(x, residual, post, comb, hc_fn, hc_scale, hc_base, hc_mult: int,
                    sinkhorn_iters: int, norm_eps: float, hc_eps: float, norm_weight,
                    pre_in, nsplit: int | None = None, tiled: bool | None = None,
                    dot: str | None = None, block_m: int | None = None,
                    num_warps: int | None = None, block_k: int | None = None,
                    block_r: int | None = None, block_dr: int | None = None):
    """`hc_step` in V4.1's order (reference ``Block.forward``): the reduce uses
    ``pre_in [B, hc]`` fp32, the `pre` the PREVIOUS sublayer computed, and the `pre`
    this call computes comes back as a fifth value for the next sublayer.
    Returns ``(stream, x_normed, post, comb, pre_out)``; with ``hc_fn=None`` the
    last four are None. Off CUDA or without Triton it runs the torch twin
    `hc_step_chained_torch`, so the call sites need no fallback of their own."""
    if pre_in is None:
        raise ValueError("hc_step_chained needs pre_in (the previous sublayer's pre); "
                         "hc_step is the call that applies its own")
    if not (HAVE_TRITON and residual.is_cuda):
        return hc_step_chained_torch(x, residual, post, comb, hc_fn, hc_scale, hc_base,
                                     hc_mult, sinkhorn_iters, norm_eps, hc_eps, norm_weight,
                                     pre_in, nsplit=nsplit, block_k=block_k, block_dr=block_dr)
    return _hc_step_impl(x, residual, post, comb, hc_fn, hc_scale, hc_base, hc_mult,
                         sinkhorn_iters, norm_eps, hc_eps, norm_weight, pre_in, nsplit,
                         tiled, dot, block_m, num_warps, block_k, block_r, block_dr)


def _hc_step_impl(x, residual, post, comb, hc_fn, hc_scale, hc_base, hc_mult: int,
                  sinkhorn_iters: int, norm_eps: float, hc_eps: float, norm_weight,
                  pre_in, nsplit, tiled, dot, block_m, num_warps, block_k=None,
                  block_r=None, block_dr=None):
    """The launches behind `hc_step` (``pre_in=None``) and `hc_step_chained`."""
    lead = residual.shape[:-2]
    HC, D = residual.shape[-2], residual.shape[-1]
    if HC != 4:
        raise ValueError(f"the fused mHC step is written for hc_mult=4, got {HC}")
    if nsplit is None:
        nsplit = nsplit_for(D)
    split_width(D, nsplit)
    res = residual.reshape(-1, HC, D)
    if res.dtype != torch.bfloat16:
        raise ValueError("the fused mHC step expects a bf16 stream")
    B = res.shape[0]
    if (tiled is None and hc_fn is not None and pre_in is None and dot is None
            and block_m is None and num_warps is None and block_k is None and block_r is None
            and block_dr is None and res.is_cuda and small_takes(D, B)
            and small_eligible(hc_fn.dtype, D, HC, hc_fn.shape[0])):
        stream, out, post2, comb2, pre2 = _hc_step_small(
            x, res, post, comb, hc_fn, hc_scale, hc_base, sinkhorn_iters, norm_eps, hc_eps,
            norm_weight)
        return (stream.reshape(residual.shape), out.reshape(*lead, D),
                post2.reshape(*lead, HC), comb2.reshape(*lead, HC, HC), pre2.reshape(*lead, HC))
    if (tiled is None and hc_fn is not None and pre_in is None and dot is None and x is not None
            and block_m is None and num_warps is None and block_k is None and block_r is None
            and block_dr is None and dg_takes(D, B) and res.is_cuda):
        r = _hc_step_dg(x, res, post, comb, hc_fn, hc_scale, hc_base, sinkhorn_iters, norm_eps,
                        hc_eps, norm_weight)
        if r is not None:
            stream, out, post2, comb2, _ = r
            return (stream.reshape(residual.shape), out.reshape(*lead, D),
                    post2.reshape(*lead, HC), comb2.reshape(*lead, HC, HC), None)
    if (tiled is None and hc_fn is not None and pre_in is None and dot is None
            and block_m is None and num_warps is None and block_k is None and block_r is None
            and block_dr is None and B >= _CUDA_FROM.get(D, 1 << 62)
            and cuda_eligible(hc_fn.dtype, D, HC, hc_fn.shape[0])):
        stream, out, post2, comb2, pre2 = _hc_step_cuda(
            x, res, post, comb, hc_fn, hc_scale, hc_base, sinkhorn_iters, norm_eps, hc_eps,
            norm_weight)
        return (stream.reshape(residual.shape), out.reshape(*lead, D),
                post2.reshape(*lead, HC), comb2.reshape(*lead, HC, HC), pre2.reshape(*lead, HC))
    if tiled is None:
        tiled = use_tiled(B, D, nsplit)
    elif tiled and D // nsplit < 16:
        raise ValueError(f"the tiled mHC step needs D / nsplit >= 16 for tl.dot, got {D} / {nsplit}")
    dev = res.device
    do_post = x is not None
    do_pre = hc_fn is not None
    if do_post:
        stream = torch.empty_like(res)
        xin = x.reshape(B, D).contiguous()
        post_c = post.reshape(B, HC)
        comb_c = comb.reshape(B, HC, HC)
        if post_c.dtype != torch.float32 or comb_c.dtype != torch.float32:
            raise ValueError("post/comb are the fp32 outputs of the previous hc_step")
    else:
        stream = res.contiguous()
        xin = post_c = comb_c = stream          # unused pointers
    if do_pre:
        MIX = hc_fn.shape[0]
        fn = hc_fn
        # The loader casts every real parameter to the model dtype (bf16 here);
        # the kernels upcast on load, exactly as the torch path's `.float()` does.
        if not fn.is_contiguous():
            raise ValueError("hc_fn must be a contiguous [mix, hc*D] parameter")
        pmix = torch.empty(B, nsplit, MIX, device=dev, dtype=torch.float32)
        psq = torch.empty(B, nsplit, device=dev, dtype=torch.float32)
    else:
        MIX = 8
        fn = pmix = psq = stream
    if tiled:
        bd = D // nsplit
        mode = resolve_dot(mhc_dot() if dot is None else dot,
                           fn.dtype if do_pre else torch.bfloat16)
        bm, warps, bk = tiled_launch(block_m, num_warps, D=D,
                                     form=("post_pre" if (do_post and do_pre)
                                           else "pre_only" if do_pre else "post_only"),
                                     block_k=block_k)
        _hc_post_pre_tiled_kernel[(triton.cdiv(B, bm), nsplit)](
            xin, res, post_c, comb_c, fn, stream, pmix, psq, B, 1.0,
            D=D, HC=HC, MIX=MIX, BLOCK_D=bd, POST=do_post, PRE=do_pre,
            MIX_P2=triton.next_power_of_2(MIX), BLOCK_M=bm, BLOCK_K=min(bk, bd),
            DOT=mode, num_warps=warps)
    else:
        _hc_post_pre_kernel[(B, nsplit)](
            xin, res, post_c, comb_c, fn, stream, pmix, psq, B,
            D=D, HC=HC, MIX=MIX, BLOCK_D=D // nsplit, POST=do_post, PRE=do_pre,
            MIX_P2=triton.next_power_of_2(MIX), num_warps=8)
    if not do_pre:
        return stream.reshape(residual.shape), None, None, None, None
    out = torch.empty(B, D, device=dev, dtype=torch.bfloat16)
    post2 = torch.empty(B, HC, device=dev, dtype=torch.float32)
    comb2 = torch.empty(B, HC, HC, device=dev, dtype=torch.float32)
    pre2 = torch.empty(B, HC, device=dev, dtype=torch.float32)
    if pre_in is not None:
        pre_c = pre_in.reshape(B, HC)
        if pre_c.dtype != torch.float32:
            raise ValueError("pre_in is the fp32 pre of the previous hc_step")
        pre_c = pre_c.contiguous()
    else:
        pre_c = pre2                               # unused pointer
    if D % min(BLOCK_DR, D):
        raise ValueError(f"D={D} must be a multiple of {min(BLOCK_DR, D)}")
    if tiled:
        br, bdr = reduce_launch(D, block_r, block_dr)
        bdr = min(bdr, D)
        if D % bdr:
            raise ValueError(f"D={D} must be a multiple of BLOCK_DR={bdr}")
        _hc_reduce_norm_tiled_kernel[(triton.cdiv(B, br),)](
            stream, pmix, psq, hc_scale, hc_base,
            norm_weight, pre_c, out, post2, comb2, pre2, B, nsplit,
            D=D, HC=HC, MIX=MIX, NSPLIT_P2=max(2, triton.next_power_of_2(nsplit)),
            ITERS=int(sinkhorn_iters), NORM_EPS=norm_eps, HC_EPS=hc_eps,
            BLOCK_R=br, BLOCK_DR=bdr, PRE_IN=pre_in is not None,
            num_warps=4)
    else:
        _hc_reduce_norm_kernel[(B,)](
            stream, pmix, psq, hc_scale, hc_base,
            norm_weight, pre_c, out, post2, comb2, pre2, B, nsplit,
            D=D, HC=HC, MIX=MIX, NSPLIT_P2=max(2, triton.next_power_of_2(nsplit)),
            ITERS=int(sinkhorn_iters), NORM_EPS=norm_eps, HC_EPS=hc_eps,
            MIX_P2=triton.next_power_of_2(MIX), BLOCK_DR=row_block(D),
            PRE_IN=pre_in is not None, num_warps=8)
    return (stream.reshape(residual.shape), out.reshape(*lead, D),
            post2.reshape(*lead, HC), comb2.reshape(*lead, HC, HC), pre2.reshape(*lead, HC))


def hc_step_tiled_torch(x, residual, post, comb, hc_fn, hc_scale, hc_base, hc_mult: int,
                        sinkhorn_iters: int, norm_eps: float, hc_eps: float, norm_weight,
                        nsplit: int | None = None, block_m: int = BLOCK_M, block_k: int | None = None,
                        block_dr: int | None = None):
    """The tiled pair's arithmetic in torch: the CPU twin of `hc_step(tiled=True)`.

    Same arguments and results as `hc_step`. It repeats what the kernels do, in
    their order:
    * rows are padded with zeros to whole ``block_m`` tiles (the masked loads);
    * per split, the mix logits and the sum of squares accumulate one
      ``block_k``-column step at a time, copies 0..3 inside each step;
    * the partials are ``[rows, nsplit, mix]`` and ``[rows, nsplit]``, summed over
      the splits, then scaled by 1/rms;
    * Sinkhorn runs on ``c[row, j, k]``: row passes sum axis 2, column passes axis 1;
    * the reduce + RMSNorm runs ``block_dr`` columns a step, the row rounded to
      bf16 before its sum of squares.
    """
    return _hc_step_torch_impl(x, residual, post, comb, hc_fn, hc_scale, hc_base, hc_mult,
                               sinkhorn_iters, norm_eps, hc_eps, norm_weight, None, nsplit,
                               block_m, block_k, block_dr)[:4]


def hc_step_chained_torch(x, residual, post, comb, hc_fn, hc_scale, hc_base, hc_mult: int,
                          sinkhorn_iters: int, norm_eps: float, hc_eps: float, norm_weight,
                          pre_in, nsplit: int | None = None, block_m: int = BLOCK_M,
                          block_k: int | None = None, block_dr: int | None = None):
    """The CPU twin of `hc_step_chained`: `hc_step_tiled_torch` with the reduce
    weighted by ``pre_in`` and the computed `pre` returned fifth."""
    return _hc_step_torch_impl(x, residual, post, comb, hc_fn, hc_scale, hc_base, hc_mult,
                               sinkhorn_iters, norm_eps, hc_eps, norm_weight, pre_in, nsplit,
                               block_m, block_k, block_dr)


def _hc_step_torch_impl(x, residual, post, comb, hc_fn, hc_scale, hc_base, hc_mult: int,
                        sinkhorn_iters: int, norm_eps: float, hc_eps: float, norm_weight,
                        pre_in, nsplit, block_m, block_k, block_dr):
    lead = residual.shape[:-2]
    HC, D = residual.shape[-2], residual.shape[-1]
    # None: the tile the kernels would take for this D (the env or the measured
    # choice), so a twin and a kernel called without a tile agree by construction
    if block_k is None or block_dr is None:
        form = ("post_pre" if (x is not None and hc_fn is not None)
                else "pre_only" if hc_fn is not None else "post_only")
        if block_k is None:
            block_k = tiled_launch(D=D, form=form)[2]
        if block_dr is None:
            block_dr = reduce_launch(D)[1]
    if HC != 4:
        raise ValueError(f"the fused mHC step is written for hc_mult=4, got {HC}")
    if nsplit is None:
        nsplit = nsplit_for(D)
    split_width(D, nsplit)
    res = residual.reshape(-1, HC, D)
    if res.dtype != torch.bfloat16:
        raise ValueError("the fused mHC step expects a bf16 stream")
    B = res.shape[0]
    Bp = -(-B // block_m) * block_m
    pad = Bp - B
    do_post = x is not None
    do_pre = hc_fn is not None
    res_p = torch.cat([res, res.new_zeros(pad, HC, D)])
    if do_post:
        x_p = torch.cat([x.reshape(B, D), x.new_zeros(pad, D)]).float()
        post_p = torch.cat([post.reshape(B, HC).float(), post.new_zeros(pad, HC).float()])
        comb_p = torch.cat([comb.reshape(B, HC, HC).float(), comb.new_zeros(pad, HC, HC).float()])
        stream = torch.empty_like(res_p)
    else:
        stream = res_p
    bd = D // nsplit
    bk = min(block_k, bd)
    if do_pre:
        fnf = hc_fn.float()
        MIX = fnf.shape[0]
        pmix = torch.zeros(Bp, nsplit, MIX, dtype=torch.float32, device=res.device)
        psq = torch.zeros(Bp, nsplit, dtype=torch.float32, device=res.device)
    for s in range(nsplit):
        for k0 in range(s * bd, (s + 1) * bd, bk):
            cols = slice(k0, k0 + bk)
            if do_post:
                r = [res_p[:, j, cols].float() for j in range(HC)]
            for k in range(HC):
                if do_post:
                    nk = post_p[:, k, None] * x_p[:, cols]
                    for j in range(HC):
                        nk = nk + comb_p[:, j, k, None] * r[j]
                    nk = nk.to(torch.bfloat16)
                    stream[:, k, cols] = nk
                else:
                    nk = res_p[:, k, cols]
                if do_pre:
                    nf = nk.float()
                    psq[:, s] += (nf * nf).sum(1)
                    pmix[:, s] += nf @ fnf[:, k * D + k0:k * D + k0 + bk].t()
    if not do_pre:
        return stream[:B].reshape(residual.shape), None, None, None, None
    rs = torch.rsqrt(psq.sum(1) / (HC * D) + norm_eps)
    mixes = pmix.sum(1) * rs[:, None]
    sc = hc_scale.float()
    base = hc_base.float()
    pre = torch.sigmoid(mixes[:, :HC] * sc[0] + base[:HC]) + hc_eps
    post2 = 2.0 * torch.sigmoid(mixes[:, HC:2 * HC] * sc[1] + base[HC:2 * HC])
    c = (mixes[:, 2 * HC:] * sc[2] + base[2 * HC:]).reshape(Bp, HC, HC)
    c = c - c.amax(2, keepdim=True)
    c = c.exp()
    c = c / c.sum(2, keepdim=True)
    c = c + hc_eps
    c = c / (c.sum(1, keepdim=True) + hc_eps)
    for _ in range(int(sinkhorn_iters) - 1):
        c = c / (c.sum(2, keepdim=True) + hc_eps)
        c = c / (c.sum(1, keepdim=True) + hc_eps)
    pre_out = pre
    if pre_in is not None:
        # V4.1's order: the collapse uses the previous sublayer's `pre`
        pre = torch.cat([pre_in.reshape(B, HC).float(), pre.new_zeros(pad, HC)])
    bdr = min(block_dr, D)
    if D % bdr:
        raise ValueError(f"D={D} must be a multiple of {bdr}")
    out = torch.empty(Bp, D, dtype=torch.bfloat16, device=res.device)
    ss = torch.zeros(Bp, dtype=torch.float32, device=res.device)
    for d0 in range(0, D, bdr):
        cols = slice(d0, d0 + bdr)
        y = pre[:, 0, None] * stream[:, 0, cols].float()
        for k in range(1, HC):
            y = y + pre[:, k, None] * stream[:, k, cols].float()
        yb = y.to(torch.bfloat16)
        yf = yb.float()
        ss += (yf * yf).sum(1)
        out[:, cols] = yb
    rn = torch.rsqrt(ss / D + norm_eps)
    out = (out.float() * rn[:, None] * norm_weight.float()).to(torch.bfloat16)
    return (stream[:B].reshape(residual.shape), out[:B].reshape(*lead, D),
            post2[:B].reshape(*lead, HC), c[:B].reshape(*lead, HC, HC),
            pre_out[:B].reshape(*lead, HC))


# ---- the head: hc reduction + the final RMSNorm, one launch ----------------------------

if HAVE_TRITON:

    @triton.jit
    def _hc_head_norm_kernel(x_ptr, fn_ptr, scale_ptr, base_ptr, w_ptr, out_ptr,
                             stride_x, stride_o, norm_eps, hc_eps,
                             HC: tl.constexpr, D: tl.constexpr):
        """One program per row: `tnd.kernels.mhc.hc_reduce_head` (rsqrt of the
        stream's mean square, the ``hc`` mixes, sigmoid, the weighted sum of the
        copies, rounded to the stream's bf16) and then `V4LayerStack._head`'s final
        RMSNorm times its weight, in fp32 as both do."""
        b = tl.program_id(0).to(tl.int64)
        c = tl.arange(0, HC)
        d = tl.arange(0, D)
        x = tl.load(x_ptr + b * stride_x + c[:, None] * D + d[None, :]).to(tl.float32)   # [HC, D]
        rs = 1.0 / tl.sqrt(tl.sum(tl.sum(x * x, axis=1), axis=0) / (HC * D) + norm_eps)
        mix = tl.zeros([HC], dtype=tl.float32)
        for o in tl.static_range(HC):
            f = tl.load(fn_ptr + o * HC * D + c[:, None] * D + d[None, :]).to(tl.float32)
            mix = tl.where(c == o, tl.sum(tl.sum(x * f, axis=1), axis=0), mix)
        scale = tl.load(scale_ptr).to(tl.float32)
        base = tl.load(base_ptr + c).to(tl.float32)
        pre = tl.sigmoid(mix * rs * scale + base) + hc_eps
        h = tl.sum(x * pre[:, None], axis=0).to(tl.bfloat16).to(tl.float32)            # [D]
        r2 = 1.0 / tl.sqrt(tl.sum(h * h, axis=0) / D + norm_eps)
        w = tl.load(w_ptr + d).to(tl.float32)
        tl.store(out_ptr + b * stride_o + d, (h * r2 * w).to(out_ptr.dtype.element_ty))


def hc_head_norm_ok(stream: torch.Tensor, hc_fn: torch.Tensor) -> bool:
    """`hc_head_norm` takes this head: CUDA bf16 stream ``[..., hc, d]`` with ``hc`` and
    ``d`` powers of two (V4: 4 x 4096) and the ``[hc, hc*d]`` mix weights."""
    hc, D = stream.shape[-2], stream.shape[-1]
    return (HAVE_TRITON and stream.is_cuda and stream.dtype == torch.bfloat16
            and hc & (hc - 1) == 0 and D & (D - 1) == 0 and 2 <= hc <= 8 and 256 <= D <= 8192
            and tuple(hc_fn.shape) == (hc, hc * D))


def hc_head_norm(stream: torch.Tensor, hc_fn: torch.Tensor, hc_scale: torch.Tensor,
                 hc_base: torch.Tensor, norm_eps: float, hc_eps: float,
                 final_w: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """``[..., hc, d]`` -> ``[..., d]``: `hc_reduce_head` then the final RMSNorm times
    ``final_w``, cast to ``out_dtype``, in ONE launch. The decode step ran it as ~25
    torch kernels, one of them a cuBLAS fp32 ``sgemm_largek`` for the ``[rows, hc*d] x
    [hc*d, hc]`` mixes: 93 us of the ~145 at 128 rows on B300. Same fp32 arithmetic;
    the sums run in another order, so a value can move in its last bits."""
    shape = stream.shape
    hc, D = shape[-2], shape[-1]
    x = stream.reshape(-1, hc * D)
    x = x if x.stride(-1) == 1 else x.contiguous()
    R = x.shape[0]
    out = torch.empty((R, D), device=stream.device, dtype=out_dtype)
    if R:
        _hc_head_norm_kernel[(R,)](
            x, hc_fn.contiguous(), hc_scale, hc_base, final_w, out, x.stride(0), out.stride(0),
            float(norm_eps), float(hc_eps), HC=hc, D=D, num_warps=8)
    return out.reshape(*shape[:-2], D)
