"""Per-size choice of the GEMM that runs V4's dense FP8 projections (``TND_V4_FP8_GEMM=auto``).

Plan: P3.

WHY. No one GEMM wins at every row count. 1xB200, V4-Flash (2026-10-25,
§4.5 and
2026-10-25-v4-decode-kernel-census-b200.md): with weights cold in HBM, DeepGEMM's
route (fused quantiser + `fp8_fp4_gemm_nt`) beat cuBLASLt MXFP8's at M <= 256 and
lost from M ~= 512; in the graph-replayed decode step it made the step 1.3-3.2%
faster, and in prefill its dense GEMMs were 1-5% slower.

WHAT THIS DOES. For each distinct weight shape ``[N, K]``:
  1. `candidates`: the routes that can run it here -- ``mx`` (sm_100 family, Triton,
     E8M0 `scaled_mm`), ``deepgemm`` (DeepGEMM usable and its shape rule met); and
     ``triton`` only when fewer than two of those are left.
  2. `measure`: time every candidate's whole route -- activation quantiser + GEMM,
     what `Fp8BlockLinear.forward` pays -- at each of `CALIBRATE_ROWS` (the decode
     graph buckets and the prefill sizes up to the 8,192-token budget). The weight
     is COLD: the captured graph cycles through copies of a random weight of this
     shape totalling >= `L2_FACTOR` x L2, so each call reads its weight from HBM as a
     decode step does (a hot L2 overstated bf16 and FP8 alike by 16-45% at decode,
     benchmark doc §4.5).
  3. `pick`: at each measured size, the fastest route -- unless today's default
     (``mx``) is within `MARGIN` (3%) of it, then the default. No assumption that the
     winner switches once.
`choose(N, K, M)` returns the winner at the smallest measured size >= M (the largest
size's winner above it). A decode graph is captured at one bucket, so its choice is
fixed in the graph; there is no branch at replay.

Every route reads the same e4m3 weight bytes; only the small scale tensors differ
(`Fp8BlockLinear.mx_scale` / `dg_scale`), so a layer can switch route by size without a
second copy of its weight. Both layouts are built on the layer's first eager call
(`prepare`), before any capture.

The choice is measured, so two server starts can differ where two routes are within
noise; `calibrate_shape` logs the timings and the table. Since
the table is kept on disk across processes (`tnd.startup_cache`): a later start on the same
GPU model and software installs the same table without timing anything, and every replica or
EP rank of one node uses the one table the first of them measured.
"""
from __future__ import annotations

import bisect
import logging
import math
import os

import torch

from tnd.kernels.v4_fp8_linear import (fp8_block_linear, mx_weight_scales,
                                       mxfp8_block_linear, quantise_fp8_block)

logger = logging.getLogger(__name__)

__all__ = ["CALIBRATE_ROWS", "ROUTES", "calibrate_modules", "calibrate_shape", "candidates",
           "choose", "pick", "prepare", "table"]

ROUTES = ("mx", "deepgemm", "triton")
# The decode CUDA-graph buckets (1..128), then the prefill sizes up to the default
# 8,192-token V4 prefill budget.
CALIBRATE_ROWS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
L2_FACTOR = 2.0          # cold weights: copies totalling >= this many L2s
# A route displaces an earlier one in `ROUTES` (``mx`` first: today's default) only
# when it is at least this much faster at that size. Without it the table followed
# noise: 1xB200 [1536, 4096] measured mx/deepgemm 12.5/12.6 us at 1,024 rows and
# 29.1/29.1 at 4,096, and the plain minimum alternated mx, deepgemm, mx, deepgemm
# over the prefill sizes -- a different table on every start for no gain.
MARGIN = 0.03
MAX_COPIES = 128
CALLS = 16               # calls captured per graph (rounded up to whole cycles of copies)
REPLAYS = 3

# (N, K) -> {rows: route}; (N, K) -> {rows: {route: us}}
_TABLE: dict[tuple[int, int], dict[int, str]] = {}
_TIMES: dict[tuple[int, int], dict[int, dict[str, float]]] = {}


def table(N: int, K: int) -> dict[int, str] | None:
    """The measured ``{rows: route}`` for a ``[N, K]`` weight, or None."""
    return _TABLE.get((N, K))


def candidates(N: int, K: int, device) -> list[str]:
    """The routes that can run a ``[N, K]`` FP8 weight on ``device``, in preference
    order for ties: ``mx``, ``deepgemm``; ``triton`` only if fewer than two remain."""
    from tnd.kernels import deepgemm_ops as dgo
    from tnd.models.deepseek_v4_fp8_linear import mx_gemm_supported
    out = []
    if mx_gemm_supported() and N % 16 == 0 and K % 128 == 0:
        out.append("mx")
    if not (dgo.shape_reason(N, K) or dgo.unavailable_reason(device)):
        out.append("deepgemm")
    if len(out) < 2:
        from tnd.kernels.v4_fp8_linear import HAVE_TRITON
        if HAVE_TRITON:
            out.append("triton")
    return out


#: With programmatic dependent launch on (`tnd.kernels.pdl`), sizes up to this many rows
#: break a tie (two routes within `MARGIN`) toward ``deepgemm``: DeepGEMM's kernels start
#: under PDL before the kernel ahead of them ends; cuBLASLt's never do, and the MXFP8 route
#: adds a split-K reduce launch at decode sizes. Larger sizes keep ``mx`` first: their
#: GEMMs are long enough that a launch gap does not matter, and the prompt path keeps the
#: routes it was measured with ( row M2).
PDL_TIE_MAX_ROWS = 64


def pick(times: dict[int, dict[str, float]], pdl: bool = False) -> dict[int, str]:
    """``{rows: {route: us}}`` -> ``{rows: route}``: at each size, the earliest route
    in `ROUTES` order (``mx`` first: today's default) whose time is within `MARGIN`
    of the fastest. So a route wins a size only by being clearly faster there.
    ``pdl``: up to `PDL_TIE_MAX_ROWS` rows ``deepgemm`` comes first in that order."""
    out = {}
    for m, t in times.items():
        routes = ROUTES
        if pdl and m <= PDL_TIE_MAX_ROWS:
            routes = ("deepgemm",) + tuple(r for r in ROUTES if r != "deepgemm")
        order = {r: i for i, r in enumerate(routes)}
        best = min(t.values())
        near = [r for r in t if t[r] <= best * (1.0 + MARGIN)]
        out[m] = min(near, key=lambda r: order.get(r, len(order)))
    return out


def snapshot() -> list[dict]:
    """The measured tables as JSON rows, one per weight shape: ``{"N", "K", "route":
    {rows: route}, "us": {rows: {route: us}}}`` (row counts as strings, JSON keys). What
    a profile records beside its kernels, so a GEMM's route at a row count can be read
    without the load-time log (`benchmarks/bench_v4_deep_census.py`)."""
    out = []
    for (N, K), t in sorted(_TABLE.items()):
        us = _TIMES.get((N, K), {})
        out.append({"N": int(N), "K": int(K),
                    "route": {str(m): r for m, r in sorted(t.items())},
                    "us": {str(m): {r: round(float(v), 2) for r, v in sorted(us[m].items())}
                           for m in sorted(us)}})
    return out


def choose(N: int, K: int, M: int) -> str:
    """The route for ``M`` rows of a ``[N, K]`` weight: the winner at the smallest
    measured size >= ``M``, or at the largest size above it. Raises if the shape
    was never calibrated (`calibrate_shape`)."""
    t = _TABLE.get((N, K))
    if not t:
        raise KeyError(f"dense FP8 GEMM [{N}, {K}] has no calibration")
    rows = sorted(t)
    i = bisect.bisect_left(rows, M)
    return t[rows[min(i, len(rows) - 1)]]


def _time_cycle(fns, calls: int, replays: int) -> float:
    """Device us per call: ``calls`` calls captured in one graph, call ``i`` running
    ``fns[i % len(fns)]``, replayed ``replays`` times. Each callable reads its own
    weight copy, so with enough copies every call's weight comes from HBM."""
    n = len(fns)
    calls = -(-max(calls, n) // n) * n
    for f in fns:
        f()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(calls):
            fns[i % n]()
    g.replay()
    torch.cuda.synchronize()
    # the replays behind a pre-roll that outlasts the host's enqueue (`tnd.gpu_timing`)
    from tnd.gpu_timing import gpu_ms
    return gpu_ms(g.replay, replays, warm=False).ms * 1e3 / calls


def measure(N: int, K: int, device, routes, rows=CALIBRATE_ROWS) -> dict[int, dict[str, float]]:
    """``{rows: {route: us}}`` for a random ``[N, K]`` FP8 weight in the checkpoint's
    format, cold in HBM. A route that fails at a size is left out of that size."""
    from tnd.kernels import deepgemm_ops as dgo
    g = torch.Generator(device=device).manual_seed(N * 131 + K)
    wq, ws = quantise_fp8_block(torch.randn(N, K, device=device, generator=g) * 0.05, 128)
    l2 = torch.cuda.get_device_properties(device).L2_cache_size
    n = max(1, min(MAX_COPIES, math.ceil(L2_FACTOR * l2 / (N * K))))
    copies = [{"wq": wq if i == 0 else wq.clone(), "ws": ws if i == 0 else ws.clone()}
              for i in range(n)]
    for c in copies:
        if "mx" in routes:
            c["smx"] = mx_weight_scales(c["ws"], N, K)
        if "deepgemm" in routes:
            c["sdg"] = dgo.fp8_weight_scales(c["ws"], N, K)
    out: dict[int, dict[str, float]] = {}
    for M in rows:
        x = torch.randn(M, K, device=device, generator=g).to(torch.bfloat16)
        fns = {
            "mx": [lambda c=c: mxfp8_block_linear(x, c["wq"], c["smx"]) for c in copies],
            "deepgemm": [lambda c=c: dgo.fp8_block_linear_dg(x, c["wq"], c["sdg"]) for c in copies],
            "triton": [lambda c=c: fp8_block_linear(x, c["wq"], c["ws"]) for c in copies],
        }
        out[M] = {}
        for r in routes:
            try:
                out[M][r] = _time_cycle(fns[r], CALLS, REPLAYS)
            except Exception as e:  # noqa: BLE001 -- that route does not run at this size
                logger.warning("V4 dense FP8 [%d, %d] M=%d: %s failed (%s); left out", N, K, M, r, e)
        if not out[M]:
            del out[M]
    del copies
    return out


def _runs(t: dict[int, str]) -> str:
    """``{1: dg, 2: dg, 4: mx}`` -> ``"1-2 deepgemm, 4 mx"``."""
    rows = sorted(t)
    parts, start = [], rows[0]
    for a, b in zip(rows, rows[1:] + [None]):
        if b is None or t[b] != t[a]:
            parts.append(f"{start}{'' if start == a else '-' + str(a)} {t[a]}")
            start = b
    return ", ".join(parts)


#: Row counts `warm_routes` runs each route at: one of each class Triton specialises an integer
#: argument by (1, not a multiple of 16, a multiple of 16).
WARM_ROWS = (1, 2, 16)


def warm_routes(N: int, K: int, device, routes) -> None:
    """Run every route of ``routes`` once at each of `WARM_ROWS` on a random ``[N, K]`` weight:
    what `measure` did to each route's kernels before any capture, done on a startup-cache hit
    so that no Triton specialisation of an activation quantiser first compiles in a served step.
    DeepGEMM's per-row-count kernels are warmed by the runner (`_warm_dense_dg`)."""
    from tnd.kernels import deepgemm_ops as dgo
    g = torch.Generator(device=device).manual_seed(N * 131 + K)
    with torch.inference_mode():
        wq, ws = quantise_fp8_block(torch.randn(N, K, device=device, generator=g) * 0.05, 128)
        smx = mx_weight_scales(ws, N, K) if "mx" in routes else None
        sdg = dgo.fp8_weight_scales(ws, N, K) if "deepgemm" in routes else None
        for M in WARM_ROWS:
            x = torch.randn(M, K, device=device, generator=g).to(torch.bfloat16)
            for r in routes:
                try:
                    if r == "mx":
                        mxfp8_block_linear(x, wq, smx)
                    elif r == "deepgemm":
                        dgo.fp8_block_linear_dg(x, wq, sdg)
                    elif r == "triton":
                        fp8_block_linear(x, wq, ws)
                except Exception:  # noqa: BLE001 -- a route that fails here failed in `measure` too
                    pass


def calibrate_shape(N: int, K: int, device) -> dict[int, str]:
    """Measure and store the route table for ``[N, K]``; return it. A shape with one
    candidate gets that route at every size, unmeasured. Must not run inside a
    CUDA-graph capture."""
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(f"dense FP8 GEMM [{N}, {K}] must be calibrated before a "
                           "CUDA-graph capture (an eager forward does it)")
    routes = candidates(N, K, device)
    if not routes:
        raise RuntimeError(f"no FP8 GEMM route can run a [{N}, {K}] weight here")
    if len(routes) == 1:
        t = {m: routes[0] for m in CALIBRATE_ROWS}
        _TABLE[(N, K)] = t
        logger.info("V4 dense FP8 GEMM [%d, %d]: %s only (no other route runs here)", N, K, routes[0])
        return t
    from tnd import startup_cache as sc
    from tnd.kernels import pdl as _pdl
    # TND_V4_DENSE_PDL_TIE=0: ties keep mx first under PDL too (the A/B arm)
    tie = os.environ.get("TND_V4_DENSE_PDL_TIE", "1") != "0"
    pdl = bool(tie and _pdl.pdl_on(device))

    def run():
        with torch.inference_mode():
            times = measure(N, K, device, routes)
        if not times:
            raise RuntimeError(f"dense FP8 GEMM [{N}, {K}]: no route ran at any size")
        return times

    times = sc.measured(
        "v4_dense_select", {"N": int(N), "K": int(K), "routes": list(routes),
                            "rows": list(CALIBRATE_ROWS), "pdl_tie": pdl, "margin": MARGIN,
                            "calls": CALLS, "replays": REPLAYS, "l2_factor": L2_FACTOR},
        run, code=(__file__, "tnd.kernels.v4_fp8_linear", "tnd.kernels.deepgemm_ops",
                   "tnd.models.deepseek_v4_fp8_linear", "tnd.kernels.pdl"),
        encode=lambda tm: {str(m): {r: float(v) for r, v in d.items()} for m, d in tm.items()},
        decode=lambda js: {int(m): {r: float(v) for r, v in d.items()} for m, d in js.items()},
        on_hit=lambda _: warm_routes(N, K, device, routes), device=device, describe=f"[{N}, {K}]")
    t = pick(times, pdl=pdl)
    _TABLE[(N, K)] = t
    _TIMES[(N, K)] = times
    logger.info("V4 dense FP8 GEMM [%d, %d], us by rows (%s): %s -> %s", N, K, "/".join(routes),
                ", ".join(f"{m}:" + "/".join(f"{times[m].get(r, float('nan')):.1f}" for r in routes)
                          for m in sorted(times)), _runs(t))
    return t


def prepare(module) -> None:
    """Build every scale layout the module's shape table uses (`mx_scale`,
    `dg_scale`), once per `scale` storage, outside any capture: a decode graph
    captured at another bucket may pick the other route."""
    s = module.scale
    key = (s.data_ptr(), s.device)
    if getattr(module, "_auto_key", None) == key:
        return
    N, K = module.weight.shape
    used = set(_TABLE[(N, K)].values())
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(f"Fp8BlockLinear [{N}, {K}] gemm=auto: its scale layouts must be "
                           "built before a CUDA-graph capture (an eager forward does it)")
    if "mx" in used:
        module.mx_scale()
    if "deepgemm" in used:
        module.dg_scale()
    module._auto_key = key


def route_for(module, M: int) -> str:
    """The route an ``auto`` layer runs for ``M`` rows: calibrate its shape and
    build its layouts on first use (eager), then look the size up."""
    N, K = module.weight.shape
    if (N, K) not in _TABLE:
        calibrate_shape(N, K, module.weight.device)
    prepare(module)
    return choose(N, K, M)


def calibrate_modules(root) -> int:
    """Calibrate every distinct shape among ``root``'s ``auto`` `Fp8BlockLinear`
    layers on CUDA, and build their scale layouts. Returns the number of shapes
    measured now. Joint layers built later (`concat_fp8_linears`) calibrate on
    their first eager call."""
    from tnd.models.deepseek_v4_fp8_linear import Fp8BlockLinear
    mods = [m for m in root.modules()
            if isinstance(m, Fp8BlockLinear) and m.gemm == "auto" and m.weight.is_cuda]
    new = 0
    for m in mods:
        N, K = m.weight.shape
        if (N, K) not in _TABLE:
            calibrate_shape(N, K, m.weight.device)
            new += 1
        prepare(m)
    return new
