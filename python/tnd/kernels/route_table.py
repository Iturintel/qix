"""Per row-count choice between implementations of one op, measured on this GPU at load.

WHY. Two kernels that compute the same bits can each be the faster one at some sizes. On 1x B200
the warp-per-head CUDA query RMS + RoPE took 1.54 us at 4
rows against 1.44 for the Triton kernel, and 3.69 against 6.45 at 128 rows; the CUDA indexer query
took 2.36 us at 4 rows against 3.08 + 3.07 for the Triton kernel and the head weights' two
launches, and 25.8 against 14.6 at 1,024 rows. No single kernel is right for every step, and a row
bound read off one GPU's sweep is wrong on another. So each op gets a table measured where it
runs: the candidates are timed at `ROWS` (`tnd.gpu_timing.gpu_ms`, GPU-bound), and a call takes
the route of the smallest measured size at or above its row count.

HOW AN OP USES IT. `calibrate(op, candidates)` once at load, before any CUDA graph records a
choice; `pick(op, rows, default)` at each call (a dict lookup and a short scan). An op with no
table (not calibrated: a CPU, a test, a failed measurement) takes ``default``. Every candidate of
one op must give the same result: the table picks a speed, never a numeric.

Model-agnostic: an op is a name; the V4 runner calibrates its decode-step kernels
(`V4ForCausalLM._calibrate_decode_kernels`), and any model can calibrate its own.
"""
from __future__ import annotations

import logging
from typing import Callable, Mapping

logger = logging.getLogger(__name__)

#: row counts timed per op: the decode buckets (1 .. 256), MTP verify, and prompt chunks
ROWS = (1, 4, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384)

_TABLES: dict[str, tuple[tuple[int, str], ...]] = {}
_TIMES: dict[str, dict[int, dict[str, float]]] = {}


def pick(op: str, rows: int, default: str) -> str:
    """The route of ``op`` for a call of ``rows`` rows: the measured winner at the smallest
    calibrated size at or above ``rows`` (the largest size's above the table), else ``default``."""
    table = _TABLES.get(op)
    if not table:
        return default
    for r, route in table:
        if rows <= r:
            return route
    return table[-1][1]


def set_table(op: str, table) -> None:
    """Install ``table`` (``{rows: route}`` or ``[(rows, route), ...]``) for ``op``; empty clears it."""
    items = sorted((int(r), str(x)) for r, x in (table.items() if isinstance(table, Mapping) else table))
    if items:
        _TABLES[op] = tuple(items)
    else:
        _TABLES.pop(op, None)


def table(op: str) -> tuple[tuple[int, str], ...]:
    return _TABLES.get(op, ())


def times(op: str) -> dict[int, dict[str, float]]:
    """The measured us per call of each candidate at each size, from the last `calibrate`."""
    return _TIMES.get(op, {})


def clear(op: str | None = None) -> None:
    if op is None:
        _TABLES.clear()
        _TIMES.clear()
    else:
        _TABLES.pop(op, None)
        _TIMES.pop(op, None)


def choose(us: Mapping[str, float], prefer: str | None = None, margin: float = 0.0) -> str:
    """The route with the least time; ``prefer`` keeps the size unless another is faster by more
    than ``margin`` (a fraction of ``prefer``'s time)."""
    best = min(us, key=lambda k: (us[k], k))
    if prefer is not None and prefer in us and best != prefer:
        if us[best] >= us[prefer] * (1.0 - margin):
            return prefer
    return best


def calibrate(op: str, candidates: Mapping[str, Callable[[int], Callable[[], object]]],
              rows=ROWS, prefer: str | None = None, margin: float = 0.0, samples: int = 2,
              calls: int = 16) -> dict[int, dict[str, float]]:
    """Time every candidate of ``op`` at each of ``rows`` and install the table. A candidate is
    ``make(rows) -> run``, ``run()`` enqueuing one call at that size (inputs built by ``make``,
    outside the timing). Candidates are timed in turns, the fastest of ``samples`` kept
    (`tnd.gpu_timing.gpu_ms`). A size where a candidate fails to build or run is timed without
    it. Returns ``{rows: {route: us}}``."""
    from tnd.gpu_timing import gpu_ms
    out: dict[int, dict[str, float]] = {}
    for r in rows:
        runs = {}
        for name, make in candidates.items():
            try:
                runs[name] = make(int(r))
            except Exception as e:  # noqa: BLE001 -- this candidate cannot take the size
                logger.debug("route_table %s: %s at %d rows not built (%s)", op, name, r, e)
        best = {name: float("inf") for name in runs}
        for i in range(max(1, samples)):
            for name, run in list(runs.items()):
                try:
                    best[name] = min(best[name], 1e3 * gpu_ms(run, calls, warm=i == 0).ms)
                except Exception as e:  # noqa: BLE001
                    logger.debug("route_table %s: %s at %d rows failed (%s)", op, name, r, e)
                    runs.pop(name)
                    best.pop(name)
        if best:
            out[int(r)] = best
    _TIMES[op] = out
    set_table(op, {r: choose(us, prefer, margin) for r, us in out.items()})
    return out


def describe(op: str) -> str:
    """One log line: ``rows:route(us/us...)`` per size."""
    t = _TIMES.get(op, {})
    return ", ".join(
        f"{r}:{x}(" + "/".join(f"{k} {v:.2f}" for k, v in sorted(t.get(r, {}).items())) + ")"
        for r, x in _TABLES.get(op, ()))
