"""Host<->device syncs inside a prompt step, with their Python stacks -- TND_SYNC_TRACE=N.

WHY THIS EXISTS. The step trace (`TND_STEP_TRACE`) times a step's host launch
(the ``fwd`` mark). A launch that reads device data (``.item()``, ``.tolist()``,
``bool(t)``, a boolean-mask index, a copy to a pageable host tensor) waits for
every kernel queued before the read, so its ``fwd`` mark holds GPU time as well
as host time. After the read the GPU queue is empty, and the GPU idles until the
host has launched far enough ahead again. This module says where those reads are.

WHAT IT DOES. When armed, `forward_launch` runs the next qualifying steps under
``torch.cuda.set_sync_debug_mode("warn")``. Torch then raises one Python warning
per synchronizing call; this module catches each one (no warning is printed) and
keeps the Python stack of the line that made it. After the step it prints one
line per step and one JSON line:

    [TND_SYNC_TRACE] step=1 prompt_tokens=16384 syncs=5 sites=3 wall_ms=...
    [TND_SYNC_TRACE_JSON] {"step": 1, ..., "sites": [{"site": "tnd/x.py:812 fn",
        "count": 2, "first_ms": 3.1, "stack": [...]}, ...]}

``first_ms`` is the time from the start of the step's forward to the first sync
at that site (the sync returned by then). A site is the innermost frame inside the
tnd package; ``stack`` holds up to `STACK_DEPTH` frames, innermost first.

What it does not see: a sync that does not go through torch's sync check -- the
caching allocator's ``cudaFree`` when an allocation retries (the step trace counts
those: ``num_alloc_retries``), ``cudaEventSynchronize``, and syncs inside a
library's own C++ code.

A QUALIFYING STEP carries at least TND_SYNC_TRACE_MIN_TOKENS prompt tokens
(default 8192). The first TND_SYNC_TRACE_SKIP such steps are skipped (default 3),
so JIT compiles and lazy captures are not traced. Never under CUDA graph capture.

COST. Off (the default): one attribute check per launch. Armed: torch's sync
check on every CUDA call of a traced step and one Python stack walk per sync.

Env:
    TND_SYNC_TRACE=N               steps to trace (default 0 = off)
    TND_SYNC_TRACE_MIN_TOKENS=T    least prompt tokens of a traced step (default 8192)
    TND_SYNC_TRACE_SKIP=K          qualifying steps to skip first (default 3)
    TND_SYNC_TRACE_DIR=path        also write one JSON file per traced step here
    TND_SYNC_TRACE_DEEP=M          also trace M steps whose deepest prompt row starts at
                                   or past TND_SYNC_TRACE_DEEP_FROM (default 65536), no skip

The grouping (`summarise`) is torch-free (tests/test_sync_trace.py).
"""
from __future__ import annotations

import json
import os
import pathlib
import time
import traceback
import warnings
from contextlib import contextmanager

__all__ = ["SyncTrace", "SYNC_TRACE", "StepCProfile", "STEP_CPROFILE", "summarise", "site_of",
           "SYNC_MESSAGE"]

# torch's message (c10/cuda/CUDAFunctions.cpp, warn_or_error_on_sync)
SYNC_MESSAGE = "called a synchronizing CUDA operation"
STACK_DEPTH = 8
NO_TND_FRAME = "(no tnd frame)"
_THIS_FILE = os.path.abspath(__file__)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    v = int(raw)
    if v < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {raw!r}")
    return v


def _short(path: str) -> str | None:
    """"tnd/models/x.py" for a file inside the tnd package, else None."""
    p = path.replace("\\", "/")
    i = p.rfind("/tnd/")
    if i < 0:
        return p if p.startswith("tnd/") else None
    return p[i + 1:]


def site_of(frames: list[tuple[str, int, str]]) -> str:
    """The innermost frame inside the tnd package, as "tnd/x.py:812 fn".
    ``frames``: ``(filename, line, function)`` innermost first."""
    for fn, line, name in frames:
        s = _short(fn)
        if s is not None and not s.endswith("tnd/sync_trace.py"):
            return f"{s}:{line} {name}"
    return NO_TND_FRAME


def summarise(events: list[tuple[float, list[tuple[str, int, str]]]]) -> list[dict]:
    """Group the syncs of one step by site. ``events``: ``(ms since the step began,
    frames innermost first)`` per sync, in order. Returns one dict per site, in
    order of the site's first sync: ``site``, ``count``, ``first_ms`` and the first
    sync's ``stack`` ("file:line fn", innermost first, at most `STACK_DEPTH`)."""
    out: dict[str, dict] = {}
    for ms, frames in events:
        site = site_of(frames)
        e = out.get(site)
        if e is None:
            out[site] = {"site": site, "count": 1, "first_ms": round(float(ms), 3),
                         "stack": [f"{_short(f) or f}:{ln} {fn}"
                                   for f, ln, fn in frames[:STACK_DEPTH]]}
        else:
            e["count"] += 1
    return list(out.values())


def _frames() -> list[tuple[str, int, str]]:
    """The caller's Python stack, innermost first, without the warnings machinery
    and this module."""
    st = traceback.extract_stack()
    out = []
    for fr in reversed(st):
        f = os.path.abspath(fr.filename)
        if f == _THIS_FILE or f.endswith("/warnings.py"):
            continue
        out.append((fr.filename, int(fr.lineno or 0), fr.name))
    return out


class SyncTrace:
    """Arms from env; traces up to `count` qualifying steps, then disarms."""

    def __init__(self, count: int = 0, min_tokens: int = 8192, skip: int = 3,
                 out_dir: str = "", deep: int = 0, deep_from: int = 65536):
        self.remaining = int(count)
        self.min_tokens = int(min_tokens)
        self.skip = int(skip)
        self.out_dir = out_dir
        # a second budget for chunks deep in a long prompt (the j4 shape)
        self.deep = int(deep)
        self.deep_from = int(deep_from)
        self.taken = 0

    @classmethod
    def from_env(cls) -> "SyncTrace":
        return cls(count=_env_int("TND_SYNC_TRACE", 0),
                   min_tokens=_env_int("TND_SYNC_TRACE_MIN_TOKENS", 8192),
                   skip=_env_int("TND_SYNC_TRACE_SKIP", 3),
                   out_dir=os.environ.get("TND_SYNC_TRACE_DIR", ""),
                   deep=_env_int("TND_SYNC_TRACE_DEEP", 0),
                   deep_from=_env_int("TND_SYNC_TRACE_DEEP_FROM", 65536))

    @property
    def armed(self) -> bool:
        return self.remaining > 0 or self.deep > 0

    def wants(self, prompt_tokens: int, deepest_start: int = -1) -> bool:
        """Does a step of ``prompt_tokens`` prompt tokens whose deepest prompt row
        starts at ``deepest_start`` get traced? A step of at least
        ``min_tokens`` starting at or past ``deep_from`` takes the deep budget
        first (no skip); any other step of at least ``min_tokens`` counts the
        skip, then takes the main budget."""
        if prompt_tokens < self.min_tokens:
            return False
        if self.deep > 0 and deepest_start >= self.deep_from:
            self.deep -= 1
            self.remaining += 1          # `step` takes one from the main budget
            return True
        if self.remaining <= 0:
            return False
        if self.skip > 0:
            self.skip -= 1
            return False
        return True

    @contextmanager
    def step(self, info: dict):
        """Run the body with torch's sync check on and log its syncs."""
        import torch

        if torch.cuda.is_current_stream_capturing():
            yield
            return
        self.remaining -= 1
        self.taken += 1
        events: list = []
        t0 = time.perf_counter()

        def show(message, category, filename, lineno, file=None, line=None):
            if SYNC_MESSAGE in str(message):
                events.append(((time.perf_counter() - t0) * 1e3, _frames()))
                return
            _orig(message, category, filename, lineno, file, line)

        prev = torch.cuda.get_sync_debug_mode()
        with warnings.catch_warnings():
            warnings.simplefilter("always")
            _orig = warnings.showwarning
            warnings.showwarning = show
            torch.cuda.set_sync_debug_mode("warn")
            try:
                yield
            finally:
                torch.cuda.set_sync_debug_mode(prev)
        wall_ms = (time.perf_counter() - t0) * 1e3
        sites = summarise(events)
        rec = dict(info, step=self.taken, syncs=len(events), wall_ms=round(wall_ms, 3),
                   sites=sites)
        head = " ".join(f"{k}={v}" for k, v in info.items())
        print(f"[TND_SYNC_TRACE] step={self.taken} {head} syncs={len(events)} "
              f"sites={len(sites)} wall_ms={wall_ms:.1f} | "
              + " | ".join(f"{s['site']} x{s['count']} @{s['first_ms']:.1f}ms" for s in sites),
              flush=True)
        print("[TND_SYNC_TRACE_JSON] " + json.dumps(rec, separators=(",", ":")), flush=True)
        if self.out_dir:
            p = pathlib.Path(self.out_dir)
            p.mkdir(parents=True, exist_ok=True)
            (p / f"sync_trace_{os.getpid()}_{self.taken}.json").write_text(
                json.dumps(rec, indent=1), encoding="utf-8")


SYNC_TRACE = SyncTrace.from_env()


class StepCProfile:
    """``TND_STEP_CPROFILE=N``: N prompt steps run under `cProfile` -- host time per
    Python function of one step, call counts exact. A deterministic profiler adds
    about a microsecond per Python call, so Python-heavy code reads somewhat high;
    time inside one C call (a launch, a torch op, a wait) is counted as it is.

    A QUALIFYING STEP has at least ``TND_STEP_CPROFILE_MIN_TOKENS`` prompt tokens
    (default 12000) in at least ``TND_STEP_CPROFILE_MIN_ROWS`` prompt rows (default 1),
    its deepest prompt row starting at or before ``TND_STEP_CPROFILE_MAX_START``
    (default 0 = no bound); the first ``TND_STEP_CPROFILE_SKIP`` (default 3) are
    skipped. Each profile prints one ``[TND_STEP_CPROFILE]`` line with the top
    functions by own time and, with ``TND_STEP_CPROFILE_DIR``, writes the pstats file."""

    def __init__(self, count: int = 0, min_tokens: int = 12000, min_rows: int = 1,
                 max_start: int = 0, skip: int = 3, out_dir: str = ""):
        self.remaining, self.min_tokens, self.min_rows = int(count), int(min_tokens), int(min_rows)
        self.max_start, self.skip, self.out_dir = int(max_start), int(skip), out_dir
        self.taken = 0

    @classmethod
    def from_env(cls) -> "StepCProfile":
        e = "TND_STEP_CPROFILE"
        return cls(count=_env_int(e, 0), min_tokens=_env_int(f"{e}_MIN_TOKENS", 12000),
                   min_rows=_env_int(f"{e}_MIN_ROWS", 1), max_start=_env_int(f"{e}_MAX_START", 0),
                   skip=_env_int(f"{e}_SKIP", 3), out_dir=os.environ.get(f"{e}_DIR", ""))

    @property
    def armed(self) -> bool:
        return self.remaining > 0

    def wants(self, prompt_rows: int, prompt_tokens: int, deepest_start: int) -> bool:
        if (self.remaining <= 0 or prompt_tokens < self.min_tokens or prompt_rows < self.min_rows
                or (self.max_start and deepest_start > self.max_start)):
            return False
        if self.skip > 0:
            self.skip -= 1
            return False
        return True

    @contextmanager
    def step(self, info: dict):
        import cProfile
        import io
        import pstats
        self.remaining -= 1
        self.taken += 1
        prof = cProfile.Profile()
        t0 = time.perf_counter()
        prof.enable()
        try:
            yield
        finally:
            prof.disable()
        wall_ms = (time.perf_counter() - t0) * 1e3
        buf = io.StringIO()
        st = pstats.Stats(prof, stream=buf)
        st.sort_stats("tottime").print_stats(40)
        head = " ".join(f"{k}={v}" for k, v in info.items())
        print(f"[TND_STEP_CPROFILE] step={self.taken} {head} wall_ms={wall_ms:.1f}\n"
              + buf.getvalue(), flush=True)
        if self.out_dir:
            p = pathlib.Path(self.out_dir)
            p.mkdir(parents=True, exist_ok=True)
            st.dump_stats(str(p / f"step_cprofile_{os.getpid()}_{self.taken}.pstats"))


STEP_CPROFILE = StepCProfile.from_env()
