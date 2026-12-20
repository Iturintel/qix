"""tnd.gpu_timing -- load-time timings that measure the GPU, not the host.

WHY. A load-time calibration that times one eager call between two CUDA events measures the
host too: the events sit on the stream, and every gap while the host is still enqueueing the
call's kernels counts. On 4x B300 (2026-11-22, round 1) four one-GPU servers started at once
under a 92-core CPU quota that was 100 % throttled at times. `calibrate_dg` read the mHC
post+pre step at 128 rows as 0.325 / 0.300 ms (TND / DeepGEMM) on lane p1_g0, against
0.062 / 0.044 ms on an EP rank that started alone; the row/tiled timings were 7x inflated
(0.565 against 0.076 ms). DeepGEMM won by 7 %, under the 10 % margin, so `mega_mhc` was off on
both one-GPU lanes. With the startup cache such a measurement would be kept and reused.

HOW (`gpu_ms`). A pre-roll kernel (`torch.cuda._sleep`) holds the stream while the host
enqueues event e0, ``calls`` calls of ``run`` and event e1. If the GPU has not reached e0 when
the host has enqueued e1 (``e0.query()`` is False), every call was queued before the GPU started
the first one: the GPU runs them back to back, no host gap enters e1 - e0, and the timing is
GPU-bound. Otherwise the pre-roll was shorter than this host's enqueue time (a throttled
container, a slow launch path): it is lengthened and the run repeated, up to `TRIES`. A timing
never proven GPU-bound is returned with ``gpu_bound=False``.

WHAT IS NOT CONVERTED. An eager forward of the whole model (the graph families' eager prices,
`graph_fit.time_replays(gpu=False)`) launches thousands of kernels; its price is meant to hold
the host's launch cost, the cost the eager road pays while serving. It is reported as kind
``eager``: it never counts as host-bound. A throttled try is measured again unless a fixed cgroup
CPU quota explains the throttling; then it is kept under a key that holds the quota
(`tnd.startup_cache._measure_watched`).

EVIDENCE. Every timing is reported to the active `watch()` blocks. `tnd.startup_cache.measured`
opens one around each measurement: it measures again when a GPU timing was not proven GPU-bound
or when the cgroup throttled the process meanwhile (``nr_throttled`` rose,
`tnd.cpu_quota.cpu_throttled_count`), stores the entry only when neither happened, and writes
the evidence (`Watch.evidence`) into the entry.
"""
from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass
from typing import Callable, Optional

TRIES = 4                  # pre-roll lengths tried before a timing is flagged host-bound
PREROLL_MIN_MS = 1.0
PREROLL_MAX_MS = 2000.0
PREROLL_FACTOR = 3.0       # pre-roll = this x the measured host time of `calls` enqueues
PREROLL_UNSIZED_MS = 2.0   # first pre-roll when the host time is not measured (`size=False`)


@dataclass
class Timing:
    """One timing: ``ms`` per call. ``kind`` ``gpu``: `gpu_ms` (``gpu_bound`` True when no host
    gap could enter it); ``eager``: a host-inclusive eager price, host time included by design
    (``gpu_bound`` None)."""
    ms: float
    gpu_bound: Optional[bool]
    kind: str = "gpu"
    enqueue_ms: float = 0.0
    preroll_ms: float = 0.0
    tries: int = 1
    calls: int = 1


_WATCHES: list = []


def note(t: Timing) -> Timing:
    """Report ``t`` to every active `watch()`."""
    for w in _WATCHES:
        w.timings.append(t)
    return t


class _Cuda:
    """The four CUDA calls `gpu_ms` makes; tests pass a fake."""

    def __init__(self):
        import torch
        self.torch = torch
        self._cpm: dict = {}

    def now(self) -> float:
        return time.perf_counter()

    def event(self):
        return self.torch.cuda.Event(enable_timing=True)

    def synchronize(self) -> None:
        self.torch.cuda.synchronize()

    def sleep_ms(self, ms: float) -> None:
        """Hold the current stream for about ``ms``: `torch.cuda._sleep` in clock cycles,
        cycles per ms read once per device (a 1 M-cycle sleep between two events, after a
        short one that covers the host's launch gap)."""
        torch = self.torch
        dev = torch.cuda.current_device()
        cpm = self._cpm.get(dev)
        if cpm is None:
            torch.cuda.synchronize()
            e0, e1 = self.event(), self.event()
            torch.cuda._sleep(200_000)
            e0.record()
            torch.cuda._sleep(1_000_000)
            e1.record()
            e1.synchronize()
            cpm = self._cpm[dev] = 1e6 / max(e0.elapsed_time(e1), 1e-3)
        torch.cuda._sleep(max(1, int(ms * cpm)))


_BACKEND: list = []


def _backend():
    if not _BACKEND:
        _BACKEND.append(_Cuda())
    return _BACKEND[0]


def gpu_ms(run: Callable[[], object], calls: int = 8, *, warm: bool = True, size: bool = True,
           tries: int = TRIES, backend=None) -> Timing:
    """Device ms per call of ``run`` (one call enqueues one unit of work on the current stream:
    an eager kernel sequence or a graph replay), ``calls`` calls back to back behind a pre-roll
    (module docstring). Reported to the active `watch()` blocks. ``run`` must not synchronize
    with the host (a read of a GPU value inside it waits for the pre-roll, and the timing is then
    flagged host-bound).

    ``size`` True: one untimed call measures the host's enqueue time and sizes the first
    pre-roll from it. False (a long graph replay, where that call would double the cost): the
    first pre-roll is `PREROLL_UNSIZED_MS` and a short one grows on retry."""
    b = backend or _backend()
    calls = max(1, int(calls))
    if warm:
        run()
        b.synchronize()
    if size:
        t = b.now()
        run()
        host1 = b.now() - t
        b.synchronize()
        pre = min(PREROLL_MAX_MS, max(PREROLL_MIN_MS, PREROLL_FACTOR * calls * host1 * 1e3))
    else:
        pre = PREROLL_UNSIZED_MS
    ms = enq = 0.0
    for k in range(1, max(1, tries) + 1):
        e0, e1 = b.event(), b.event()
        b.sleep_ms(pre)
        t0 = b.now()
        e0.record()
        for _ in range(calls):
            run()
        e1.record()
        enq = (b.now() - t0) * 1e3
        reached = e0.query()            # the GPU got past the pre-roll before the host finished
        e1.synchronize()
        ms = e0.elapsed_time(e1) / calls
        if not reached:
            return note(Timing(ms, True, "gpu", enq, pre, k, calls))
        pre = min(PREROLL_MAX_MS, max(pre * 4.0, enq * 2.0))
    return note(Timing(ms, False, "gpu", enq, pre, max(1, tries), calls))


def eager_ms(run: Callable[[], object], reps: int = 3, *, warm: bool = True,
             backend=None) -> Timing:
    """Device ms of one call of ``run`` started on an idle device, the host's launch time and
    every wait inside the call included: the median of ``reps`` calls, each between two events
    with a synchronize after it (after one untimed, synchronized call when ``warm``).

    For a call that waits on the device while it launches (a DeepSeek-V4 step reads row
    offsets and copies pageable host arrays inside its forward), no timing can be GPU-bound:
    the wait meets the pre-roll of `gpu_ms` on every try. A served step pays those waits, so
    this is its price. Reported to `watch()` as kind ``eager`` (never counted as host-bound;
    the CPU-throttle check decides whether an entry is kept); ``enqueue_ms`` is the longest
    host time of one call."""
    b = backend or _backend()
    if warm:
        run()
        b.synchronize()
    ms, enq = [], 0.0
    for _ in range(max(1, int(reps))):
        e0, e1 = b.event(), b.event()
        t0 = b.now()
        e0.record()
        run()
        e1.record()
        enq = max(enq, (b.now() - t0) * 1e3)
        e1.synchronize()
        ms.append(e0.elapsed_time(e1))
    ms.sort()
    return note(Timing(ms[len(ms) // 2], None, "eager", enq, 0.0, 1, 1))


def gpu_pair_ms(fa, fb, samples: int, calls: int = 8) -> tuple:
    """``(a_ms, b_ms)``: the fastest of ``samples`` `gpu_ms` timings of each, taken in turns."""
    a = b = float("inf")
    for i in range(max(1, samples)):
        a = min(a, gpu_ms(fa, calls, warm=i == 0).ms)
        b = min(b, gpu_ms(fb, calls, warm=i == 0).ms)
    return a, b


def throttled_count() -> Optional[int]:
    """`tnd.cpu_quota.cpu_throttled_count` (a seam for tests)."""
    from tnd.cpu_quota import cpu_throttled_count
    return cpu_throttled_count()


class Watch:
    """What happened during one measurement: its timings and the cgroup's throttle count before
    and after (`watch`)."""

    def __init__(self):
        self.timings: list = []
        self.thr0 = throttled_count()
        self.thr1: Optional[int] = None

    @property
    def throttled(self) -> Optional[int]:
        """Periods the cgroup throttled the process in during the block; None when unreadable."""
        if self.thr0 is None or self.thr1 is None:
            return None
        return max(0, self.thr1 - self.thr0)

    @property
    def host_bound(self) -> int:
        return sum(1 for t in self.timings if t.kind == "gpu" and not t.gpu_bound)

    @property
    def clean(self) -> bool:
        """No GPU timing left unproven and no throttling seen."""
        return self.host_bound == 0 and not self.throttled

    def why(self) -> str:
        parts = []
        if self.host_bound:
            parts.append(f"{self.host_bound} of {len(self.timings)} timings not GPU-bound "
                         "(the host had not finished enqueueing when the GPU reached them)")
        if self.throttled:
            parts.append(f"the CPU quota throttled the process in {self.throttled} periods")
        return "; ".join(parts) or "clean"

    def evidence(self) -> dict:
        """The record an entry keeps: timings by kind, how many were proven GPU-bound, the
        longest host enqueue and pre-roll, retries, and the throttle delta."""
        gpu = [t for t in self.timings if t.kind == "gpu"]
        return {"timings": len(self.timings), "gpu": len(gpu),
                "gpu_bound": sum(1 for t in gpu if t.gpu_bound),
                "eager": len(self.timings) - len(gpu),
                "max_enqueue_ms": round(max((t.enqueue_ms for t in gpu), default=0.0), 3),
                "max_preroll_ms": round(max((t.preroll_ms for t in gpu), default=0.0), 3),
                "retried": sum(1 for t in gpu if t.tries > 1),
                "throttled_periods": self.throttled}


@contextlib.contextmanager
def watch():
    """A `Watch` over the block: every timing reported (`note`) and the throttle delta."""
    w = Watch()
    _WATCHES.append(w)
    try:
        yield w
    finally:
        _WATCHES[:] = [x for x in _WATCHES if x is not w]
        w.thr1 = throttled_count()
