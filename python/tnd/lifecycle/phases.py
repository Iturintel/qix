"""The phase recorder: where one server start spent its time.

A start-up is twelve phases in a row (`STARTUP_PHASES`). Each phase writes one
`PhaseRecord` and one log line:

    [TND-PHASE] <phase> <seconds> <source> <flags>

``seconds`` is the phase's length. ``source`` says where its result came from
(``-`` when it was computed now, else a short name such as ``disk-cache``).
``flags`` is ``-`` or ``SKIPPED``: the phase did not run because a kept value was
used.

ONE CLOCK. Begin and end are seconds since the process start, read from
`time.monotonic()` minus the origin `tnd.serve` sets
(`tnd.model_runner_memlog.set_clock_origin`). The ``[TND-MEM]`` rows and the
ready line use the same origin, so the phases can be summed against the ready
line. With no origin set (a test, a library use) the times are raw monotonic
seconds: lengths are still right, begins are not start-up seconds.

NO OVERLAP. Phases follow one another. A phase that begins while another is
open, or a record whose span crosses an earlier one, raises `PhaseError`: the
sum would count that time twice. The same phase may appear more than once (a
server that captures its graphs in two passes).

Each process keeps its own recorder (`RECORDER`); under expert or tensor
parallelism every rank records its own phases. Load time only: nothing here
runs per step.
"""
from __future__ import annotations

import contextlib
import logging
import threading
import time
from dataclasses import dataclass

from tnd import model_runner_memlog as _memlog

logger = logging.getLogger(__name__)

# The start-up phases in order: process start, Python imports, tokenizer, the
# weight map (which tensor goes where), the weight fill (bytes onto the device),
# the memory budget, the KV map, the EP/TP communicators, kernel compiles, the
# load-time decisions (measured choices), graph capture, and the ready line.
STARTUP_PHASES = (
    "process", "imports", "tokenizer", "weight_map", "weight_fill", "memory_budget",
    "kv_map", "communicators", "jit", "decisions", "graphs", "ready",
)

SKIPPED = 1                      # the phase did not run: a kept value was used
_FLAG_NAMES = ((SKIPPED, "SKIPPED"),)


class PhaseError(ValueError):
    """A phase that nests in, or overlaps, another one, or a malformed record."""


@dataclass(frozen=True)
class PhaseRecord:
    """One phase of one start. ``begin`` and ``end`` are seconds on the shared
    clock. ``bytes`` and ``count`` are what the phase moved or made (weight
    bytes, graphs captured); 0 when it has no such number. ``device`` is the GPU
    index, -1 for the whole process."""
    phase: str
    begin: float
    end: float
    bytes: int = 0
    count: int = 0
    source: str = "-"
    flags: int = 0
    device: int = -1

    @property
    def seconds(self) -> float:
        return self.end - self.begin

    @property
    def flag_text(self) -> str:
        names = [n for bit, n in _FLAG_NAMES if self.flags & bit]
        return ",".join(names) or "-"

    def line(self) -> str:
        """The ``[TND-PHASE]`` log line of this record."""
        return "[TND-PHASE] %s %.3f %s %s" % (
            self.phase, self.seconds, self.source, self.flag_text)


def _token(what: str, value: str) -> str:
    """``value`` as one field of the space-separated log line."""
    value = str(value)
    if not value or any(c.isspace() for c in value):
        raise PhaseError(f"{what} {value!r} must be one word: the [TND-PHASE] line is "
                         f"split on spaces")
    return value


class PhaseRecorder:
    """The records of one process, in the order the phases ended."""

    def __init__(self, clock=None, log=None):
        self._clock = clock                     # a test's clock; None = the shared one
        self._log = logger if log is None else log
        self._lock = threading.Lock()
        self._records: list[PhaseRecord] = []
        self._open: tuple[str, float, str, int] | None = None

    def now(self) -> float:
        """Seconds on the shared clock: since the process start when `tnd.serve`
        set the origin, raw monotonic seconds otherwise."""
        if self._clock is not None:
            return float(self._clock())
        return time.monotonic() - _memlog._t_origin

    def begin(self, phase: str, source: str = "-", device: int = -1) -> None:
        """Open ``phase`` now. Raises `PhaseError` while another phase is open."""
        phase, source = _token("phase", phase), _token("source", source)
        with self._lock:
            if self._open is not None:
                raise PhaseError(f"phase {phase!r} begins inside {self._open[0]!r}: "
                                 f"phases do not nest")
            self._open = (phase, self.now(), source, int(device))

    def end(self, phase: str, *, bytes: int = 0, count: int = 0, flags: int = 0,
            source: str | None = None) -> PhaseRecord:
        """Close ``phase`` now, log its line and return its record. ``source``
        replaces the one given at `begin` (a phase learns it while it runs)."""
        with self._lock:
            if self._open is None or self._open[0] != phase:
                opened = "no phase" if self._open is None else repr(self._open[0])
                raise PhaseError(f"phase {phase!r} ends but {opened} is open")
            _, t0, src, device = self._open
            self._open = None
            rec = self._add(PhaseRecord(
                phase, t0, self.now(), int(bytes), int(count),
                src if source is None else _token("source", source), int(flags), device))
        self._log.info("%s", rec.line())
        return rec

    @contextlib.contextmanager
    def phase(self, phase: str, source: str = "-", device: int = -1):
        """``with recorder.phase("tokenizer"):`` -- begin, then end on the way
        out. A body that raises leaves no record: the phase did not finish."""
        self.begin(phase, source, device)
        try:
            yield
        except BaseException:
            with self._lock:
                self._open = None
            raise
        self.end(phase)

    def add(self, phase: str, begin: float, end: float, *, bytes: int = 0, count: int = 0,
            source: str = "-", flags: int = 0, device: int = -1) -> PhaseRecord:
        """Record a phase measured elsewhere, by its begin and end on the shared
        clock (the process and import phases end before any recorder call can
        run). Raises `PhaseError` when the span crosses a recorded or open one."""
        rec = PhaseRecord(_token("phase", phase), float(begin), float(end), int(bytes),
                          int(count), _token("source", source), int(flags), int(device))
        with self._lock:
            if self._open is not None and rec.end > self._open[1]:
                raise PhaseError(f"phase {rec.phase!r} overlaps the open phase "
                                 f"{self._open[0]!r}")
            self._add(rec)
        self._log.info("%s", rec.line())
        return rec

    def skipped(self, phase: str, source: str, device: int = -1) -> PhaseRecord:
        """Record ``phase`` as not run: ``source`` names the kept value that was
        used in its place. The record has no length."""
        t = self.now()
        return self.add(phase, t, t, source=source, flags=SKIPPED, device=device)

    def _add(self, rec: PhaseRecord) -> PhaseRecord:
        if rec.end < rec.begin:
            raise PhaseError(f"phase {rec.phase!r} ends at {rec.end:.3f} s, before it "
                             f"begins at {rec.begin:.3f} s")
        for r in self._records:
            if rec.begin < r.end and r.begin < rec.end:
                raise PhaseError(
                    f"phase {rec.phase!r} [{rec.begin:.3f}, {rec.end:.3f}] s overlaps "
                    f"{r.phase!r} [{r.begin:.3f}, {r.end:.3f}] s")
        self._records.append(rec)
        return rec

    def records(self) -> tuple[PhaseRecord, ...]:
        with self._lock:
            return tuple(self._records)

    def total_seconds(self) -> float:
        """The recorded phases summed; the ready line's start-up time is the
        number this is checked against."""
        return sum(r.seconds for r in self.records())

    def missing(self, phases=STARTUP_PHASES) -> tuple[str, ...]:
        """The phases of ``phases`` with no record yet, in order."""
        seen = {r.phase for r in self.records()}
        return tuple(p for p in phases if p not in seen)

    def reset(self) -> None:
        with self._lock:
            self._records.clear()
            self._open = None


# This process's recorder. Call sites use it; a test builds its own.
RECORDER = PhaseRecorder()
