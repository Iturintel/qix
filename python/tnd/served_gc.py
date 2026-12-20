"""Python's cyclic garbage collector on the served path (``tnd-serve``).

WHY. Under the EP convoy every rank's GPU waits, inside each layer's Mega MoE
exchange, for the last rank to launch the step. So a pause on one rank's driver
thread that is longer than that rank's host slack stalls every rank for the
length of the pause. On 4x B300, DeepSeek-V4-Flash EP4 at 32 decode rows per
rank, the slack is about 9 ms of a 10.9 ms step: the driver thread waits 9.0 to
9.2 ms per step in ``cudaEventSynchronize`` (nsys, 2026-11-24).

The driver thread runs Python on every step (the async forward bridge's
``forward_launch`` and ``forward_collect``). Any allocation there can start a
collection. A generation-2 collection walks every object the collector
tracks, and a served process holds the model, its captured graphs and the KV
bookkeeping. The library path froze that heap once after warm-up (item A3, as
vLLM and SGLang do). The served path (``tnd.serve._serve_tnd``) never did: no
rank log of the 2026-11-24 B300 runs has the ``gc.freeze() applied`` line.
Both paths now call `freeze_after_warm` and collect between steps through
`IdleCollector`: ``tnd.serve`` from its forward callbacks, and
``tnd.worker.InferenceWorker`` from ``_step_once``.

WHAT.
  * `freeze_after_warm` runs ``gc.collect()`` then ``gc.freeze()`` once, after
    the served-step warm and before the driver thread starts. Then it turns
    automatic collection off (``gc.disable``, plan H2): after the
    freeze an allocation on the driver thread could still start a collection
    inside a served step. ``TND_DISABLE_GC_FREEZE=1`` skips both, the same
    switch the library path reads (for an A/B only).
  * `IdleCollector` collects between steps instead. The step loop calls
    `IdleCollector.after_step` once per step with the step index and whether
    the engine is idle. It collects at the first idle step on or after each due
    index, and at a forced index when the engine never goes idle. Both indices
    come from the step index alone, so every EP rank collects on the same step.
  * `unfreeze` undoes it before the runner's teardown, so teardown sees the
    collector exactly as it did before this module existed.
  * `GcPauses` times each collection by generation through ``gc.callbacks``.
    It is on with ``TND_STEP_PROFILE=1``, and prints one ``[TND_GC]`` line at
    shutdown, next to the step profile's flush. That line says whether a
    collection ever came close to the slack above. Off, nothing is installed.

Torch-free, so the tests run on any host (tests/test_served_gc.py).
"""
from __future__ import annotations

import gc
import os
import time

from tnd.step_profile import _HIST_SIZE, _bucket, _dist

__all__ = ["freeze_after_warm", "unfreeze", "IdleCollector", "GcPauses"]

# The longest pause the driver thread can absorb before every EP rank waits for
# it: the 4x B300 EP4 slack named in the module docstring, rounded down.
SLACK_MS = 9.0

# True while automatic collection is off because `freeze_after_warm` turned it
# off; `unfreeze` turns it back on only then.
_DISABLED_BY_FREEZE = False

# How many callers froze and have not yet unfrozen. `gc` is process-wide, so two
# `InferenceWorker`s share one collector: the first to close must not turn automatic
# collection back on while the second still serves.
_FREEZE_OWNERS = 0


def freeze_after_warm(label: str, env=None) -> str:
    """Collect once, then move every live object to the permanent generation.

    Returns the log line. Call it once, after the served-step warm and before the
    driver thread starts: a collection here costs nothing, the same one inside a
    served step stalls the whole EP group."""
    env = os.environ if env is None else env
    if env.get("TND_DISABLE_GC_FREEZE", "0") == "1":
        return (f"gc.freeze() skipped [{label}] (TND_DISABLE_GC_FREEZE=1): the served "
                "steps' collections walk the whole heap")
    global _DISABLED_BY_FREEZE, _FREEZE_OWNERS
    _FREEZE_OWNERS += 1
    t0 = time.perf_counter()
    collected = gc.collect()
    gc.freeze()
    if gc.isenabled():
        gc.disable()
        _DISABLED_BY_FREEZE = True
    ms = (time.perf_counter() - t0) * 1e3
    return (f"gc.freeze() applied [{label}]: {gc.get_freeze_count()} objects moved out of "
            f"the collector's reach after the served-step warm (gc.collect() freed "
            f"{collected} objects in {ms:.0f} ms); automatic collection is off, objects made "
            f"while serving are collected between steps (TND_DISABLE_GC_FREEZE=1 skips this, "
            f"for an A/B)")


def unfreeze() -> None:
    """Undo `freeze_after_warm` (shutdown, before the runner's teardown).

    With several owners, only the last call undoes the freeze."""
    global _DISABLED_BY_FREEZE, _FREEZE_OWNERS
    if _FREEZE_OWNERS > 1:
        _FREEZE_OWNERS -= 1
        return
    _FREEZE_OWNERS = 0
    try:
        gc.unfreeze()
        if _DISABLED_BY_FREEZE:
            gc.enable()
    except Exception:  # noqa: BLE001 - shutdown must not fail on an instrument
        pass
    finally:
        _DISABLED_BY_FREEZE = False


class IdleCollector:
    """Collects the objects made while serving, between steps, on every rank together.

    With automatic collection off, cycles made while serving stay in memory
    until something calls ``gc.collect()``. The step loop calls `after_step`
    once per step, after the step's forward has returned:

      * a collection is due every `interval` steps (step 0 excluded);
      * a due collection runs at the first step on or after the due index where
        ``idle`` is true;
      * if the engine is not idle for a whole further `interval`, it runs anyway
        at ``due + interval``, so resident memory stays bounded under constant load.

    Every index here is a function of ``step_index`` alone. ``idle`` MUST be
    computed the same way on every rank (from the replicated schedule, such as
    zero rows in the next batch), so every rank collects on the same step and
    no rank's collection lands inside another rank's step.

    Collections run on the calling thread; an installed `GcPauses` times them
    as it times any other collection. Nothing is logged here."""

    # Steps between collections. UNMEASURED: no run has measured resident
    # memory or the pause against this value. H2's gate (resident memory flat
    # over a 2,048-request run, no [TND_GC] event inside a step) sets it.
    DEFAULT_INTERVAL = 1024

    def __init__(self, interval: int = DEFAULT_INTERVAL, collect=gc.collect):
        if interval < 1:
            raise ValueError(f"IdleCollector interval must be >= 1, got {interval}")
        self.interval = int(interval)
        self._collect = collect
        self._due = self.interval        # the step index of the next due collection
        self.collections = 0
        self.forced = 0                  # collections run on a busy step

    def after_step(self, step_index: int, idle: bool) -> bool:
        """Collect if one is due at ``step_index``; return whether it ran."""
        if gc.isenabled() or step_index < self._due:
            return False
        forced = step_index >= self._due + self.interval
        if not (idle or forced):
            return False
        self._collect()
        self.collections += 1
        self.forced += int(forced and not idle)
        # The next due index is the next multiple of `interval` after this step,
        # the same on every rank whatever step this one ran on.
        self._due = (step_index // self.interval + 1) * self.interval
        return True


class GcPauses:
    """Each collection's pause, by generation, from ``gc.callbacks``.

    Python calls the hook with ``("start", info)`` and ``("stop", info)`` around
    every collection, on the thread that triggered it, with the GIL held. Only
    one collection runs at a time, so the state below needs no lock."""

    def __init__(self, clock=time.perf_counter):
        self._clock = clock
        self._t0: float | None = None
        self._gen = [{"n": 0, "total": 0.0, "max": 0.0, "h": [0] * _HIST_SIZE}
                     for _ in range(3)]
        self.over_slack = 0          # collections longer than SLACK_MS
        self._installed = False

    def __call__(self, phase: str, info: dict) -> None:
        if phase == "start":
            self._t0 = self._clock()
            return
        if self._t0 is None:         # installed while a collection ran
            return
        ms = (self._clock() - self._t0) * 1e3
        self._t0 = None
        g = self._gen[min(max(int(info.get("generation", 0)), 0), 2)]
        g["n"] += 1
        g["total"] += ms
        if ms > g["max"]:
            g["max"] = ms
        g["h"][_bucket(ms)] += 1
        if ms > SLACK_MS:
            self.over_slack += 1

    def install(self) -> "GcPauses":
        if not self._installed:
            gc.callbacks.append(self)
            self._installed = True
        return self

    def uninstall(self) -> None:
        if self._installed:
            try:
                gc.callbacks.remove(self)
            except ValueError:
                pass
            self._installed = False

    @property
    def installed(self) -> bool:
        return self._installed

    def summary(self) -> dict:
        out = {}
        for k, g in enumerate(self._gen):
            d = {"n": g["n"], "total_ms": round(g["total"], 3)}
            if g["n"]:
                d.update(_dist(g["h"], g["n"], g["max"]))
            out[f"gen{k}"] = d
        out["over_slack"] = self.over_slack
        out["slack_ms"] = SLACK_MS
        return out

    def line(self) -> str:
        parts = []
        for k, g in enumerate(self._gen):
            if not g["n"]:
                parts.append(f"gen{k} n=0")
                continue
            d = _dist(g["h"], g["n"], g["max"])
            parts.append(f"gen{k} n={g['n']} total_ms={g['total']:.1f} p50={d['p50_ms']:.3f}ms "
                         f"p99={d['p99_ms']:.3f}ms max={d['max_ms']:.3f}ms")
        return ("[TND_GC] " + " | ".join(parts) +
                f" | over {SLACK_MS:.0f} ms (the EP4 decode step's host slack): {self.over_slack}")

    @classmethod
    def from_env(cls, env=None) -> "GcPauses | None":
        """An installed monitor under ``TND_STEP_PROFILE=1``, else ``None``."""
        env = os.environ if env is None else env
        if env.get("TND_STEP_PROFILE", "0") != "1":
            return None
        return cls().install()
