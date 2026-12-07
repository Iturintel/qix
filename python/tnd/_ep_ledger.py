"""The exchange ledger: which expert exchanges one EP convoy step still owes.

Under the EP convoy every rank makes the same exchanges in the same order with
the same size (LOCKSTEP-M, ``csrc/distributed/ep_dispatcher.h``). An exchange
is one MoE layer's dispatch and combine (or one Engram lookup's two
all-to-alls on DeepSeek-V4.1). When one rank's forward runs out of GPU memory,
its peers are waiting in their next exchange for that rank's dispatch. The
rank can still finish the step for them: it issues every exchange the step
still owes as a dummy exchange (no tokens of its own, its experts still serve
the peers), then undoes only its own rows
(the round-2-under-EP design §3.1).

That is only safe when the rank knows exactly which exchanges are left. This
module keeps that count. It is torch-free and model-agnostic:

* ``LEDGER`` is the process's one ledger (one process is one rank).
* The forward callback opens each step with `ExchangeLedger.step_begin`.
* The model runner hands the model's plan for the step to `ExchangeLedger.plan`:
  the exchange units of one forward, in order, and the forwards of the step as
  ``[(forwards, pad rows)]`` segments.
* Each exchange reports `ExchangeLedger.opened` just before its dispatch and
  `ExchangeLedger.closed` just after its combine. A captured CUDA graph runs
  its exchanges without Python, so its replay reports one whole forward with
  `ExchangeLedger.replayed` right after ``graph.replay()``: a replay allocates
  nothing (its memory is the graph's private pool), so it cannot run out of
  memory half way.
* When the model call returns, `ExchangeLedger.complete` records that the step
  owes nothing more.
* `drain` issues the remaining exchanges as dummies, or refuses.

The success path is integer bookkeeping: no tensor, no device read.
"""

from __future__ import annotations

import logging
import time
from typing import Callable, NamedTuple, Sequence

__all__ = ["ExchangeLedger", "DrainResult", "LEDGER", "drain"]

# Ledger states. Plain ints: the hooks compare them on every exchange.
IDLE = 0        # not a convoy step: nothing is counted, nothing is drained
UNPLANNED = 1   # a convoy step whose model gave no plan (yet): no drain
PLANNED = 2     # the step's exchanges are known and counted
COMPLETE = 3    # the model returned: the step owes no exchange
BROKEN = 4      # the count stopped matching what ran: no drain

_STATE_NAMES = {IDLE: "idle", UNPLANNED: "unplanned", PLANNED: "planned",
                COMPLETE: "complete", BROKEN: "broken"}


class DrainResult(NamedTuple):
    """What `drain` did. ``kept``: every exchange the step owed has now been
    issued, so the peers can finish the step. ``drained``: dummy exchanges
    issued. ``ms``: wall time of the drain (how long the peers waited on it).
    ``why``: the reason when ``kept`` is False, else ""."""
    kept: bool
    drained: int
    ms: float
    why: str


class ExchangeLedger:
    """One rank's count of the exchanges of the current convoy step.

    Invariant while PLANNED: ``0 <= done <= planned``, and ``open`` implies
    ``done < planned``. Position ``k`` of the step (``0 <= k < planned``) is
    exchange unit ``units[k % len(units)]`` of forward ``k // len(units)``,
    padded to that forward's segment's pad rows (that unit's entry when the
    segment gives one pad per unit).
    """

    __slots__ = ("state", "units", "seg_ends", "seg_pads", "planned", "done",
                 "open", "why", "distrust")

    def __init__(self):
        self.state = IDLE
        self.units: tuple = ()
        self.seg_ends: tuple = ()   # cumulative forward count at each segment's end
        self.seg_pads: tuple = ()   # each segment's pad rows
        self.planned = 0
        self.done = 0
        self.open = False
        self.why = ""
        # Set once a step's count disagreed with what the model ran. From then
        # on no drain runs in this process: a count that was wrong once may be
        # wrong again, and a wrong drain desynchronises the group silently.
        self.distrust = ""

    def reset(self) -> None:
        """Back to a new process's state, ``distrust`` included (tests)."""
        self.__init__()

    # ---- the step's lifecycle ------------------------------------------------

    def step_begin(self, convoy: bool) -> None:
        """Start of one forward crossing. ``convoy``: the batch carries the EP
        convoy's agreement (``batch["ep_lockstep"]``)."""
        self.units = ()
        self.planned = self.done = 0
        self.open = False
        if convoy:
            self.state = UNPLANNED
            self.why = "the model reported no exchange plan for this step"
        else:
            self.state = IDLE
            self.why = "not an EP convoy step"

    def plan(self, units: Sequence, segments: Sequence[tuple]) -> None:
        """The step's exchanges: ``units`` are the exchange units of ONE
        forward, in the order the forward runs them; ``segments`` are
        ``(forwards, pad_rows)`` pairs in step order. An empty ``units`` means
        the step exchanges nothing (EP world 1 with no forced exchange).

        ``pad_rows`` is one int for every unit of the segment's forwards, or a
        tuple with one int per unit, in unit order: a forward whose units pad to
        two widths (DeepSeek-V4 with MTP under the convoy: the main layers at
        T_group, the MTP block's FFN at ``W_mtp``)."""
        if self.state == IDLE:
            return
        if self.state != UNPLANNED:
            self._break(f"a second plan arrived in the same step (state {_STATE_NAMES[self.state]})")
            return
        ends, pads, n = [], [], 0
        for f, pad in segments:
            f = int(f)
            if f < 0:
                self._break(f"a plan segment has {f} forwards")
                return
            if f == 0:
                continue
            if isinstance(pad, (tuple, list)):
                if len(pad) != len(units):
                    # the model's plan arithmetic is wrong, not this step's count: no
                    # drain is trusted again, and the log says so now, not at the next
                    # out-of-memory
                    self._distrust(f"a plan segment has {len(pad)} pads for {len(units)} units",
                                   line="the model's plan is malformed")
                    return
                pad = tuple(int(p) for p in pad)
            else:
                pad = int(pad)
            n += f
            ends.append(n)
            pads.append(pad)
        self.units = tuple(units)
        self.seg_ends = tuple(ends)
        self.seg_pads = tuple(pads)
        self.planned = n * len(self.units)
        self.done = 0
        self.open = False
        # A step with no exchange owes its peers nothing from the start; a
        # kernel that only looks like an exchange (Mega MoE on one GPU) is not
        # counted.
        self.state = PLANNED if self.planned else COMPLETE
        self.why = ""

    def refuse(self, why: str) -> None:
        """The model knows this step's exchanges cannot be counted exactly."""
        if self.state in (UNPLANNED, PLANNED):
            self.state = UNPLANNED
            self.why = why

    def forget(self, why: str) -> None:
        """A path the plan did not foresee is running: stop trusting this step's
        count (no effect outside a planned step)."""
        if self.state == PLANNED:
            self._break(why)

    def complete(self) -> None:
        """The model call returned: every exchange of the step has been issued."""
        if self.state == PLANNED and (self.open or self.done != self.planned):
            self._distrust(f"the model returned after {self.done} of {self.planned} planned "
                           f"exchanges{' (one still open)' if self.open else ''}")
        if self.state != IDLE:
            self.state = COMPLETE
            self.open = False

    # ---- the hooks the exchanges call ------------------------------------------

    def opened(self, unit=None) -> None:
        """An exchange is about to issue its dispatch. ``unit``: the exchange
        unit (checked against the plan's order when given)."""
        if self.state != PLANNED:
            return
        if self.open:
            self._break("a dispatch was issued while another exchange was open")
            return
        if self.done >= self.planned:
            self._break(f"exchange {self.done + 1} ran but the step planned {self.planned}")
            return
        if unit is not None and unit is not self.units[self.done % len(self.units)]:
            self._break(f"exchange {self.done + 1} ran on another unit than the plan's")
            return
        self.open = True

    def closed(self, unit=None) -> None:
        """The exchange's combine returned."""
        if self.state != PLANNED:
            return
        if not self.open:
            self._break("a combine returned with no exchange open")
            return
        self.open = False
        self.done += 1

    def replayed(self) -> None:
        """A captured graph of one whole forward replayed: all of that forward's
        exchanges ran."""
        if self.state != PLANNED:
            return
        u = len(self.units)
        if self.open or (u and self.done % u):
            self._break("a graph replayed in the middle of a forward")
            return
        if self.done + u > self.planned:
            self._break(f"a graph replay ran past the {self.planned} planned exchanges")
            return
        self.done += u

    # ---- reading the count ---------------------------------------------------------

    def remaining(self):
        """``[(unit, pad_rows)]`` of the exchanges still owed, in order, or None
        when they are not exactly known (and ``why`` says why)."""
        if self.distrust:
            self.why = self.distrust
            return None
        if self.state == COMPLETE:
            return []
        if self.state != PLANNED:
            return None
        if self.open:
            self.why = ("the forward failed inside an exchange (its dispatch was issued and "
                        "its combine was not); the tokens it received are gone")
            return None
        out, u, seg = [], len(self.units), 0
        for k in range(self.done, self.planned):
            f = k // u
            while f >= self.seg_ends[seg]:
                seg += 1
            pad = self.seg_pads[seg]
            out.append((self.units[k % u], pad[k % u] if isinstance(pad, tuple) else pad))
        return out

    def _break(self, why: str) -> None:
        self.state = BROKEN
        self.open = False
        self.why = why

    def _distrust(self, why: str, line: str | None = None) -> None:
        # Mismatch path only: one error line the moment the count goes wrong,
        # so the log shows it here and not hours later when a drain refuses.
        # ``line``: what went wrong, when it is not a count that ran short or long
        # (a malformed plan).
        first = not self.distrust
        self.distrust = (f"the exchange count was wrong on an earlier step ({why}); "
                         "no drain runs in this process")
        if first:
            what = line or f"the step planned {self.planned} exchanges and {self.done} ran"
            logging.getLogger(__name__).error(
                "[TND-OOM] EP exchange ledger: %s (%s); no drain runs in this process "
                "from now on, so a forward out-of-memory under the EP convoy stops the "
                "group", what, why)
        self._break(why)


LEDGER = ExchangeLedger()


def drain(ledger: ExchangeLedger | None = None, free_memory: Callable[[], None] | None = None,
          is_oom: Callable[[BaseException], bool] | None = None,
          clock: Callable[[], float] = time.perf_counter) -> DrainResult:
    """Issue every exchange the failed step still owes, as dummy exchanges, in
    order, each at its forward's pad rows. Called by the forward callback after
    a forward ran out of memory and before the slow part of freeing.

    Refuses (no exchange issued, ``kept`` False) when the step is not a convoy
    step, when the remaining exchanges are not exactly known (no plan, an
    exchange left open, a count that broke), or when a unit has no dummy
    exchange (``ep_dummy_exchange(pad)``). A dummy that fails before its
    dispatch is retried once after ``free_memory()``; a second failure, or a
    failure with its exchange open, stops the drain (``kept`` False). Never
    guesses a count or a size: a wrong guess desynchronises the group silently,
    which is worse than stopping it."""
    led = LEDGER if ledger is None else ledger
    t0 = clock()
    if led.state == IDLE:
        return DrainResult(False, 0, 0.0, led.why or "not an EP convoy step")
    todo = led.remaining()
    if todo is None:
        return DrainResult(False, 0, 0.0, led.why)
    for unit, _pad in todo:
        if not callable(getattr(unit, "ep_dummy_exchange", None)):
            return DrainResult(False, 0, 0.0,
                               f"{type(unit).__name__} has no dummy exchange")
    retried = False
    drained = 0
    k = 0
    while k < len(todo):
        unit, pad = todo[k]
        before = led.done
        try:
            unit.ep_dummy_exchange(pad)
        except Exception as exc:  # noqa: BLE001 -- the result says it; the caller stops the group
            was_open = led.open
            led._break(f"dummy exchange {k + 1} of {len(todo)} raised "
                       f"{type(exc).__name__}: {exc}")
            oom = is_oom(exc) if is_oom is not None else type(exc).__name__ == "OutOfMemoryError"
            if was_open or retried or not oom or free_memory is None:
                why = led.why + (" inside its exchange" if was_open else "")
                return DrainResult(False, drained, (clock() - t0) * 1e3, why)
            retried = True
            # Back to the count before this dummy: its dispatch never left.
            led.state, led.done, led.open = PLANNED, before, False
            free_memory()
            continue
        if led.done != before + 1 or led.state != PLANNED:
            led._break(f"dummy exchange {k + 1} of {len(todo)} did not report exactly one "
                       "exchange to the ledger")
            return DrainResult(False, drained + 1, (clock() - t0) * 1e3, led.why)
        drained += 1
        k += 1
    led.state = COMPLETE
    return DrainResult(True, drained, (clock() - t0) * 1e3, "")
