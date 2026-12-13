"""Carry out the C++ graph planner's plans (csrc/core/graph_planner.h).

The planner (`tnd._paged_core.GraphPlanner`, csrc/core/graph_planner.h) decides,
for every step, which CUDA-graph recordings replay. The batch assembler attaches
its decision to the batch (`batch["graph_plan"]`, `batch["row_plans"]`). This
module reads that decision and helps a runner execute it. Nothing here prices,
fits or chooses: the runner replays what it is handed and reports two CUDA events
per timed part.

Terms (from the plan):

* FAMILY -- one kind of forward at one context limit (V4: one decode lane width,
  one chunk context bucket; the generic decode graphs). A runner registers its
  families with `PlannerHost.add_family` and keeps a `slot -> recording` map.
* SLOT -- a recording's id inside its family (0-63).
* PIECES -- the slots one step part replays, largest first; the last one pads.

Per step:

1. `read_plan(batch, host)` -- one `struct.unpack_from`; None without a planner.
2. `PlannerHost.service(plan)` -- only when the plan says capture work waits.
3. per part: `plan.begin_decode()`, the replays (`plan.decode_pieces()`) or the
   eager forward, `plan.end_decode()`; the same for the multi-token part.
"""
from __future__ import annotations

import logging
import struct
import time

logger = logging.getLogger(__name__)

EAGER, COVER, RECUP = 0, 1, 2
NONE = 0xFF

# graph_planner.h StepPlan (64 bytes, the verify part from offset 44) and RowPlan (32 bytes)
_STEP = struct.Struct("<IBBBBhhHBB16sffifhHBBBB8s")
_ENTRY = struct.Struct("<BBBB8sf")
_ROW = struct.Struct("<iihBBB3x16s")
assert _STEP.size == 64 and _ENTRY.size == 16 and _ROW.size == 32
VERIFY_EXPLORED = 8                     # StepPlan.flags bit3

# Recordings per planner family: `kMaxSlots` in csrc/core/graph_planner.h (a slot id fits a
# uint8 and a slot row is 64 x uint16). The binding does not expose it; a test parses the
# header so the two cannot drift (tests/test_graph_planner_decode_graphs.py). A family asked
# for more sizes than this records the first 64 its `load_next` hands out and no more.
GRAPH_PLANNER_MAX_SLOTS = 64


def planner_slot_cap(planner=None) -> int:
    """Recording slots in one planner family: the planner's own ``max_slots`` when the
    binding has one, else `GRAPH_PLANNER_MAX_SLOTS`."""
    v = getattr(planner, "max_slots", None) if planner is not None else None
    try:
        v = int(v() if callable(v) else v) if v is not None else 0
    except (TypeError, ValueError):
        v = 0
    return v if v > 0 else GRAPH_PLANNER_MAX_SLOTS


def planner_recorded_rows(planner, fam) -> list:
    """The row count of every slot of family ``fam`` that holds a recording."""
    out = []
    for s in range(planner_slot_cap(planner)):
        r = int(planner.slot_rows(fam, s))
        if r > 0:
            out.append(r)
    return out


class Entry:
    """One plan entry: what a step part of n rows does in one family."""

    __slots__ = ("route", "npieces", "rec_up", "alt", "rec", "cover_ms")

    def __init__(self, raw):
        self.route, self.npieces, self.rec_up, self.alt, rec, self.cover_ms = _ENTRY.unpack(raw)
        self.rec = tuple(rec[: self.npieces])

    def pieces(self, route: int) -> tuple:
        """The slots ``route`` replays: the cover, the one padded ``rec_up``, or
        none (eager)."""
        if route == COVER:
            return self.rec
        if route == RECUP and self.rec_up != NONE:
            return (self.rec_up,)
        return ()


class RowPlan:
    __slots__ = ("start", "len", "row", "fam", "kind", "route", "entry")

    def __init__(self, raw):
        self.start, self.len, self.row, self.fam, self.kind, self.route, e = _ROW.unpack(raw)
        self.entry = Entry(e)

    def pieces(self) -> tuple:
        return self.entry.pieces(self.route) if self.kind == 1 else ()


class StepPlan:
    """The planner's decision for one step (`read_plan`)."""

    __slots__ = ("version", "decode_fam", "decode_route", "flags", "prefill_route",
                 "decode_ring", "prefill_ring", "n_row_plans", "pending", "prefill_fam",
                 "decode", "decode_pred_ms", "prefill_pred_ms", "decode_n", "verify_pred_ms",
                 "verify_ring", "verify_n", "verify_fam", "verify_route", "verify_rec_up",
                 "verify_rec", "_raw_rows", "_rows", "host", "stream")

    def __init__(self, raw, rows_raw, host):
        (self.version, self.decode_fam, self.decode_route, self.flags, self.prefill_route,
         self.decode_ring, self.prefill_ring, self.n_row_plans, self.pending, self.prefill_fam,
         dec, self.decode_pred_ms, self.prefill_pred_ms, self.decode_n,
         self.verify_pred_ms, self.verify_ring, self.verify_n, self.verify_fam,
         self.verify_route, npieces, self.verify_rec_up, vrec) = _STEP.unpack_from(raw)
        self.decode = Entry(dec)
        self.verify_rec = tuple(vrec[:npieces])
        self._raw_rows = rows_raw
        self._rows = None
        self.host = host
        self.stream = 0             # the CUstream the marks go to; 0 = the legacy default

    def decode_pieces(self) -> tuple:
        return self.decode.pieces(self.decode_route)

    def rows(self) -> dict:
        """``(start, length) -> RowPlan`` of every multi-token row. Keyed by the
        row's own values, so a sub-batch (the overlap path's prefill half) finds
        its rows without knowing their index in the full batch; two rows with the
        same start and length have the same plan."""
        if self._rows is None:
            raw = bytes(memoryview(self._raw_rows).cast("B")) if self.n_row_plans else b""
            self._rows = {}
            for k in range(self.n_row_plans):
                r = RowPlan(raw[32 * k: 32 * (k + 1)])
                self._rows[(r.start, r.len)] = r
        return self._rows

    # ---- the two events of each timed part (no-ops when untimed) ----
    def begin_decode(self) -> None:
        if self.decode_ring >= 0:
            self.host.planner.begin(self.decode_ring, self.stream)

    def end_decode(self, clean: bool = True, route: int | None = -1) -> None:
        """``route`` None: the part ran something the family does not price (another
        bank, a sampling graph); its sample is dropped."""
        if self.decode_ring >= 0:
            if route is None:
                self.host.planner.discard(self.decode_ring)
            else:
                self.host.planner.end(self.decode_ring, self.stream, clean, route)
            self.decode_ring = -1

    def begin_prefill(self) -> None:
        if self.prefill_ring >= 0:
            self.host.planner.begin(self.prefill_ring, self.stream)

    def end_prefill(self, clean: bool = True, route: int = -1) -> None:
        if self.prefill_ring >= 0:
            self.host.planner.end(self.prefill_ring, self.stream, clean, route)
            self.prefill_ring = -1

    # ---- the verify part (graph_planner.h, THE VERIFY PART) ----
    def verify_pieces(self) -> tuple:
        """The slots the verify part replays: the cover, the one padded
        ``rec_up``, or none (eager)."""
        if self.verify_route == COVER:
            return self.verify_rec
        if self.verify_route == RECUP and self.verify_rec_up != NONE:
            return (self.verify_rec_up,)
        return ()

    def begin_verify(self) -> None:
        if self.verify_ring >= 0:
            self.host.planner.begin(self.verify_ring, self.stream)

    def end_verify(self, clean: bool = True, route: int | None = -1) -> None:
        """``clean`` False: the verify forward shared the GPU (the two-stream
        split); its sample goes to the route log only. ``route`` None: the plan
        was not run; its sample is dropped."""
        if self.verify_ring >= 0:
            if route is None:
                self.host.planner.discard(self.verify_ring)
            else:
                self.host.planner.end(self.verify_ring, self.stream, clean, route)
            self.verify_ring = -1

    def drop_marks(self) -> None:
        """Release the ring slots of parts that did not run as planned (the
        merged ragged MTP step's verify part among them)."""
        for ring in (self.decode_ring, self.prefill_ring, self.verify_ring):
            if ring >= 0:
                self.host.planner.discard(ring)
        self.decode_ring = self.prefill_ring = self.verify_ring = -1


def _free_bytes() -> int | None:
    """Free device memory of the current device; None without CUDA."""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        return int(torch.cuda.mem_get_info()[0])
    except Exception:  # noqa: BLE001 -- a reading, not a decision
        return None


def _outside_allocator() -> int | None:
    """Device bytes in use that the caching allocator does not hold (graph executables,
    loaded kernels, library workspaces, the KV pool's own mapping), on the current device;
    None without CUDA. Its growth over a capture is what the capture took besides its
    pool (`PlannerHost._capture`)."""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        free, total = torch.cuda.mem_get_info()
        return int(total) - int(free) - int(torch.cuda.memory_reserved())
    except Exception:  # noqa: BLE001 -- a reading, not a decision
        return None


def read_plan(batch: dict, host) -> StepPlan | None:
    """The step's plan, or None when no planner is attached. On an EP convoy step
    the plan is rank 0's, mapped to this rank's recordings (convoy wire v5); a
    convoy step it does not fit (a prefill round) carries none."""
    if host is None:
        return None
    raw = batch.get("graph_plan")
    if raw is None:
        return None
    p = StepPlan(raw, batch.get("row_plans"), host)
    return p if p.version else None


def run_pieces(rows_of, pieces, n: int, replay_piece) -> list:
    """Replay ``n`` rows over ``pieces`` (slots, largest first), consecutive rows
    per piece; the last pads. ``replay_piece(slot, lo, hi)`` runs one replay of
    rows ``lo..hi`` and returns its output. ``rows_of[slot]``: the recording's rows."""
    out, lo = [], 0
    for s in pieces:
        hi = min(n, lo + rows_of[s])
        if hi <= lo:
            break
        out.append(replay_piece(s, lo, hi))
        lo = hi
    if lo < n:
        raise RuntimeError(f"plan pieces {pieces} hold {lo} of {n} rows")
    return out


# The host spans of a timed recording (`graph_pool.capture`, V4 `_SelectGraphs._capture`):
# disjoint, so with ``other_ms`` they add up to the step's wait.
PHASE_SPANS = ("alloc_ms", "warm_launch_ms", "warm_sync_ms", "sync_ms", "free_ms",
               "host_free_ms", "enter_ms", "record_ms", "instantiate_ms")


def _num(v, fmt: str = "%.1f") -> str:
    return "n/a" if v is None else fmt % v


def capture_phase_text(phases: dict, stall_ms: float, before, after) -> str:
    """The suffix of a timed recording's log line: ``phases:`` (each span, then
    ``other_ms``, the wait outside them), the context read beside them,
    ``in flight:`` (the runner's steps not yet collected when the recording began:
    rows, prompt rows, done on the device) and ``tier:`` (host-tier pinning
    finished during the recording, this process). Never raises."""
    try:
        parts = [f"{k}={_num(phases[k])}" for k in PHASE_SPANS if k in phases]
        timed = sum(phases[k] for k in PHASE_SPANS if isinstance(phases.get(k), (int, float)))
        parts.append(f"other_ms={stall_ms - timed:.1f}")
        for k, fmt in (("gpu_warm_ms", "%.1f"), ("freed_mib", "%.0f"),
                       ("free_gib_before", "%.2f"), ("free_gib_after", "%.2f")):
            if k in phases:
                parts.append(f"{k}={_num(phases[k], fmt)}")
        out = " phases: " + " ".join(parts)
    except Exception:  # noqa: BLE001
        out = " phases: n/a"
    try:
        fl = before.get("inflight") if before else None
        out += " in flight: " + ("n/a" if fl is None else "[" + ", ".join(
            f"{p['n']} rows/{p['npf']} prompt/{_done(p['done'])}" for p in fl) + "]")
    except Exception:  # noqa: BLE001
        out += " in flight: n/a"
    try:
        t0 = (before or {}).get("tier")
        t1 = (after or {}).get("tier")
        if t0 is None or t1 is None:
            out += " tier: n/a"
        elif not t0 and not t1:
            out += " tier: none"
        else:
            out += (f" tier: register +{t1['register_s'] - t0['register_s']:.2f} s, fault "
                    f"+{t1['fault_s'] - t0['fault_s']:.2f} s, chunks "
                    f"+{t1['chunks'] - t0['chunks']}")
    except Exception:  # noqa: BLE001
        out += " tier: n/a"
    return out


def _done(v) -> str:
    return "n/a" if v is None else ("done" if v else "running")


class PlannerHost:
    """The Python owner of one `GraphPlanner`: registers families, runs the
    capture protocol when a plan says work waits, logs the planner's report.

    A family's executor object implements ``capture(slot, rows, warm) ->
    (capture_ms, warm_ms, nbytes, pad_ms, real_ms)`` (record ``rows`` into
    ``slot``; ``warm`` 1 when the family's kernels are warm from its other
    recordings) and ``drop(slot)`` (free that recording)."""

    def __init__(self, planner, max_rows: int):
        self.planner = planner
        self.max_rows = int(max_rows)
        self.executors: dict = {}           # fam -> executor
        self.names: dict = {}               # fam -> a label for the logs
        self.room = None                    # () -> device bytes a capture may take
        # () -> bytes the KV pool would hold if no more graphs record, for the
        # planner's worth rule (`GraphPlanner.set_kv_bytes`); None: rule off
        self.kv_bytes = None
        # () -> tokens the KV pool holds now: a family no request can reach yet
        # is left for serving (`capture_at_load` ``reach_from``); None: no check
        self.reach_tokens = None
        # `tnd.planner_group.PlannerGroup` under expert parallelism (`new_host`),
        # else None. With a group, rank 0 takes every load-time decision that
        # changes which recordings exist and every rank captures the same sizes
        # in the same order (`capture_at_load`); nothing records while serving.
        self.group = None
        self._waiting: list = []            # drop_then_capture answers awaiting their version
        self.stalls: list = []              # (family, rows, ms the step waited)
        # () -> {"inflight": [...], "tier": {...}}: what the runner had in flight and
        # what the host tier pinned, read around a timed recording (`_capture`); None: off
        self.probe = None
        # (device bytes) -> None: what a recording while serving took, less what the drops
        # before it gave back (`kv_growth.Grower.note_capture`); None: nobody is told
        self.on_capture = None

    def add_family(self, executor, name: str, kind: str, ctx_limit: int, quantum: int,
                   max_rows: int, **kw) -> int:
        fam = self.planner.add_family(kind, int(ctx_limit), int(quantum), int(max_rows), **kw)
        self.executors[fam] = executor
        self.names[fam] = name
        return fam

    def start(self, overlap: bool = False) -> None:
        timed = self.planner.use_cuda_events()
        if self.group is not None:
            # Under EP a capture's warm-ups enter the all-to-all, which the other
            # ranks would not join mid-step: no family records while serving.
            self.planner.set_adapt(False)
        self.planner.set_overlap(bool(overlap))
        self.planner.start()
        for fam, name in sorted(self.names.items()):
            c = self.planner.costs(fam)
            logger.info("graph planner family %d (%s): D per recording %s; F %.3f ms, p %.4f "
                        "ms/row, rho %.4f ms/row; eager E0 %s, Fe %s, a %s",
                        fam, name, {k: round(v, 3) for k, v in sorted(c["D"].items())},
                        c["F"], c["p"], c["rho"], *(f"{c[k]:.3f}" for k in ("E0", "Fe", "a")))
        if not timed:
            logger.info("graph planner: no CUDA events (libcuda not loaded); plans come from "
                        "the load-time prices only")

    def handle(self):
        return self.planner.handle()

    # ---- the capture protocol (step boundary) ----
    def service(self, plan) -> None:
        if plan is None or not (plan.pending or self._waiting):
            return
        if plan.pending:
            for w in self.planner.take_work():
                room = int(self.room()) if self.room is not None else 1 << 62
                ans = self.planner.room(w[1], room)
                if ans[0] == "capture":
                    self._capture(ans)
                elif ans[0] == "drop_then_capture":
                    self._waiting.append(ans)
                else:
                    logger.info("graph planner: %s %d rows refused (room %.2f GiB, need %.2f "
                                "GiB)", self.names.get(w[2]), w[4], room / 2**30, w[5] / 2**30)
        keep = []
        for ans in self._waiting:
            if plan.version < ans[7]:
                keep.append(ans)
                continue
            # no batch from here on names the dropped recordings; the one before
            # may still be on the GPU, so wait for it before freeing their pool blocks
            import torch
            torch.cuda.synchronize()
            free0 = _free_bytes()
            for fam, slot in ans[8]:
                self._drop(fam, slot)
            torch.cuda.empty_cache()
            freed = 0
            free1 = _free_bytes()
            if free0 is not None and free1 is not None:
                freed = max(0, free1 - free0)
            logger.info("graph planner: dropped %s to make room (%.1f MiB of device memory "
                        "back)", ans[8], freed / 2**20)
            self._capture(ans, freed=freed)
        self._waiting = keep

    def _drop(self, fam: int, slot: int) -> None:
        """Free one recording the planner retired. An executor that cannot drop
        (one whose family does not adapt; the planner no longer names those
        since its verify part landed) is logged, not raised: a raise
        here left the answer in `_waiting` and raised again on every later step.
        The planner is told either way, so its tables and slots stay consistent;
        the recording's memory is then not freed and the capture that follows may
        fail for room, which `_capture` reports as a failed capture."""
        try:
            self.executors[fam].drop(slot)
        except Exception as e:  # noqa: BLE001 -- see the docstring
            logger.warning("graph planner: %s cannot drop slot %d (%s); its memory stays",
                           self.names.get(fam), slot, e)
        self.planner.recording_dropped(fam, slot)

    def _capture(self, ans, freed: int = 0) -> None:
        """Record ``ans`` (the planner's answer). ``freed``: device bytes the drops before
        it gave back (`service`).

        The executor's ``nbytes`` is the allocator's growth over the capture (its pool).
        The recording also takes device memory the allocator does not hold: the graph's
        executable and the kernels its warm-ups load first. On 1x B200 (V4-Flash) each
        recording while serving logged "+0.0 MiB" while the free memory fell by tens of
        MiB. Both are measured here, and the sum
        less ``freed`` goes to ``on_capture`` (the KV grower's room)."""
        _, req, fam, slot, rows, _, warm = ans[:7]
        ex = self.executors.get(fam)    # a missing family fails in `capture` below, as before
        # An executor with ``last_phases`` times its recording into it (V4 decode
        # lanes); the probe's reads frame that recording. Neither changes it.
        phases = before = None
        if hasattr(ex, "last_phases"):
            phases = {}
            try:
                ex.last_phases = phases
            except Exception:  # noqa: BLE001 -- untimed
                phases = None
            before = self._probe() if phases is not None else None
        t0 = time.perf_counter()
        out0 = _outside_allocator()
        # no cuEventQuery from the planner thread while the capture records
        self.planner.hold_events(True)
        try:
            cap_ms, warm_ms, nbytes, pad_ms, real_ms = ex.capture(slot, rows, warm)
        except Exception as e:  # noqa: BLE001 -- the family keeps serving without it
            logger.warning("graph planner: capturing %d rows in %s failed (%s)", rows,
                           self.names.get(fam), e)
            self.planner.recording_ready(req, False, 0.0, 0.0, 0, 0.0, 0.0)
            if freed and self.on_capture is not None:
                self.on_capture(-int(freed))
            return
        finally:
            self.planner.hold_events(False)
            if phases is not None:
                try:
                    ex.last_phases = None
                except Exception:  # noqa: BLE001
                    pass
        stall = (time.perf_counter() - t0) * 1e3
        self.stalls.append((self.names.get(fam), rows, stall))
        self.planner.recording_ready(req, True, cap_ms, warm_ms, int(nbytes), pad_ms, real_ms)
        out1 = _outside_allocator()
        outside = max(0, out1 - out0) if out0 is not None and out1 is not None else 0
        line = ("graph planner: recorded %d rows in %s (capture %.0f ms, warm-ups %.0f ms, "
                "the step waited %.0f ms, %+.1f MiB in the allocator, %+.1f MiB of device "
                "memory outside it; replay pad/real %.2f/%.2f ms)" % (
                    rows, self.names.get(fam), cap_ms, warm_ms, stall, nbytes / 2**20,
                    outside / 2**20, pad_ms, real_ms))
        if phases:
            line += capture_phase_text(phases, stall, before, self._probe())
        logger.info("%s", line)
        if self.on_capture is not None:
            self.on_capture(max(0, int(nbytes)) + outside - int(freed))

    def _probe(self):
        """`probe`'s reading, or None when there is none or it raised."""
        if self.probe is None:
            return None
        try:
            return self.probe()
        except Exception:  # noqa: BLE001 -- diagnostics only
            return None

    def flush(self, out=print) -> None:
        """At shutdown: per (family, route) the steps, mean predicted and measured
        device ms; the planner's counters; the capture stalls."""
        r = self.planner.report()
        for fam, route, clean, n, pred, meas, err in r["routes"]:
            out(f"[TND_ROUTE_COST] {self.names.get(fam, fam)}/{('eager', 'cover', 'rec_up')[route]}"
                f"{'' if clean else '_beside'} n={n} predicted={pred / n:.2f}ms "
                f"measured={meas / n:.2f}ms mean|err|={err / n:.2f}ms")
        names = ("eager", "cover", "rec_up")
        for fam, route, alt, fired, priced, n, ms, pred, alt_ms, margin, ver in r.get("dearer", ()):
            out(f"[TND_GRAPH_DEARER] {self.names.get(fam, fam)} n={n} {names[route]}->{names[alt]} "
                f"measured={ms:.2f}ms predicted={pred:.2f}ms{'' if priced else '(unpriced)'} "
                f"alt={alt_ms:.2f}ms margin={margin:.2f}ms v{ver}{' EXPLORE' if fired else ''}")
        stall = (f"; capture stalls ms {[round(s, 1) for _, _, s in self.stalls]}"
                 if self.stalls else "")
        out(f"[TND_GRAPH_PLANNER] version {self.planner.version} samples {r['samples']} "
            f"(clean {r['clean']}, stale {r['stale']}, outliers {r.get('outliers', 0)}) rebuilds {r['rebuilds']} "
            f"(mean {r['rebuild_us']:.1f} us) publishes {r['publishes']} explores "
            f"{r['explores']} ring_full {r['ring_full']} captures {r['captures']}/"
            f"{r['requests']} drops {r['drops']} refused {r['refused']}{stall}")


# ---------------------------------------------------------------------------
# Load-time captures (graph_planner.h, LOAD-TIME CAPTURES)
# ---------------------------------------------------------------------------

# family name -> {rows: device bytes its last capture took}. Filled by every
# `capture_at_load`, the startup probe's included, so the real captures after it
# reach the planner with a measured need per size (`GraphPlanner.want`).
NEED: dict = {}
# The first capture failure that left the allocator recording into a graph pool
# ("already recording to mempool_id"): every later capture would fail and eager
# sampling raises. `model_runner._capture_refusal_reason` refuses to serve on it.
POISON: list = []
_POOL_STILL_RECORDING = "already recording to mempool_id"
# The largest standalone peak (bytes) of any recording made through the planner
# since `new_host`. The worth rule charges a size its peak above this mark: a
# capture under it fits the shared pool's free blocks. That charge is LOW when
# the size's largest tensor outgrows every free block: torch's caching allocator
# (no expandable segments) then maps a new segment of that tensor's whole size --
# 64/128/256/512 MiB transients captured ascending into one pool reserved 1,924 MiB,
# descending 1,028 MiB (RTX 5080, 2026-11-17).
POOL_HIGH: list = [0]


def record_all() -> bool:
    """True unless ``TND_GRAPH_RECORD_ALL=0``: every want that fits records at load and no
    family is left for serving. ``TND_GRAPH_RECORD_ALL=0`` turns the worth rule on.

    The worth rule is NOT the default (2026-11-17, 4x B200, DeepSeek-V4-Flash, one server per
    GPU). It leaves the 4,096-row chunk recordings out, the KV pool takes their memory
    (1.09 M -> 1.43 M tokens), and those chunks then run eager from the general allocator,
    which keeps only the measured margin of one prompt step (4.33 GiB). A step of 4,096
    prompt tokens and 39 decode rows at a 17k context held 4.73 GiB live and asked for
    260 MiB more with 222 MiB free. Two of six starts fell into that and stayed in it
    (prompt rows halved, a failed forward every 256 steps): 128 sessions 449.3 and
    454.7 out tok/s against 656.7 and 663.3 on the GPU beside them, same tree and flags.
    With every size recorded: 0 such events in 7 starts, 600.9-631.1 out tok/s.
    The rule comes back as the default when a size it leaves for eager is charged to the
    prompt-step reserve."""
    import os
    return os.environ.get("TND_GRAPH_RECORD_ALL", "1") != "0"


_WHY = {1: "replay not cheaper than eager or a cover of the smaller sizes",
        2: "saves a smaller share of prefill time than its bytes take of the KV pool",
        3: "no request can reach this context yet"}


class LoadReport:
    """What one family's load-time captures did: ``recorded`` [(rows, bytes)],
    ``refused`` [(rows, need bytes, room bytes)], ``failed`` [(rows, error)]."""

    __slots__ = ("name", "recorded", "refused", "failed", "poisoned", "left_open", "note",
                 "capped", "cap")

    def __init__(self, name: str):
        self.name = name
        self.recorded: list = []
        self.refused: list = []
        self.failed: list = []
        self.poisoned = False
        # [(rows, why, save share, byte share)]: sizes the worth rule left open for
        # serving (`GraphPlanner.kWhy*`)
        self.left_open: list = []
        self.note = ""
        # [rows]: sizes never handed out because every recording slot of the family was
        # taken (`planner_slot_cap`, ``cap``); before 2026-12-08 they were dropped silently
        self.capped: list = []
        self.cap = 0

    def line(self, fam=None) -> str:
        gib = 2.0 ** 30
        head = (f"graph planner family {fam} ({self.name})" if fam is not None
                else f"graph family ({self.name}, no planner)")
        rec = ", ".join(f"{r}" for r, _ in sorted(self.recorded)) or "none"
        mib = sum(b for _, b in self.recorded) / 2.0 ** 20
        out = f"{head}: recorded rows [{rec}] ({mib:.1f} MiB)"
        if self.refused:
            # need < 0: found by trying (the capture ran out of memory)
            out += "; refused for room " + ", ".join(
                (f"{r} (needs {n / gib:.2f} GiB, room {m / gib:.2f} GiB)" if n >= 0
                 else f"{r} (out of memory at capture, room {m / gib:.2f} GiB)")
                for r, n, m in sorted(self.refused))
        if self.failed:
            out += "; capture failed " + ", ".join(f"{r} ({e})" for r, e in self.failed)
        if self.capped:
            out += (f"; not recorded {sorted(self.capped)} (planner slot cap {self.cap}: "
                    f"every recording slot of the family is taken)")
        if self.left_open:
            parts = []
            for r, why, sf, bf in sorted(self.left_open):
                if why == 2:
                    parts.append(f"{r} (saves {100 * sf:.2f} % of prefill time, its bytes "
                                 f"{100 * bf:.2f} % of the KV pool)")
                else:
                    parts.append(f"{r} ({_WHY.get(why, why)})")
            out += "; left open for serving " + ", ".join(parts)
        if self.note:
            out += f"; {self.note}"
        if not self.recorded:
            out += "; this family runs eager until a size records"
        return out


def _short(e: BaseException) -> str:
    s = str(e).splitlines()[0] if str(e) else ""
    return f"{type(e).__name__}: {s[:160]}" if s else type(e).__name__


def _is_oom(e: BaseException) -> bool:
    """True for a CUDA allocation failure: `torch.cuda.OutOfMemoryError`, or a
    RuntimeError whose message says so (a capture re-raises some as that)."""
    import torch
    oom = getattr(torch.cuda, "OutOfMemoryError", None)
    return (oom is not None and isinstance(e, oom)) or "out of memory" in str(e).lower()


def note_failure(rep: LoadReport, rows: int, e: BaseException) -> bool:
    """Add one failed size to ``rep``; True (and `POISON` kept) when the message
    says the pool is still recording, so the family's loop must stop."""
    rep.failed.append((int(rows), _short(e)))
    if _POOL_STILL_RECORDING in str(e):
        rep.poisoned = True
        if not POISON:
            POISON.append(f"{rep.name} rows={rows}: {_short(e)}")
    return rep.poisoned


def note_recorded(rep: LoadReport, rows: int, nbytes: int) -> None:
    """Add one recorded size to ``rep`` and its bytes to `NEED`."""
    NEED.setdefault(rep.name, {})[int(rows)] = int(nbytes)
    rep.recorded.append((int(rows), int(nbytes)))


def note_capped(rep: LoadReport, planner, fam, order) -> None:
    """Add to ``rep.capped`` the wanted sizes the loop never reached because the family's
    recording slots ran out (`GraphPlanner::load_next` then hands out nothing and says
    nothing). A size is counted only when it is neither recorded (now or by an earlier load
    of the family), refused, failed nor left open, and every slot holds a recording."""
    if rep.poisoned:
        return
    try:
        held = planner_recorded_rows(planner, fam)
    except Exception:  # noqa: BLE001 -- a planner without slot_rows: nothing to report
        return
    cap = planner_slot_cap(planner)
    if len(held) < cap:
        return
    done = ({int(r) for r, _ in rep.recorded} | {int(w[0]) for w in rep.refused}
            | {int(r) for r, _ in rep.failed} | {int(w[0]) for w in rep.left_open}
            | set(held))
    rest = sorted({int(r) for r, _ in order} - done)
    if rest:
        rep.capped = rest
        rep.cap = cap


def capture_at_load(host, fam, name: str, executor, wants, room=None, log=None,
                    rule: bool = True, reach_from: int | None = None) -> LoadReport:
    """Record one family's load-time graphs, one recording per size.

    ``wants``: ``[(rows, need_bytes)]`` in the family's own order, largest first;
    ``need_bytes`` 0 takes `NEED` (the last capture of that size, the probe's), else
    unknown. ``executor.capture_at_load(slot, rows, warm, priced)`` records ``rows``
    and returns ``(capture_ms, warm_ms, nbytes, pad_ms, real_ms)``, or raises; it
    registers nothing on a raise. ``room()``: device bytes a capture may take now.

    With a planner (``host`` and ``fam`` not None), the capture protocol: every size
    is a `GraphPlanner.want`; `load_next` refuses the sizes that need more than the
    room and hands out the next one to record; `recording_ready` reports each
    capture, ok or not. A raise is one failed size: the family keeps every
    recording that captured, and the planner prices the failed size as covered by
    them.

    THE WORTH RULE (graph_planner.h), when ``host.kv_bytes`` is
    set, ``rule`` is True and ``TND_GRAPH_RECORD_ALL=0``: the planner weighs
    the sizes smallest first and records one only when the share of prefill time
    it saves beats the share of the KV pool its bytes take (`GraphPlanner.
    set_kv_bytes`). An executor with ``eager_price(rows) -> (ms, peak_bytes)``
    (an eager forward, no capture) is priced at its smallest and largest size
    first: the ms seed the eager line, the peaks give each size's bytes (a size
    is charged its peak above `POOL_HIGH`). ``reach_from``: chunks of
    this family end past this many tokens; when the KV pool holds no more than
    that now (``host.reach_tokens``) no request can reach the family yet, and
    every size is left for the planner to record while serving. A size the rule
    leaves out stays an open want either way.

    Under expert parallelism (``host.group`` set, `new_host`): the same protocol,
    with every decision that changes which recordings exist taken by rank 0 and
    shared (`_capture_agreed`): the room is the smallest of any rank, the worth
    rule and the reach check run on rank 0, rank 0's planner hands out each size
    and its warm-up count, and a size whose capture failed on any rank is
    reported failed on every rank. EP ranks must capture the same keys in the
    same order or their warm-ups stop meeting in the all-to-all.

    Without a planner (tensor parallelism, the startup probe): every size in the
    given order, two warm-ups each, no room check.

    A message that says the pool is still recording stops the family's loop and
    is kept in `POISON`. One startup line per family, on ``log`` (default this
    module's logger), a warning when a size failed, was refused or none recorded."""
    rep = LoadReport(name)
    need_of = NEED.setdefault(name, {})
    order = [(int(r), int(b) or int(need_of.get(int(r), 0))) for r, b in wants]
    planner = host.planner if (host is not None and fam is not None) else None
    cap = getattr(executor, "capture_at_load", None)

    def one(slot, rows, warm):
        try:
            if cap is not None:
                return cap(slot, rows, warm, planner is not None), None
            return executor.capture(slot, rows, warm), None
        except Exception as e:  # noqa: BLE001 -- one failed size, the family goes on
            return None, e

    if planner is None:
        for slot, (rows, _) in enumerate(order):
            stats, err = one(slot, rows, 0)
            if err is not None:
                if note_failure(rep, rows, err):
                    break
                continue
            note_recorded(rep, rows, int(stats[2]))
        _say(log, rep, rep.line())
        return rep

    group = getattr(host, "group", None)
    if group is not None:
        return _capture_agreed(host, group, fam, executor, order, room, log, rule,
                               reach_from, rep, one)

    for rows, need in order:
        planner.want(fam, rows, need)
    rule_on = bool(rule) and getattr(host, "kv_bytes", None) is not None and not record_all()
    reach = getattr(host, "reach_tokens", None)
    if rule_on and reach_from is not None and reach is not None:
        tokens = int(reach())
        if tokens > 0 and int(reach_from) >= tokens:
            for w in planner.defer(fam):
                rep.left_open.append((int(w[4]), int(w[9]), 0.0, 0.0))
            rep.note = (f"its chunks end past {int(reach_from)} tokens and the KV pool holds "
                        f"{tokens} now; the first such chunk runs eager and asks for a recording")
            _say(log, rep, rep.line(fam))
            return rep
    peak = _peak_line(planner, fam, executor, [r for r, _ in order], log) if rule_on else None
    reuse: set = set()                  # sizes told to the planner as "fits in the pool"
    while True:
        r = int(room()) if room is not None else 1 << 62
        planner.set_kv_bytes(max(0, int(host.kv_bytes())) if rule_on else -1)
        if peak is not None:
            # the bytes each size would add to the shared pool now: its peak above
            # the pool's high-water mark (see POOL_HIGH for when that is low)
            for rr, _ in order:
                planner.want(fam, rr, max(1, int(peak(rr) - POOL_HIGH[0])))
        work = planner.load_next(fam, r)
        nxt = None
        for w in work:
            if w[0] == "capture":
                nxt = w
            elif len(w) > 9 and int(w[9]) != 0:
                rep.left_open.append((int(w[4]), int(w[9]), float(w[10]), float(w[11])))
            else:
                rep.refused.append((int(w[4]), int(w[5]), r))
        if nxt is None:
            break
        req, slot, rows, warm = nxt[1], nxt[3], int(nxt[4]), int(nxt[6])
        planner.hold_events(True)
        try:
            stats, err = one(slot, rows, warm)
        finally:
            planner.hold_events(False)
        if err is not None:
            if _is_oom(err) and _POOL_STILL_RECORDING not in str(err):
                # the size did not fit: a room refusal found by trying. The planner
                # keeps it open for a later request (bytes -1), it is not a failed size
                planner.recording_ready(req, False, 0.0, 0.0, -1, 0.0, 0.0)
                rep.refused.append((rows, -1, r))
                del err
                continue
            planner.recording_ready(req, False, 0.0, 0.0, 0, 0.0, 0.0)
            poisoned = note_failure(rep, rows, err)
            del err
            if poisoned:
                break
            continue
        cap_ms, warm_ms, nbytes, pad_ms, real_ms = stats
        planner.recording_ready(req, True, float(cap_ms), float(warm_ms), int(nbytes),
                                float(pad_ms), float(real_ms))
        note_recorded(rep, rows, int(nbytes))
        if peak is not None:
            POOL_HIGH[0] = max(POOL_HIGH[0], int(peak(rows)))
            continue
        # A smaller size captures into the blocks this recording left in the pool,
        # so its need is known: about nothing. Without this an unmeasured size takes
        # the family's mean bytes -- this recording's -- and is refused for room it
        # does not need (1x B200, 2026-11-17, room 1 GiB: [128, 2048] kept and 256,
        # 512, 1024 refused at 7.34 GiB each).
        for rr, nn in order:
            if rr < rows and nn == 0 and rr not in reuse:
                reuse.add(rr)
                planner.want(fam, rr, 1)
    planner.set_kv_bytes(-1)
    note_capped(rep, planner, fam, order)
    _say(log, rep, rep.line(fam))
    return rep


# What one rank's capture of a size did, as `_capture_agreed` exchanges it.
_CAP_FAILED, _CAP_OK, _CAP_OOM, _CAP_POISONED = 0, 1, 2, 3


def _capture_agreed(host, group, fam, executor, order, room, log, rule, reach_from,
                    rep: LoadReport, one) -> LoadReport:
    """`capture_at_load` under expert parallelism: every rank records the same
    sizes in the same order, with the same warm-up count.

    Rank 0 (``group.lead``) owns the decisions and runs the planner's load
    protocol as on one GPU: its wants, its `load_next`, its worth rule and reach
    check. The other ranks register only the size rank 0 hands out, right
    before they capture it, so their own `load_next` has exactly that one want
    to give. Per size, three small exchanges (`PlannerGroup.gather`): the room
    (the smallest of any rank), rank 0's choice (rows and warm-up count, 0 rows
    to stop), and each rank's outcome. A size that failed on any rank is
    reported failed on every rank, and a rank whose capture succeeded drops it,
    so no rank's table holds a size another rank lacks. The eager price runs of
    the worth rule (`_peak_line`) are forwards too: every rank runs them, in the
    same order, when rank 0 says the rule is on."""
    planner = host.planner
    lead = group.lead
    rule_local = bool(rule) and getattr(host, "kv_bytes", None) is not None and not record_all()
    rule_on = bool(group.from_lead([int(rule_local)])[0])
    if lead:
        for rows, need in order:
            planner.want(fam, rows, need)
    defer = 0
    reach = getattr(host, "reach_tokens", None)
    tokens = 0
    if lead and rule_on and reach_from is not None and reach is not None:
        tokens = int(reach())
        defer = int(tokens > 0 and int(reach_from) >= tokens)
    defer, tokens = group.from_lead([defer, tokens])
    if defer:
        if lead:
            for w in planner.defer(fam):
                rep.left_open.append((int(w[4]), int(w[9]), 0.0, 0.0))
        rep.note = (f"its chunks end past {int(reach_from)} tokens and rank 0's KV pool holds "
                    f"{tokens} now; the family runs eager under EP (no recording while serving)")
        _say(log, rep, rep.line(fam))
        return rep
    peak = _peak_line(planner, fam, executor, [r for r, _ in order], log) if rule_on else None
    need_of = dict(order)
    reuse: set = set()
    while True:
        r = group.minimum(int(room()) if room is not None else 1 << 62)
        rows = warm = 0
        nxt = None
        if lead:
            planner.set_kv_bytes(max(0, int(host.kv_bytes())) if rule_on else -1)
            if peak is not None:
                for rr, _ in order:
                    planner.want(fam, rr, max(1, int(peak(rr) - POOL_HIGH[0])))
            for w in planner.load_next(fam, r):
                if w[0] == "capture":
                    nxt = w
                elif len(w) > 9 and int(w[9]) != 0:
                    rep.left_open.append((int(w[4]), int(w[9]), float(w[10]), float(w[11])))
                else:
                    rep.refused.append((int(w[4]), int(w[5]), r))
            if nxt is not None:
                rows, warm = int(nxt[4]), int(nxt[6])
        rows, warm = group.from_lead([rows, warm])
        if rows == 0:
            break
        if not lead:
            planner.want(fam, rows, need_of.get(rows, 0))
            got = [w for w in planner.load_next(fam, 1 << 62)
                   if w[0] == "capture" and int(w[4]) == rows]
            if not got:
                # Every peer is about to capture `rows`; their warm-ups would wait
                # for this rank in the all-to-all. Stop the load loudly instead.
                raise RuntimeError(
                    f"graph planner family {fam} ({rep.name}): rank {group.rank} could not "
                    f"take the {rows}-row capture rank 0 handed out")
            nxt = got[0]
        req, slot = nxt[1], nxt[3]
        planner.hold_events(True)
        try:
            stats, err = one(slot, rows, warm)
        finally:
            planner.hold_events(False)
        if err is None:
            code = _CAP_OK
        elif _POOL_STILL_RECORDING in str(err):
            code = _CAP_POISONED
        elif _is_oom(err):
            code = _CAP_OOM
        else:
            code = _CAP_FAILED
        codes = [row[0] for row in group.gather([code])]
        if all(c == _CAP_OK for c in codes):
            cap_ms, warm_ms, nbytes, pad_ms, real_ms = stats
            planner.recording_ready(req, True, float(cap_ms), float(warm_ms), int(nbytes),
                                    float(pad_ms), float(real_ms))
            note_recorded(rep, rows, int(nbytes))
            if peak is not None:
                POOL_HIGH[0] = max(POOL_HIGH[0], int(peak(rows)))
            elif lead:
                # as on one GPU: a smaller size reuses this recording's pool blocks
                for rr, nn in order:
                    if rr < rows and nn == 0 and rr not in reuse:
                        reuse.add(rr)
                        planner.want(fam, rr, 1)
            continue
        bad = [p for p, c in enumerate(codes) if c != _CAP_OK]
        if err is None:
            # recorded here, failed on a peer: no rank keeps it
            drop = getattr(executor, "drop", None)
            try:
                if callable(drop):
                    drop(slot)
            except Exception as e:  # noqa: BLE001 -- the planner never names it either way
                (log or logger).info("graph planner family %s: %d rows not freed after a "
                                     "peer's capture failed (%s)", fam, rows, _short(e))
        oom_only = all(c in (_CAP_OK, _CAP_OOM) for c in codes)
        # bytes -1: refused for room (rank 0 keeps the want open), else a failed size
        planner.recording_ready(req, False, 0.0, 0.0, -1 if (oom_only and lead) else 0,
                                0.0, 0.0)
        if err is not None and code == _CAP_OOM:
            rep.refused.append((rows, -1, r))
        elif err is not None:
            note_failure(rep, rows, err)
        else:
            rep.failed.append((rows, f"capture failed on rank(s) {bad}"))
        del err
        if any(c == _CAP_POISONED for c in codes):
            rep.poisoned = True
            break
    if lead:
        planner.set_kv_bytes(-1)
        note_capped(rep, planner, fam, order)
    _say(log, rep, rep.line(fam))
    return rep


def _peak_line(planner, fam, executor, rows, log):
    """Price ``executor``'s eager forward at the smallest and the largest of
    ``rows`` BEFORE any capture (`eager_price`): the ms seed the family's eager
    line (`GraphPlanner.seed`), the peaks of transient memory give ``rows -> bytes``
    linear between them (a capture's private pool holds what the eager forward
    allocates at its peak). None when the executor cannot price."""
    price = getattr(executor, "eager_price", None)
    if not callable(price) or not rows:
        return None
    pts = {}
    for r in sorted({min(rows), max(rows)}):
        try:
            ms, pk = price(int(r))
        except Exception as e:  # noqa: BLE001 -- no price: the rule weighs without it
            (log or logger).info("graph planner family %s: no eager price at %d rows (%s)",
                                 fam, r, _short(e))
            continue
        planner.seed(fam, [], int(r), float(ms))
        pts[int(r)] = max(0, int(pk))
    if not pts:
        return None
    (r0, p0), (r1, p1) = min(pts.items()), max(pts.items())
    if r1 == r0:
        return lambda r: p0 * r / max(1, r0)
    return lambda r: max(0.0, p0 + (p1 - p0) * (r - r0) / (r1 - r0))


def _say(log, rep: LoadReport, line: str) -> None:
    log = log or logger
    # a size the worth rule left open is a decision, not a fault: info
    bad = rep.failed or rep.refused or rep.capped or (not rep.recorded and not rep.left_open)
    (log.warning if bad else log.info)("%s", line)


def new_host(runner):
    """The `PlannerHost` for ``runner``, not started, made BEFORE the load-time
    captures so each family records through the planner (`capture_at_load`); or
    None when there is nothing to plan: no planner in this build, or tensor
    parallelism.

    Under expert parallelism with two or more ranks the host carries a
    `tnd.planner_group.PlannerGroup`: the load-time captures are agreed across
    the ranks, nothing records while serving, and each decode step replays rank
    0's plan, which travels on the convoy (wire v5,
    csrc/distributed/convoy_coordinator.h). An EP group of one rank gets no group, as before wire
    v5: the ordinary host (adaptation on) when no layer exchanges, None for the
    loopback rig whose layers force the exchange. Tensor parallelism (a TP
    group, alone or beside EP) has no channel for the plan yet: no planner, the
    one-bucket rule."""
    try:
        from tnd._paged_core import GraphPlanner
    except ImportError:
        return None
    if getattr(runner, "_tp_group", None) is not None:
        return None
    from tnd import planner_group
    group = planner_group.for_runner(runner)
    gr = getattr(runner, "_graph_runner", None)
    if group is None and gr is not None and getattr(gr, "_collective_forward", False):
        return None                     # TP, or a one-rank EP forward that still exchanges
    model = getattr(runner, "model", None)
    if group is None and getattr(model, "_ep_moes", None) is not None and model._ep_moes():
        return None                     # EP layers that exchange, no group (a rig)
    POOL_HIGH[0] = 0                    # a fresh pool: the probe's graphs were released
    host = PlannerHost(GraphPlanner(), getattr(runner, "max_batch_size", 256))
    host.group = group
    return host


def build_host(runner, host=None):
    """A started `PlannerHost` with the families of ``runner``'s decode graphs
    and of its model, or None when there is nothing to plan (`new_host`, or no
    graphs). ``host``: the one `new_host` made before the captures; the families
    the captures registered there (`capture_at_load`) stay, the rest register
    now.

    No family replays a graph or writes a tensor here: each measures its prices
    in its capture step, under the captures' `torch.inference_mode()`
    (`model_runner.capture_model_owned_graphs`), and registers only stored
    numbers. The registrations still run under inference mode as a cheap guard:
    a replay outside it writes in place into static buffers made under it and
    raises (2026-11-22, the V4 verify families priced here: the planner never
    started)."""
    import torch
    if host is None:
        host = new_host(runner)
    if host is None:
        return None
    gr = getattr(runner, "_graph_runner", None)
    model = getattr(runner, "model", None)
    # A model that refuses the runner's own decode graphs at every context gets no family
    # for them, so no plan routes a step there. (V4 with MTP on request-keyed state no longer
    # refuses: those graphs take the request slots, `CUDAGraphRunner._populate_spec_slots`.)
    ok = getattr(model, "cuda_graph_ok", None)
    runner_graphs = not callable(ok) or bool(ok(1))
    with torch.inference_mode():
        if gr is not None and hasattr(gr, "register_graph_family") and runner_graphs:
            limit = (getattr(model, "graph_ctx_limit", None)
                     if hasattr(model, "cuda_graph_ok") else None)
            gr.register_graph_family(host, limit if limit is not None else 2**31 - 1)
        reg = getattr(model, "register_graph_families", None)
        if callable(reg):
            reg(host)
    if not host.executors:
        return None
    host.start(overlap=bool(getattr(runner, "_overlap_mode", False)))
    import atexit
    atexit.register(host.planner.stop)      # join the planner thread before CUDA tears down
    return host
