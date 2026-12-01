"""Phase timers of a graph recording made while serving.

`graph_pool.capture(..., phases=)` times the calls torch's `cuda.graph.__enter__`
already makes, the body and `__exit__`; V4 `_SelectGraphs._capture` adds its own
spans; `PlannerHost._capture` appends them to its log line; the runner's
`_capture_probe` reads the steps in flight and the host tier. CPU only: every
CUDA call and `torch.cuda.graph` are fakes that advance a controlled clock, so
every time is exact and a busy host cannot move it.
"""
from __future__ import annotations

import logging
import re
import time
from types import SimpleNamespace

import pytest
import torch

from tnd import graph_family as gf
from tnd import graph_pool
from tnd.model_runner import GenerationModelRunner
from tnd.models import deepseek_v4_runner as v4

SYNC_S, FREE_S, HOST_S, EXIT_S, FWD_S = 0.015, 0.030, 0.005, 0.040, 0.010


class Clock:
    """`time.perf_counter` of the modules under test: moves only when a fake
    advances it."""

    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def advance(self, s):
        self.t += s


CLOCK = Clock()


@pytest.fixture(autouse=True)
def _clock(monkeypatch):
    CLOCK.t = 1000.0
    fake = SimpleNamespace(**{k: getattr(time, k) for k in dir(time) if not k.startswith("_")})
    fake.perf_counter = CLOCK
    for mod in (graph_pool, gf, v4):
        monkeypatch.setattr(mod, "time", fake)


class Fakes:
    """CUDA calls of `torch.cuda` for a CPU run: each sleeps a fixed time and
    leaves a mark in ``calls``."""

    def __init__(self):
        self.calls: list = []
        self.reserved = 256 * 2**20
        self.enter_raises = False
        self.seen_wrapped: list = []    # was `torch.cuda.synchronize` swapped, per `__enter__`
        self.reserved_fails_after = None    # `memory_reserved` raises after this many reads
        self.reads = 0
        self.read_cost = 0.0                # seconds one `memory_reserved` read takes

    def synchronize(self, *a, **k):
        self.calls.append("sync")
        CLOCK.advance(SYNC_S)

    def empty_cache(self):
        self.calls.append("free")
        CLOCK.advance(FREE_S)
        self.reserved -= 64 * 2**20

    def host_empty_cache(self):
        self.calls.append("host_free")
        CLOCK.advance(HOST_S)

    def memory_reserved(self, *a):
        self.reads += 1
        CLOCK.advance(self.read_cost)
        if self.reserved_fails_after is not None and self.reads > self.reserved_fails_after:
            raise RuntimeError("allocator stats unavailable")
        return self.reserved


@pytest.fixture
def fk(monkeypatch):
    f = Fakes()
    monkeypatch.setattr(torch.cuda, "synchronize", f.synchronize)
    monkeypatch.setattr(torch.cuda, "empty_cache", f.empty_cache)
    monkeypatch.setattr(torch._C, "_host_emptyCache", f.host_empty_cache, raising=False)
    monkeypatch.setattr(torch.cuda, "memory_reserved", f.memory_reserved)

    class FakeGraph:
        """torch 2.11 `torch.cuda.graph`: sync, free, host free, then capture."""

        def __init__(self, cuda_graph, pool=None, stream=None, **kw):
            pass

        def __enter__(self):
            f.seen_wrapped.append(torch.cuda.synchronize != f.synchronize)
            torch.cuda.synchronize()
            if f.enter_raises:
                raise RuntimeError("capture_begin failed")
            torch.cuda.empty_cache()
            torch._C._host_emptyCache()
            f.calls.append("begin")

        def __exit__(self, *exc):
            f.calls.append("end")
            CLOCK.advance(EXIT_S)
            return False

    monkeypatch.setattr(torch.cuda, "graph", FakeGraph)
    ended: list = []
    monkeypatch.setattr(graph_pool, "end_recording", lambda pool, device=None: ended.append(pool))
    f.ended = ended
    return f


def _originals_back(f):
    return (torch.cuda.synchronize == f.synchronize and torch.cuda.empty_cache == f.empty_cache
            and torch._C._host_emptyCache == f.host_empty_cache)


def _ms(s):
    return pytest.approx(s * 1e3, abs=1e-6)


# ---- 1. each phase in its own field, no work added --------------------------------

def test_capture_times_each_enter_call_in_place(fk):
    ph: dict = {}
    with graph_pool.capture(object(), pool=None, phases=ph):
        fk.calls.append("body")
        CLOCK.advance(0.020)
    assert fk.calls == ["sync", "free", "host_free", "begin", "body", "end"]
    assert fk.seen_wrapped == [True]
    assert ph["sync_ms"] == _ms(SYNC_S) and ph["free_ms"] == _ms(FREE_S)
    assert ph["host_free_ms"] == _ms(HOST_S) and ph["record_ms"] == _ms(0.020)
    assert ph["instantiate_ms"] == _ms(EXIT_S) and ph["enter_ms"] == _ms(0.0)
    assert ph["freed_mib"] == pytest.approx(64.0)
    assert _originals_back(fk)


def test_capture_without_phases_is_unchanged(fk):
    with graph_pool.capture(object()):
        fk.calls.append("body")
    assert fk.calls == ["sync", "free", "host_free", "begin", "body", "end"]
    assert fk.seen_wrapped == [False]


def test_body_raise_restores_and_ends_recording(fk):
    pool = object()
    with pytest.raises(ValueError, match="boom"):
        with graph_pool.capture(object(), pool=pool, phases={}):
            raise ValueError("boom")
    assert _originals_back(fk) and fk.ended == [pool]


def test_enter_raise_restores_and_ends_recording(fk):
    fk.enter_raises = True
    pool = object()
    with pytest.raises(RuntimeError, match="capture_begin failed"):
        with graph_pool.capture(object(), pool=pool, phases={}):
            pass
    assert _originals_back(fk) and fk.ended == [pool]
    assert not graph_pool._SWAP.locked()


def test_held_swap_lock_times_enter_whole(fk):
    ph: dict = {}
    assert graph_pool._SWAP.acquire(blocking=False)
    try:
        with graph_pool.capture(object(), phases=ph):
            pass
    finally:
        graph_pool._SWAP.release()
    assert fk.seen_wrapped == [False]
    assert set(ph) == {"enter_ms", "record_ms", "instantiate_ms"}
    assert ph["enter_ms"] == _ms(SYNC_S + FREE_S + HOST_S)


def test_a_failed_memory_sample_keeps_the_free_timer(fk):
    fk.reserved_fails_after = 1             # the read after `empty_cache` raises
    ph: dict = {}
    with graph_pool.capture(object(), phases=ph):
        fk.calls.append("body")
    assert fk.calls == ["sync", "free", "host_free", "begin", "body", "end"]
    assert ph["free_ms"] == _ms(FREE_S) and ph["freed_mib"] is None
    assert ph["enter_ms"] == _ms(0.0)       # the free time did not move into enter_ms
    assert _originals_back(fk) and not graph_pool._SWAP.locked()


class FakeStream:
    def wait_stream(self, other):
        pass


class FakeEvent:
    def __init__(self, enable_timing=False):
        self.t = None

    def record(self, stream=None):
        self.t = CLOCK()

    def elapsed_time(self, end):
        return (end.t - self.t) * 1e3


def _fake_model():
    def decode(ids, pos, sl, bt, start, select_kmax=None, spec_slots=None):
        CLOCK.advance(FWD_S)
        return torch.zeros(ids.shape[0], 4)
    lm = SimpleNamespace(weight=torch.zeros(1))
    return SimpleNamespace(_decode_paged=decode, _trash_block=0, _spec_trash_slot=0,
                           spec_slots_available=False, _comps=None,
                           _select_faults_host=None, _indexed_ratio=lambda: 4,
                           stack=SimpleNamespace(lm_head=lm))


@pytest.fixture
def v4fk(fk, monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: FakeStream())
    monkeypatch.setattr(torch.cuda, "stream", lambda s: _null())
    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: object())
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (4 * 2**30, 8 * 2**30))
    return fk


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *e):
        return False


def _graphs():
    g = v4._SelectGraphs([4])
    g._pool, g._stream = object(), FakeStream()
    return g


def test_v4_capture_spans_land_once_each(v4fk):
    g, model = _graphs(), _fake_model()
    # a block table that looks like a CUDA tensor, so the allocator reads of
    # `_capture` run (each costs READ_S) while every tensor stays on the CPU
    like = SimpleNamespace(is_cuda=True, device=torch.device("cpu"), shape=(1, 8),
                           dtype=torch.int32)
    READ_S = 0.002
    v4fk.read_cost = READ_S
    key = g.key(4, 64, like)
    ph: dict = {}
    t0 = CLOCK()
    g._capture(model, key, 4, 64, like, phases=ph)
    wall = (CLOCK() - t0) * 1e3
    assert g.phases_at[key] is ph
    assert ph["alloc_ms"] == _ms(0.0)
    assert ph["warm_launch_ms"] == _ms(2 * FWD_S)       # two warm-ups
    assert ph["warm_sync_ms"] == _ms(SYNC_S)            # `_warm`'s own synchronize
    assert ph["sync_ms"] == _ms(SYNC_S)                 # `__enter__`'s
    assert ph["record_ms"] == _ms(FWD_S) and ph["instantiate_ms"] == _ms(EXIT_S)
    assert ph["gpu_warm_ms"] == _ms(2 * FWD_S)
    assert ph["free_gib_before"] == 4.0 and ph["free_gib_after"] == 4.0
    # the two reads around `empty_cache` sit outside its timer, inside `__enter__`
    assert ph["free_ms"] == _ms(FREE_S) and ph["enter_ms"] == _ms(2 * READ_S)
    timed = sum(ph[k] for k in gf.PHASE_SPANS)
    # outside every span: `_capture`'s own two reads (before `_alloc`, after the capture)
    assert wall - timed == _ms(2 * READ_S)
    assert g.capture_ms_at[key] == pytest.approx(wall - READ_S * 1e3, abs=1e-6)
    assert g.warm_ms_at[key] == _ms(READ_S + 2 * FWD_S + SYNC_S)
    assert v4fk.calls.count("sync") == 2               # no synchronize added


# ---- 2. load time is not timed -------------------------------------------------------

def test_load_time_capture_is_not_timed(v4fk):
    g, model = _graphs(), _fake_model()
    lane = v4._LaneFamily(g, model, (64, 8, torch.int32))
    lane.capture_at_load(0, 4, 0, priced=False)
    assert g.phases_at == {} and v4fk.seen_wrapped == [False]
    lane.last_phases = {}
    lane.capture(1, 8, 1)
    assert list(g.phases_at) == [g.key(8, 64, torch.zeros(1, 8, dtype=torch.int32))]
    assert v4fk.seen_wrapped == [False, True]


# ---- 3. the log line keeps its prefix and adds up -----------------------------------

class FakePlanner:
    def __init__(self):
        self.ready: list = []
        self.held: list = []

    def hold_events(self, on):
        self.held.append(on)

    def recording_ready(self, *a):
        self.ready.append(a)


class TimedExec:
    """A family executor that times its recording into ``last_phases``."""

    def __init__(self, raises=False, bad=False):
        self.last_phases = None
        self.raises, self.bad = raises, bad
        self.seen = None

    def capture(self, slot, rows, warm):
        self.seen = self.last_phases
        if self.raises:
            raise RuntimeError("no room")
        CLOCK.advance(0.030)
        self.last_phases.update(warm_sync_ms="bad" if self.bad else 20.0, record_ms=5.0,
                                gpu_warm_ms=2.0)
        return 100.0, 40.0, 2**20, 0.0, 0.0


class PlainExec:
    def capture(self, slot, rows, warm):
        return 100.0, 40.0, 2**20, 0.0, 0.0


PREFIX = re.compile(r"^graph planner: recorded 8 rows in fam \(capture 100 ms, warm-ups 40 ms, "
                    r"the step waited \d+ ms, \+1\.0 MiB; replay pad/real 0\.00/0\.00 ms\)")


def _run(ex, caplog, probe=None):
    pl = FakePlanner()
    host = gf.PlannerHost(pl, 8)
    host.executors[0], host.names[0] = ex, "fam"
    host.probe = probe
    with caplog.at_level(logging.INFO, logger="tnd.graph_family"):
        host._capture(("capture", 7, 0, 3, 8, 0, 1))
    lines = [r.getMessage() for r in caplog.records if r.name == "tnd.graph_family"]
    return host, pl, lines


def _probe():
    n = {"k": 0}

    def probe():
        n["k"] += 1
        return {"inflight": [{"slot": 0, "n": 40, "npf": 1, "done": False}],
                "tier": {"register_s": 1.0 * n["k"], "fault_s": 0.5, "chunks": 2 * n["k"]}}
    return probe


def test_line_prefix_fields_and_sum(caplog):
    ex = TimedExec()
    host, pl, lines = _run(ex, caplog, _probe())
    (line,) = lines
    assert PREFIX.match(line)
    assert " phases: warm_sync_ms=20.0 record_ms=5.0 other_ms=" in line
    assert " in flight: [40 rows/1 prompt/running]" in line
    assert " tier: register +1.00 s, fault +0.00 s, chunks +2" in line
    assert "the step waited 30 ms" in line and "other_ms=5.0" in line   # 30 - 20 - 5
    assert host.stalls[-1][2] == _ms(0.030)
    assert pl.ready == [(7, True, 100.0, 40.0, 2**20, 0.0, 0.0)]
    assert ex.seen == {"warm_sync_ms": 20.0, "record_ms": 5.0, "gpu_warm_ms": 2.0}
    assert ex.last_phases is None and pl.held == [True, False]


def test_untimed_executor_logs_todays_line(caplog):
    host, pl, lines = _run(PlainExec(), caplog, _probe())
    stall = host.stalls[-1][2]
    assert lines == ["graph planner: recorded 8 rows in fam (capture 100 ms, warm-ups 40 ms, "
                     f"the step waited {stall:.0f} ms, +1.0 MiB; replay pad/real 0.00/0.00 ms)"]
    assert not hasattr(host.executors[0], "last_phases")


def test_failed_capture_clears_phases_and_reports_once(caplog):
    ex = TimedExec(raises=True)
    host, pl, lines = _run(ex, caplog, _probe())
    assert ex.seen == {} and ex.last_phases is None
    assert pl.ready == [(7, False, 0.0, 0.0, 0, 0.0, 0.0)] and pl.held == [True, False]


def test_failing_probe_and_bad_reads_fail_open(caplog):
    def boom():
        raise RuntimeError("probe")
    ex = TimedExec(bad=True)
    host, pl, lines = _run(ex, caplog, boom)
    (line,) = lines
    assert PREFIX.match(line)
    assert line.endswith(" phases: n/a in flight: n/a tier: n/a")
    assert pl.ready == [(7, True, 100.0, 40.0, 2**20, 0.0, 0.0)]
    assert ex.last_phases is None


def test_malformed_probe_reading_fails_open(caplog):
    host, pl, lines = _run(TimedExec(), caplog, lambda: {"inflight": [{"n": 1}], "tier": None})
    (line,) = lines
    assert " in flight: n/a tier: n/a" in line and " phases: warm_sync_ms=20.0" in line
    assert len(pl.ready) == 1


# ---- 4. the probe and every absent state --------------------------------------------

class Ev:
    def __init__(self, done):
        self.done = done

    def query(self):
        if self.done is None:
            raise RuntimeError("no device")
        return self.done


def test_probe_without_pending_or_tier():
    r = SimpleNamespace(kv_host_tier=None)
    assert GenerationModelRunner._capture_probe(r) == {"inflight": [], "tier": {}}


def test_probe_reads_pending_steps_and_tier():
    lazy = SimpleNamespace(counters={"register_s": 1.5, "fault_s": 0.25, "chunks": 3,
                                     "sync_waits": 9})
    tier = SimpleNamespace(spaces=[SimpleNamespace(lazy=None), SimpleNamespace(lazy=lazy)])
    r = SimpleNamespace(kv_host_tier=tier, _async_pending={
        1: ([], 5, Ev(False), 0, None, None, None),
        0: ([], 40, Ev(True), 2, None, None, None),
        2: ([], 1, Ev(None), 0, None, None, None)})
    out = GenerationModelRunner._capture_probe(r)
    assert out["inflight"] == [{"slot": 0, "n": 40, "npf": 2, "done": True},
                               {"slot": 1, "n": 5, "npf": 0, "done": False},
                               {"slot": 2, "n": 1, "npf": 0, "done": None}]
    assert out["tier"] == {"register_s": 1.5, "fault_s": 0.25, "chunks": 3}


def test_probe_tier_with_no_lazy_space_and_unreadable_tier():
    r = SimpleNamespace(kv_host_tier=SimpleNamespace(spaces=[SimpleNamespace(lazy=None)]))
    assert GenerationModelRunner._capture_probe(r)["tier"] == {
        "register_s": 0.0, "fault_s": 0.0, "chunks": 0}
    r = SimpleNamespace(kv_host_tier=SimpleNamespace())          # no `spaces`
    assert GenerationModelRunner._capture_probe(r)["tier"] is None
