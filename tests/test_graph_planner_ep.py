"""The graph planner under expert parallelism, at load
§10.11; §3.3).

Every EP rank must capture the same recordings in the same order: a capture's
warm-ups enter the MoE all-to-all. `graph_family.capture_at_load` with a
`PlannerGroup` lets rank 0 take every decision that changes the recording set and
every rank follow it. These tests run two simulated ranks in two threads, each
with its own planner whose prices, room and capture outcomes differ, and check
that both end with the same recordings, captured in the same order with the same
warm-up count.

CPU only. The planner is a small Python fake of the `GraphPlanner` load protocol
(`want`, `load_next`, `recording_ready`): it picks the open want its own prices
favour, so two ranks left alone would capture in different orders.
"""
from __future__ import annotations

import os
import sys
import threading
import types

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

from tnd import graph_family as gf  # noqa: E402
from tnd import planner_group  # noqa: E402
from tnd.planner_group import PlannerGroup  # noqa: E402


class FakePlanner:
    """The load protocol of `GraphPlanner`, one family. `prices[rows]`: what this
    rank's planner thinks recording `rows` saves; the most saving open want that
    fits the room is handed out first (ties: more rows)."""

    def __init__(self, prices):
        self.prices = dict(prices)
        self.wants = {}            # rows -> [need, state]
        self.slots = {}            # slot -> rows (recorded)
        self.reqs = {}             # req -> (rows, slot)
        self.next_req = 1
        self.adapt = True
        self.deferred = []

    def want(self, fam, rows, need=0):
        w = self.wants.get(int(rows))
        if w is None:
            self.wants[int(rows)] = [int(need), "open"]
        else:
            w[0] = int(need)

    def set_kv_bytes(self, kv):
        pass

    def hold_events(self, on):
        pass

    def set_adapt(self, on):
        self.adapt = bool(on)

    def seed(self, *a):
        pass

    def defer(self, fam):
        out = []
        for rows, w in self.wants.items():
            if w[1] == "open":
                w[1] = "deferred"
                out.append(("refused", 0, fam, 255, rows, w[0], 0, 0, [], 3, 0.0, 0.0))
        self.deferred = [o[4] for o in out]
        return out

    def load_next(self, fam, room):
        if self.reqs:
            return []
        out, cand = [], []
        for rows, w in sorted(self.wants.items()):
            if w[1] != "open":
                continue
            if w[0] > room:
                w[1] = "noroom"
                out.append(("refused", 0, fam, 255, rows, w[0], 0, 0, [], 0, 0.0, 0.0))
                continue
            cand.append(rows)
        if not cand:
            return out
        best = max(cand, key=lambda r: (self.prices.get(r, 0.0), r))
        slot = next(s for s in range(64) if s not in self.slots and
                    all(s != v[1] for v in self.reqs.values()))
        req = self.next_req
        self.next_req += 1
        self.reqs[req] = (best, slot)
        self.wants[best][1] = "inflight"
        warm = 1 if self.slots else 0
        out.append(("capture", req, fam, slot, best, self.wants[best][0], warm, 0, [], 0, 0.0, 0.0))
        return out

    def recording_ready(self, req, ok, cap_ms, warm_ms, nbytes, pad_ms, real_ms):
        rows, slot = self.reqs.pop(req)
        if ok:
            self.slots[slot] = rows
            self.wants[rows][1] = "recorded"
        else:
            self.wants[rows][1] = "noroom" if nbytes < 0 else "failed"

    def recorded(self):
        return sorted(self.slots.values())


class FakeExecutor:
    """Records each capture; raises an out-of-memory error for `oom` sizes."""

    def __init__(self, oom=()):
        self.oom = set(oom)
        self.captures = []         # (rows, warm) in order
        self.dropped = []

    def capture_at_load(self, slot, rows, warm, priced):
        self.captures.append((int(rows), int(warm)))
        if int(rows) in self.oom:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return 1.0, 0.0, 10, 0.0, 0.0

    def drop(self, slot):
        self.dropped.append(int(slot))


def _gathers(world):
    """An in-process all-gather for `world` threads (a `PlannerGroup` gather)."""
    barrier = threading.Barrier(world, timeout=10)
    box = [None] * world

    def make(rank):
        def gather(values):
            box[rank] = list(values)
            barrier.wait()
            out = [list(v) for v in box]
            barrier.wait()
            return out
        return gather
    return [make(r) for r in range(world)]


def _host(rank, world, gather, prices, room, kv_bytes=None, reach=None):
    planner = FakePlanner(prices)
    host = gf.PlannerHost(planner, 256)
    host.group = PlannerGroup(rank, world, gather)
    host.room = (lambda: room)
    host.kv_bytes = kv_bytes
    host.reach_tokens = reach
    return host


def _run_ranks(hosts, executors, wants, reach_from=None):
    reps, errs = [None] * len(hosts), [None] * len(hosts)

    def drive(r):
        try:
            reps[r] = gf.capture_at_load(hosts[r], 0, "decode lane", executors[r], wants,
                                         room=hosts[r].room, reach_from=reach_from)
        except BaseException as e:  # noqa: BLE001 -- surfaced below
            errs[r] = e

    th = [threading.Thread(target=drive, args=(r,)) for r in range(len(hosts))]
    for t in th:
        t.start()
    for t in th:
        t.join(30)
    assert all(e is None for e in errs), errs
    return reps


@pytest.fixture(autouse=True)
def _clean():
    gf.NEED.clear()
    gf.POISON.clear()
    gf.POOL_HIGH[0] = 0
    yield
    gf.NEED.clear()
    gf.POISON.clear()
    gf.POOL_HIGH[0] = 0


def test_two_ranks_with_different_prices_record_the_same_sizes_in_the_same_order():
    # Rank 0's planner favours 8, 2, 4, 1; rank 1's favours 1, 4, 2, 8. Rank 1 has
    # less room (8 rows needs 60, only rank 0 has room for it), and its 2-row
    # capture runs out of memory.
    wants = [(8, 60), (4, 20), (2, 10), (1, 5)]
    g = _gathers(2)
    hosts = [_host(0, 2, g[0], {8: 4.0, 2: 3.0, 4: 2.0, 1: 1.0}, room=100),
             _host(1, 2, g[1], {1: 4.0, 4: 3.0, 2: 2.0, 8: 1.0}, room=50)]
    ex = [FakeExecutor(), FakeExecutor(oom={2})]
    reps = _run_ranks(hosts, ex, wants)

    # The same captures, in rank 0's order, with rank 0's warm-up count.
    assert ex[0].captures == ex[1].captures == [(2, 0), (4, 0), (1, 1)]
    # The same recordings: 8 refused for the smallest room, 2 failed on rank 1.
    assert hosts[0].planner.recorded() == hosts[1].planner.recorded() == [1, 4]
    # Rank 0 recorded 2 and then dropped it, so its table never names it.
    assert len(ex[0].dropped) == 1 and ex[1].dropped == []
    assert [r for r, _ in reps[0].recorded] == [r for r, _ in reps[1].recorded] == [4, 1]
    assert (8, 60, 50) in reps[0].refused


def test_rank_zero_decides_to_leave_a_family_for_later():
    # The worth rule's reach check: rank 0's KV pool holds 1,000 tokens, too few
    # for this family's chunks (they end past 4,096), rank 1's holds 100,000.
    # Rank 0 decides; neither rank captures anything.
    os.environ["TND_GRAPH_RECORD_ALL"] = "0"
    try:
        wants = [(256, 10), (128, 5)]
        g = _gathers(2)
        hosts = [_host(0, 2, g[0], {256: 2.0, 128: 1.0}, room=100, kv_bytes=lambda: 1 << 30,
                       reach=lambda: 1000),
                 _host(1, 2, g[1], {256: 2.0, 128: 1.0}, room=100, kv_bytes=lambda: 1 << 30,
                       reach=lambda: 100_000)]
        ex = [FakeExecutor(), FakeExecutor()]
        _run_ranks(hosts, ex, wants, reach_from=4096)
    finally:
        del os.environ["TND_GRAPH_RECORD_ALL"]
    assert ex[0].captures == ex[1].captures == []
    assert sorted(hosts[0].planner.deferred) == [128, 256]


def test_one_rank_group_needs_no_exchange():
    # The world-1 loopback rig: same code path, the gather is never called.
    def never(values):
        raise AssertionError("a world of one has no peer to gather from")
    host = _host(0, 1, never, {4: 2.0, 1: 1.0}, room=100)
    ex = FakeExecutor()
    rep = gf.capture_at_load(host, 0, "decode", ex, [(4, 1), (1, 1)], room=host.room)
    assert ex.captures == [(4, 0), (1, 1)]
    assert [r for r, _ in rep.recorded] == [4, 1]


def test_start_turns_adaptation_off_under_ep():
    planner = FakePlanner({})
    planner.use_cuda_events = lambda: False
    planner.set_overlap = lambda on: None
    planner.start = lambda: None
    planner.costs = lambda fam: {}
    host = gf.PlannerHost(planner, 8)
    host.group = PlannerGroup(0, 2, lambda v: [v, v])
    host.start()
    assert planner.adapt is False


# --- new_host: which runners get a planner -------------------------------------------

class _Dispatcher:
    def __init__(self, world, rank):
        self._w, self._r = world, rank

    def world_size(self):
        return self._w

    def rank(self):
        return self._r


def _runner(collective, dispatcher=None, tp=None):
    gr = types.SimpleNamespace(_collective_forward=collective)
    return types.SimpleNamespace(_graph_runner=gr, _ep_dispatcher=dispatcher, _tp_group=tp,
                                 model=types.SimpleNamespace(), max_batch_size=64,
                                 device="cpu")


@pytest.fixture
def fake_core(monkeypatch):
    """A `tnd._paged_core` with a GraphPlanner, and a gather that needs no device."""
    mod = types.ModuleType("tnd._paged_core")
    mod.GraphPlanner = lambda: FakePlanner({})
    monkeypatch.setitem(sys.modules, "tnd._paged_core", mod)
    monkeypatch.setattr(planner_group, "_dispatcher_gather",
                        lambda d, world, device: (lambda v: [v] * world))
    return mod


def test_new_host_under_an_ep_collective_forward(fake_core):
    host = gf.new_host(_runner(True, _Dispatcher(4, 2)))
    assert host is not None
    assert host.group is not None
    assert (host.group.rank, host.group.world) == (2, 4)
    assert not host.group.lead


def test_new_host_refuses_tensor_parallelism(fake_core):
    # A collective forward with no EP dispatcher is TP: no planner (out of scope).
    assert gf.new_host(_runner(True)) is None
    # TP beside EP: still none, the plan has no TP channel.
    assert gf.new_host(_runner(True, _Dispatcher(2, 0), tp=object())) is None


def test_a_world_of_one_rank_keeps_the_single_gpu_planner(fake_core):
    # TND_EP_WORLD_SIZE=1 on one GPU: no peer, so no group and adaptation stays on.
    assert planner_group.for_runner(_runner(False, _Dispatcher(1, 0))) is None
    host = gf.new_host(_runner(False, _Dispatcher(1, 0)))
    assert host is not None and host.group is None
    # A world of two gets a group.
    host2 = gf.new_host(_runner(True, _Dispatcher(2, 1)))
    assert host2 is not None and host2.group is not None and host2.group.world == 2


def test_new_host_on_one_gpu_has_no_group(fake_core):
    host = gf.new_host(_runner(False))
    assert host is not None and host.group is None
