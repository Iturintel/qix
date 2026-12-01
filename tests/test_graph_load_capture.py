"""Load-time captures through the graph planner.

`tnd.graph_family.capture_at_load` records one family's sizes one at a time: with a
planner through want -> load_next -> capture -> recording_ready(ok); without one in
the family's own order. CPU only: the executor is a fake whose capture can raise.
The planner is the real C++ one (`tnd._paged_core.GraphPlanner`, host build).
"""
from __future__ import annotations

import logging
import os
import sys
import types

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

from test_graph_planner_api import planner_module  # noqa: E402

from tnd import graph_family as gf  # noqa: E402


class FakeFamily:
    """An executor: D_b = 10 + 0.15 b, rho 0.05; ``fail``: sizes whose capture raises;
    ``nbytes``: bytes a capture reports."""

    def __init__(self, fail=(), nbytes=100, msg="operation not permitted when stream is capturing"):
        self.fail = set(fail)
        self.nbytes = nbytes
        self.msg = msg
        self.calls = []                 # (slot, rows, warm, priced)
        self.slots = {}

    def capture_at_load(self, slot, rows, warm, priced):
        self.calls.append((slot, rows, warm, priced))
        if rows in self.fail:
            raise RuntimeError(self.msg)
        self.slots[slot] = rows
        D = 10.0 + 0.15 * rows
        return 100.0, 40.0, self.nbytes, D, D + 0.05 * rows

    def capture(self, slot, rows, warm):
        return self.capture_at_load(slot, rows, warm, False)[:3] + (0.0, 0.0)

    def drop(self, slot):
        self.slots.pop(slot, None)


@pytest.fixture(autouse=True)
def _clean():
    gf.NEED.clear()
    gf.POISON.clear()
    yield
    gf.NEED.clear()
    gf.POISON.clear()


def _host(pc, ex, name="fake", max_rows=8):
    host = gf.PlannerHost(pc.GraphPlanner(), max_rows)
    fam = host.add_family(ex, name, "decode", 16384, 1, max_rows)
    host.planner.seed(fam, [], 1, 80.0)
    host.planner.seed(fam, [], max_rows, 80.0)
    return host, fam


def test_a_raising_size_leaves_the_others_registered_and_its_plan_is_a_cover(caplog):
    pc = planner_module()
    ex = FakeFamily(fail={2})
    host, fam = _host(pc, ex)
    with caplog.at_level(logging.INFO, logger="tnd.graph_family"):
        rep = gf.capture_at_load(host, fam, "fake", ex, [(8, 0), (4, 0), (2, 0), (1, 0)],
                                 room=lambda: 1 << 40)
    assert sorted(r for r, _ in rep.recorded) == [1, 4, 8]
    assert [r for r, _ in rep.failed] == [2]
    assert "operation not permitted" in rep.failed[0][1]
    assert not rep.refused and not rep.poisoned
    # the planner holds exactly the three that captured, in the executor's slots
    assert sorted(host.planner.slot_rows(fam, s) for s in ex.slots) == [1, 4, 8]
    host.planner.start(threaded=False)
    route, slots, rec_up, _, _ = host.planner.plan(fam, 2)
    assert route == gf.COVER and slots, "the failed size replays the others, not eager"
    assert all(host.planner.slot_rows(fam, s) in (1, 4, 8) for s in slots)
    assert "graph planner family 0 (fake): recorded rows [1, 4, 8]" in caplog.text
    assert "capture failed 2 (RuntimeError" in caplog.text


def test_a_short_room_records_what_the_planner_chose(caplog):
    pc = planner_module()
    ex = FakeFamily(nbytes=100)
    host, fam = _host(pc, ex)
    # the 8 needs 500 B (measured on the probe), the others 100; the room starts at
    # 250 and each capture takes its 100
    gf.NEED["fake"] = {8: 500, 4: 100, 2: 100, 1: 100}
    left = [250]

    def room():
        return left[0]

    real = ex.capture_at_load

    def take(slot, rows, warm, priced):
        out = real(slot, rows, warm, priced)
        left[0] -= out[2]
        return out

    ex.capture_at_load = take
    with caplog.at_level(logging.INFO, logger="tnd.graph_family"):
        rep = gf.capture_at_load(host, fam, "fake", ex, [(8, 0), (4, 0), (2, 0), (1, 0)], room)
    # the 4 first (it covers every row count), not the 8; the 8 never attempted
    assert [c[1] for c in ex.calls] == [4, 2]
    assert [r for r, _, _ in rep.refused] == [8, 1]
    assert rep.refused[0][1] == 500 and rep.refused[0][2] == 250
    assert ex.calls[0][2] == 0 and ex.calls[1][2] == 1, "warm once the family holds one"
    assert "refused for room 1 (needs" in caplog.text and "8 (needs" in caplog.text


def test_an_out_of_memory_size_is_refused_for_room_and_smaller_sizes_reuse_the_pool(caplog):
    """1x B200, 2026-11-17, room capped at 1 GiB: a family kept [128, 2048] and refused
    256, 512, 1024 at "7.34 GiB" each. Two rules fix it: a capture that runs out of
    memory is a room refusal (not a failed size), and a size smaller than one already
    recorded needs about nothing, whatever the first recording took."""
    pc = planner_module()
    ex = FakeFamily(nbytes=2000)         # a capture reports 2,000 B of pool growth: over the room
    host, fam = _host(pc, ex)
    real = ex.capture_at_load

    def take(slot, rows, warm, priced):
        if rows == 8:
            raise RuntimeError("CUDA out of memory. Tried to allocate 7.34 GiB")
        return real(slot, rows, warm, priced)

    ex.capture_at_load = take
    with caplog.at_level(logging.INFO, logger="tnd.graph_family"):
        # no need is known (no probe ran); the room is 1,000 B throughout
        rep = gf.capture_at_load(host, fam, "fake", ex, [(8, 0), (4, 0), (2, 0), (1, 0)],
                                 room=lambda: 1000)
    assert sorted(r for r, _ in rep.recorded) == [1, 2, 4], "2 and 1 reuse the 4's blocks"
    assert rep.refused == [(8, -1, 1000)] and not rep.failed
    assert "8 (out of memory at capture, room" in caplog.text
    host.planner.start(threaded=False)
    route, slots, _, _, _ = host.planner.plan(fam, 8)
    assert route == gf.COVER and [host.planner.slot_rows(fam, s) for s in slots] == [4, 4]


def test_without_a_planner_every_size_in_order_and_a_failure_costs_one(caplog):
    ex = FakeFamily(fail={4})
    with caplog.at_level(logging.INFO, logger="tnd.graph_family"):
        rep = gf.capture_at_load(None, None, "lane", ex, [(8, 0), (4, 0), (2, 0)])
    assert [(r, w, p) for _, r, w, p in ex.calls] == [(8, 0, False), (4, 0, False), (2, 0, False)]
    assert [r for r, _ in rep.recorded] == [8, 2]
    assert [r for r, _ in rep.failed] == [4]
    assert gf.NEED["lane"] == {8: 100, 2: 100}, "the probe's bytes reach the real pass"
    assert "graph family (lane, no planner): recorded rows [2, 8]" in caplog.text


def test_a_pool_left_recording_stops_the_family_and_is_kept():
    ex = FakeFamily(fail={4}, msg="beginAllocateToPool: already recording to mempool_id (0, 3)")
    rep = gf.capture_at_load(None, None, "lane", ex, [(8, 0), (4, 0), (2, 0)])
    assert rep.poisoned and [r for _, r, _, _ in ex.calls] == [8, 4]
    assert gf.POISON and "lane rows=4" in gf.POISON[0]
    from tnd.model_runner import _family_poison_reason
    assert "Refusing to serve" in _family_poison_reason()


def test_a_poisoned_planner_family_reports_the_failure_and_stops():
    pc = planner_module()
    ex = FakeFamily(fail={4}, msg="already recording to mempool_id")
    host, fam = _host(pc, ex)
    rep = gf.capture_at_load(host, fam, "fake", ex, [(8, 0), (4, 0), (2, 0)], room=lambda: 1 << 40)
    assert rep.poisoned
    assert [r for _, r, _, _ in ex.calls] == [8, 4]
    host.planner.start(threaded=False)
    assert [host.planner.slot_rows(fam, s) for s in range(4)] == [8, 0, 0, 0]


def test_capture_model_owned_graphs_hands_the_host_to_a_method_that_takes_it():
    from tnd.model_runner import capture_model_owned_graphs
    got = []
    model = types.SimpleNamespace(
        capture_prefill_graphs=lambda host=None: got.append(("prefill", host)),
        capture_select_graphs=lambda: got.append(("select", None)))
    capture_model_owned_graphs(model, "HOST")
    assert got == [("prefill", "HOST"), ("select", None)]


def test_capture_room_is_the_growers_floor():
    from tnd.kv_growth import Grower
    g = Grower.__new__(Grower)
    g.keep, g.transient, g.util, g.keep_util_share = 2 << 30, 3 << 30, 0.9, True
    gib = 1 << 30
    # kept share: free + cache - transient - 10 % of the GPU
    assert g.capture_room(20 * gib, 5 * gib, 100 * gib) == 25 * gib - 3 * gib - 10 * gib
    # not kept (auto-config): free + cache - the prompt-step margin
    assert g.capture_room(20 * gib, 5 * gib, 100 * gib, keep_util_share=False) == 23 * gib
    assert g.keep_util_share is True, "the override does not stick"
