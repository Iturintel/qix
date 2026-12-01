"""`tests/test_graph_planner_ep.py`'s two-rank load, with the real C++ planner
(`tnd._paged_core.GraphPlanner`, host build). Not a core test: it skips without a
build (CORE_TESTS.txt files must not skip).

Checks the part the fake cannot: a rank other than 0 registers only the size
rank 0 hands out, and the real `load_next` then gives it exactly that size.
"""
from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

from test_graph_planner_api import planner_module  # noqa: E402
from test_graph_planner_ep import FakeExecutor, _clean, _gathers, _run_ranks  # noqa: E402,F401

from tnd import graph_family as gf  # noqa: E402
from tnd.planner_group import PlannerGroup  # noqa: E402


def _host(pc, rank, gather, room):
    g = pc.GraphPlanner()
    fam = g.add_family("decode", 1 << 20, 1, 64, adapt=False)
    host = gf.PlannerHost(g, 64)
    host.group = PlannerGroup(rank, 2, gather)
    host.room = (lambda: room)
    return host, fam


def test_real_planners_record_the_same_sizes_in_the_same_order():
    pc = planner_module()
    g = _gathers(2)
    (h0, f0), (h1, f1) = _host(pc, 0, g[0], 100), _host(pc, 1, g[1], 50)
    assert f0 == f1 == 0
    ex = [FakeExecutor(), FakeExecutor(oom={2})]
    _run_ranks([h0, h1], ex, [(8, 60), (4, 20), (2, 10), (1, 5)])
    assert ex[0].captures == ex[1].captures
    assert [r for r, _ in ex[0].captures] == [4, 2, 1]
    for h in (h0, h1):
        h.planner.start(False)
    rows = [sorted(r for r in (h.planner.slot_rows(0, s) for s in range(64)) if r)
            for h in (h0, h1)]
    assert rows[0] == rows[1] == [1, 4]
