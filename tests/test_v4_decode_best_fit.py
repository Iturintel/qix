"""V4 selecting decode steps execute the graph planner's plan (CPU).

§10.6. The C++ planner chooses, per step, the
recordings a decode part replays; `_decode_rows` only executes the plan it is
handed (`tnd.graph_family.StepPlan`). These tests hand it explicit plans -- real
StepPlan bytes, no planner -- and check the SAME RESULT law: a split, a single
padded replay and the eager step give identical outputs. The harness is
`test_v4_select_graphs_ep.py`'s: real toy V4MoE layers, attention stubbed, the
bank's CUDA steps replaced by eager runs of the same static buffers.
"""
from __future__ import annotations

import os
import struct
import sys
import types

import pytest

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "..", "python"))
sys.path.insert(0, _HERE)
torch = pytest.importorskip("torch")

from test_ep_v4_lockstep import _batch  # noqa: E402
from test_v4_select_graphs_ep import _CTX, _model, rec, v4  # noqa: E402,F401

_W = 16384 // 4                     # lane width of a 13k context
_LANE = 7                           # the planner family id the tests give the lane


def make_plan(*, decode_fam=0xFF, decode_n=0, route=0, rec=(), rec_up=0xFF, alt=0, flags=1,
              rows=(), prefill_route=0, prefill_ring=-1, verify_fam=0xFF, verify_n=0,
              verify_route=1, verify_rec=(), verify_rec_up=0xFF, verify_ring=-1):
    """`tnd.graph_family.StepPlan` from packed bytes, as the batch assembler writes
    them (graph_planner.h). ``rows``: ``(start, len, fam, kind, route, rec, rec_up)``.
    The ``verify_*`` fields: the step's verify part (none by default)."""
    from tnd import graph_family as gf

    def entry(route_, rec_, up_, alt_):
        r8 = bytes(rec_) + b"\xff" * (8 - len(rec_))
        return struct.pack("<BBBB8sf", min(route_, 1), len(rec_), up_, alt_, r8, 0.0)

    raw = struct.pack("<IBBBBhhHBB16sffi", 1, decode_fam, route, flags, prefill_route, -1,
                      prefill_ring, len(rows), 0, 0xFF, entry(route, rec, rec_up, alt), 0.0,
                      0.0, decode_n) + struct.pack(
        "<fhHBBBB8s", 0.0, verify_ring, verify_n, verify_fam, verify_route, len(verify_rec),
        verify_rec_up, bytes(verify_rec) + b"\xff" * (8 - len(verify_rec)))
    rr = b"".join(struct.pack("<iihBBB3x16s", s, n, i, f, k, ro, entry(ro, rc, up, ro))
                  for i, (s, n, f, k, ro, rc, up) in enumerate(rows))
    return gf.StepPlan(raw, rr, None)


def _rows(n):
    return _batch([(1, 13_000 - i, False) for i in range(n)], n)


def _lane(R, m, slots):
    """Register the model's lane width as planner family `_LANE` with
    ``slots``: slot -> batch bucket (what `_SelectGraphs.register` does with a
    real planner)."""
    g = m._select_graphs
    lane = R._LaneFamily(g, m, (_W, 4, torch.int32))
    lane.fam = _LANE
    lane.slots = dict(slots)
    g.lanes[_LANE] = lane
    return g


def test_a_split_plan_equals_one_eager_step(rec, v4):
    a, b = _model(v4, ep=False), _model(v4, ep=False)
    g = _lane(v4, a, {0: 1, 1: 2, 2: 4, 3: 8})
    tok, pos, slots, bt, _, _ = _rows(5)
    a._step_plan = make_plan(decode_fam=_LANE, decode_n=5, route=1, rec=(2, 0), rec_up=3, alt=0)
    from tnd.graph_fit import GRAPH_HITS
    GRAPH_HITS.reset()
    got = a._decode_step(tok, pos, slots, bt, _CTX)
    want = b._decode_paged(tok, pos, slots, bt, _CTX)
    torch.testing.assert_close(got, want)
    assert g.replays == 2
    assert GRAPH_HITS.summary()["decode"]["graph"] == 1


def test_a_padded_plan_and_the_eager_route_give_the_same_tokens(rec, v4):
    a, b, c = _model(v4, ep=False), _model(v4, ep=False), _model(v4, ep=False)
    tok, pos, slots, bt, _, _ = _rows(5)
    ga = _lane(v4, a, {0: 1, 1: 2, 2: 4, 3: 8})
    a._step_plan = make_plan(decode_fam=_LANE, decode_n=5, route=1, rec=(3,), rec_up=3)
    pad = a._decode_step(tok, pos, slots, bt, _CTX)
    assert ga.replays == 1
    gb = _lane(v4, b, {0: 1, 1: 2, 2: 4, 3: 8})
    b._step_plan = make_plan(decode_fam=_LANE, decode_n=5, route=0, rec=(3,), rec_up=3, alt=1)
    eager = b._decode_step(tok, pos, slots, bt, _CTX)
    assert gb.replays == 0
    torch.testing.assert_close(pad, eager)
    torch.testing.assert_close(pad, c._decode_paged(tok, pos, slots, bt, _CTX))


def test_the_explored_option_runs_as_handed(rec, v4):
    """NO LOCK-IN is the planner's: the plan's route is already the flipped one
    (rec_up here), and the step replays exactly that."""
    a = _model(v4, ep=False)
    g = _lane(v4, a, {0: 1, 1: 2, 2: 4, 3: 8})
    tok, pos, slots, bt, _, _ = _rows(5)
    a._step_plan = make_plan(decode_fam=_LANE, decode_n=5, route=2, rec=(2, 0), rec_up=3,
                             flags=3)
    a._decode_step(tok, pos, slots, bt, _CTX)
    assert g.replays == 1


def test_past_the_largest_bucket_the_plan_splits(rec, v4):
    a, b = _model(v4, ep=False), _model(v4, ep=False)
    g = _lane(v4, a, {0: 1, 1: 2, 2: 4, 3: 8})
    tok, pos, slots, bt, _, _ = _rows(11)
    a._step_plan = make_plan(decode_fam=_LANE, decode_n=11, route=1, rec=(3, 2))
    got = a._decode_step(tok, pos, slots, bt, _CTX)
    torch.testing.assert_close(got, b._decode_paged(tok, pos, slots, bt, _CTX))
    assert g.replays == 2


def test_without_a_plan_the_smallest_bucket_that_holds_it(rec, v4):
    """No planner (or the plan was made for other rows): one padded replay of the
    smallest bucket that holds the batch, eager past the largest -- the rule
    before the planner."""
    a = _model(v4, ep=False)
    g = a._select_graphs
    tok, pos, slots, bt, _, _ = _rows(5)
    a._decode_step(tok, pos, slots, bt, _CTX)
    assert g.replays == 1
    a._step_plan = make_plan(decode_fam=_LANE, decode_n=4, route=1, rec=(3,))   # not these rows
    _lane(v4, a, {3: 8})
    a._decode_step(tok, pos, slots, bt, _CTX)
    assert g.replays == 2
    tok, pos, slots, bt, _, _ = _rows(11)
    a._step_plan = None
    a._decode_step(tok, pos, slots, bt, _CTX)
    assert g.replays == 2


def test_a_plan_for_another_family_runs_eagerly(rec, v4):
    """The plan's family is not one of this model's lane widths (the runner's own
    decode graphs, or no family holds the context): the decode rows run eagerly."""
    a = _model(v4, ep=False)
    g = _lane(v4, a, {3: 8})
    tok, pos, slots, bt, _, _ = _rows(5)
    a._step_plan = make_plan(decode_fam=0xFF, decode_n=5)
    a._decode_step(tok, pos, slots, bt, _CTX)
    assert g.replays == 0


def test_under_ep_nothing_splits(rec, v4):
    """Under the convoy a replay must dispatch exactly the batch's rows on every
    rank; 5 rows fit no bucket exactly, so the step stays eager (unchanged)."""
    a = _model(v4)
    g = _lane(v4, a, {0: 1, 1: 2, 2: 4, 3: 8})
    tok, pos, slots, bt, _, _ = _rows(5)
    a._step_plan = make_plan(decode_fam=_LANE, decode_n=5, route=1, rec=(2, 0))
    a._decode_step(tok, pos, slots, bt, _CTX)
    assert g.replays == 0


def test_the_planner_records_a_size_and_drops_it(rec, v4, monkeypatch):
    """The capture the planner asks for (`_LaneFamily.capture`): the new key is
    captured with one warm-up when the lane is warm, runs no pricing replay (the
    planner prices it from its neighbours until its own replays are timed), and
    replays as the plan's piece; `drop` frees it."""
    a, b = _model(v4, ep=False), _model(v4, ep=False)
    a.stack._rope_plain = a.stack._rope_compressed = torch.empty(32768, 0)
    a._comps["index"] = types.SimpleNamespace(select_faults=torch.ones(2))
    g = _lane(v4, a, {0: 1, 1: 2, 2: 4, 3: 8})
    warms = []
    base_warm = type(g)._warm
    monkeypatch.setattr(type(g), "_warm",
                        lambda self, m, buf, kmax, warm=0: (warms.append(warm),
                                                            base_warm(self, m, buf, kmax, warm)))
    lane = g.lanes[_LANE]
    n0 = g.replays
    cap_ms, warm_ms, nbytes, pad, real = lane.capture(9, 6, 1)
    assert (pad, real) == (0.0, 0.0) and warms == [1] and g.replays == n0
    assert 6 in g.buckets and lane.slots[9] == 6 and cap_ms >= warm_ms >= 0
    tok, pos, slots, bt, _, _ = _rows(6)
    a._step_plan = make_plan(decode_fam=_LANE, decode_n=6, route=1, rec=(9,))
    n = g.replays
    got = a._decode_step(tok, pos, slots, bt, _CTX)
    assert g.replays == n + 1
    torch.testing.assert_close(got, b._decode_paged(tok, pos, slots, bt, _CTX))
    assert int(a._comps["index"].select_faults.sum()) == 0, "the dummy replays' counters cleared"
    lane.drop(9)
    assert 6 not in g.buckets and not any(k[0] == 6 for k in g._graphs)
