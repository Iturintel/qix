"""The lockstep route rank 0 priced, as every rank's model reads it (CPU).

Convoy wire v7: rank 0's coordinator prices
each EP convoy step's route -- per-kind (one forward per multi-token row plus one for
the 1-token rows) or ragged (one forward over every row) -- from its timed steps
(`csrc/distributed/lockstep_route.h`) and sends it on the response. The forward
bridge hands it over as ``batch["ep_lockstep"][4]``; `lockstep_ragged_wanted` must
follow it on every rank, or the ranks make different dispatch counts and
``route_plan.cu`` traps. The harness is `tests/test_v4_lockstep_ragged.py`'s: the
real ``V4MoE`` at toy scale, one process standing in for every rank.
"""
from __future__ import annotations

import os
import sys

import pytest

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "..", "python"))
sys.path.insert(0, _HERE)
torch = pytest.importorskip("torch")

from tnd._ep_runner import (  # noqa: E402
    LOCKSTEP_ROUTE_NONE, LOCKSTEP_ROUTE_PER_KIND, LOCKSTEP_ROUTE_RAGGED,
    EpLockstepPlan, plan_from_batch)
from test_ep_v4_lockstep import _K, _LAYERS, _Recorder, _batch, _runner  # noqa: E402
from test_v4_lockstep_ragged import _STEP, _T, _RaggedStack  # noqa: E402


@pytest.fixture
def rec(monkeypatch):
    monkeypatch.delenv("TND_EP_WORLD_SIZE", raising=False)
    monkeypatch.setenv("TND_V4_RAGGED", "1")
    monkeypatch.setenv("TND_V4_FEED_FUSED", "1")
    # The token rule calls T_group = 8 narrow: per-kind unless the route says ragged.
    monkeypatch.setenv("TND_V4_LOCKSTEP_RAGGED_MAX_STEP_TOKENS", str(_T))
    from tnd import _ep_ops
    r = _Recorder()
    monkeypatch.setattr(_ep_ops, "ep_dispatch", r.ep_dispatch)
    monkeypatch.setattr(_ep_ops, "ep_combine", r.ep_combine)
    return r


def _run(rec, route, step=_STEP, T=_T):
    multi = max(sum(1 for n, _, pad in r if n > 1 and not pad) for r in step)
    single = any(n == 1 and not pad for r in step for n, _, pad in r)
    runner = _runner(_RaggedStack())
    for rank, rows in enumerate(step):
        rec.rank = rank
        tok, pos, slots, bt, qsl, pads = _batch(rows, T)
        runner.set_ep_lockstep(EpLockstepPlan(T, multi, single, True, pads, route, 1))
        runner._forward_paged(tok, pos, slots, bt, qsl, len(qsl) - 1,
                              torch.device("cpu"), torch.float32)
    return [rec.calls.get(r, []) for r in range(len(step))]


def test_the_bridge_tuple_carries_the_route():
    plan = plan_from_batch({"ep_lockstep": (12, 2, 1, 1, LOCKSTEP_ROUTE_RAGGED, 2),
                            "req_indices": [0, -1, 1, -1]})
    assert plan == EpLockstepPlan(12, 2, True, True, frozenset({1, 3}),
                                  LOCKSTEP_ROUTE_RAGGED, 2)
    # an older bridge's 4-tuple: no route, the token rule
    old = plan_from_batch({"ep_lockstep": (12, 2, 1, 1), "req_indices": [0]})
    assert old.route == LOCKSTEP_ROUTE_NONE and old.context_rows == 0


def test_the_gate_follows_the_route(rec):
    from tnd.models.deepseek_v4_runner import lockstep_ragged_wanted
    P = lambda t, m, s, route, p=True: EpLockstepPlan(  # noqa: E731
        t, m, s, p, frozenset(), route, 0)
    narrow, wide = _T, _T + 1
    assert lockstep_ragged_wanted(P(narrow, 2, True, LOCKSTEP_ROUTE_RAGGED))
    assert not lockstep_ragged_wanted(P(wide, 2, True, LOCKSTEP_ROUTE_PER_KIND))
    # no route: the token rule, as before
    assert not lockstep_ragged_wanted(P(narrow, 2, True, LOCKSTEP_ROUTE_NONE))
    assert lockstep_ragged_wanted(P(wide, 2, True, LOCKSTEP_ROUTE_NONE))
    # a closed round stays closed whatever the route says
    assert not lockstep_ragged_wanted(P(wide, 1, False, LOCKSTEP_ROUTE_RAGGED))
    assert not lockstep_ragged_wanted(P(wide, 2, True, LOCKSTEP_ROUTE_RAGGED, False))


def test_every_rank_takes_rank_zeros_route_on_a_narrow_step(rec):
    """The CPU check that would have caught a rank taking another route: on a step
    the token rule calls narrow, route 2 makes EVERY rank -- the context-row rank, the
    prompt + decode rank, the decode-only rank, the all-pad rank -- run ONE forward at
    T_group; route 1 and no route keep the per-kind route's 2 + 1 forwards."""
    ragged = _run(rec, LOCKSTEP_ROUTE_RAGGED)
    assert ragged == [[_T * _K] * _LAYERS] * len(_STEP), ragged
    rec.calls.clear()
    per_kind = _run(rec, LOCKSTEP_ROUTE_PER_KIND)
    assert per_kind == [[_T * _K] * (3 * _LAYERS)] * len(_STEP), per_kind
    rec.calls.clear()
    assert _run(rec, LOCKSTEP_ROUTE_NONE) == per_kind


def test_the_price_is_attached_only_where_the_route_can_follow_it(rec, monkeypatch):
    from tnd.models.deepseek_v4_runner import lockstep_ragged_max_step_tokens
    runner = _runner(_RaggedStack())
    assert runner.lockstep_route_static_tokens() == lockstep_ragged_max_step_tokens() == _T
    monkeypatch.setenv("TND_V4_LOCKSTEP_ROUTE", "static")      # the B-only A/B arm
    assert runner.lockstep_route_static_tokens() is None
    monkeypatch.delenv("TND_V4_LOCKSTEP_ROUTE")
    monkeypatch.setenv("TND_V4_RAGGED", "0")                    # no ragged forward to take
    assert runner.lockstep_route_static_tokens() is None
