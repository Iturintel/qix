"""The opt-in refusal counter for the lockstep 1-token graph (TND_V4_REFUSAL_COUNTER).

`_lockstep_single_graph` already names each refusal once in the log; the 2026-11-03
EP4 run measured 0 refusals, so this counter is observability for the next run, not
a fix. With the env var on, every refusal records (reason, count), a replay records
a hit, and the shutdown flush prints one `[TND_V4_LOCKSTEP_REFUSALS]` line plus one
JSON line — the record/summary shape of `tnd.graph_fit.GRAPH_HITS`, no second
accumulator format. With the env var off nothing records and nothing prints.
"""
from __future__ import annotations

import logging
import os
import sys

import pytest

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "..", "python"))
sys.path.insert(0, _HERE)
torch = pytest.importorskip("torch")

from test_v4_select_graphs_ep import (  # noqa: E402,F401
    _CTX, _KEY_8, _model, rec, v4,
)

ENV = "TND_V4_REFUSAL_COUNTER"


@pytest.fixture
def counter_on(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    from tnd.graph_fit import LOCKSTEP_REFUSALS
    LOCKSTEP_REFUSALS.reset()
    yield LOCKSTEP_REFUSALS
    LOCKSTEP_REFUSALS.reset()


class TestCounterOn:
    def test_every_refusal_records_its_reason_and_count(self, rec, v4, counter_on):
        from tnd.graph_fit import LOCKSTEP_REFUSALS
        m = _model(v4)
        rec.rank = -1
        m._select_graphs.capture_all(
            m, [(b, w) for b in (1, 2, 4, 8) for w in (2048, 4096, 8192)],
            torch.zeros(1, 4, dtype=torch.int32))
        rec.calls.clear()
        ids = torch.zeros(3, dtype=torch.long)
        bt = torch.zeros(3, 4, dtype=torch.int32)
        assert m._lockstep_single_graph(ids, 3, 8, 0, bt) is None
        assert m._lockstep_single_graph(ids, 3, 8, 0, bt) is None
        # past the widest selecting bucket (65,536): no lane width exists
        assert m._lockstep_single_graph(ids, 3, 8, 70_000, bt) is None
        assert LOCKSTEP_REFUSALS.counts() == {
            "max_seq_len not given": 2, "no lane width for this context": 1}

    def test_a_replay_records_a_hit(self, rec, v4, counter_on):
        from tnd.graph_fit import LOCKSTEP_REFUSALS
        m = _model(v4)
        like = torch.zeros(1, 4, dtype=torch.int32)
        rec.rank = -1
        m._select_graphs.capture_all(m, [_KEY_8], like)
        rec.calls.clear()
        ids = torch.zeros(3, dtype=torch.long)
        bt = torch.zeros(3, 4, dtype=torch.int32)
        assert m._lockstep_single_graph(ids, 3, 8, _CTX, bt) == (8, 4096)
        assert LOCKSTEP_REFUSALS.hits() == 1
        assert LOCKSTEP_REFUSALS.counts() == {}

    def test_flush_prints_one_line_and_one_json_line(self, rec, v4, counter_on, capsys):
        from tnd.graph_fit import LOCKSTEP_REFUSALS
        m = _model(v4)
        ids = torch.zeros(3, dtype=torch.long)
        bt = torch.zeros(3, 4, dtype=torch.int32)
        assert m._lockstep_single_graph(ids, 3, 8, 0, bt) is None
        rec.rank = -1
        m._select_graphs.capture_all(m, [_KEY_8], torch.zeros(1, 4, dtype=torch.int32))
        rec.calls.clear()
        assert m._lockstep_single_graph(ids, 3, 8, _CTX, bt) == (8, 4096)
        LOCKSTEP_REFUSALS.flush()
        out = capsys.readouterr().out
        assert "[TND_V4_LOCKSTEP_REFUSALS] hits=1 refusals=max_seq_len not given:1" in out
        assert "[TND_V4_LOCKSTEP_REFUSALS_JSON] " in out

    def test_flush_is_silent_when_nothing_recorded(self, rec, v4, counter_on, capsys):
        from tnd.graph_fit import LOCKSTEP_REFUSALS
        LOCKSTEP_REFUSALS.flush()
        assert capsys.readouterr().out == ""


class TestCounterOff:
    def test_counter_off_records_nothing_and_flush_is_silent(self, rec, v4, monkeypatch, capsys):
        monkeypatch.delenv(ENV, raising=False)
        from tnd.graph_fit import LOCKSTEP_REFUSALS
        LOCKSTEP_REFUSALS.reset()
        m = _model(v4)
        ids = torch.zeros(3, dtype=torch.long)
        bt = torch.zeros(3, 4, dtype=torch.int32)
        assert m._lockstep_single_graph(ids, 3, 8, 0, bt) is None       # refused
        rec.rank = -1
        m._select_graphs.capture_all(m, [_KEY_8], torch.zeros(1, 4, dtype=torch.int32))
        rec.calls.clear()
        assert m._lockstep_single_graph(ids, 3, 8, _CTX, bt) == (8, 4096)  # replay
        assert LOCKSTEP_REFUSALS.counts() == {} and LOCKSTEP_REFUSALS.hits() == 0
        LOCKSTEP_REFUSALS.flush()
        assert capsys.readouterr().out == ""

    def test_counter_off_keeps_the_per_reason_log(self, rec, v4, monkeypatch, caplog):
        monkeypatch.delenv(ENV, raising=False)
        m = _model(v4)
        ids = torch.zeros(3, dtype=torch.long)
        bt = torch.zeros(3, 4, dtype=torch.int32)
        with caplog.at_level(logging.INFO):
            assert m._lockstep_single_graph(ids, 3, 8, 0, bt) is None
        assert "V4 lockstep 1-token forward runs eagerly" in caplog.text
