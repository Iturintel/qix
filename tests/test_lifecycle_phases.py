"""tnd.lifecycle.phases: the start-up phase recorder (CPU only, no torch)."""
from __future__ import annotations

import logging
import time

import pytest

from tnd import model_runner_memlog as memlog
from tnd.lifecycle import phases as ph


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_every_startup_phase_records_and_sums(caplog):
    clock = _Clock()
    rec = ph.PhaseRecorder(clock=clock)
    assert rec.missing() == ph.STARTUP_PHASES
    with caplog.at_level(logging.INFO, logger=ph.__name__):
        rec.add("process", 0.0, 0.5)
        rec.add("imports", 0.5, 2.0)
        clock.t = 2.0
        for p in ph.STARTUP_PHASES[2:]:
            if p == "jit":
                rec.skipped(p, "disk-cache")
                continue
            with rec.phase(p):
                clock.t += 1.0
    assert rec.missing() == ()
    assert [r.phase for r in rec.records()] == list(ph.STARTUP_PHASES)
    assert rec.total_seconds() == pytest.approx(clock.t)        # the ready-line total
    lines = [r.getMessage() for r in caplog.records]
    assert lines[0] == "[TND-PHASE] process 0.500 - -"
    assert "[TND-PHASE] jit 0.000 disk-cache SKIPPED" in lines
    assert len(lines) == len(ph.STARTUP_PHASES)


def test_nested_and_overlapping_phases_are_rejected():
    clock = _Clock()
    rec = ph.PhaseRecorder(clock=clock)
    rec.begin("tokenizer")
    with pytest.raises(ph.PhaseError, match="do not nest"):
        rec.begin("weight_map")
    with pytest.raises(ph.PhaseError, match="is open"):
        rec.end("weight_map")
    clock.t = 3.0
    with pytest.raises(ph.PhaseError, match="open phase"):
        rec.add("imports", 1.0, 2.0)                # inside the open tokenizer phase
    rec.end("tokenizer", count=1)
    with pytest.raises(ph.PhaseError, match="overlaps 'tokenizer'"):
        rec.add("imports", 2.0, 4.0)
    with pytest.raises(ph.PhaseError, match="before it"):
        rec.add("imports", 9.0, 8.0)
    with pytest.raises(ph.PhaseError, match="one word"):
        rec.add("weight fill", 5.0, 6.0)
    rec.add("weight_map", 3.0, 4.0)                 # touching spans are not an overlap
    assert [r.phase for r in rec.records()] == ["tokenizer", "weight_map"]
    with pytest.raises(RuntimeError):
        with rec.phase("graphs"):
            raise RuntimeError("capture failed")
    assert rec.missing(("graphs",)) == ("graphs",)  # an unfinished phase leaves no record
    rec.begin("graphs")                             # and does not stay open


def test_clock_origin_is_the_memory_ledgers(monkeypatch):
    rec = ph.PhaseRecorder()
    monkeypatch.setattr(memlog, "_t_origin", 0.0)
    memlog.set_clock_origin(time.monotonic() - 100.0)   # what tnd.serve does at start
    assert 100.0 <= rec.now() < 101.0
