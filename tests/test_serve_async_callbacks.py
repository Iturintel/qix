#!/usr/bin/env python3
"""tnd.serve attaches `launch`/`collect` for the async serve loop.

On one GPU `make_forward_cb` gives the callback two attributes the C++ server
looks for, by default, wherever the runner has `forward_launch`;
`TND_ASYNC_SCHED=0` keeps the synchronous loop. `collect` applies per-row ignore_eos with the flags
`launch` saved, because the batch dict is reused by the next step before the
step is collected. Host-only: a fake runner stands in for the GPU.
"""

import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))

pytest.importorskip("torch")
from tnd.serve import make_forward_cb  # noqa: E402


class FakeRunner:
    def __init__(self):
        self.launched = {}

    def forward(self, batch, sp, oti):
        raise AssertionError("the synchronous forward ran")

    def forward_launch(self, batch, sp, oti, slot):
        n = int(batch["num_reqs"])
        self.launched[slot] = np.asarray(batch["req_ids"][:n]).copy()

    def forward_collect(self, slot):
        rids = self.launched.pop(slot)
        return {"req_ids": rids, "tokens": np.full(len(rids), 2, np.int32),
                "finished": np.ones(len(rids), bool)}


def _batch(rids, ignore):
    return {"num_reqs": len(rids), "req_ids": np.array(rids, np.uint64),
            "ignore_eos": np.array(ignore, np.uint8)}


def test_on_by_default_on_one_gpu(monkeypatch):
    monkeypatch.delenv("TND_ASYNC_SCHED", raising=False)
    monkeypatch.setattr("tnd.config.ep_world_size", lambda: 1)
    monkeypatch.setattr("tnd.config.tp_world_size", lambda: 1)
    cb = make_forward_cb(FakeRunner())
    assert hasattr(cb, "launch") and hasattr(cb, "collect")


def test_on_by_default_under_expert_parallelism(monkeypatch):
    monkeypatch.delenv("TND_ASYNC_SCHED", raising=False)
    monkeypatch.setattr("tnd.config.ep_world_size", lambda: 4)
    monkeypatch.setattr("tnd.config.tp_world_size", lambda: 1)
    cb = make_forward_cb(FakeRunner())
    assert hasattr(cb, "launch") and hasattr(cb, "collect")


def test_zero_keeps_the_synchronous_loop(monkeypatch):
    monkeypatch.setenv("TND_ASYNC_SCHED", "0")
    cb = make_forward_cb(FakeRunner())
    assert not hasattr(cb, "launch") and not hasattr(cb, "collect")


def test_collect_applies_the_ignore_eos_flags_saved_at_launch(monkeypatch):
    monkeypatch.setenv("TND_ASYNC_SCHED", "1")
    cb = make_forward_cb(FakeRunner())
    cb.launch(_batch([10, 11], [0, 1]), {"temperature": 0.0}, 0)
    # The next step reuses the dict before step 0 is collected.
    cb.launch(_batch([12], [0]), {"temperature": 0.0}, 1)
    out0 = cb.collect(0)
    assert list(out0["finished"]) == [True, False]
    out1 = cb.collect(1)
    assert list(out1["finished"]) == [True]


def test_a_runner_without_launch_keeps_the_synchronous_loop(monkeypatch):
    monkeypatch.setenv("TND_ASYNC_SCHED", "1")

    class SyncOnly:
        def forward(self, batch, sp, oti):
            return {}

    cb = make_forward_cb(SyncOnly())
    assert not hasattr(cb, "launch")
