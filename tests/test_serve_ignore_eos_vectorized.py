#!/usr/bin/env python3
"""tnd.serve's step bridge: vectorized ignore_eos and one SamplingParams per sp_dict.

`collect` clears `finished` for the rows whose request ignores EOS. It used to
loop over every row in Python; it now uses numpy masks. The first test checks
the stop decisions against the old per-row loop, kept here as the reference.
The second test checks that the step's SamplingParams is built once per
distinct sp_dict and reused across steps. Host-only: a fake runner stands in
for the GPU, and a stand-in builder replaces the torch-importing one.
"""

import gc
import os
import sys
import weakref

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))

from tnd import serve  # noqa: E402


class _Params:
    """Stand-in for SamplingParams (the real one imports torch)."""

    def __init__(self, **kw):
        self.kw = kw


class _Runner:
    """Launch saves the rows; collect returns them in `order` with an EOS
    check (`finished`) that fires on every row whose token is EOS."""

    def __init__(self, order):
        self.order = order
        self.launched = {}
        self.params_seen = []

    def forward(self, batch, sp, oti):
        raise AssertionError("the synchronous forward ran")

    def forward_launch(self, batch, sp, oti, slot):
        self.params_seen.append(sp)
        n = int(batch["num_reqs"])
        self.launched[slot] = (np.asarray(batch["req_ids"][:n]).copy(),
                               np.asarray(batch["eos_hit"][:n]).copy())

    def forward_collect(self, slot):
        rids, eos = self.launched.pop(slot)
        idx = self.order(len(rids))
        return {"req_ids": rids[idx], "tokens": np.full(len(idx), 2, np.int32),
                "finished": eos[idx].astype(bool)}


def _old_clear(batch, out):
    """The pre-change `row_ignore_eos_ids` + `collect` loop, verbatim logic."""
    flags = batch.get("ignore_eos")
    ids = set()
    if flags is not None:
        n = int(batch.get("num_reqs", len(flags)))
        f = np.asarray(flags)[:n].astype(bool)
        if f.any():
            ids = {int(r) for r in np.asarray(batch["req_ids"])[:n][f]}
    if not ids:
        return np.asarray(out["finished"])
    fin = np.asarray(out["finished"], dtype=bool).copy()
    for i, rid in enumerate(out["req_ids"]):
        if int(rid) in ids:
            fin[i] = False
    return fin


@pytest.fixture
def cb_factory(monkeypatch):
    monkeypatch.setattr(serve, "make_sampling_params", lambda **kw: _Params(**kw))
    monkeypatch.setenv("TND_ASYNC_SCHED", "1")
    monkeypatch.delenv("TND_TEST_FORWARD_OOM", raising=False)
    return lambda runner: serve.make_forward_cb(runner)


ORDERS = {
    "same": lambda n: np.arange(n),
    "reversed": lambda n: np.arange(n)[::-1],
    "subset": lambda n: np.arange(n)[1::2],
}


@pytest.mark.parametrize("order", sorted(ORDERS))
def test_stop_decisions_match_the_old_per_row_loop(cb_factory, order):
    rng = np.random.default_rng(7)
    runner = _Runner(ORDERS[order])
    cb = cb_factory(runner)
    # Each step mixes ignore_eos rows, normal rows and rows still under their
    # min_tokens (their EOS check does not fire: eos_hit 0), with large ids.
    for step in range(40):
        n = int(rng.integers(1, 33))
        rids = (rng.choice(1 << 20, size=n, replace=False).astype(np.uint64)
                + np.uint64(1 << 60))
        mode = step % 4
        if mode == 0:
            ignore = np.ones(n, np.uint8)            # fixed-length benchmark
        elif mode == 1:
            ignore = np.zeros(n, np.uint8)           # no row ignores EOS
        else:
            ignore = rng.integers(0, 2, n).astype(np.uint8)
        batch = {"num_reqs": n, "req_ids": rids.copy(), "ignore_eos": ignore.copy(),
                 "eos_hit": rng.integers(0, 2, n).astype(np.uint8)}
        if step % 5 == 4:
            del batch["ignore_eos"]                  # an in-process batch
        slot = step % 2
        cb.launch(batch, {"temperature": 0.0}, slot)
        ref_out = {"req_ids": rids[ORDERS[order](n)],
                   "finished": batch["eos_hit"][ORDERS[order](n)].astype(bool)}
        want = _old_clear(batch, ref_out)
        # The C++ bridge overwrites the dict before collecting: prove the
        # launch kept copies.
        batch["ignore_eos"] = np.zeros(n, np.uint8)
        batch["req_ids"][:] = 0
        got = cb.collect(slot)
        assert got["finished"].dtype == np.bool_
        assert np.array_equal(got["finished"], want), (order, step)
        # The synchronous path's helper agrees too.
        batch2 = {"num_reqs": n, "req_ids": rids, "ignore_eos": ignore}
        out2 = {"req_ids": ref_out["req_ids"], "finished": ref_out["finished"]}
        assert np.array_equal(
            serve.apply_row_ignore_eos(batch2, out2)["finished"],
            _old_clear(batch2, ref_out))


def test_sampling_params_built_once_per_sp_dict_and_old_one_dropped(cb_factory):
    runner = _Runner(ORDERS["same"])
    cb = cb_factory(runner)
    batch = {"num_reqs": 1, "req_ids": np.array([5], np.uint64),
             "eos_hit": np.zeros(1, np.uint8)}
    sp = {"temperature": 0.0, "top_p": 1.0, "seed": -1, "ignore_eos": False}
    for slot in (0, 1, 0, 1):
        cb.launch(batch, sp, slot)
        cb.collect(slot)
    # An equal dict rebuilt by the bridge is a hit as well.
    cb.launch(batch, dict(sp), 0)
    cb.collect(0)
    first = runner.params_seen[0]
    assert all(p is first for p in runner.params_seen)
    assert first.kw == sp
    old = weakref.ref(first)
    runner.params_seen.clear()
    del first

    # A changed step-wide setting builds a new object and drops the old one.
    sp2 = dict(sp, temperature=0.7)
    cb.launch(batch, sp2, 1)
    cb.collect(1)
    assert runner.params_seen[-1].kw == sp2
    runner.params_seen.clear()
    gc.collect()
    assert old() is None

    cache = serve.SamplingParamsCache()
    a = cache.get(sp)
    assert cache.get(dict(sp)) is a and cache.builds == 1
    assert cache.get(sp2) is not a and cache.builds == 2
