"""The served-step warm under EP: the same steps and exchanges on every rank, every served
step class covered, nothing left to compile after ready (CPU).

(4x B300, DeepSeek-V4-Flash, EP4) served 0 requests: rank 1
compiled three `_compressor_feed_kernel` variants for 51 s inside its first served chunk.
The load-time walk had compiled that kernel on a 2,126-block pool, where its untyped arena
offsets fit i32; the served pool held 169,559 blocks, where they do not. Under EP the warm
on the served pool (`GenerationModelRunner._measure_serve_step`'s first pass) did not run
(the EP robust-first-steps design, item 1).

An in-process group stands in for the byte all-to-all (as in test_ep_warmup_barrier.py):
each simulated rank runs `GenerationModelRunner._warm_serve_steps_ep` on its own thread.
A fake JIT stands in for Triton: it compiles one variant per (row kind, lockstep route,
arena offset type), the keys that decided the failing run, and reports each compile through
`tnd.compile_log`.
"""
from __future__ import annotations

import io
import os
import sys
import threading
import types

import numpy as np
import pytest

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "..", "python"))

torch = pytest.importorskip("torch")

from tnd import _ep_load_agree as la  # noqa: E402
from tnd import _ep_warm as ew  # noqa: E402
from tnd import model_runner as mr  # noqa: E402
from tnd._ep_runner import (LOCKSTEP_ROUTE_PER_KIND, LOCKSTEP_ROUTE_RAGGED,  # noqa: E402
                            plan_from_batch)
from tnd.compile_log import CompileLog  # noqa: E402
from tnd.memory_probe import _row_batch  # noqa: E402

BS, MBPS, VOCAB, DECODES = 16, 64, 1000, 16
ROUTES = (LOCKSTEP_ROUTE_PER_KIND, LOCKSTEP_ROUTE_RAGGED)


class _Group:
    """An in-process EP group: ``exchange`` returns every rank's tensor in rank order once
    every rank has sent, like the byte all-to-all."""

    def __init__(self, world):
        self.slots = [None] * world
        self.barrier = threading.Barrier(world, timeout=20)

    def exchange_for(self, rank):
        def exchange(t):
            self.slots[rank] = t.clone()
            self.barrier.wait()
            out = torch.stack(self.slots)
            self.barrier.wait()
            return out
        return exchange


class _Rank:
    """The parts of a GenerationModelRunner the warm reads. ``forward_launch`` records what
    the step makes this rank exchange."""

    def __init__(self, exchange, blocks, rows, mtp=False):
        self.device = "cpu"
        self._exchange = exchange
        self._ep_dispatcher = object()
        self._kv_grower = types.SimpleNamespace(rows=rows, steps=7)
        self.memory_probe = types.SimpleNamespace(rows=rows, walk=[(0, 1), (192, 1)])
        self.num_gpu_blocks = blocks
        self._engine_vocab_size = VOCAB
        self.config = types.SimpleNamespace(vocab_size=VOCAB)
        self.max_num_batched_tokens = 64 + DECODES
        self.max_batch_size = DECODES
        self._kvb = types.SimpleNamespace(block_size=BS)
        self.max_blocks_per_seq = MBPS
        self.plans = []
        # MTP with pad mode: the model's predicate holds and no route is priced
        # (`lockstep_route_static_tokens` is None under MTP)
        self.model = types.SimpleNamespace(
            lockstep_route_static_tokens=(lambda: None) if mtp else (lambda: 4096),
            set_ep_lockstep=self.plans.append, mtp_skips_load_decode_graphs=lambda: mtp)
        self.mtp = mtp
        self.seen = []

    def forward_launch(self, batch, params, out, slot):
        self.seen.append(ew.exchange_signature(batch, mtp_bound=DECODES if self.mtp else None))

    def forward_collect(self, slot):
        pass


def _warm_on(world, inputs, monkeypatch, mtp=False):
    """Run the real `_warm_serve_steps_ep` on ``world`` simulated ranks; their `_Rank`s."""
    monkeypatch.setattr(la, "runner_exchange", lambda r: r._exchange)
    group = _Group(world)
    ranks = [_Rank(group.exchange_for(r), *inputs[r], mtp=mtp) for r in range(world)]
    errs = [None] * world

    def body(r):
        try:
            mr.GenerationModelRunner._warm_serve_steps_ep(ranks[r])
        except BaseException as e:  # noqa: BLE001 -- the test reads it
            errs[r] = e
    threads = [threading.Thread(target=body, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert not any(t.is_alive() for t in threads), "a rank hung in a collective"
    assert errs == [None] * world, errs
    return ranks


def test_every_rank_warms_the_same_steps_with_the_same_exchanges(monkeypatch):
    # Different pools and prompt budgets per rank: the ranks agree on the smallest.
    inputs = [(300, 64), (280, 64), (310, 48), (290, 64)]
    ranks = _warm_on(4, inputs, monkeypatch)
    first = ranks[0].seen
    assert len(first) >= 12
    for r in ranks[1:]:
        assert r.seen == first, "every rank must make the same exchanges in the same order"
    for r in ranks:
        assert r.ep_serve_warm_seconds is not None and r.ep_serve_warm_seconds >= 0
        assert r._kv_grower.steps == 7, "the grower's step count is put back"
        assert r.plans[-1] is None, "the last lockstep plan is cleared after the warm"
    # the agreed prompt budget (48) and both routes reached the forwards
    assert any(sig[0] == 48 for sig in first)
    assert {sig[4] for sig in first} >= set(ROUTES)


def test_the_warm_builds_every_served_step_class_on_both_routes():
    steps = ew.ep_warm_steps(64, DECODES, BS, MBPS, VOCAB, 64 + DECODES, 280, 192,
                             routes=ROUTES)
    assert {c for _, c, _ in steps} == set(ew.SERVED_STEP_CLASSES)
    for cls in ew.SERVED_STEP_CLASSES:
        got = [b for _, c, b in steps if c == cls]
        plan = plan_from_batch(got[0])
        if ew.two_routes(plan):
            assert {plan_from_batch(b).route for b in got} == set(ROUTES), cls
    for _, _, b in steps:
        ew.exchange_signature(b)  # the batch agrees with its plan (schedule raises if not)
    # A peer's prompt takes no row of this rank: the warm pads a FULL rank, all DECODES
    # decode rows, with the pad rows past them (the convoy pad-row capacity rule).
    for _, c, b in steps:
        if c == "peer_prompt_pads_beside_decode":
            real = int((np.asarray(b["req_indices"])[: int(b["num_reqs"])] >= 0).sum())
            assert real == DECODES, real
            assert int(b["num_reqs"]) > DECODES


def test_under_mtp_every_warm_step_is_an_mtp_convoy_step_of_pairs(monkeypatch):
    """Item 8 of the last E3b piece of. With MTP pad mode
    (the model's predicate, `GenerationModelRunner._serves_pairs`) the warm builds every
    decode row as a pair (`memory_probe._row_batch(pairs=True)`, ``spec_k`` 1, two
    positions), every step is prompt-class in its agreement (no decode-shaped round: a
    peer's decode is a peer's pairs, this rank idle, prompt-shaped pads), and every rank
    makes the same exchanges: one forward, the main layers at T_group and the MTP FFN at
    ``W_mtp = min(T_group, max_num_seqs)``. With MTP off the steps are what they were."""
    steps = ew.ep_warm_steps(64, DECODES, BS, MBPS, VOCAB, 64 + 2 * DECODES, 280, 192,
                             pairs=True)
    assert {c for _, c, _ in steps} == set(ew.SERVED_STEP_CLASSES)
    for label, _, b in steps:
        plan = plan_from_batch(b)
        assert plan.has_prefill, label
        dec, qsl = int(b["num_decodes"]), np.asarray(b["query_start_loc"])
        assert all(qsl[i + 1] - qsl[i] == 2 for i in range(dec)), label
        if dec:
            assert list(np.asarray(b["spec_k"])[:dec]) == [1] * dec, label
            assert len(b["spec_k"]) == int(b["num_reqs"]), label
        assert ew.exchange_signature(b, mtp_bound=DECODES)[-1] == min(plan.tokens, DECODES)
    idle = [b for _, c, b in steps if c == "peer_decode_pads"][0]
    assert int(idle["num_decodes"]) == 0 and int(idle["num_tokens"]) == 2 * DECODES
    off = ew.ep_warm_steps(64, DECODES, BS, MBPS, VOCAB, 64 + DECODES, 280, 192, routes=ROUTES)
    again = ew.ep_warm_steps(64, DECODES, BS, MBPS, VOCAB, 64 + DECODES, 280, 192,
                             routes=ROUTES, pairs=False)
    assert [(lbl, c) for lbl, c, _ in off] == [(lbl, c) for lbl, c, _ in again]
    assert all("spec_k" not in b for _, _, b in off)
    ranks = _warm_on(2, [(300, 64), (280, 64)], monkeypatch, mtp=True)
    assert ranks[0].seen == ranks[1].seen and len(ranks[0].seen) >= 10
    assert all(sig[1] and sig[2] == "one forward" for sig in ranks[0].seen)


# ---- a fake JIT, keyed as the failing run's kernels were ------------------------------------

#: Arena bytes per block of one layer row in the fake: 2,126 blocks fit i32 offsets, 169,559 do not.
_STRIDE = 65536
_LOAD_POOL, _SERVED_POOL = 2126, 169559


def _variants(batch, pool):
    plan = plan_from_batch(batch)
    route = plan.route if ew.two_routes(plan) else 0
    offset = "i64" if pool * _STRIDE >= 2 ** 31 else "i32"
    n = int(batch["num_reqs"])
    qsl, pos = batch["query_start_loc"], batch["positions"]
    keys = set()
    for i in range(n):
        ln, p0, pad = int(qsl[i + 1] - qsl[i]), int(pos[qsl[i]]), int(batch["req_indices"][i]) < 0
        kind = ("prefill_pad" if pad and ln > 1 else "decode_pad" if pad
                else "context" if ln > 1 and p0 > 0 else "fresh" if ln > 1
                else "decode" if p0 > 0 else "one_token")
        keys.add(f"{kind}/route{route}/{offset}")
    return keys


class _FakeJit:
    def __init__(self, log):
        self.log, self.compiled = log, set()

    def run(self, batch, pool):
        for key in sorted(_variants(batch, pool)):
            if key not in self.compiled:
                self.compiled.add(key)
                self.log.end(self.log.begin("Triton", key))


def _served_steps():
    """Steps as the convoy serves them, built here, not by `ep_warm_steps`: other lengths,
    depths and row counts than the warm's."""
    def b(rows, dec, pads=(), **peer):
        out = _row_batch(rows, dec, BS, MBPS, VOCAB) if rows else ew._empty(MBPS, VOCAB)
        if pads:
            out = ew.with_pads(out, pads, MBPS * BS)
        return out, peer
    own = [list(range(j, j + 1)) for j in range(DECODES)]
    seq = list(range(40, 40 + 40))
    steps = [
        b([(0, 37, seq)], 0), b([(128, 37, seq)], 0), b([(320, 64, seq)], 0),
        b([(5, 1, own[0])], 1), b([(9, 1, o) for o in own[:7]], 7),
        b([(0, 1, o) for o in own[:3]], 0),
        b([], 0, pads=[45], peer_multi=1, peer_prefill=True),
        b([], 0, pads=[1] * 7, peer_single=True),
    ]
    for route in ROUTES:
        steps += [
            b([(6, 1, o) for o in own[:5]] + [(0, 30, seq)], 5, route=route),
            b([(6, 1, o) for o in own[:5]] + [(256, 30, seq)], 5, route=route),
            b([(6, 1, o) for o in own[:3]], 3, pads=[50], peer_multi=1, peer_prefill=True,
              route=route),
        ]
    return [ew.stamp(x, **peer) for x, peer in steps]


def _served_after_warm(warm_pool):
    log = CompileLog(rank=1, out=io.StringIO())
    jit = _FakeJit(log)
    for _, _, batch in ew.ep_warm_steps(64, DECODES, BS, MBPS, VOCAB, 64 + DECODES, 280, 192,
                                        routes=ROUTES):
        jit.run(batch, warm_pool)
    log.mark_ready()
    for batch in _served_steps():
        jit.run(batch, _SERVED_POOL)
    return log.after


def test_nothing_compiles_after_ready_when_the_warm_ran_on_the_served_pool():
    assert _served_after_warm(_SERVED_POOL) == []


def test_a_warm_on_the_load_time_pool_leaves_compiles_for_served_steps():
    after = _served_after_warm(_LOAD_POOL)
    assert after, "the failing run's mechanism: the small pool compiled the i32 variants"
    assert all(rec.name.endswith("/i64") for rec in after)
    assert any(rec.name.startswith("context/") for rec in after)
