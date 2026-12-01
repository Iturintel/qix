"""Every EP rank enters the decode graph warmup together (CPU).

Autobench runs 20261120113801 and 20261120135405 (4x B300, one EP group of 4
ranks, ``TND_V4_FFN=mega``): the ranks finished mapping their KV pools 4-82 s
apart and went straight into the decode graph warmup. Its first forward runs
DeepGEMM's MegaMoE kernel, which waits for its peers on the device and traps
after a few seconds ("DeepGEMM grid sync timeout"). The first rank in trapped,
its CUDA context died, and the server died at start-up in both tries.

`model_runner._ep_warmup_barrier` (over `_ep_load_agree.agree_barrier`) holds
every rank until the last one arrives. Here an in-process group stands in for
the byte all-to-all: each simulated rank runs on its own thread, and
``exchange`` blocks until every rank has sent. Every test joins its threads with
a timeout and fails on a hang.
"""
from __future__ import annotations

import ast
import os
import sys
import threading
import time
import types
from pathlib import Path

import pytest

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "..", "python"))

torch = pytest.importorskip("torch")

from tnd import _ep_load_agree as la  # noqa: E402
from tnd import model_runner as mr  # noqa: E402

PKG = Path(_HERE).resolve().parents[0] / "python" / "tnd"


class _Group:
    """An in-process EP group: ``exchange`` returns every rank's tensor in rank
    order once every rank has sent, like the byte all-to-all."""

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


def _run(world, fn):
    """``fn(rank, exchange)`` on ``world`` threads; each rank's result or the
    exception it raised. Fails on a hang."""
    group = _Group(world)
    out = [None] * world

    def body(rank):
        try:
            out[rank] = fn(rank, group.exchange_for(rank))
        except BaseException as e:  # noqa: BLE001 -- the test reads it
            out[rank] = e

    threads = [threading.Thread(target=body, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not any(t.is_alive() for t in threads), "a rank hung in a collective"
    return out


def _runner(exchange):
    return types.SimpleNamespace(device="cpu", _exchange=exchange)


def test_no_rank_leaves_the_barrier_before_the_last_rank_arrives(monkeypatch):
    """The case the change makes true: ranks that arrive 0-0.6 s apart (the
    KV-pool mapping skew, scaled down) all leave after the last arrival."""
    monkeypatch.setattr(la, "runner_exchange", lambda r: r._exchange)
    arrived = [0.0] * 4
    left = [0.0] * 4

    def rank_body(rank, ex):
        time.sleep(0.2 * rank)
        arrived[rank] = time.monotonic()
        mr._ep_warmup_barrier(_runner(ex), mr._EP_BARRIER_DECODE_WARMUP)
        left[rank] = time.monotonic()
        return "ok"

    assert _run(4, rank_body) == ["ok"] * 4
    assert min(left) >= max(arrived)


def test_a_rank_that_skips_the_warmup_raises_on_every_rank(monkeypatch):
    """Boundary: one rank has no graph warmup (no runner, or
    TND_DISABLE_GRAPH_WARMUP=1) while its peers warm up. Every rank raises at
    the barrier; none is left waiting in the warmup's first exchange."""
    monkeypatch.setattr(la, "runner_exchange", lambda r: r._exchange)

    def rank_body(rank, ex):
        tag = mr._EP_BARRIER_NO_WARMUP if rank == 2 else mr._EP_BARRIER_DECODE_WARMUP
        mr._ep_warmup_barrier(_runner(ex), tag)
        return "ok"

    out = _run(4, rank_body)
    assert all(isinstance(e, RuntimeError) for e in out), out
    assert "rank 2:" in str(out[0])


def test_no_peer_means_no_exchange():
    """Boundary: one process, or an EP group of one rank, has no exchange; the
    barrier returns at once and touches no device."""
    mr._ep_warmup_barrier(types.SimpleNamespace(device="cpu"), mr._EP_BARRIER_DECODE_WARMUP)
    one = types.SimpleNamespace(device="cpu",
                                _ep_dispatcher=types.SimpleNamespace(world_size=lambda: 1))
    mr._ep_warmup_barrier(one, mr._EP_BARRIER_DECODE_WARMUP)


def _setup_graphs_body() -> ast.FunctionDef:
    tree = ast.parse((PKG / "model_runner.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "GenerationModelRunner":
            for fn in node.body:
                if isinstance(fn, ast.FunctionDef) and fn.name == "_setup_graphs":
                    return fn
    raise AssertionError("GenerationModelRunner._setup_graphs not found")


def _call_name(node):
    f = node.func
    return f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)


def test_the_barrier_runs_before_the_first_warmup_forward_and_is_not_swallowed():
    """The check that would have caught the start-up death on a CPU: in
    `_setup_graphs` the barrier comes before every call that runs a warmup
    forward, and no ``try`` around it turns a failed barrier into an eager
    fallback that serves without its peers."""
    fn = _setup_graphs_body()
    lines = {}
    for node in ast.walk(fn):
        if isinstance(node, ast.Call):
            lines.setdefault(_call_name(node), []).append(node.lineno)
    barrier = lines.get("_ep_warmup_barrier")
    assert barrier and len(barrier) == 1, "the decode warmup lost its EP barrier"
    for forward in ("_prep", "capture_all", "_decode_graphs_through_planner",
                    "capture_model_owned_graphs"):
        assert forward in lines, f"_setup_graphs no longer calls {forward}"
        assert barrier[0] < min(lines[forward]), f"{forward} runs before the EP barrier"
    for node in ast.walk(fn):
        if isinstance(node, ast.Try):
            inside = {n.lineno for n in ast.walk(node) if isinstance(n, ast.Call)}
            assert barrier[0] not in inside, "a try around the EP barrier swallows its failure"
