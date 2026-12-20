"""CPU tests for detached async host-tier restore-ahead (`tnd.kv_host_tier.KVHostTier`).

Covers the background restore worker thread, dedicated restore stream,
non-blocking `poll_completed_restores()`, spill-before-restore ordering (RAW on
host slots, WAR on reused GPU blocks, prerequisite spills on 0-row steps, and
forced rotated conversations), clean `close()` join, runner/serve wiring, and
`TND_KV_HOST_RESTORE_AHEAD` auto-config rules. Runs entirely on CPU with no GPU.
"""
from __future__ import annotations

import contextlib
import os
import sys
import threading
import types

import numpy as np
import pytest
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

from tnd.kv_host_tier import KVHostTier, PoolTensor, word_view  # noqa: E402
from tnd.layout_config import LAYOUT_ENV_RULES, ServeLayout, layout_env_decisions  # noqa: E402
from tnd.model_runner import GenerationModelRunner  # noqa: E402
from tnd.serve import connect_kv_host_tier  # noqa: E402


class _ControllableEvent:
    """Fake CUDA event whose `query()` can be held False on a chosen stream."""

    def __init__(self, enable_timing=False, *, gate_stream_ref=None, gate=None):
        self.on = None
        self._gate_stream_ref = gate_stream_ref
        self._gate = gate

    def record(self, stream=None):
        self.on = stream

    def query(self):
        if (self._gate is not None and self._gate_stream_ref is not None
                and self.on is self._gate_stream_ref[0]):
            return self._gate.is_set()
        return True

    def elapsed_time(self, other):
        return 0.25


class _Stream:
    def __init__(self, device=None, name="side"):
        self.name = name
        self.waits = []

    def wait_event(self, ev):
        self.waits.append(ev)

    def synchronize(self):
        pass


class _Cudart:
    def cudaHostRegister(self, ptr, nbytes, flags):
        return 0

    def cudaHostUnregister(self, ptr):
        return 0


class _FakeGpu:
    """CPU stand-in for `torch.cuda` with an optional completion gate."""

    def __init__(self, *, gate_restore_events: bool = False):
        self.fwd = _Stream(name="forward")
        self.made: list[_Stream] = []
        self.restore_gate = threading.Event()
        if not gate_restore_events:
            self.restore_gate.set()
        self.gated_stream: list[_Stream | None] = [None]
        self._gate_enabled = gate_restore_events

    def Event(self, enable_timing=False):
        return _ControllableEvent(
            enable_timing=enable_timing,
            gate_stream_ref=self.gated_stream if self._gate_enabled else None,
            gate=self.restore_gate if self._gate_enabled else None,
        )

    def Stream(self, device=None):
        s = _Stream(device, name=f"side-{len(self.made)}")
        self.made.append(s)
        # Streams 0 and 1 are spill_stream and sync restore_stream; stream 2 is
        # the background worker's dedicated _restore_stream.
        if len(self.made) == 3:
            self.gated_stream[0] = s
        return s

    def current_stream(self, device=None):
        return self.fwd

    @contextlib.contextmanager
    def stream(self, s):
        yield

    def current_device(self):
        return 0

    def cudart(self):
        return _Cudart()

    def _sleep(self, cycles):
        pass


def _i32(*vals):
    return np.array(vals, dtype=np.int32)


def _make_tier(spaces, host_slots, cap=3, *, mapped=False, gate_restore_events=False):
    gpu = _FakeGpu(gate_restore_events=gate_restore_events)
    tier = KVHostTier(
        spaces, host_slots, max_copy_per_step=cap, device="cpu", gpu=gpu,
        register=lambda ptr, n: 0, check=True,
    )
    for s in tier.spaces:
        s.lazy.ensure(s.host_slots)
        s.map_tried = True
        if mapped:
            s.host_dev = [word_view(h, s.host_slots) for h in s.host]
    return tier, gpu


@pytest.mark.parametrize("mapped", [False, True])
def test_async_enqueue_and_nonblocking_poll_blocks_and_planes(mapped: bool, monkeypatch):
    monkeypatch.setenv("TND_KV_HOST_RESTORE_AHEAD_CE", "0" if mapped else "1")
    torch.manual_seed(7)
    L, H, B, D, NB, NP = 2, 2, 4, 8, 12, 8
    kv_pool = torch.randn((L, 2, NB, H, B, D), dtype=torch.bfloat16)
    plane_pool = torch.randn((L, NP, H, B, D), dtype=torch.bfloat16)
    kv_ref = kv_pool.clone()
    plane_ref = plane_pool.clone()

    tier, gpu = _make_tier(
        {
            "blocks": [PoolTensor("kv", lambda: kv_pool, axis=2)],
            "planes": [PoolTensor("win", lambda: plane_pool, axis=1)],
        },
        {"blocks": 10, "planes": 6},
        cap=3,
        mapped=mapped,
        gate_restore_events=True,
    )
    try:
        # Spill 5 blocks and 3 planes to host RAM, then wipe their GPU targets.
        tier.run_step({
            "spill_blocks": _i32(0, 2, 4, 6, 8),
            "spill_slots": _i32(5, 3, 1, 7, 2),
            "spill_planes": _i32(0, 2, 4),
            "spill_plane_slots": _i32(4, 1, 0),
        })
        dst_blocks = _i32(1, 3, 5, 7, 9)
        dst_planes = _i32(1, 3, 5)
        kv_pool[:, :, dst_blocks].zero_()
        plane_pool[:, dst_planes].zero_()

        fwd_waits_before = len(gpu.fwd.waits)
        tier.enqueue_restore(
            42,
            _i32(5, 3, 1, 7, 2),
            dst_blocks,
            _i32(4, 1, 0),
            dst_planes,
        )
        # Worker finishes submitting copies on _restore_stream, but the fake GPU
        # completion event stays pending until restore_gate is released.
        tier._restore_queue.join()
        assert tier.poll_completed_restores() == []
        assert tier.counters["restore_ahead_jobs"] == 1
        assert tier.counters["restore_ahead_in_flight"] == 1
        assert tier.counters["steps_waited_on_restore"] == 0
        # Forward stream never waits on the detached restore stream.
        assert len(gpu.fwd.waits) == fwd_waits_before

        # Release completion event: non-blocking poll reports req 42 once.
        gpu.restore_gate.set()
        assert tier.poll_completed_restores() == [42]
        assert tier.poll_completed_restores() == []
        assert tier.counters["restore_ahead_in_flight"] == 0
        assert tier.counters["restore_ahead_blocks"] == 5
        assert tier.counters["restore_ahead_planes"] == 3
        assert tier.counters["restore_ahead_avg_ms"] >= 0.0
        assert tier.counters["steps_waited_on_restore"] == 0
        assert len(gpu.fwd.waits) == fwd_waits_before
        if mapped:
            assert tier.counters["mapped_chunks"] > 0
        else:
            assert tier.counters["mapped_chunks"] == 0
            assert tier.counters["run_copies"] > 0

        for src_b, dst_b in zip((0, 2, 4, 6, 8), (1, 3, 5, 7, 9)):
            assert torch.equal(kv_pool[:, :, dst_b], kv_ref[:, :, src_b])
        for src_p, dst_p in zip((0, 2, 4), (1, 3, 5)):
            assert torch.equal(plane_pool[:, dst_p], plane_ref[:, src_p])
    finally:
        tier.close()


def test_spill_before_restore_ordering_and_prereq_spills():
    torch.manual_seed(11)
    L, H, B, D, NB = 2, 2, 4, 8, 12
    kv_pool = torch.randn((L, 2, NB, H, B, D), dtype=torch.bfloat16)
    kv_ref = kv_pool.clone()
    tier, gpu = _make_tier(
        {"blocks": [PoolTensor("kv", lambda: kv_pool, axis=2)]},
        {"blocks": 10},
        cap=3,
        mapped=False,
        gate_restore_events=False,
    )
    try:
        s = tier.space("blocks")
        # 1. Host-slot RAW + reused-GPU-block WAR ordering:
        #    spill block 1 -> slot 7, then immediately restore slot 7 -> block 1.
        tier.run_step({"spill_blocks": _i32(1), "spill_slots": _i32(7)})
        spill_tick = int(s.last_spill[7])
        spill_ev = s.spill_ev[spill_tick % 8]
        gather_ev = s.gather_ev
        assert gather_ev is not None
        kv_pool[:, :, 1].zero_()

        fwd_waits_before = len(gpu.fwd.waits)
        tier.enqueue_restore(7, _i32(7), _i32(1))
        tier._restore_queue.join()
        assert tier.poll_completed_restores() == [7]
        assert spill_ev in tier._restore_stream.waits
        assert gather_ev in tier._restore_stream.waits
        assert len(gpu.fwd.waits) == fwd_waits_before
        assert tier.counters["steps_waited_on_restore"] == 0
        assert torch.equal(kv_pool[:, :, 1], kv_ref[:, :, 1])

        # 2. Prerequisite spill on a 0-scheduled-row step:
        #    block 2 is evicted into slot 5 and overwritten by slot 7 (block 1).
        tier.enqueue_restore(
            8,
            _i32(7),
            _i32(2),
            prereq={"spill_blocks": _i32(2), "spill_slots": _i32(5)},
        )
        tier._restore_queue.join()
        assert tier.poll_completed_restores() == [8]
        # Slot 5 received block 2's bytes BEFORE block 2 was overwritten by slot 7.
        assert torch.equal(s.host[0][5], kv_ref[:, :, 2])
        assert torch.equal(kv_pool[:, :, 2], kv_ref[:, :, 1])

        # 3. Rotated conversation queued on slot 6 is forced before async restore,
        #    and _restore_stream waits on _conv_ev so a block reused after
        #    rotate_flush cannot be overwritten while spill_stream gathers it.
        assert tier.run_step({
            "rotate_blocks": _i32(3),
            "rotate_slots": _i32(6),
            "rotate_lens": _i32(1),
        }) is False
        kv_pool[:, :, 10].zero_()
        tier.enqueue_restore(9, _i32(6), _i32(10))
        conv_ev = tier._conv_ev
        assert conv_ev is not None
        tier._restore_queue.join()
        assert tier.poll_completed_restores() == [9]
        assert tier.counters["conv_forced"] == 1
        assert conv_ev in tier._restore_stream.waits
        assert torch.equal(s.host[0][6], kv_ref[:, :, 3])
        assert torch.equal(kv_pool[:, :, 10], kv_ref[:, :, 3])

        # 4. Zero extra GPU staging buffers: async restore reuses s.in_stage
        #    cleanly even when interleaved with a synchronous restore.
        assert not hasattr(s, "async_in_stage")
        kv_pool[:, :, 11].zero_()
        tier.restore(_i32(6), _i32(11))
        assert torch.equal(kv_pool[:, :, 11], kv_ref[:, :, 3])
    finally:
        tier.close()


def test_clean_shutdown_joins_worker_and_rejects_late_enqueue():
    kv_pool = torch.zeros((1, 2, 4, 1, 2, 4), dtype=torch.bfloat16)
    tier, _gpu = _make_tier(
        {"blocks": [PoolTensor("kv", lambda: kv_pool, axis=2)]},
        {"blocks": 4},
        cap=2,
    )
    tier.run_step({"spill_blocks": _i32(0), "spill_slots": _i32(0)})
    tier.enqueue_restore(1, _i32(0), _i32(1))
    tier._restore_queue.join()
    assert tier.poll_completed_restores() == [1]

    worker = tier._restore_thread
    assert worker is not None and worker.is_alive()
    # stop_restore_worker joins the thread while preserving spaces/counters for exit logs.
    tier.stop_restore_worker()
    assert tier._restore_thread is None
    assert not worker.is_alive()
    assert len(tier.spaces) == 1
    assert tier.counters["restore_ahead_jobs"] == 1
    with pytest.raises(RuntimeError, match="closed"):
        tier.enqueue_restore(2, _i32(0), _i32(1))
    tier.close()
    # Second close is idempotent.
    tier.close()


def test_runner_and_serve_bridge_wiring_and_layout_rule():
    # GenerationModelRunner delegates safely when kv_host_tier is None or attached.
    runner = GenerationModelRunner.__new__(GenerationModelRunner)
    runner.kv_host_tier = None
    assert runner.poll_completed_restores() == []
    runner.enqueue_host_restores([])

    recorded: list[tuple] = []
    started = {"n": 0}

    class _FakeTier:
        def __init__(self):
            self.cost_sink = None
            self.spill_cost_sink = None

        def start_restore_worker(self):
            started["n"] += 1

        def enqueue_restore(self, rid, rs, rb, rps=(), rp=(), prereq=None):
            recorded.append((rid, list(rs), list(rb), list(rps), list(rp), prereq))

        def poll_completed_restores(self):
            return [101, 202]

    tier = _FakeTier()
    runner.kv_host_tier = tier
    runner.enqueue_host_restores([{
        "req_id": 101,
        "restore_slots": [1, 2],
        "restore_blocks": [3, 4],
        "restore_plane_slots": [0],
        "restore_planes": [1],
        "prereq": {"spill_blocks": [3], "spill_slots": [9]},
    }])
    assert recorded == [(101, [1, 2], [3, 4], [0], [1], {"spill_blocks": [3], "spill_slots": [9]})]
    assert runner.poll_completed_restores() == [101, 202]

    # connect_kv_host_tier registers callbacks on the server and starts the worker.
    wired = {}

    class _FakeServer:
        def set_host_restore_cost(self, *args):
            pass

        def set_host_spill_cost(self, *args):
            pass

        def set_host_restore_callbacks(self, poll_fn, enq_fn):
            wired["poll"] = poll_fn
            wired["enqueue"] = enq_fn
            return True

    connect_kv_host_tier(runner, _FakeServer())
    assert wired["poll"] == runner.poll_completed_restores
    assert wired["enqueue"] == runner.enqueue_host_restores
    assert started["n"] == 1

    # Layout rule: enabled on ep/replicas/single, off on tp, operator override wins.
    assert "TND_KV_HOST_RESTORE_AHEAD" in LAYOUT_ENV_RULES
    for kind, expected in (("ep", "1"), ("replicas", "1"), ("single", "1"), ("tp", "0")):
        decs = {
            d.name: d
            for d in layout_env_decisions(ServeLayout(kind, 4 if kind != "single" else 1, "test"),
                                          env={}, gpu="b300")
        }
        assert decs["TND_KV_HOST_RESTORE_AHEAD"].value == expected
        assert not decs["TND_KV_HOST_RESTORE_AHEAD"].operator

    override = {
        d.name: d
        for d in layout_env_decisions(
            ServeLayout("ep", 4, "test"),
            env={"TND_KV_HOST_RESTORE_AHEAD": "0"},
            gpu="b300",
        )
    }
    assert override["TND_KV_HOST_RESTORE_AHEAD"].value == "0"
    assert override["TND_KV_HOST_RESTORE_AHEAD"].operator


def test_async_restore_worker_handles_inference_mode_pool_tensors():
    """Production KV pool tensors are allocated inside torch.inference_mode(),
    and inference_mode is thread-local: the background restore worker and
    ServeLoop prereq/pump callers run outside inference_mode and must still
    copy/scatter into inference tensors cleanly."""
    with torch.inference_mode():
        kv_pool = torch.randn((2, 2, 8, 1, 2, 4), dtype=torch.bfloat16)
        plane_pool = torch.randn((2, 4, 2, 4), dtype=torch.bfloat16)
    assert kv_pool.is_inference()
    assert plane_pool.is_inference()
    kv_ref = kv_pool.clone()
    plane_ref = plane_pool.clone()

    # Tier built outside inference_mode (mirrors attach_kv_engine in serve.py).
    tier, _gpu = _make_tier(
        {
            "blocks": [PoolTensor("kv", lambda: kv_pool, axis=2)],
            "planes": [PoolTensor("win", lambda: plane_pool, axis=1)],
        },
        {"blocks": 8, "planes": 4},
        cap=2,
    )
    try:
        # Spill + rotated-conversation pump called outside inference_mode.
        tier.run_step({
            "spill_blocks": _i32(0, 1, 2),
            "spill_slots": _i32(0, 1, 2),
            "spill_planes": _i32(0, 1),
            "spill_plane_slots": _i32(0, 1),
            "rotate_blocks": _i32(3),
            "rotate_slots": _i32(3),
            "rotate_lens": _i32(1),
        })
        assert tier.pump() == 1

        with torch.inference_mode():
            kv_pool[:, :, 4:8].zero_()
            plane_pool[:, 2:4].zero_()

        # Background worker thread + prereq spill both run outside inference_mode.
        tier.enqueue_restore(
            302,
            _i32(0, 1, 2, 3),
            _i32(4, 5, 6, 7),
            _i32(0, 1),
            _i32(2, 3),
            prereq={"spill_blocks": _i32(0), "spill_slots": _i32(5)},
        )
        tier._restore_queue.join()
        assert tier.poll_completed_restores() == [302]
        for dst, src in ((4, 0), (5, 1), (6, 2), (7, 3)):
            assert torch.equal(kv_pool[:, :, dst], kv_ref[:, :, src])
        assert torch.equal(plane_pool[:, 2], plane_ref[:, 0])
        assert torch.equal(plane_pool[:, 3], plane_ref[:, 1])
    finally:
        tier.close()


@pytest.mark.parametrize("mapped", [False, True])
def test_async_restore_ahead_with_float8_e4m3fn_pool_tensor_on_cpu(mapped: bool, monkeypatch):
    """Detached async restore-ahead copies `float8_e4m3fn` pools (like V4.1's
    `V41WindowStore.vals` with a trailing trash slot) bit-exact on CPU via
    `PoolTensor.copy_dtype()` uint8 views."""
    monkeypatch.setenv("TND_KV_HOST_RESTORE_AHEAD_CE", "0" if mapped else "1")
    torch.manual_seed(19)
    L, NB, BS, W = 2, 8, 4, 32
    # +1 trailing trash slot, matching V41WindowStore.vals layout
    vals = torch.zeros((L, NB * BS + 1, W), dtype=torch.float8_e4m3fn)
    raw = torch.randint(0, 120, (L, NB * BS, W), dtype=torch.uint8)
    vals[:, : NB * BS].view(torch.uint8).copy_(raw)
    ref_bytes = vals.view(torch.uint8).clone()

    pt = PoolTensor("window.vals", lambda: vals, axis=1, unit=BS)
    assert pt.copy_dtype() == torch.uint8
    tier, _gpu = _make_tier({"blocks": [pt]}, {"blocks": 6}, cap=2, mapped=mapped)
    try:
        tier.run_step({"spill_blocks": _i32(0, 2, 5), "spill_slots": _i32(4, 1, 2)})
        vals[:, 1 * BS : 2 * BS].view(torch.uint8).zero_()
        vals[:, 3 * BS : 4 * BS].view(torch.uint8).zero_()
        vals[:, 6 * BS : 7 * BS].view(torch.uint8).zero_()
        tier.enqueue_restore(77, _i32(4, 1, 2), _i32(1, 3, 6))
        tier._restore_queue.join()
        assert tier.poll_completed_restores() == [77]
        cur = vals.view(torch.uint8)
        for src_b, dst_b in ((0, 1), (2, 3), (5, 6)):
            assert torch.equal(
                cur[:, dst_b * BS : (dst_b + 1) * BS],
                ref_bytes[:, src_b * BS : (src_b + 1) * BS],
            )
    finally:
        tier.close()
