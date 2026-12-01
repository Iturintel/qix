"""The host tier pins every slot before the server reports ready (CPU, no GPU).

A ``cudaHostRegister`` holds the CUDA driver while it runs. Under the lazy rule
DeepSeek-V4 registered its 16.85 GiB of plane slots per rank while cells ran
(4x B300 EP4, 2026-11-24): every decode step of the group waited 4.6 ms on
average for it (15.8 ms per step against 11.6 ms after). Since then the
default ("start") registers everything when the tier is built, in parallel
pieces, and a served step never registers.

`_Gpu` stands in for ``torch.cuda`` (CPU tensors, nothing asynchronous), and a
fake register records every call with the phase it came in.
"""
from __future__ import annotations

import contextlib
import logging
import os
import sys
import threading

import numpy as np
import pytest
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import tnd.kv_host_tier as kh  # noqa: E402


class _Event:
    def __init__(self, enable_timing=False):
        pass

    def record(self, stream=None):
        pass

    def query(self):
        return True

    def elapsed_time(self, other):
        return 0.0


class _Stream:
    def __init__(self, device=None):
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


class _Gpu:
    Event = _Event

    def __init__(self):
        self.fwd = _Stream()

    def Stream(self, device=None):
        return _Stream(device)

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


class _Reg:
    """A cudaHostRegister stand-in: records (ptr, nbytes, thread, phase)."""

    def __init__(self):
        self.calls = []
        self.phase = "build"
        self.lock = threading.Lock()

    def __call__(self, ptr, nbytes):
        with self.lock:
            self.calls.append((int(ptr), int(nbytes), threading.current_thread().name, self.phase))
        return 0


def _tier(reg, blocks=40, planes=9, **kw):
    """Two spaces over CPU pools: blocks (two pool tensors, one of them small)
    and planes, built with the module's default pin policy unless ``kw`` says."""
    kv = torch.randn((2, 64, 4, 32))               # 64 blocks of 2 x 4 x 32 floats = 1 KiB
    small = torch.randn((64, 8))                   # 32 B a block: a small host buffer
    pl = torch.randn((16, 3, 1024))                # 16 planes of 12 KiB
    spaces = {"blocks": [kh.PoolTensor("kv", lambda: kv, axis=1),
                         kh.PoolTensor("small", lambda: small, axis=0)],
              "planes": [kh.PoolTensor("window", lambda: pl, axis=0)]}
    tier = kh.KVHostTier(spaces, {"blocks": blocks, "planes": planes},
                         max_copy_per_step={"blocks": 4, "planes": 2}, device="cpu",
                         gpu=_Gpu(), register=reg, **kw)
    for s in tier.spaces:
        s.map_tried = True                         # no CUDA view on a CPU
    return tier


def _covered(reg, lz):
    """Every host buffer of ``lz`` is registered exactly once, contiguously."""
    for b in lz._bufs:
        base, length = b[1].data_ptr(), b[4]
        mine = sorted((p, n) for p, n, _t, _ph in reg.calls if base <= p < base + length)
        assert mine and mine[0][0] == base, "the buffer's first byte is registered"
        for (p0, n0), (p1, _n1) in zip(mine, mine[1:]):
            assert p0 + n0 == p1, "pieces are contiguous, none twice"
        assert mine[-1][0] + mine[-1][1] == base + length, "the last piece ends at the buffer's end"


def _pin_threads_alive():
    return [t.name for t in threading.enumerate() if t.name.startswith("tnd-kv-pin")]


# 1. The default pins every slot before ready, on every family and arm; lazy is
#    an explicit A/B override.
def test_the_default_policy_pins_every_slot_before_ready(monkeypatch, caplog):
    serve = pytest.importorskip("tnd.serve")
    from tnd.kv_cache import PagedKVCache, V4PagedKVCache
    monkeypatch.delenv("TND_KV_HOST_PIN_POLICY", raising=False)
    v4 = object.__new__(V4PagedKVCache)
    dense = PagedKVCache(num_layers=1, num_kv_heads=1, head_dim=8, num_blocks=4,
                         block_size=4, dtype=torch.float16, device="cpu")
    for cache in (v4, dense):
        for arm in ("gate", "start", "demand"):
            assert serve.host_tier_pin_policy(cache, arm) == "start", (type(cache), arm)
    monkeypatch.setenv("TND_KV_HOST_PIN_POLICY", "lazy")       # the A/B override
    assert serve.host_tier_pin_policy(v4, "gate") == "lazy"
    monkeypatch.setenv("TND_KV_HOST_PIN_POLICY", "sometimes")
    with pytest.raises(ValueError, match="TND_KV_HOST_PIN_POLICY"):
        serve.host_tier_pin_policy(v4, "gate")
    monkeypatch.delenv("TND_KV_HOST_PIN_POLICY")

    monkeypatch.setattr(kh, "PIN_WHOLE_BYTES", 4096)
    monkeypatch.setattr(kh, "PIN_START_PIECE", 8 * 4096, raising=False)
    caplog.set_level(logging.INFO, logger="tnd.kv_host_tier")
    reg = _Reg()
    tier = _tier(reg)                              # no pin_policy: the default
    assert tier.pin_policy == "start"
    for s in tier.spaces:
        assert s.lazy.pinned == s.host_slots, s.name
        assert s.lazy.pinned_bytes() >= s.host_slots * s.bytes_per_slot()
        _covered(reg, s.lazy)
    assert all(ph == "build" for _p, _n, _t, ph in reg.calls)
    assert tier.start_pin["calls"] == len(reg.calls) > 3
    assert tier.start_pin["pinned_bytes"] == tier.pinned_bytes()
    assert not _pin_threads_alive(), "no background pin thread under the default"
    line = [r.getMessage() for r in caplog.records if "before ready in" in r.getMessage()]
    assert line and "calls of up to" in line[0] and "longest call" in line[0] and "GiB/s" in line[0]
    tier.close()


# 2. No registration from a served step: spills and restores up to the last slot
#    of both spaces register nothing, and no step waits for pinning.
def test_no_registration_while_serving(monkeypatch):
    monkeypatch.delenv("TND_KV_HOST_PIN_POLICY", raising=False)
    monkeypatch.setattr(kh, "PIN_WHOLE_BYTES", 4096)
    reg = _Reg()
    tier = _tier(reg)
    built = len(reg.calls)
    reg.phase = "serving"
    i32 = lambda *v: np.array(v, dtype=np.int32)    # noqa: E731
    sb, sp = tier.space("blocks"), tier.space("planes")
    tier.run_step({"spill_blocks": i32(0, 1, 2), "spill_slots": i32(0, sb.host_slots - 1, 7),
                   "spill_planes": i32(3), "spill_plane_slots": i32(sp.host_slots - 1)})
    tier.run_step({"restore_slots": i32(sb.host_slots - 1), "restore_blocks": i32(5),
                   "restore_plane_slots": i32(sp.host_slots - 1), "restore_planes": i32(4)})
    serving = [c for c in reg.calls if c[3] == "serving"]
    assert serving == [], f"registered while serving: {serving[:3]}"
    assert len(reg.calls) == built
    assert tier.counters["pin_waits"] == 0
    assert not _pin_threads_alive()
    tier.close()


# 3. The boundaries: a tier that is off pins nothing; a buffer under
#    PIN_WHOLE_BYTES is one registration; the last piece of a large buffer is a
#    remainder that still ends at the buffer's last byte, and copies are cut
#    where a piece starts.
def test_tier_off_pins_nothing_and_the_last_piece_is_a_remainder(monkeypatch):
    monkeypatch.delenv("TND_KV_HOST_PIN_POLICY", raising=False)
    assert kh.build_host_tier(None, gib=0) is None   # off: nothing built, nothing pinned
    monkeypatch.setattr(kh, "PIN_WHOLE_BYTES", 4096)
    monkeypatch.setattr(kh, "PIN_START_PIECE", 16 * 1024, raising=False)
    reg = _Reg()
    tier = _tier(reg, blocks=37)                     # 37 slots: not a multiple of a piece
    lz = tier.space("blocks").lazy
    big, small = lz._bufs[0], lz._bufs[1]
    assert small[4] <= kh.PIN_WHOLE_BYTES < big[4]
    in_small = [c for c in reg.calls if small[1].data_ptr() <= c[0] < small[1].data_ptr() + small[4]]
    assert len(in_small) == 1 and in_small[0][1] == small[4]
    _covered(reg, lz)
    assert lz.pinned == 37 and lz.bounds, "pieces of the large buffer start at the cuts"
    assert 37 % lz.bounds[0] != 0, "the last piece is a remainder"
    cut = lz.bounds[-1]
    assert lz.split([(0, cut - 1, 3)]) == [(0, cut - 1, 1), (1, cut, 2)]
    tier.close()
    # The lazy override still pins nothing at build (the A/B arm).
    reg2 = _Reg()
    tier2 = _tier(reg2, pin_policy="lazy")
    assert all(s.lazy.pinned == 0 for s in tier2.spaces)
    assert tier2.start_pin is None
    tier2.close()
