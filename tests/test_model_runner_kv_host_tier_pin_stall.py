"""CPU tests of the host tier's pin thread:
the fault-in runs in short slices with no hugepage advice, 2 MiB pages come from MADV_COLLAPSE on the background
thread only, and a concurrent mmap waits briefly while a fault-in runs. The pin thread used to hold the process's
address-space lock for a whole 64 MiB piece with 2 MiB page advice: on 1x B200 up to 6.2 s, and the serve loop
stalled 2-48 s.

The page-size chooser (plan §3.1): the pin thread collapses a chunk only ahead of the step's demand, and only when
the measured gain of 2 MiB pages (registration time, restores from 2 MiB slots) covers the measured collapse cost.
A slow or refused collapse costs a probe interval; nothing turns the collapse off for good."""
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # FakeGpu of the copy test


def test_fault_in_runs_in_short_slices_without_hugepage_advice(monkeypatch):
    """The stall (plan §2): one MADV_POPULATE_WRITE call holds the
    process's address-space lock for its whole range, and with MADV_HUGEPAGE a
    64 MiB call took 6.2 s on 1x B200 while the step thread's mmap waited. The
    fault-in now goes in slices of `_prefault_slice_bytes`, and no range gets
    the hugepage advice."""
    kvh = pytest.importorskip("tnd.kv_host_tier")
    calls = []

    class Lib:
        def madvise(self, addr, n, advice):
            calls.append((addr, n, advice))
            return 0

    monkeypatch.setattr(kvh, "_libc", lambda: Lib())
    two = 2 << 20
    assert kvh._prefault(0, 10 << 20, two) == "populate"
    assert [c[1] for c in calls] == [two] * 5
    assert all(c[2] == kvh._MADV_POPULATE_WRITE for c in calls)
    assert [c[0] for c in calls] == [i * two for i in range(5)]
    # The slice rule: the fault-in rate x pin_share x the step period, at least the first slice.
    t = object.__new__(kvh.KVHostTier)
    t.pin_share, t.step_period_s = 0.10, 0.0
    lazy = types.SimpleNamespace(counters={"fault_s": 0.0, "registered_bytes": 0})
    assert t._prefault_slice_bytes(lazy) == kvh.PREFAULT_FIRST_SLICE
    t.step_period_s = 0.008
    lazy.counters = {"fault_s": 1.0, "registered_bytes": 3_400 << 20}   # 3.4 GB/s
    assert t._prefault_slice_bytes(lazy) == int(0.10 * 0.008 * (3_400 << 20))
    # no hugepage advice on a reservation larger than one piece
    advised = []
    import mmap as _mm
    real = _mm.mmap

    class Spy(real):
        def madvise(self, *a):
            advised.append(a)
            return super().madvise(*a)

    monkeypatch.setattr(kvh.mmap, "mmap", Spy)
    import torch
    kvh.LazyPinnedHost([((1 << 20,), torch.uint8)], 80, register=None, unregister=None,
                       background=False)
    assert all(a[0] != kvh._MADV_HUGEPAGE for a in advised)


def test_collapse_runs_on_the_background_thread_only(monkeypatch):
    """2 MiB pages come from MADV_COLLAPSE after the 4 KiB fault-in, one unit per
    call, and only on the pin thread: a step that waits for pinning (`ensure`)
    does not also wait for a collapse. A refused unit stops that range's
    collapse, and so does a step that starts waiting (``stop``)."""
    kvh = pytest.importorskip("tnd.kv_host_tier")
    import torch
    calls = []

    class Lib:
        def __init__(self, refuse_from=None):
            self.refuse_from = refuse_from

        def madvise(self, addr, n, advice):
            calls.append((addr, n, advice))
            if advice == kvh._MADV_COLLAPSE and self.refuse_from is not None and addr >= self.refuse_from:
                return -1
            return 0

    huge = kvh._HUGE
    monkeypatch.setattr(kvh, "_libc", lambda: Lib())
    made, _ = kvh._collapse(huge, 5 * huge)
    assert made == 5 * huge
    assert [c for c in calls if c[2] == kvh._MADV_COLLAPSE] == [(huge * (i + 1), huge, kvh._MADV_COLLAPSE) for i in range(5)]
    calls.clear()
    monkeypatch.setattr(kvh, "_libc", lambda: Lib(refuse_from=3 * huge))
    made, _ = kvh._collapse(huge, 5 * huge)
    assert made == 2 * huge
    monkeypatch.setattr(kvh, "_libc", lambda: Lib())
    asked = []
    made, _ = kvh._collapse(huge, 5 * huge, stop=lambda: asked.append(1) or len(asked) > 2)
    assert made == 2 * huge              # a step started waiting: no third unit

    seen = []
    monkeypatch.delenv("TND_KV_HOST_COLLAPSE", raising=False)
    lazy = kvh.LazyPinnedHost([((1 << 20,), torch.uint8)], 256, register=lambda p, n: 0,
                              unregister=lambda p: 0, background=False,
                              prefault=lambda p, n: "populate",
                              collapse=lambda p, n, stop=None: seen.append(n) or (0, 0.0))
    lazy.ensure(8)                       # the step's synchronous path
    assert 8 <= lazy.pinned < lazy.slots and seen == []
    lazy._cv.acquire()
    try:
        lazy.target = lazy.slots
        lazy._register_step_locked(collapse=True)   # the background thread's call
    finally:
        lazy._cv.release()
    assert seen and lazy.collapse_mode == "auto"    # collapsed nothing: measured, not switched off


def test_sliced_fault_in_bounds_a_concurrent_mmap_wait():
    """The probe's bound, kept: while `_prefault` faults 32 MiB in 2 MiB slices,
    another thread's mmap + munmap of 1 MiB never waits long (on 1x B200: at most
    1.6 ms; one unsliced 64 MiB call with hugepage advice: 6.2 s). The bound here
    is loose for shared CI machines. Off Linux there is no populate call to
    measure, and the fault-in falls back to memset."""
    kvh = pytest.importorskip("tnd.kv_host_tier")
    import mmap as _mm
    import threading
    import time as _t
    n = 32 << 20
    m = _mm.mmap(-1, n, flags=_mm.MAP_PRIVATE | _mm.MAP_ANONYMOUS)
    import ctypes
    ptr = ctypes.addressof(ctypes.c_char.from_buffer(m))
    waits, stop = [], []

    def churn():
        while not stop:
            t = _t.perf_counter()
            x = _mm.mmap(-1, 1 << 20)
            x[0] = 1
            x.close()
            waits.append(_t.perf_counter() - t)
            _t.sleep(0.0005)

    th = threading.Thread(target=churn)
    th.start()
    how = kvh._prefault(ptr, n, 2 << 20)
    stop.append(1)
    th.join()
    del ctypes
    assert how in ("populate", "memset")
    assert waits and max(waits) < 0.25


def _bg(lazy):
    """One chunk of the pin thread (`LazyPinnedHost._run`'s call)."""
    lazy._cv.acquire()
    try:
        lazy._register_step_locked(collapse=True)
    finally:
        lazy._cv.release()


def _pinner(kvh, collapse, slots=4096):
    import torch
    return kvh.LazyPinnedHost([((1 << 20,), torch.uint8)], slots, register=lambda p, n: 0,
                              unregister=lambda p: 0, background=False,
                              prefault=lambda p, n: "populate", collapse=collapse)


def test_page_size_chooser_collapses_ahead_of_demand_only_when_it_pays(monkeypatch):
    """The rule that replaced "collapse every background chunk": on 1x B200 the
    collapse doubled the pin thread's time per GiB (0.45 s collapse against
    0.36 s fault-in and registration) and added 40-90 ms of pinning waits per
    copy burst, while 2 MiB pages saved 0.04 s/GiB of registration. So: 4 KiB
    while the step's demand is ahead of pinning; ahead of it, 2 MiB only when
    the measured gain (registration + restores) is at least the measured cost."""
    kvh = pytest.importorskip("tnd.kv_host_tier")
    monkeypatch.delenv("TND_KV_HOST_COLLAPSE", raising=False)
    seen = []

    def col(p, n, stop=None):
        seen.append(n)
        return n // kvh._HUGE * kvh._HUGE, 0.0          # every unit made 2 MiB

    lazy = _pinner(kvh, col)
    # 1. A step asked for 200 slots (what `request` records when a pin thread runs; this
    #    instance has none, so the test sets it): chunks behind that demand stay 4 KiB, and
    #    they measure the 4 KiB registration rate.
    lazy.need, lazy.target = 200, 300
    while lazy.pinned < 200:
        _bg(lazy)
        assert seen == [] and "behind" in lazy.page_why
    assert len(lazy.page_cost["reg_4k"]) == 4          # 4 full chunks of 64 slots
    lazy.need, lazy.target = 1000, lazy.pinned + 8     # a remainder chunk: no rate sample
    _bg(lazy)
    assert len(lazy.page_cost["reg_4k"]) == 4 and seen == []
    lazy.need = lazy.pinned
    # 2. Ahead of demand, nothing measured yet: the first chunk probes 2 MiB pages.
    lazy.target = lazy.slots
    _bg(lazy)
    assert len(seen) == 1 and lazy.page_why == "2 MiB: first probe"
    assert lazy.huge_share(range(lazy.pinned - 1, lazy.pinned)) == 1.0
    assert lazy.huge_share([0, 1]) == 0.0
    # 3. Measured as on the node: 0.07 s/GiB registration with 4 KiB, 0.035 with
    #    2 MiB, collapse 0.45 s/GiB. The gain does not pay: 4 KiB.
    g = kvh.GIB
    for k, v in (("reg_4k", 0.07), ("reg_2m", 0.035), ("collapse_s", 0.45), ("collapse_share", 1.0)):
        lazy.page_cost[k].clear()
        lazy.page_cost[k].extend([v / g if k != "collapse_share" else v] * 3)
    _bg(lazy)
    assert len(seen) == 1 and lazy.page_why.startswith("4 KiB: gain 0.035 < cost 0.450")
    # 4. Restores from 2 MiB slots measured faster by enough: 2 MiB pays.
    lazy.restore_gain = lambda: 0.5 / g
    _bg(lazy)
    assert len(seen) == 2 and lazy.page_why.startswith("2 MiB: gain")
    # 5. A step waiting for pinning: 4 KiB again, whatever the gain.
    lazy._waiters = 1
    _bg(lazy)
    assert len(seen) == 2 and "behind" in lazy.page_why
    lazy._waiters = 0
    # The override keeps 4 KiB pages.
    monkeypatch.setenv("TND_KV_HOST_COLLAPSE", "0")
    off = _pinner(kvh, col)
    off.target = off.slots
    _bg(off)
    assert len(seen) == 2 and off.page_why.startswith("4 KiB (TND_KV_HOST_COLLAPSE=0)")


def _arm_pinner(kvh, monkeypatch, collapse_s_per_gib=0.01):
    """A pinner under the "arm" policy's piece rule (`KVHostTier._pin_piece_bytes`,
    9 ms step, PIN_STEP_SHARE) on a fake clock: a registration takes 0.072 s/GiB
    on 4 KiB pages and 0.035 s/GiB on pages a collapse made 2 MiB (1x B200).
    13.9 GiB/s x 0.10 x 9 ms gives pieces of ~12.8 MiB after the first."""
    clock = {"t": 0.0, "huge": False}
    monkeypatch.setattr(kvh, "time", types.SimpleNamespace(perf_counter=lambda: clock["t"]))
    g = kvh.GIB

    def reg(p, n):
        clock["t"] += n * (0.035 if clock["huge"] else 0.072) / g
        clock["huge"] = False
        return 0

    def col(p, n, stop=None):
        clock["huge"] = True
        whole = n // kvh._HUGE * kvh._HUGE
        return whole, whole * collapse_s_per_gib / g

    import torch
    lazy = kvh.LazyPinnedHost([((1 << 20,), torch.uint8)], 4096, register=reg,
                              unregister=lambda p: 0, background=False,
                              prefault=lambda p, n: "populate", collapse=col)
    tier = types.SimpleNamespace(step_period_s=0.009, pin_share=kvh.PIN_STEP_SHARE)
    lazy.chunk_bytes = lambda: kvh.KVHostTier._pin_piece_bytes(tier, lazy)
    return lazy


def test_arm_pieces_after_the_build_chunk_still_measure_both_page_sizes(monkeypatch):
    """The reviewer's case on fc25a8022: the build-time chunk (`_alloc_space`'s
    request(1)) is PIN_MAX_CHUNK, every later "arm" piece ~12.8 MiB. The rate
    filter compared each chunk with the largest chunk so far, so no later chunk
    gave a sample: the 2 MiB side was never measured and the chooser stayed on
    4 KiB. Now each chunk is compared with the piece it was meant to take."""
    kvh = pytest.importorskip("tnd.kv_host_tier")
    monkeypatch.delenv("TND_KV_HOST_COLLAPSE", raising=False)
    lazy = _arm_pinner(kvh, monkeypatch)
    lazy.need, lazy.target = 1, 1 + 64              # request(1) at build: one 64 MiB chunk
    _bg(lazy)
    assert lazy.pinned == 64 and len(lazy.page_cost["reg_4k"]) == 1
    lazy.pin_all = True
    lazy.need, lazy.target = 100, lazy.slots        # the first copy list: behind demand, 4 KiB
    sizes = []
    while lazy.pinned < 100:
        p0 = lazy.pinned
        _bg(lazy)
        sizes.append(lazy.pinned - p0)
    assert sizes == [12, 12, 12]                    # ~12.8 MiB pieces of 1 MiB slots
    assert len(lazy.page_cost["reg_4k"]) == 4       # fc25a8022: 1 (the build chunk only)
    lazy.need = lazy.pinned
    p0 = lazy.pinned
    _bg(lazy)                                       # ahead of demand: the first probe
    assert lazy.page_why == "2 MiB: first probe"
    assert len(lazy.page_cost["reg_2m"]) == 1
    assert lazy.huge_share(range(p0, lazy.pinned)) == 1.0
    _bg(lazy)                                       # gain 0.037 >= cost 0.010 s/GiB
    assert lazy.page_why.startswith("2 MiB: gain 0.037 >= cost 0.010"), lazy.page_why
    assert len(lazy.page_cost["reg_2m"]) == 2


def test_a_remainder_chunk_under_arm_pieces_gives_no_rate_but_keeps_its_page_size(monkeypatch):
    """A chunk that the target cuts to a few slots still gives no rate sample
    (its per-call cost over few bytes read 0.246 s/GiB against 0.072, plan §4.4),
    whatever the piece size. Its slots still count as 2 MiB pages when a
    collapse made them so: the restore term reads `huge_share`."""
    kvh = pytest.importorskip("tnd.kv_host_tier")
    monkeypatch.setenv("TND_KV_HOST_COLLAPSE", "1")     # every background chunk 2 MiB
    lazy = _arm_pinner(kvh, monkeypatch)
    lazy.target = lazy.slots
    for _ in range(4):                                  # the 64 MiB chunk and three pieces
        _bg(lazy)
    assert len(lazy.page_cost["reg_2m"]) == 4
    p0 = lazy.pinned
    assert lazy._piece_slots() >= 12                    # ~12.8 MiB or more
    lazy.target = p0 + 2                                # a remainder of 2 slots
    _bg(lazy)
    assert lazy.pinned == p0 + 2
    assert len(lazy.page_cost["reg_2m"]) == 4
    assert lazy.huge_share(range(p0, p0 + 2)) == 1.0


def test_a_slow_collapse_costs_a_probe_interval_not_the_run(monkeypatch):
    """On 1x B200 one slow 2 MiB unit ended the collapse for the whole run
    (blocks space: 1.62 of 1.83 GiB, then 4 KiB for the other ~20 GiB in 3 of 3
    starts). Now a slow probe makes the next chunks 4 KiB, the chooser probes
    again after COLLAPSE_PROBE_BYTES, and the median of the recent probes
    drops the outlier once two fast probes follow it."""
    kvh = pytest.importorskip("tnd.kv_host_tier")
    monkeypatch.delenv("TND_KV_HOST_COLLAPSE", raising=False)
    monkeypatch.setattr(kvh, "COLLAPSE_PROBE_BYTES", 256 << 20)      # 4 chunks of 64 MiB
    took = {"s": 1.0}                                                  # the first probe: 1 s
    seen = []

    def col(p, n, stop=None):
        seen.append(took["s"])
        return n // kvh._HUGE * kvh._HUGE, took["s"]

    lazy = _pinner(kvh, col)
    lazy.ensure(64)                                  # the step's own chunk: not a sample
    assert not lazy.page_cost["reg_4k"]
    lazy.target = lazy.slots
    lazy.restore_gain = lambda: 1.0 / kvh.GIB      # 1 s/GiB of restores saved
    _bg(lazy)                                        # probe: 1 s per 64 MiB = 16 s/GiB
    assert seen == [1.0]
    took["s"] = 0.001                                # fast from now on (0.016 s/GiB)
    decisions = []
    for _ in range(16):
        n = len(seen)
        _bg(lazy)
        decisions.append("2M" if len(seen) > n else "4k")
    # 4 KiB until the interval (the first of them measures the 4 KiB registration),
    # a probe, 4 KiB (median of slow + fast still too high), the next probe, then
    # 2 MiB every chunk: the gain is back.
    assert decisions[:3] == ["4k"] * 3
    assert decisions[3] == "2M"
    first_on = decisions.index("2M", 4)
    assert all(d == "2M" for d in decisions[first_on:])
    assert first_on <= 8
    assert lazy.page_why.startswith("2 MiB: gain")


def test_restores_from_2mib_slots_feed_the_chooser_apart_from_4kib_slots():
    """The restore term of the gain is measured, not assumed: the sampled
    restore chunks of the blocks space are split by the page size of the slots
    they read, and the term is positive only when 2 MiB slots restore faster.
    On 1x B200 a mapped restore ran 33 ms per 1,600 MiB with either page size
    (plan §2), so the term must be able to stay 0."""
    kvh = pytest.importorskip("tnd.kv_host_tier")
    import numpy as np
    import torch
    from test_model_runner_kv_host_tier_copy import FakeGpu
    gpu = FakeGpu()
    took = {"ms": 0.0}

    class Ev:
        def __init__(self, enable_timing=False):
            self.ms = None

        def record(self, stream=None):
            self.ms = took["ms"]

        def query(self):
            return True

        def elapsed_time(self, other):
            return other.ms

    gpu.Event = Ev
    pool = torch.zeros((2, 16, 4), dtype=torch.float32)
    tier = kvh.KVHostTier({"blocks": [kvh.PoolTensor("kv", lambda: pool, axis=1)]}, {"blocks": 32},
                          max_copy_per_step=4, device="cpu", gpu=gpu, register=lambda p, n: 0)
    s = tier.space("blocks")
    s.lazy.ensure(s.host_slots)
    s.map_tried = True
    s.lazy._mark_huge(0, 8)              # slots 0-7 on 2 MiB pages, the rest 4 KiB
    assert s.lazy.restore_gain() == 0.0  # nothing measured
    for slots, ms in (([0, 1, 2, 3], 0.4), ([8, 9, 10, 11], 0.8)) * 4:   # 100 against 200 us/block
        took["ms"] = ms
        tier.restore(np.array(slots), np.array([0, 1, 2, 3]))
        tier._read_restore_cost()
    assert tier.restore_kind_us["2m"][1] == 4 and tier.restore_kind_us["4k"][1] == 4
    assert abs(tier.restore_kind_us["2m"][0] - 100.0) < 1e-6
    assert abs(tier.restore_kind_us["4k"][0] - 200.0) < 1e-6
    gain = s.lazy.restore_gain()
    # 100 us saved per restore x 32 restores over 32 slots asked for, per slot byte
    assert abs(gain - 100e-6 * (32 / 32) / s.slot_bytes) < 1e-12
    for _ in range(16):                  # 2 MiB slots now restore slower: no gain
        took["ms"] = 1.2
        tier.restore(np.array([0, 1, 2, 3]), np.array([0, 1, 2, 3]))
        tier._read_restore_cost()
    assert s.lazy.restore_gain() == 0.0
