"""GPU tests of `tnd.kv_host_tier.KVHostTier` ( B3).

Skips without CUDA. Every copy list here is synthetic: the C++ core that emits
the lists (B2) is tested on its own.
"""
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA not available", allow_module_level=True)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from tnd.kv_host_tier import (  # noqa: E402
    KVHostTier, PoolTensor, build_host_tier, dense_pool_tensors,
)
from tnd.kv_cache import PagedKVCache  # noqa: E402

L, H, B, D = 3, 2, 4, 8


def _pool(n_blocks, dtype=torch.float16, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn((L, 2, n_blocks, H, B, D), device="cuda", dtype=torch.float32,
                       generator=g).to(dtype)


def _tier(pool, host_slots, cap):
    return KVHostTier({"blocks": [PoolTensor("kv", lambda: pool, axis=2)]},
                      {"blocks": host_slots}, max_copy_per_step=cap)


def _i32(*v):
    return np.array(v, dtype=np.int32)


def test_round_trip_byte_exact_random_blocks():
    pool = _pool(64, dtype=torch.bfloat16)
    ref = pool.clone()
    tier = _tier(pool, 40, 16)
    rng = np.random.default_rng(1)
    src = rng.choice(32, 16, replace=False).astype(np.int32)
    slots = rng.choice(40, 16, replace=False).astype(np.int32)
    dst = (32 + rng.choice(32, 16, replace=False)).astype(np.int32)
    tier.run_step({"spill_blocks": src, "spill_slots": slots})
    pool.zero_()                       # the new owners write the blocks
    tier.run_step({"restore_slots": slots, "restore_blocks": dst})
    torch.cuda.synchronize()
    for s, d in zip(src, dst):
        a = pool[:, :, int(d)].contiguous().view(torch.uint8)
        b = ref[:, :, int(s)].contiguous().view(torch.uint8)
        assert torch.equal(a, b)
    tier.close()


def test_no_host_sync_on_the_step_path():
    pool = _pool(32)
    tier = _tier(pool, 16, 8)
    tier.run_step({"spill_blocks": _i32(1), "spill_slots": _i32(0)})   # warm events
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        for step in range(20):
            tier.run_step({"spill_blocks": _i32(step % 8, 8 + step % 8),
                           "spill_slots": _i32(step % 16, (step + 5) % 16),
                           "restore_slots": _i32((step + 5) % 16),
                           "restore_blocks": _i32(20 + step % 8)})
    finally:
        torch.cuda.set_sync_debug_mode(0)
    torch.cuda.synchronize()
    # idx_waits (the index ring wrapped while a copy still read its buffer, so
    # the host waited on a GPU event) is not asserted: it depends on GPU timing.
    # On an RTX 5080 shared with other processes this run counts 0-6 of them.
    # The bytes above are the check.
    tier.close()


def test_spill_then_restore_same_slot_same_step():
    """The restore must read the bytes the same step's spill wrote."""
    pool = _pool(16)
    ref = pool.clone()
    tier = _tier(pool, 8, 4)
    tier.run_step({"spill_blocks": _i32(3), "spill_slots": _i32(5),
                   "restore_slots": _i32(5), "restore_blocks": _i32(3 + 8)})
    torch.cuda.synchronize()
    assert torch.equal(pool[:, :, 11], ref[:, :, 3])
    tier.close()


def test_restore_into_the_block_being_spilled():
    """Block 2 goes out to slot 0 and, in the same step, receives slot 1."""
    pool = _pool(16)
    ref = pool.clone()
    tier = _tier(pool, 8, 4)
    tier.run_step({"spill_blocks": _i32(7), "spill_slots": _i32(1)})
    tier.run_step({"spill_blocks": _i32(2), "spill_slots": _i32(0),
                   "restore_slots": _i32(1), "restore_blocks": _i32(2)})
    tier.run_step({"restore_slots": _i32(0), "restore_blocks": _i32(9)})
    torch.cuda.synchronize()
    assert torch.equal(pool[:, :, 2], ref[:, :, 7])
    assert torch.equal(pool[:, :, 9], ref[:, :, 2])
    tier.close()


def test_one_slot_restored_into_two_blocks():
    pool = _pool(16)
    ref = pool.clone()
    tier = _tier(pool, 8, 4)
    tier.run_step({"spill_blocks": _i32(4), "spill_slots": _i32(6)})
    tier.run_step({"restore_slots": _i32(6, 6), "restore_blocks": _i32(10, 12)})
    torch.cuda.synchronize()
    assert torch.equal(pool[:, :, 10], ref[:, :, 4])
    assert torch.equal(pool[:, :, 12], ref[:, :, 4])
    tier.close()


@pytest.mark.parametrize("n", [8, 9, 21])
def test_lists_at_and_past_the_staging_bound(n):
    """cap = 8: n = 8 is one chunk, 9 and 21 are copied in chunks in one step."""
    pool = _pool(64)
    ref = pool.clone()
    tier = _tier(pool, 32, 8)
    src = np.arange(n, dtype=np.int32)
    slots = np.arange(31, 31 - n, -1, dtype=np.int32)    # descending: runs of 1
    dst = np.arange(32, 32 + n, dtype=np.int32)
    tier.run_step({"spill_blocks": src, "spill_slots": slots,
                   "restore_slots": slots, "restore_blocks": dst})
    torch.cuda.synchronize()
    assert torch.equal(pool[:, :, 32:32 + n], ref[:, :, 0:n])
    assert tier.counters["spill_chunks"] == -(-n // 8)
    tier.close()


def test_absent_or_empty_lists_do_nothing():
    pool = _pool(8)
    tier = _tier(pool, 4, 2)
    assert tier.run_step({}) is False
    assert tier.run_step({"spill_blocks": _i32(), "spill_slots": _i32()}) is False
    assert tier.counters["steps"] == 0
    tier.close()


def test_out_of_range_slot_raises():
    pool = _pool(8)
    tier = _tier(pool, 4, 2)
    with pytest.raises(IndexError):
        tier.run_step({"spill_blocks": _i32(1), "spill_slots": _i32(4)})
    tier.close()


@pytest.mark.parametrize("delay", [None, "spill", "restore"])
def test_randomized_2000_steps_against_cpu_reference(delay):
    """Random spill/restore lists and random KV writes, no host sync between
    steps; checked against a CPU model of the pool and the host store.

    A block's content is ``base + v`` with v a per-block float, so the reference
    keeps one number per block and per host slot.
    Per step, as in serving: spills read the pool as the step starts; restores
    land after the spills; then the step's forward writes some blocks."""
    n_blocks, n_slots, cap = 48, 24, 6
    base = torch.randn((L, 2, H, B, D), device="cuda", dtype=torch.float32)
    pool = torch.empty((L, 2, n_blocks, H, B, D), device="cuda", dtype=torch.float32)
    val = np.arange(n_blocks, dtype=np.float64)           # reference pool
    for b in range(n_blocks):
        pool[:, :, b].copy_(base + float(val[b]))
    host = np.full(n_slots, np.nan)                        # reference host store
    tier = _tier(pool, n_slots, cap)
    if delay is not None:
        # Make one copy stream slow so every missing event wait corrupts bytes.
        tier.delay_cycles[delay] = 200_000
    rng = np.random.default_rng(7)
    next_v = float(n_blocks)
    for step in range(2000):
        ns = int(rng.integers(0, cap + 3))                 # sometimes past the bound
        nr = int(rng.integers(0, cap + 3))
        sb = rng.choice(n_blocks, ns, replace=False).astype(np.int32)
        ss = rng.choice(n_slots, ns, replace=False).astype(np.int32)
        filled = np.flatnonzero(~np.isnan(host))
        start_host = host.copy()
        for b, s in zip(sb, ss):
            host[s] = val[b]
        filled = np.flatnonzero(~np.isnan(host))
        nr = min(nr, filled.size)
        rs = rng.choice(filled, nr, replace=True).astype(np.int32) if nr else np.zeros(0, np.int32)
        rb = rng.choice(n_blocks, nr, replace=False).astype(np.int32)
        new_val = val.copy()
        for s, b in zip(rs, rb):
            new_val[b] = host[s]
        tier.run_step({"spill_blocks": sb, "spill_slots": ss,
                       "restore_slots": rs, "restore_blocks": rb})
        # The forward writes 0-3 blocks after the copies.
        for b in rng.choice(n_blocks, int(rng.integers(0, 4)), replace=False):
            next_v += 1.0
            new_val[b] = next_v
            pool[:, :, int(b)].copy_(base + next_v)
        val = new_val
        del start_host
        if step % 250 == 249 or step == 1999:
            torch.cuda.synchronize()
            want = base.unsqueeze(2) + torch.as_tensor(val, device="cuda",
                                                       dtype=torch.float32).view(1, 1, -1, 1, 1, 1)
            assert torch.equal(pool, want), f"pool differs at step {step}"
            tier.spill_stream.synchronize()
            h = tier.space("blocks").host[0]
            for s in np.flatnonzero(~np.isnan(host)):
                assert torch.equal(h[int(s)], (base + float(host[s])).cpu()), \
                    f"host slot {s} differs at step {step}"
    # idx_waits (the index ring wrapped while a copy still read its buffer, so
    # the host waited on a GPU event) is not asserted: it depends on GPU timing.
    # On an RTX 5080 shared with other processes this run counts 0-6 of them.
    # The bytes above are the check.
    tier.close()


def test_dense_cache_builder_and_tier_off_allocates_nothing():
    cache = PagedKVCache(num_layers=2, num_kv_heads=2, head_dim=8, num_blocks=16,
                         block_size=4, dtype=torch.float16, device="cuda")
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    assert build_host_tier(cache, gib=0, max_copy_per_step=4) is None
    assert torch.cuda.memory_allocated() == before
    [pt] = dense_pool_tensors(cache)
    assert pt.block_bytes() == 2 * 2 * 2 * 4 * 8 * 2
    # A size too small for one block is also off.
    assert build_host_tier(cache, gib=1e-9, max_copy_per_step=4,
                           meminfo=(256 << 30, 200 << 30)) is None
    tier = build_host_tier(cache, gib=1 / 1024, max_copy_per_step=4,
                           meminfo=(256 << 30, 200 << 30))
    assert tier.host_slots() == (1 << 20) // pt.block_bytes()
    # Lazy pinning: nothing pinned at start.
    assert tier.pinned_bytes() == 0
    assert not tier.space("blocks").host[0].is_pinned()
    tier.run_step({"spill_blocks": _i32(3), "spill_slots": _i32(0)})
    torch.cuda.synchronize()
    assert tier.pinned_bytes() > 0
    assert tier.space("blocks").host[0].is_pinned()
    tier.close()


def test_lazy_pinning_long_lists_in_small_chunks_byte_exact():
    """Small staging (3 rows) and lists of 40 blocks: every list is copied in
    chunks inside one step, into host slots pinned on first use as the
    high-water mark rises. Bytes come back exact and pinned memory grows with
    the slots named, not with the slots that exist."""
    import tnd.kv_host_tier as kh
    old = (kh.PIN_FIRST_CHUNK, kh.PIN_MAX_CHUNK, kh.PIN_WHOLE_BYTES)
    kh.PIN_FIRST_CHUNK = kh.PIN_MAX_CHUNK = 16 << 10
    kh.PIN_WHOLE_BYTES = 0
    try:
        pool = _pool(128, dtype=torch.float16, seed=3)
        ref = pool.clone()
        tier = _tier(pool, 4000, 3)
        per = tier.bytes_per_slot()
        assert tier.pinned_bytes() == 0
        for k in range(3):
            src = np.arange(40 * k, 40 * k + 40, dtype=np.int32) % 128
            slots = np.arange(40 * k, 40 * k + 40, dtype=np.int32)
            tier.run_step({"spill_blocks": src, "spill_slots": slots})
        torch.cuda.synchronize()
        named = 120 * per
        assert named <= tier.pinned_bytes() < 4000 * per
        assert tier.space("blocks").lazy.bounds, "the lists crossed registrations"
        pool.zero_()
        rs = np.arange(0, 120, dtype=np.int32)
        dst = (rs % 128).astype(np.int32)
        tier.run_step({"restore_slots": rs, "restore_blocks": dst})
        torch.cuda.synchronize()
        assert torch.equal(pool[:, :, :120].contiguous().view(torch.uint8),
                           ref[:, :, :120].contiguous().view(torch.uint8))
        assert tier.counters["spill_chunks"] == 3 * 14 and tier.counters["restore_chunks"] == 40
        tier.close()
    finally:
        kh.PIN_FIRST_CHUNK, kh.PIN_MAX_CHUNK, kh.PIN_WHOLE_BYTES = old


def test_restore_cost_is_measured_and_pushed():
    pool = _pool(64)
    tier = _tier(pool, 64, 8)
    got = []
    tier.cost_sink = got.append
    for k in range(12):
        tier.run_step({"spill_blocks": _i32(k), "spill_slots": _i32(k)})
        tier.run_step({"restore_slots": np.arange(8, dtype=np.int32),
                       "restore_blocks": np.arange(32, 40, dtype=np.int32)})
        torch.cuda.synchronize()
    tier.run_step({"spill_blocks": _i32(20), "spill_slots": _i32(20)})
    assert tier.restore_cost_samples >= 4
    assert tier.restore_cost_us > 0
    assert got and got[-1] == pytest.approx(tier._cost_pushed)
    tier.close()


def test_spill_only_steps_with_a_slow_spill_stream():
    """Steps that only spill, each followed by a KV write of the spilled block.
    The spill staging is a ring of two: step k+2's gather must wait for step k's
    host copies, or step k's slot receives step k+2's bytes."""
    base = torch.randn((L, 2, H, B, D), device="cuda", dtype=torch.float32)
    pool = torch.empty((L, 2, 8, H, B, D), device="cuda", dtype=torch.float32)
    tier = _tier(pool, 64, 4)
    tier.delay_cycles["spill"] = 2_000_000
    for step in range(48):
        pool[:, :, 0].copy_(base + float(step))
        tier.run_step({"spill_blocks": _i32(0), "spill_slots": _i32(step)})
    torch.cuda.synchronize()
    h = tier.space("blocks").host[0]
    for step in range(48):
        assert torch.equal(h[step], (base + float(step)).cpu()), f"slot {step}"
    tier.close()


def test_v4_shaped_spaces_blocks_and_planes():
    """The V4 layouts on the GPU path: layer-leading pools with the block on axis
    1, a 1-D bool mark on axis 0, and a window arena with ``block_size`` rows per
    plane and one bin row at the end (`V4PagedWindow`), in its own index space."""
    nb, bs, planes = 10, 8, 6
    ent = torch.randn((3, nb + 1, 2, 16), device="cuda").to(torch.bfloat16)
    ring = torch.randn((3, nb + 1, 2, 16), device="cuda")
    keyed = torch.rand(nb + 1, device="cuda") > 0.5
    win = torch.randn((4, planes * bs + 1, 16), device="cuda").to(torch.bfloat16)
    ref = [t.clone() for t in (ent, ring, keyed, win)]
    tier = KVHostTier(
        {"blocks": [PoolTensor("ent", lambda: ent, 1), PoolTensor("ring", lambda: ring, 1),
                    PoolTensor("keyed", lambda: keyed, 0)],
         "planes": [PoolTensor("win", lambda: win, 1, unit=bs)]},
        {"blocks": 8, "planes": 4}, max_copy_per_step=4)
    assert tier.bytes_per_slot("blocks") == 3 * 2 * 16 * 2 + 3 * 2 * 16 * 4 + 1
    assert tier.bytes_per_slot("planes") == 4 * bs * 16 * 2
    tier.run_step({"spill_blocks": _i32(2, 4), "spill_slots": _i32(0, 1),
                   "spill_planes": _i32(3), "spill_plane_slots": _i32(2)})
    tier.run_step({"restore_slots": _i32(0, 1), "restore_blocks": _i32(7, 8),
                   "restore_plane_slots": _i32(2), "restore_planes": _i32(5)})
    torch.cuda.synchronize()
    for got, want in ((ent, ref[0]), (ring, ref[1])):
        assert torch.equal(got[:, 7], want[:, 2]) and torch.equal(got[:, 8], want[:, 4])
    assert bool(keyed[7] == ref[2][2]) and bool(keyed[8] == ref[2][4])
    assert torch.equal(win[:, 5 * bs:6 * bs], ref[3][:, 3 * bs:4 * bs])
    assert torch.equal(win[:, -1], ref[3][:, -1])          # the bin row is untouched
    tier.close()


def test_graph_captures_survive_background_registration():
    """torch captures in the global capture mode, where a cudaHostRegister on
    another thread fails (error 900) and breaks the capture. The pin thread
    opts out (relaxed mode), so captures on this thread keep working while it
    registers. Without that opt-out 1 of 40 captures failed on an RTX 5080
    ; the overlap is timing-dependent, so
    this test catches a regression often, not always."""
    import threading
    import time
    import tnd.kv_host_tier as kh
    old = (kh.PIN_FIRST_CHUNK, kh.PIN_MAX_CHUNK, kh.PIN_WHOLE_BYTES)
    kh.PIN_FIRST_CHUNK = kh.PIN_MAX_CHUNK = 16 << 20
    kh.PIN_WHOLE_BYTES = 0
    try:
        h = kh.LazyPinnedHost([((1 << 20,), torch.uint8)], 1024, name="cap",
                              device_index=torch.cuda.current_device())
        x = torch.zeros(1 << 20, device="cuda")
        y = torch.zeros_like(x)
        stop = threading.Event()

        def grow():
            hw = 1
            while not stop.is_set() and hw < 1024:
                hw += 8
                h.ensure(hw)
                time.sleep(0.0005)

        t = threading.Thread(target=grow)
        t.start()
        for i in range(30):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.stream(torch.cuda.Stream()):
                with torch.cuda.graph(g):
                    y.copy_(x * 2 + i)
            g.replay()
        torch.cuda.synchronize()
        stop.set()
        t.join()
        assert not h.broken
        assert h.counters["chunks"] > 1
        h.close()
    finally:
        kh.PIN_FIRST_CHUNK, kh.PIN_MAX_CHUNK, kh.PIN_WHOLE_BYTES = old
