"""CPU tests of the host-tier sizing, run coalescing and flag rules
(`tnd.kv_host_tier`, `tnd.serve.kv_host_tier_request`). No GPU needed."""
import os
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from tnd.kv_host_tier import (  # noqa: E402
    AUTO_POOL_MULTIPLE, GIB, copy_runs, host_memory, host_reserve_bytes, host_slots_for,
    parse_host_tier_gib, read_cgroup_memory, read_meminfo,
    host_tier_size_reason, _numa_node_via_nvml, resolve_host_tier_bytes,
)


def test_reserve_is_16_gib_or_a_fifth_of_ram():
    assert host_reserve_bytes(32 * GIB) == 16 * GIB
    assert host_reserve_bytes(1000 * GIB) == 200 * GIB


def test_auto_is_available_minus_reserve():
    assert resolve_host_tier_bytes(None, mem_total=2000 * GIB, mem_available=1800 * GIB) \
        == 1400 * GIB
    # Less available than the reserve: nothing.
    assert resolve_host_tier_bytes(None, mem_total=64 * GIB, mem_available=10 * GIB) == 0


def test_size_reason_names_the_bound_that_won():
    mem = dict(mem_total=1000 * GIB, mem_available=900 * GIB)   # room 700 GiB
    assert resolve_host_tier_bytes(None, auto_cap=100 * GIB, **mem) == 100 * GIB
    assert host_tier_size_reason(None, auto_cap=100 * GIB, **mem).startswith("auto cap: 100.0 GiB")
    assert host_tier_size_reason(None, auto_cap=5000 * GIB, **mem).startswith("host room: 700.0 GiB")
    split = host_tier_size_reason(None, auto_cap=5000 * GIB, share=4, **mem)
    assert split.startswith("host room: 175.0 GiB") and "split by 4 processes" in split


@pytest.mark.parametrize("bus", [b"00000000:1B:00.0", "00000000:1B:00.0"])
def test_nvml_numa_lookup_takes_bytes_or_str(bus, monkeypatch, tmp_path):
    fake = types.SimpleNamespace(
        nvmlInit=lambda: None, nvmlShutdown=lambda: None,
        nvmlDeviceGetHandleByIndex=lambda i: i,
        nvmlDeviceGetPciInfo=lambda h: types.SimpleNamespace(busId=bus))
    monkeypatch.setitem(sys.modules, "pynvml", fake)
    real_open = open
    node = tmp_path / "numa_node"
    node.write_text("1\n")
    monkeypatch.setattr("builtins.open", lambda path, *a, **k: real_open(
        node if str(path).endswith("0000:1b:00.0/numa_node") else path, *a, **k))
    assert _numa_node_via_nvml(0) == 1


def test_given_size_is_capped_by_room():
    assert resolve_host_tier_bytes(8, mem_total=128 * GIB, mem_available=100 * GIB) == 8 * GIB
    assert resolve_host_tier_bytes(500, mem_total=128 * GIB, mem_available=100 * GIB) \
        == 100 * GIB - int(0.2 * 128 * GIB)


def test_cgroup_v2_limit_and_use(tmp_path):
    (tmp_path / "memory.max").write_text("727422337024\n")
    (tmp_path / "memory.current").write_text("53687091200\n")
    assert read_cgroup_memory(str(tmp_path)) == (727422337024, 53687091200)


def test_cgroup_without_a_limit_reads_as_none(tmp_path):
    (tmp_path / "memory.max").write_text("max\n")
    (tmp_path / "memory.current").write_text("1\n")
    assert read_cgroup_memory(str(tmp_path)) == (0, 0)
    assert read_cgroup_memory(str(tmp_path / "missing")) == (0, 0)


def test_cgroup_v1_limit_and_its_no_limit_number(tmp_path):
    d = tmp_path / "memory"
    d.mkdir()
    (d / "memory.limit_in_bytes").write_text(str(64 * GIB))
    (d / "memory.usage_in_bytes").write_text(str(4 * GIB))
    assert read_cgroup_memory(str(tmp_path)) == (64 * GIB, 4 * GIB)
    (d / "memory.limit_in_bytes").write_text("9223372036854771712")
    assert read_cgroup_memory(str(tmp_path)) == (0, 0)


def test_host_memory_is_cut_to_the_container_limit():
    # The Vast B200 node of 2026-11-16: the host reports 1.7 TB available, the
    # container may use 677 GiB and already uses 50.
    meminfo = (1996 * GIB, 1647 * GIB)
    assert host_memory(meminfo, (0, 0)) == meminfo
    total, avail = host_memory(meminfo, (677 * GIB, 50 * GIB))
    assert (total, avail) == (677 * GIB, 627 * GIB)
    # the tier sized from that fits under the limit with the reserve left
    auto = resolve_host_tier_bytes(None, mem_total=total, mem_available=avail)
    assert auto == 627 * GIB - host_reserve_bytes(677 * GIB)
    assert auto + 50 * GIB < 677 * GIB
    # no /proc/meminfo: the limit alone
    assert host_memory((0, 0), (8 * GIB, 3 * GIB)) == (8 * GIB, 5 * GIB)


def test_auto_is_capped_and_a_given_size_is_not():
    room = dict(mem_total=677 * GIB, mem_available=627 * GIB)
    assert resolve_host_tier_bytes(None, auto_cap=132 * GIB, **room) == 132 * GIB
    assert resolve_host_tier_bytes(None, auto_cap=10_000 * GIB, **room) \
        == 627 * GIB - host_reserve_bytes(677 * GIB)
    assert resolve_host_tier_bytes(200, auto_cap=132 * GIB, **room) == 200 * GIB
    assert AUTO_POOL_MULTIPLE == 8


def test_v4_is_not_refused_and_no_switch_is_read():
    """The DeepSeek-V4 refusal is gone: no
    `refuse_v4_host_tier`, and the module reads no TND_KV_HOST_TIER_V4."""
    import tnd.kv_host_tier as kht
    assert not hasattr(kht, "refuse_v4_host_tier")
    with open(kht.__file__) as f:
        assert "TND_KV_HOST_TIER_V4" not in f.read()


def test_parse():
    assert parse_host_tier_gib(None) is None
    assert parse_host_tier_gib("auto") is None
    assert parse_host_tier_gib("AUTO") is None
    assert parse_host_tier_gib("0") == 0
    assert parse_host_tier_gib("12.5") == 12.5
    assert parse_host_tier_gib(3) == 3.0
    with pytest.raises(ValueError):
        parse_host_tier_gib("-1")
    with pytest.raises(ValueError):
        parse_host_tier_gib("lots")


def test_slots_for_v4_and_dense_blocks():
    # V4-Flash with planes: 10,360 B/token x 128 = 1,326,080 B per block.
    assert host_slots_for(100 * GIB, 1_326_080) == 80_971
    # 80,971 blocks x 128 tokens = 10.36 M tokens ("about 10 M tokens", plan B2).
    assert host_slots_for(100 * GIB, 1_326_080) * 128 > 10_000_000
    # TinyLlama block: 22 x 2 x 4 x 16 x 64 x 2 B.
    assert host_slots_for(1 * GIB, 360_448) == 2978
    with pytest.raises(ValueError):
        host_slots_for(GIB, 0)


def test_host_plane_slots_rule(monkeypatch):
    """Window-plane slots: the larger of one end group (1 end + T tail planes) per
    conversation and one slot per PLANE_EVERY block slots (the rule before
    ), taken out of the host room first. The tail count comes from the
    engine, not a second literal."""
    from tnd.kv_host_tier import (PLANE_EVERY, host_plane_slots, plane_slots_per_blocks,
                                  plane_tail_blocks, serve_loop_tail_blocks)
    plane, block = 5_636_096, 1_326_080          # V4-Flash bf16 plane, a block with planes
    # V4-Flash, 128 conversations, T = 8, an explicit 144 GiB, for a 20, 50 and
    # 100 GiB GPU pool (the pool size sets only the auto aim, which an explicit
    # size does not read). The room holds 102,927 blocks at one plane per 32, so
    # the per-blocks rule (3,216) is above the 1,152 the conversations want.
    for pool_gib in (20, 50, 100):
        aim = AUTO_POOL_MULTIPLE * pool_gib * GIB + 1_152 * plane
        nbytes = resolve_host_tier_bytes(144, mem_total=4096 * GIB, mem_available=4096 * GIB,
                                         auto_cap=aim)
        per_blocks = plane_slots_per_blocks(nbytes, plane, block)
        assert per_blocks == int(nbytes // (block + plane / PLANE_EVERY)) // PLANE_EVERY > 1_152
        assert host_plane_slots(128, 8, nbytes, plane, block) == (
            per_blocks, 1_152, nbytes // (plane + block)), pool_gib
    # A small room with many conversations: the per-conversation rule is the
    # larger (a V4-class model, 1.03 GiB, 128 conversations, T = 8: 1,152
    # against 81 by blocks).
    gp, gb = 655_360, 113_667
    room = int(1.03 * GIB)
    assert plane_slots_per_blocks(room, gp, gb) < 128 * 9
    assert host_plane_slots(128, 8, room, gp, gb)[:2] == (1_152, 1_152)
    # A short-session server: 8 rows, end planes only (T = 0). 8 is the larger
    # until the room holds 9 x PLANE_EVERY blocks with their planes.
    small = 8 * PLANE_EVERY * block + 8 * plane
    assert plane_slots_per_blocks(small, plane, block) == 8
    assert host_plane_slots(8, 0, small, plane, block)[0] == 8
    assert host_plane_slots(8, 0, 64 * GIB, plane, block)[0] == plane_slots_per_blocks(
        64 * GIB, plane, block) > 8
    # Never below one, never more than one plane slot per block slot of room.
    assert host_plane_slots(128, 8, plane + block - 1, plane, block)[0] == 1
    assert host_plane_slots(10_000, 8, 10 * (plane + block), plane, block)[0] == 10
    # The tail count: the serve loop's env value when it would honour it, else the engine's.
    monkeypatch.setenv("TND_PLANE_TAIL_BLOCKS", "3")
    assert plane_tail_blocks() == (3, "TND_PLANE_TAIL_BLOCKS")
    monkeypatch.setenv("TND_PLANE_TAIL_BLOCKS", "-1")   # ignored by the serve loop
    n, why = plane_tail_blocks()
    assert why != "TND_PLANE_TAIL_BLOCKS"
    try:
        from tnd import _paged_core
    except ImportError:
        assert n is None
    else:
        assert n == _paged_core.DEFAULT_PLANE_TAIL_BLOCKS
    # Exactly what the serve loop's strtol check takes: leading whitespace and
    # a sign, no trailing text, 0 to 2**20.
    for raw, want in (("8", 8), ("  8", 8), ("+8", 8), ("-0", 0), ("0", 0),
                      (str(1 << 20), 1 << 20), (str((1 << 20) + 1), None), ("8 ", None),
                      ("1_0", None), ("0x8", None), ("-1", None), ("", None), ("  ", None),
                      (None, None)):
        assert serve_loop_tail_blocks(raw) == want, raw


def test_serve_plane_conversations_rule():
    """`serve.host_tier_plane_conversations`: max_num_seqs, raised by this
    process's share of --expected-sessions; nothing with neither."""
    serve = pytest.importorskip("tnd.serve")
    assert serve.host_tier_plane_conversations(_args(), env={}) == (0, "")
    conv, why = serve.host_tier_plane_conversations(_args(max_num_seqs=128), env={})
    assert conv == 128 and "max_num_seqs 128" in why
    # One GPU holds all of --expected-sessions: 200 raises the 128 rows.
    conv, why = serve.host_tier_plane_conversations(
        _args(max_num_seqs=128, expected_sessions=200), env={})
    assert conv == 200 and "sessions held here 200" in why
    # Fewer sessions than rows: the rows stay.
    conv, _ = serve.host_tier_plane_conversations(
        _args(max_num_seqs=128, expected_sessions=50), env={})
    assert conv == 128


def test_copy_runs():
    assert copy_runs(np.array([], dtype=np.int64)) == []
    assert copy_runs(np.array([5])) == [(0, 5, 1)]
    assert copy_runs(np.array([3, 4, 5, 9, 10, 2])) == [(0, 3, 3), (3, 9, 2), (5, 2, 1)]
    # A repeated slot is two runs (two copies), not one.
    assert copy_runs(np.array([7, 7])) == [(0, 7, 1), (1, 7, 1)]


def test_read_meminfo(tmp_path):
    p = tmp_path / "meminfo"
    p.write_text("MemTotal:       131072 kB\nMemFree: 1 kB\nMemAvailable:    65536 kB\n")
    assert read_meminfo(str(p)) == (131072 * 1024, 65536 * 1024)
    assert read_meminfo(str(tmp_path / "missing")) == (0, 0)


def _args(**kw):
    base = dict(kv_host_tier_gib=None, prefix_caching=None, tensor_parallel_size=1,
                expert_parallel_size=1)
    base.update(kw)
    return types.SimpleNamespace(**base)


def test_serve_flag_rules():
    serve = pytest.importorskip("tnd.serve")
    assert serve.kv_host_tier_request(_args()) == 0.0
    assert serve.kv_host_tier_request(_args(kv_host_tier_gib="0")) == 0.0
    assert serve.kv_host_tier_request(_args(kv_host_tier_gib="auto")) is None
    assert serve.kv_host_tier_request(_args(kv_host_tier_gib="4")) == 4.0
    with pytest.raises(SystemExit):
        serve.kv_host_tier_request(_args(kv_host_tier_gib="4", prefix_caching=False))
    with pytest.raises(SystemExit):
        serve.kv_host_tier_request(_args(kv_host_tier_gib="4", tensor_parallel_size=2))
    # EP is served: each rank's tier is its own (tests/test_ep_round2_load.py)
    assert serve.kv_host_tier_request(_args(kv_host_tier_gib="4", expert_parallel_size=8)) == 4.0
    with pytest.raises(SystemExit):
        serve.kv_host_tier_request(_args(kv_host_tier_gib="-3"))


def test_serve_publishes_the_tier_and_drops_hand_set_env(monkeypatch):
    """--kv-host-tier-gib is the only switch: hand-exported TND_KV_HOST_* are
    dropped when no tier was built, and a built tier sets all three."""
    serve = pytest.importorskip("tnd.serve")
    env = {"TND_KV_HOST_SLOTS": "1000", "TND_KV_HOST_MAX_SPILL": "8", "OTHER": "x"}
    serve.publish_kv_host_tier(None, env)
    assert env == {"OTHER": "x"}

    class Tier:
        cap = 64

        def host_slots(self, space="blocks"):
            return {"blocks": 2978, "planes": 0}[space]

    monkeypatch.delenv("TND_KV_HOST_MAX_SPILL", raising=False)
    monkeypatch.delenv("TND_KV_HOST_PLANE_MAX_SPILL", raising=False)
    serve.publish_kv_host_tier(Tier(), env)
    assert env["TND_KV_HOST_SLOTS"] == "2978"
    # no per-step bound: the host slot count
    assert env["TND_KV_HOST_MAX_SPILL"] == "2978"
    assert env["TND_KV_HOST_PLANE_SLOTS"] == "0"
    assert env["TND_KV_HOST_PLANE_MAX_SPILL"] == "1"
    assert env["TND_KV_HOST_ARM"] == "start"
    serve.publish_kv_host_tier(Tier(), env, arm="demand")
    assert env["TND_KV_HOST_ARM"] == "demand"


def test_serve_default_rule(monkeypatch):
    """No flag: auto for a cache family in `HOST_TIER_DEFAULT_FAMILIES` with prefix
    caching and one GPU; off for every other family, no prefix caching, TP and EP
    . Families are resolved declaratively through
    `HostTierSpec` (`host_tier_spec_for`). The shipped list holds "v4" only, so
    dense and mla stay off until listed or explicitly enabled."""
    serve = pytest.importorskip("tnd.serve")
    import torch
    from tnd.kv_cache import MLAPagedKVCache, PagedKVCache, V4PagedKVCache
    from tnd.kv_host_tier import HostTierSpec, PoolTensor
    dense = PagedKVCache(num_layers=1, num_kv_heads=1, head_dim=8, num_blocks=4,
                         block_size=4, dtype=torch.float16, device="cpu")
    mla = MLAPagedKVCache(num_layers=1, num_blocks=4, block_size=4,
                          kv_lora_rank=8, qk_rope_head_dim=4,
                          dtype=torch.float16, device="cpu")
    v4 = object.__new__(V4PagedKVCache)
    v4_buf = torch.empty((1, 4, 8), dtype=torch.bfloat16)
    v4_model = types.SimpleNamespace(
        host_tier_spec=lambda _kv=None: HostTierSpec(
            family="v4",
            spaces={"blocks": [PoolTensor("entries", lambda: v4_buf, axis=1)]},
            logical_gpu_blocks=4,
        )
    )
    unsupported = object()
    assert serve.host_tier_cache_family(dense) == "dense"
    assert serve.host_tier_cache_family(mla) == "mla"
    assert serve.host_tier_cache_family(v4, v4_model) == "v4"
    assert serve.host_tier_cache_family(v4) == "other"       # V4 arenas live on the model
    assert serve.host_tier_cache_family(unsupported) == "other"
    assert serve.HOST_TIER_DEFAULT_FAMILIES == ("v4",)
    gib, why = serve.default_kv_host_tier(_args(), dense)
    assert gib == 0.0 and "not measured" in why              # shipped: off
    gib, why = serve.default_kv_host_tier(_args(), mla)
    assert gib == 0.0 and "mla cache: not in serve.HOST_TIER_DEFAULT_FAMILIES" in why
    monkeypatch.setattr(serve, "HOST_TIER_DEFAULT_FAMILIES", ("dense",))
    gib, _ = serve.default_kv_host_tier(_args(), dense)
    assert gib is None                                       # auto, once a family is listed
    for args, cache, model in (
        (_args(prefix_caching=False), dense, None),
        (_args(tensor_parallel_size=2), dense, None),
        (_args(expert_parallel_size=4), dense, None),
        (_args(), v4, v4_model),
        (_args(), mla, None),
        (_args(), unsupported, None),
    ):
        gib, why = serve.default_kv_host_tier(args, cache, model=model)
        assert gib == 0.0 and why


def test_default_floor_leaves_the_tier_off_below_one_pool():
    """`build_host_tier(min_pools=1)`: an auto size under one GPU pool of blocks
    builds nothing (and allocates nothing: the check runs before any pinning)."""
    import torch
    from tnd.kv_cache import PagedKVCache
    from tnd.kv_host_tier import build_host_tier, dense_pool_tensors
    cache = PagedKVCache(num_layers=2, num_kv_heads=2, head_dim=8, num_blocks=1024,
                         block_size=4, dtype=torch.float16, device="cpu")
    pool = 1024 * dense_pool_tensors(cache)[0].block_bytes()        # 1 MiB
    reserve = host_reserve_bytes(64 * GIB)
    room = (64 * GIB, reserve + pool // 2)                            # half a pool of room
    assert build_host_tier(cache, gib=None, max_copy_per_step=4, meminfo=room,
                           min_pools=1.0) is None


# --- -------------------------------------------

MIB = 1 << 20
V4_BLOCK = int(1.147 * MIB)     # DeepSeek-V4-Flash, one block of every "blocks" tensor
V4_PLANE = int(5.375 * MIB)     # one window plane


def test_stage_rows_v4_flash_under_two_percent_of_the_pool():
    """V4-Flash on one B200: the 2026-11-17 pool was 821,120 tokens (block 128)
    = 6,415 blocks, and 768 planes. The old staging (64 rows, 3 buffers, both
    spaces) took 1,252 MiB; the new one stays under 2 % of the pool."""
    from tnd.kv_host_tier import stage_rows, staging_bytes
    per = {"blocks": V4_BLOCK, "planes": V4_PLANE}
    pool = 6415 * V4_BLOCK + 768 * V4_PLANE
    old = staging_bytes(per, {"blocks": 64, "planes": 64})
    assert 1240 * MIB < old < 1265 * MIB
    rows = stage_rows(per, pool)
    new = staging_bytes(per, rows)
    assert rows["planes"] >= 1 and rows["blocks"] >= 1
    assert new < 0.02 * pool, (rows, new / MIB, pool / MIB)
    assert new <= 96 * MIB


def test_stage_rows_dense_small_pool_and_overrides():
    from tnd.kv_host_tier import stage_rows, staging_bytes
    tiny = 352 * 1024                       # TinyLlama: 22 layers x 2 x 4 heads x 16 x 64 x fp16
    rows = stage_rows({"blocks": tiny}, 2048 * tiny)
    assert staging_bytes({"blocks": tiny}, rows) <= 0.01 * 2048 * tiny + 3 * tiny
    assert stage_rows({"blocks": tiny}, 10 * tiny)["blocks"] == 1   # at least one row
    assert stage_rows({"blocks": tiny}, 2048 * tiny, {"blocks": 64})["blocks"] == 64
    big = stage_rows({"blocks": tiny}, 1 << 40)
    assert staging_bytes({"blocks": tiny}, big) <= 96 * MIB


class _FakeReg:
    """cudaHostRegister stand-in: records (ptr, nbytes), refuses overlap, and can
    fail on demand or sleep to stand for a slow registration."""

    def __init__(self, fail_after=None, delay=0.0):
        import threading
        self.calls = []
        self.unreg = []
        self.fail_after = fail_after
        self.delay = delay
        self.lock = threading.Lock()

    def register(self, ptr, n):
        import time
        if self.delay:
            time.sleep(self.delay)
        with self.lock:
            if self.fail_after is not None and len(self.calls) >= self.fail_after:
                return 2   # cudaErrorMemoryAllocation
            for p0, n0 in self.calls:
                assert ptr >= p0 + n0 or ptr + n <= p0, "two registrations share bytes"
            assert ptr % 4096 == 0
            self.calls.append((ptr, n))
        return 0

    def unregister(self, ptr):
        self.unreg.append(ptr)
        return 0


def _lazy(slots=1000, reg=None, background=False):
    import torch
    from tnd.kv_host_tier import LazyPinnedHost
    shapes = [((3, 8), torch.float16), ((8,), torch.uint8)]   # 48 B + 8 B per slot
    return LazyPinnedHost(shapes, slots, register=reg.register, unregister=reg.unregister,
                          background=background, name="t")


def test_host_tier_numa_policy_and_prefault_failure(monkeypatch, caplog):
    import ctypes
    import ctypes.util
    import logging
    import torch
    import tnd.kv_host_tier as kh
    serve = pytest.importorskip("tnd.serve")

    class Mbind:
        def __init__(self):
            self.calls = []
            self.result = 0

        def __call__(self, ptr, length, mode, mask, maxnode, flags):
            self.calls.append((ptr, length, mode, mask[0], maxnode, flags))
            return self.result

    mbind = Mbind()
    monkeypatch.setattr(kh.sys, "platform", "linux")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7")
    monkeypatch.delenv("TND_KV_HOST_NUMA_STRICT", raising=False)
    monkeypatch.setattr(serve, "_probe_gpu_numa_nodes", lambda: {7: 5})
    monkeypatch.setattr(kh, "_numa_free_bytes", lambda node: 1 << 30)
    monkeypatch.setattr(ctypes.util, "find_library", lambda name: "libnuma")
    monkeypatch.setattr(ctypes, "CDLL", lambda *args, **kwargs: types.SimpleNamespace(mbind=mbind))
    caplog.set_level(logging.INFO, logger=kh.__name__)

    def make_host(**kwargs):
        return kh.LazyPinnedHost([((8,), torch.uint8)], 4, background=False,
                                 device_index=0, name="numa-test", **kwargs)

    host = make_host(register=None)
    assert len(mbind.calls) == 1
    ptr, length, mode, mask, maxnode, flags = mbind.calls[-1]
    assert ptr == host.tensors[0].data_ptr() and length == kh.mmap.PAGESIZE
    assert (mode, mask, maxnode, flags) == (1, 1 << 5, 6, 0)
    assert "kv host tier: memory on NUMA node 5 (GPU on 5)" in caplog.text
    assert "MemFree only" in caplog.text and "required" in caplog.text
    host.close()

    for available, reason in ((0, "headroom short"), (None, "headroom unknown")):
        caplog.clear()
        monkeypatch.setattr(kh, "_numa_free_bytes", lambda node, value=available: value)
        host = make_host(register=None)
        assert mbind.calls[-1][2] == 1
        assert reason in caplog.text
        host.close()

    caplog.clear()
    monkeypatch.setenv("TND_KV_HOST_NUMA_STRICT", "1")
    host = make_host(register=None)
    assert mbind.calls[-1][2] == 2
    assert "a short node can kill the process during fault" in caplog.text
    host.close()
    monkeypatch.delenv("TND_KV_HOST_NUMA_STRICT")

    monkeypatch.setattr(serve, "_probe_gpu_numa_nodes", lambda: {7: -1})
    count = len(mbind.calls)
    host = make_host(register=None)
    assert len(mbind.calls) == count
    host.close()

    monkeypatch.setattr(serve, "_probe_gpu_numa_nodes", lambda: {7: 5})
    mbind.result = -1
    host = make_host(register=None)
    host.tensors[0][0, 0] = 42
    assert host.tensors[0][0, 0].item() == 42
    assert host._bufs[0][5] == "unbound"
    host.close()

    mbind.result = 0
    caplog.clear()
    reg = _FakeReg()
    host = make_host(register=reg.register, unregister=reg.unregister,
                     prefault=lambda ptr, n: "none")
    host.ensure(1)
    assert host.broken and not reg.calls
    assert "prefault failed" in caplog.text and "NUMA policy stays preferred" in caplog.text
    host.close()


def test_lazy_pinning_registers_nothing_at_start_then_in_slot_order(monkeypatch):
    import tnd.kv_host_tier as kh
    monkeypatch.setattr(kh, "PIN_WHOLE_BYTES", 0)
    monkeypatch.setattr(kh, "PIN_FIRST_CHUNK", 4096)
    monkeypatch.setattr(kh, "PIN_MAX_CHUNK", 16384)
    reg = _FakeReg()
    h = _lazy(slots=5000, reg=reg)
    assert reg.calls == [] and h.pinned == 0 and h.pinned_bytes() == 0
    assert h.tensors[0].shape == (5000, 3, 8) and h.tensors[1].shape == (5000, 8)
    w = h.ensure(10)                          # first use: the step registers the first chunk
    assert w >= 0 and h.pinned >= 10 and h.counters["sync_waits"] == 1
    first = h.pinned
    assert h.ensure(first) == 0.0             # covered: no wait, no registration
    assert h.counters["sync_waits"] == 1
    assert h.target > first                   # the thread's goal moved ahead
    h.ensure(h.slots)                         # everything
    assert h.pinned == h.slots
    # every byte of every buffer registered exactly once, in ascending pieces
    for k, t in enumerate(h.tensors):
        base = t.data_ptr()
        nbytes = t.numel() * t.element_size()
        mine = sorted((p, n) for p, n in reg.calls if base <= p < base + max(nbytes, 4096) + 4096)
        assert mine[0][0] == base
        for (p0, n0), (p1, _) in zip(mine, mine[1:]):
            assert p0 + n0 == p1
        assert mine[-1][0] + mine[-1][1] >= base + nbytes
    # each registration starts on a slot boundary (no slot spans two)
    for p, n in reg.calls:
        for t in h.tensors:
            row = t[0].numel() * t.element_size()
            base = t.data_ptr()
            if base <= p < base + t.numel() * t.element_size():
                assert (p - base) % row == 0
    # split() cuts a run where a registration starts
    assert h.bounds and all(b % h.align == 0 for b in h.bounds)
    b0 = h.bounds[0]
    assert h.split([(0, b0 - 2, 5)]) == [(0, b0 - 2, 2), (2, b0, 3)]
    h.close()
    assert sorted(reg.unreg) == sorted(p for p, _ in reg.calls)


def test_lazy_pinning_background_thread_stays_ahead(monkeypatch):
    import time
    import tnd.kv_host_tier as kh
    monkeypatch.setattr(kh, "PIN_WHOLE_BYTES", 0)
    monkeypatch.setattr(kh, "PIN_FIRST_CHUNK", 4096)
    monkeypatch.setattr(kh, "PIN_MAX_CHUNK", 8192)
    reg = _FakeReg()
    h = _lazy(slots=20000, reg=reg, background=True)
    h.ensure(1)
    waits = h.counters["sync_waits"]
    hwm = 1
    for _ in range(200):
        deadline = time.time() + 5
        while h.pinned < h.target and time.time() < deadline:
            time.sleep(0.001)
        hwm = min(h.slots, hwm + 37)
        h.ensure(hwm)
    assert h.counters["sync_waits"] == waits, "the thread kept ahead: no step waited"
    assert h.pinned >= hwm
    # and not far ahead: pinned <= 1.5 x the slots in use + the first chunk (+ alignment)
    first = h._slots_of(kh.PIN_FIRST_CHUNK)
    assert h.pinned <= hwm + max(first, hwm // 2) + 2 * h.align
    h.close()


def test_lazy_pinning_waits_when_the_thread_falls_behind(monkeypatch):
    import tnd.kv_host_tier as kh
    monkeypatch.setattr(kh, "PIN_WHOLE_BYTES", 0)
    monkeypatch.setattr(kh, "PIN_FIRST_CHUNK", 4096)
    monkeypatch.setattr(kh, "PIN_MAX_CHUNK", 4096)
    reg = _FakeReg(delay=0.02)
    h = _lazy(slots=5000, reg=reg, background=True)
    w = h.ensure(4000)                         # far past anything registered
    assert h.pinned >= 4000 and w > 0
    assert h.counters["sync_waits"] == 1 and h.counters["sync_wait_s"] >= w * 0.99
    h.close()


def test_lazy_pinning_failure_is_logged_once_and_never_retried(monkeypatch, caplog):
    import tnd.kv_host_tier as kh
    monkeypatch.setattr(kh, "PIN_WHOLE_BYTES", 0)
    monkeypatch.setattr(kh, "PIN_FIRST_CHUNK", 4096)
    monkeypatch.setattr(kh, "PIN_MAX_CHUNK", 4096)
    reg = _FakeReg(fail_after=1)   # the second buffer of the first chunk fails
    h = _lazy(slots=5000, reg=reg)
    with caplog.at_level("WARNING"):
        h.ensure(h.slots)
    assert h.broken
    n = len(reg.calls)
    assert h.ensure(h.slots) == 0.0 and len(reg.calls) == n
    assert sum("cudaHostRegister failed" in r.message for r in caplog.records) == 1
    h.close()


def test_serve_arm_rule():
    """The arm rule: the no-flag default
    and --kv-host-tier-gib auto are gated; a size in GiB arms at start;
    --kv-host-tier-arm overrides either."""
    serve = pytest.importorskip("tnd.serve")
    assert serve.host_tier_arm(_args(), explicit=False) == "gate"
    assert serve.host_tier_arm(_args(kv_host_tier_gib="auto"), explicit=True) == "gate"
    assert serve.host_tier_arm(_args(kv_host_tier_gib="4"), explicit=True) == "start"
    assert serve.host_tier_arm(_args(kv_host_tier_arm="demand"), explicit=True) == "demand"
    assert serve.host_tier_arm(_args(kv_host_tier_arm="start"), explicit=False) == "start"
    assert serve.host_tier_arm(_args(kv_host_tier_arm="gate"), explicit=True) == "gate"


def test_serve_default_rule_publishes_a_gated_tier(monkeypatch):
    """A family in HOST_TIER_DEFAULT_FAMILIES with no flag: built (auto size) and
    published with TND_KV_HOST_ARM=gate; checked with "dense" listed."""
    serve = pytest.importorskip("tnd.serve")
    import torch
    from tnd.kv_cache import PagedKVCache
    dense = PagedKVCache(num_layers=1, num_kv_heads=1, head_dim=8, num_blocks=4,
                         block_size=4, dtype=torch.float16, device="cpu")

    class Tier:
        cap = 4

        def host_slots(self, space="blocks"):
            return {"blocks": 100, "planes": 0}[space]

        def cap_of(self, space):
            return 4 if space == "blocks" else 0

        def reserved_bytes(self):
            return 1 << 30

        def pinned_bytes(self):
            return 0

        def staging_bytes(self):
            return 1 << 20

    class Runner:
        kv_cache = dense
        asked = None

        def enable_kv_host_tier(self, gib, min_pools=0.0, share=1, pin_policy="start"):
            Runner.asked = (gib, min_pools)
            Runner.pin = pin_policy
            return Tier()

    monkeypatch.setattr(serve, "HOST_TIER_DEFAULT_FAMILIES", ("dense",))
    env = {}
    serve.attach_kv_host_tier(Runner(), _args(), env)
    assert Runner.asked == (None, serve.HOST_TIER_DEFAULT_MIN_POOLS)
    assert env["TND_KV_HOST_ARM"] == "gate"
    assert Runner.pin == "start"        # every family pins before ready
    env = {}
    serve.attach_kv_host_tier(Runner(), _args(kv_host_tier_gib="auto"), env)
    assert env["TND_KV_HOST_ARM"] == "gate"


def test_serve_default_rule_v4_is_auto_and_gated(monkeypatch):
    """Shipped default: a DeepSeek-V4 cache with no flag gets an auto-sized tier
    behind the one-pool floor, gated, also under EP (UNMEASURED there);
    TP stays refused and an explicit size still wins and arms at start."""
    serve = pytest.importorskip("tnd.serve")
    import torch
    from tnd.kv_cache import V4PagedKVCache
    from tnd.kv_host_tier import HostTierSpec, PoolTensor
    for name in ("TND_EP_WORLD_SIZE", "TND_TP_WORLD_SIZE"):
        monkeypatch.delenv(name, raising=False)
    v4 = object.__new__(V4PagedKVCache)
    v4_buf = torch.empty((1, 4, 8), dtype=torch.bfloat16)
    v4_model = types.SimpleNamespace(
        host_tier_spec=lambda _kv=None: HostTierSpec(
            family="v4",
            spaces={"blocks": [PoolTensor("entries", lambda: v4_buf, axis=1)]},
            logical_gpu_blocks=4,
        )
    )
    gib, why = serve.default_kv_host_tier(_args(), v4, model=v4_model)
    assert gib is None and "gated" in why and "UNMEASURED" in why and "17 %" in why
    gib, why = serve.default_kv_host_tier(_args(expert_parallel_size=8), v4, model=v4_model)
    assert gib is None and "UNMEASURED under EP" in why
    assert serve.default_kv_host_tier(_args(tensor_parallel_size=2), v4, model=v4_model)[0] == 0.0

    class Runner:
        kv_cache = v4
        model = v4_model
        asked = []

        def enable_kv_host_tier(self, gib, min_pools=0.0, share=1, **kw):
            Runner.asked.append((gib, min_pools))
            return None                     # the floor left it off: nothing published

    env = {}
    serve.attach_kv_host_tier(Runner(), _args(), env)
    assert Runner.asked[-1] == (None, serve.HOST_TIER_DEFAULT_MIN_POOLS)
    assert "TND_KV_HOST_SLOTS" not in env
    assert serve.host_tier_arm(_args(), explicit=False) == "gate"
    serve.attach_kv_host_tier(Runner(), _args(kv_host_tier_gib="4"), {})
    assert Runner.asked[-1] == (4.0, 0.0)


def test_step_host_cost_stays_flat_while_the_pin_thread_grows_the_tier(monkeypatch):
    """The armed tier's step-side host work, timed with N spilled blocks per step
    while the pin thread registers the slots they take ( and
    decode launch_prep 11-18 ms once armed, against 0.9-1.5 ms).

    A fake CUDA driver: a registration holds one lock (the driver) and costs
    time per byte it pins plus time per byte it must fault in first; a step's
    CUDA call takes the same lock. The pin thread faults each piece in before
    it registers (`_prefault`), so the driver is held for the pinning alone.
    Checks: every registered byte was faulted in first, outside the driver; the
    driver time per registered MiB is the pin cost only; and the step's host
    time does not grow as the pinned bytes grow 5-fold."""
    import threading
    import time
    import tnd.kv_host_tier as kh
    from tnd.kv_host_tier import LazyPinnedHost, copy_runs

    mib = 1 << 20
    monkeypatch.setattr(kh, "PIN_WHOLE_BYTES", 0)
    monkeypatch.setattr(kh, "PIN_FIRST_CHUNK", 2 * mib)
    monkeypatch.setattr(kh, "PIN_MAX_CHUNK", 2 * mib)
    fault_s_per_mib, pin_s_per_mib = 3e-3, 5e-5
    driver = threading.Lock()
    resident, regs, held = [], [], []

    def prefault(ptr, n):                       # outside the driver, as on a node
        time.sleep(n / mib * fault_s_per_mib)
        resident.append((ptr, n))
        return "populate"

    def register(ptr, n):
        cold = n if not any(p <= ptr and ptr + n <= p + m for p, m in resident) else 0
        t0 = time.perf_counter()
        with driver:
            time.sleep(n / mib * pin_s_per_mib + cold / mib * fault_s_per_mib)
            regs.append((ptr, n))
        held.append(time.perf_counter() - t0)
        return 0

    torch = pytest.importorskip("torch")
    row = 64 * 1024                              # one slot: 64 KiB
    slots = 6000                                 # ~375 MiB reserved, never touched
    h = LazyPinnedHost([((row,), torch.uint8)], slots, register=register,
                       unregister=lambda p: 0, background=True, name="t", prefault=prefault)
    n_spill = 13                                 # V4-Flash on B300: 13 block rows per chunk
    hwm, step_s, pinned_at = 0, [], []
    rng = np.random.default_rng(0)
    for step in range(420):
        t0 = time.perf_counter()
        slot_ids = np.arange(hwm, hwm + n_spill, dtype=np.int64)
        rng.shuffle(slot_ids)
        hwm += n_spill
        h.ensure(hwm)                            # the step's only pinning call
        h.split(copy_runs(np.sort(slot_ids)))
        with driver:                             # the step's CUDA launches
            pass
        step_s.append(time.perf_counter() - t0)
        pinned_at.append(h.pinned_bytes())
        time.sleep(0.003)                        # the GPU step the host waits on
    h.close()

    assert regs, "the pin thread registered nothing"
    for p, n in regs:                            # every registered byte faulted in first
        assert any(q <= p and p + n <= q + m for q, m in resident), "registered cold pages"
    reg_mib = sum(n for _, n in regs) / mib
    assert sum(held) / reg_mib < fault_s_per_mib / 4, \
        "the driver was held for more than the pinning"
    early, late = step_s[20:120], step_s[-100:]
    assert pinned_at[-1] >= 5 * max(1, pinned_at[70]), "pinned bytes did not grow 5-fold"
    e, l_ = sorted(early)[len(early) // 2], sorted(late)[len(late) // 2]
    assert l_ <= 3 * e + 1e-3, f"step host time grew with the pinned size: {e:.6f} -> {l_:.6f} s"
    assert h.counters["fault_s"] > 0 and h.counters["register_max_s"] < 0.05


def test_tier_and_http_count_sessions_at_the_context_cap():
    """Sessions at their real length: the host tier keeps what of `max_num_seqs`
    sessions at the context cap the GPU pool cannot (not all free RAM), and the
    HTTP pool divides by the same length, not by the pool's share per row
    (49,772 = pool / 128 rows counted 587 sessions, ~146 ran)."""
    from tnd.kv_host_tier import session_host_tokens, session_overflow_blocks
    from tnd.serve import http_sessions_held
    pool_tokens, cap = 8_582_272, 2126 * 128      # one B300 replica; the swebv context cap
    want = session_host_tokens(128, cap)
    assert want == 128 * 272_128
    over = session_overflow_blocks(want, pool_tokens // 128, 128)
    assert over == -(-want // 128) - pool_tokens // 128
    # V4-Flash: 1.147 MiB per block -> ~235 GiB, not the 650 GiB free RAM gave
    assert 200 < over * 1.147 / 1024 < 260
    assert session_overflow_blocks(session_host_tokens(16, 4096), 4096, 128) == 0
    assert session_host_tokens(0, cap) == 0 and session_host_tokens(128, 0) == 0
    host_tokens = over * 128
    assert http_sessions_held(pool_tokens, host_tokens, cap) == 128
    assert http_sessions_held(pool_tokens, host_tokens, pool_tokens // 128) > 4 * 128


def test_host_tier_spec_protocol_for_mla_v41_qwen_and_window_ring(monkeypatch):
    """`host_tier_spec_for` and `build_host_tier` work declaratively across
    `MLAPagedKVCache`, `ArenaOwnedKVCache`, `WindowRingKV`-bearing dense caches,
    and Qwen3.5/3.6 hybrid state-checkpoint models."""
    import torch
    from test_model_runner_kv_host_tier_copy import FakeGpu
    from tnd.kv_cache import ArenaOwnedKVCache, MLAPagedKVCache, PagedKVCache, WindowRingKV
    from tnd.kv_host_tier import (
        StateCheckpointPolicy, build_host_tier, check_against_spec, host_tier_spec_for,
        pool_tensors_for,
    )
    from tnd.kv_spec import WindowRingLayout, mla_cache_spec

    # 1. MLA cache: host_tier_spec_for + build_host_tier succeed on CPU
    mla = MLAPagedKVCache(num_layers=2, num_blocks=8, block_size=4,
                          kv_lora_rank=16, qk_rope_head_dim=8,
                          dtype=torch.bfloat16, device="cpu")
    mspec = host_tier_spec_for(mla)
    assert mspec.family == "mla" and mspec.logical_gpu_blocks == 8
    assert pool_tensors_for(mla)["blocks"][0].name == "latent"
    cspec = mla_cache_spec(num_layers=2, kv_lora_rank=16, qk_rope_head_dim=8,
                           dtype=torch.bfloat16)
    tier = build_host_tier(
        mla, gib=0.01, max_copy_per_step=2, device="cpu",
        meminfo=(64 * GIB, 48 * GIB), spec=cspec, gpu=FakeGpu(), pin_host=False,
    )
    assert tier is not None and tier.host_slots("blocks") > 0
    tier.close()

    # 2. ArenaOwnedKVCache without model raises ValueError; without hook raises NotImplementedError
    arena = ArenaOwnedKVCache(num_layers=2, num_kv_heads=1, head_dim=16, num_blocks=4,
                              block_size=16, dtype=torch.bfloat16, device="cpu",
                              arena_bytes_per_block=1024)
    with pytest.raises(ValueError, match="needs the model"):
        host_tier_spec_for(arena)
    with pytest.raises(NotImplementedError, match="host_tier_spec"):
        host_tier_spec_for(arena, object())

    # 3. Dense PagedKVCache with attached WindowRingKV exposes refill_tokens
    dense = PagedKVCache(num_layers=2, num_kv_heads=2, head_dim=8, num_blocks=6,
                         block_size=16, dtype=torch.bfloat16, device="cpu")
    layout = WindowRingLayout(window=128, window_layers=(0, 2), full_layers=(1, 3))
    dense.window_ring = WindowRingKV(layout, max_seqs=2, block_size=16, num_kv_heads=2,
                                     head_dim=8, dtype=torch.bfloat16, device="cpu")
    dspec = host_tier_spec_for(dense)
    assert dspec.refill_tokens == layout.refill_blocks(16) * 16

    # 4. Qwen3.5/3.6 hybrid model returns StateCheckpointPolicy and matches CacheSpec planes
    from test_qwen3_x_moe_state_checkpoint import BLOCK, CFG, SLOTS
    from tnd.models.qwen3_x_moe import STATE_CHECKPOINTS_ENV, TndQwen3XMoeForCausalLM
    monkeypatch.setenv(STATE_CHECKPOINTS_ENV, "1")
    qm = TndQwen3XMoeForCausalLM(types.SimpleNamespace(**CFG))
    qm.allocate_request_state(SLOTS, "cpu", block_size=BLOCK)
    qm.declare_state_checkpoint_entry()
    qcache = PagedKVCache(num_layers=qm.kv_pool_layers, num_kv_heads=qm.num_kv_heads,
                          head_dim=qm.head_dim, num_blocks=4, block_size=BLOCK,
                          dtype=torch.float32, device="cpu")
    qtspec = host_tier_spec_for(qcache, qm)
    assert isinstance(qtspec.plane_policy, StateCheckpointPolicy)
    assert qtspec.plane_policy.tags is qm._checkpoints.tokens
    qcspec = qm.kv_cache_spec(BLOCK, dtype=torch.float32)
    assert check_against_spec(qtspec, qcspec, BLOCK) == 0


def test_qwen3x_blocks_only_host_tier_when_state_checkpoints_unresident_or_unwired(monkeypatch):
    """Regression: `check_against_spec` and `build_host_tier` must allow Qwen3.5/3.6
    blocks-only host tiers when `kv_cache_spec` includes state-checkpoint planes
    (`STATE_CHECKPOINTS_DEFAULT_ON=True`) but `host_tier_spec()` omits `"planes"`
    because either (a) 0 planes fit in VRAM (`_checkpoints is None`) or (b) the
    entry point did not call `declare_state_checkpoint_entry()`. A mismatched
    `"planes"` space or an active `WindowPlanePolicy(gpu_planes > 0)` omitting
    `"planes"` must still fail loud with `RuntimeError`."""
    import torch
    from test_model_runner_kv_host_tier_copy import FakeGpu
    from test_qwen3_x_moe_state_checkpoint import BLOCK, CFG, SLOTS
    from tnd.kv_cache import PagedKVCache
    from tnd.kv_host_tier import (
        HostTierSpec, WindowPlanePolicy, build_host_tier, check_against_spec,
        host_tier_spec_for,
    )
    from tnd.kv_spec import plane_bytes
    from tnd.models.qwen3_x_moe import STATE_CHECKPOINTS_ENV, TndQwen3XMoeForCausalLM

    monkeypatch.setenv(STATE_CHECKPOINTS_ENV, "1")
    room = (64 * GIB, 48 * GIB)

    def _make_cache(model):
        return PagedKVCache(num_layers=model.kv_pool_layers, num_kv_heads=model.num_kv_heads,
                            head_dim=model.head_dim, num_blocks=4, block_size=BLOCK,
                            dtype=torch.float32, device="cpu")

    # Scenario A: 0 GPU planes fit in VRAM (`self._checkpoints is None`), entry declared.
    qm_none = TndQwen3XMoeForCausalLM(types.SimpleNamespace(**CFG))
    qm_none.allocate_request_state(SLOTS, "cpu", block_size=BLOCK)
    qm_none.allocate_state_checkpoints(0)
    assert qm_none._checkpoints is None
    qm_none.declare_state_checkpoint_entry()
    qcache_none = _make_cache(qm_none)
    qcspec_none = qm_none.kv_cache_spec(BLOCK, dtype=torch.float32)
    assert plane_bytes(qcspec_none, BLOCK) > 0
    tspec_none = host_tier_spec_for(qcache_none, qm_none)
    assert "planes" not in tspec_none.spaces and tspec_none.plane_policy is None
    assert check_against_spec(tspec_none, qcspec_none, BLOCK) == 0
    tier_none = build_host_tier(
        qcache_none, gib=0.01, max_copy_per_step=2, model=qm_none, device="cpu",
        meminfo=room, spec=qcspec_none, gpu=FakeGpu(), pin_host=False,
    )
    assert tier_none is not None
    assert tier_none.host_slots("blocks") > 0 and tier_none.host_slots("planes") == 0
    tier_none.close()

    # Scenario B: GPU planes allocated, but entry point never called declare_state_checkpoint_entry().
    qm_unwired = TndQwen3XMoeForCausalLM(types.SimpleNamespace(**CFG))
    qm_unwired.allocate_request_state(SLOTS, "cpu", block_size=BLOCK)
    assert qm_unwired._checkpoints is not None and not qm_unwired._checkpoint_entry_ready
    qcache_unwired = _make_cache(qm_unwired)
    qcspec_unwired = qm_unwired.kv_cache_spec(BLOCK, dtype=torch.float32)
    assert plane_bytes(qcspec_unwired, BLOCK) > 0
    tspec_unwired = host_tier_spec_for(qcache_unwired, qm_unwired)
    assert "planes" not in tspec_unwired.spaces and tspec_unwired.plane_policy is None
    assert check_against_spec(tspec_unwired, qcspec_unwired, BLOCK) == 0
    tier_unwired = build_host_tier(
        qcache_unwired, gib=0.01, max_copy_per_step=2, model=qm_unwired, device="cpu",
        meminfo=room, spec=qcspec_unwired, gpu=FakeGpu(), pin_host=False,
    )
    assert tier_unwired is not None
    assert tier_unwired.host_slots("blocks") > 0 and tier_unwired.host_slots("planes") == 0
    tier_unwired.close()

    # Strictness: once `"planes"` is present (mismatched or empty) OR plane_policy
    # declares active GPU planes, `check_against_spec` still raises RuntimeError.
    qm_unwired.declare_state_checkpoint_entry()
    tspec_wired = host_tier_spec_for(qcache_unwired, qm_unwired)
    assert check_against_spec(tspec_wired, qcspec_unwired, BLOCK) == 0
    partial_planes = HostTierSpec(
        family="dense",
        spaces={"blocks": tspec_wired.spaces["blocks"], "planes": tspec_wired.spaces["planes"][:1]},
        logical_gpu_blocks=tspec_wired.logical_gpu_blocks,
        plane_policy=tspec_wired.plane_policy,
    )
    with pytest.raises(RuntimeError, match="plane's tensors"):
        check_against_spec(partial_planes, qcspec_unwired, BLOCK)
    empty_planes = HostTierSpec(
        family="dense",
        spaces={"blocks": tspec_wired.spaces["blocks"], "planes": []},
        logical_gpu_blocks=tspec_wired.logical_gpu_blocks,
    )
    with pytest.raises(RuntimeError, match="plane's tensors"):
        check_against_spec(empty_planes, qcspec_unwired, BLOCK)
    active_policy_missing_planes = HostTierSpec(
        family="dense",
        spaces={"blocks": tspec_wired.spaces["blocks"]},
        logical_gpu_blocks=tspec_wired.logical_gpu_blocks,
        plane_policy=WindowPlanePolicy(gpu_planes=4),
    )
    with pytest.raises(RuntimeError, match="plane's tensors"):
        check_against_spec(active_policy_missing_planes, qcspec_unwired, BLOCK)


def test_serve_host_tier_spec_wiring_all_cache_families(monkeypatch):
    """`serve.host_tier_cache_family`, `default_kv_host_tier`, and
    `attach_kv_host_tier` consume `HostTierSpec` declaratively for
    `PagedKVCache`, `MLAPagedKVCache`, `V4PagedKVCache`, `ArenaOwnedKVCache`
    (V4.1, with and without window planes), Qwen3.5/3.6 hybrid checkpoints, and
    custom `HostTierSpec` classes, with zero cache-class whitelisting while
    preserving all existing refusals and auto-config economics."""
    import torch
    serve = pytest.importorskip("tnd.serve")
    from test_deepseek_v41_serve_wiring import _tiny
    from test_model_runner_kv_host_tier_copy import FakeGpu
    from test_qwen3_x_moe_state_checkpoint import BLOCK, CFG, SLOTS
    from tnd.kv_cache import ArenaOwnedKVCache, MLAPagedKVCache, PagedKVCache, V4PagedKVCache
    from tnd.kv_host_tier import HostTierSpec, PoolTensor, build_host_tier
    from tnd.models.deepseek_v41_model import V41Model
    from tnd.models.deepseek_v41_serve import V41ServeModel
    from tnd.models.qwen3_x_moe import STATE_CHECKPOINTS_ENV, TndQwen3XMoeForCausalLM

    for name in ("TND_EP_WORLD_SIZE", "TND_TP_WORLD_SIZE", "TND_NODE_SERVER_PROCS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(serve, "measure_host_link_gbs", lambda dev=None: 50.0)
    room = (64 * GIB, 48 * GIB)
    prices = {1: 5.0, 101: 15.0}      # 100 us/token recompute floor
    built: list = []

    class _RealBuildRunner:
        def __init__(self, kv_cache, model=None, spec=None):
            self.kv_cache = kv_cache
            self.model = model
            self.kv_spec = spec
            self.device = "cpu"
            self.kv_host_tier = None
            self._graph_runner = types.SimpleNamespace(_replay_cost=prices)

        def enable_kv_host_tier(self, gib, min_pools=0.0, share=1, **kw):
            tier = build_host_tier(
                self.kv_cache, gib=gib, max_copy_per_step=2, model=self.model,
                device="cpu", meminfo=room, spec=self.kv_spec, min_pools=min_pools,
                share=share, gpu=FakeGpu(), pin_host=False, **kw,
            )
            self.kv_host_tier = tier
            if tier is not None:
                built.append(tier)
            return tier

    try:
        # 1. PagedKVCache (dense)
        dense = PagedKVCache(num_layers=2, num_kv_heads=2, head_dim=8, num_blocks=6,
                             block_size=16, dtype=torch.bfloat16, device="cpu")
        assert serve.host_tier_cache_family(dense) == "dense"
        env_dense = {}
        serve.attach_kv_host_tier(_RealBuildRunner(dense), _args(kv_host_tier_gib="0.01"), env_dense)
        assert int(env_dense["TND_KV_HOST_SLOTS"]) > 0
        assert env_dense["TND_KV_HOST_PLANE_SLOTS"] == "0"
        assert env_dense["TND_KV_HOST_ARM"] == "start"

        # 2. MLAPagedKVCache: family "mla", off by default, builds cleanly when enabled or listed
        mla = MLAPagedKVCache(num_layers=2, num_blocks=8, block_size=16,
                              kv_lora_rank=16, qk_rope_head_dim=8,
                              dtype=torch.bfloat16, device="cpu")
        assert serve.host_tier_cache_family(mla) == "mla"
        env_mla_default = {"TND_KV_HOST_SLOTS": "999"}
        r_mla = _RealBuildRunner(mla)
        serve.attach_kv_host_tier(r_mla, _args(), env_mla_default)
        assert r_mla.kv_host_tier is None and env_mla_default == {}

        env_mla_auto = {}
        r_mla_auto = _RealBuildRunner(mla)
        serve.attach_kv_host_tier(r_mla_auto, _args(kv_host_tier_gib="auto"), env_mla_auto)
        assert r_mla_auto.kv_host_tier is not None
        assert int(env_mla_auto["TND_KV_HOST_SLOTS"]) > 0
        assert env_mla_auto["TND_KV_HOST_PLANE_SLOTS"] == "0"
        assert env_mla_auto["TND_KV_HOST_ARM"] == "gate"
        assert float(env_mla_auto["TND_KV_HOST_COPY_US"]) > 0
        assert float(env_mla_auto["TND_KV_HOST_RECOMPUTE_US"]) == pytest.approx(1600.0, rel=1e-3)

        # Listing "mla" in HOST_TIER_DEFAULT_FAMILIES turns no-flag auto on (1 GPU only; EP/TP/no-PC refused)
        with monkeypatch.context() as mp:
            mp.setattr(serve, "HOST_TIER_DEFAULT_FAMILIES", ("v4", "mla"))
            env_mla_listed = {}
            r_mla_listed = _RealBuildRunner(mla)
            serve.attach_kv_host_tier(r_mla_listed, _args(), env_mla_listed)
            assert r_mla_listed.kv_host_tier is not None
            assert env_mla_listed["TND_KV_HOST_ARM"] == "gate"
            assert serve.default_kv_host_tier(_args(expert_parallel_size=4), mla)[0] == 0.0
            assert serve.default_kv_host_tier(_args(tensor_parallel_size=2), mla)[0] == 0.0
            assert serve.default_kv_host_tier(_args(prefix_caching=False), mla)[0] == 0.0

        # Explicit flag refusals still hold for MLA
        with pytest.raises(SystemExit):
            serve.attach_kv_host_tier(_RealBuildRunner(mla),
                                      _args(kv_host_tier_gib="auto", prefix_caching=False), {})
        with pytest.raises(SystemExit):
            serve.attach_kv_host_tier(_RealBuildRunner(mla),
                                      _args(kv_host_tier_gib="auto", tensor_parallel_size=2), {})

        # 3. V4PagedKVCache + V4 model: family "v4", default on (gated) on 1 GPU and EP
        v4 = object.__new__(V4PagedKVCache)
        v4.block_size = 16
        v4_entries = torch.empty((2, 6, 32), dtype=torch.bfloat16)
        v4_model = types.SimpleNamespace(
            host_tier_spec=lambda _kv=None: HostTierSpec(
                family="v4",
                spaces={"blocks": [PoolTensor("entries", lambda: v4_entries, axis=1)]},
                logical_gpu_blocks=6,
            )
        )
        assert serve.host_tier_cache_family(v4, v4_model) == "v4"
        env_v4 = {}
        r_v4 = _RealBuildRunner(v4, v4_model)
        serve.attach_kv_host_tier(r_v4, _args(), env_v4)
        assert r_v4.kv_host_tier is not None
        assert int(env_v4["TND_KV_HOST_SLOTS"]) > 0 and env_v4["TND_KV_HOST_ARM"] == "gate"

        # 4. ArenaOwnedKVCache + real V41ServeModel (wp=0 and wp=4): family "v41"
        _, cfg, hasher = _tiny()
        bs = int(cfg.window_size)
        for wp in (0, 4):
            inner = V41Model(cfg, hasher, max_batch_size=1, max_seq_len=256, eager_caches=False)
            v41_model = V41ServeModel(inner)
            if wp:
                v41_model.set_window_planes(wp)
            arena = ArenaOwnedKVCache(
                num_layers=cfg.n_layers, num_kv_heads=1, head_dim=cfg.head_dim,
                num_blocks=6, block_size=bs, dtype=torch.bfloat16, device="cpu",
                arena_bytes_per_block=v41_model.kv_bytes_per_block(bs),
            )
            # Without model -> "other"; with V41ServeModel (no manual _runner_for),
            # _host_tier_spec_or_none binds arenas via prepare_kv_cache -> "v41".
            assert serve.host_tier_cache_family(arena) == "other"
            assert v41_model._runner is None
            assert serve.host_tier_cache_family(arena, v41_model) == "v41"
            assert v41_model._runner is not None

            # Shipped no-flag default leaves "v41" off cleanly (no KeyError, accurate reason)
            gib_v41, why_v41 = serve.default_kv_host_tier(_args(), arena, model=v41_model)
            assert gib_v41 == 0.0 and "v41 cache: not in serve.HOST_TIER_DEFAULT_FAMILIES" in why_v41

            # Explicit --kv-host-tier-gib auto builds real FP8-safe V4.1 tier and publishes slots
            env_v41 = {}
            r_v41 = _RealBuildRunner(arena, v41_model, spec=v41_model.kv_cache_spec(bs))
            serve.attach_kv_host_tier(r_v41, _args(kv_host_tier_gib="auto", max_num_seqs=4), env_v41)
            assert r_v41.kv_host_tier is not None
            assert int(env_v41["TND_KV_HOST_SLOTS"]) > 0
            assert env_v41["TND_KV_HOST_ARM"] == "gate"
            if wp:
                assert int(env_v41["TND_KV_HOST_PLANE_SLOTS"]) > 0
            else:
                assert env_v41["TND_KV_HOST_PLANE_SLOTS"] == "0"

            # Listing "v41" enables no-flag gated auto on 1 GPU while keeping TP/EP/no-PC off
            with monkeypatch.context() as mp:
                mp.setattr(serve, "HOST_TIER_DEFAULT_FAMILIES", ("v4", "v41"))
                env_v41_listed = {}
                r_v41_listed = _RealBuildRunner(arena, v41_model, spec=v41_model.kv_cache_spec(bs))
                serve.attach_kv_host_tier(r_v41_listed, _args(max_num_seqs=4), env_v41_listed)
                assert r_v41_listed.kv_host_tier is not None
                assert env_v41_listed["TND_KV_HOST_ARM"] == "gate"
                assert serve.default_kv_host_tier(_args(expert_parallel_size=4), arena, model=v41_model)[0] == 0.0
                assert serve.default_kv_host_tier(_args(tensor_parallel_size=2), arena, model=v41_model)[0] == 0.0
                assert serve.default_kv_host_tier(_args(prefix_caching=False), arena, model=v41_model)[0] == 0.0

        # 5. Qwen3.5/3.6 hybrid checkpoints: wired activates no-flag rule via StateCheckpointPolicy, unwired stays off
        monkeypatch.setenv(STATE_CHECKPOINTS_ENV, "1")
        qm_unwired = TndQwen3XMoeForCausalLM(types.SimpleNamespace(**CFG))
        qm_unwired.allocate_request_state(SLOTS, "cpu", block_size=BLOCK)
        qcache = PagedKVCache(num_layers=qm_unwired.kv_pool_layers, num_kv_heads=qm_unwired.num_kv_heads,
                              head_dim=qm_unwired.head_dim, num_blocks=4, block_size=BLOCK,
                              dtype=torch.float32, device="cpu")
        r_qu = _RealBuildRunner(qcache, qm_unwired, spec=qm_unwired.kv_cache_spec(BLOCK, dtype=torch.float32))
        env_qu = {}
        serve.attach_kv_host_tier(r_qu, _args(), env_qu, session_len=32_768)
        assert r_qu.kv_host_tier is None and env_qu == {}

        qm_unwired.declare_state_checkpoint_entry()
        r_qw = _RealBuildRunner(qcache, qm_unwired, spec=qm_unwired.kv_cache_spec(BLOCK, dtype=torch.float32))
        env_qw = {}
        serve.attach_kv_host_tier(r_qw, _args(), env_qw, session_len=32_768)
        assert r_qw.kv_host_tier is not None
        assert int(env_qw["TND_KV_HOST_SLOTS"]) > 0
        assert int(env_qw["TND_KV_HOST_PLANE_SLOTS"]) > 0
        assert env_qw["TND_KV_HOST_ARM"] == "gate"

        # 6. Custom HostTierSpec class works with zero serve.py changes; broken return type fails loud
        custom_buf = torch.empty((4, 16), dtype=torch.float16)

        class _CustomCache:
            block_size = 16

            def host_tier_spec(self, model=None):
                return HostTierSpec(
                    family="custom_latent",
                    spaces={"blocks": [PoolTensor("custom", lambda: custom_buf, axis=0)]},
                    logical_gpu_blocks=4,
                )

        assert serve.host_tier_cache_family(_CustomCache()) == "custom_latent"
        gib_c, why_c = serve.default_kv_host_tier(_args(), _CustomCache())
        assert gib_c == 0.0 and "custom_latent cache: not in serve.HOST_TIER_DEFAULT_FAMILIES" in why_c

        class _BrokenCache:
            def host_tier_spec(self, model=None):
                return {"blocks": []}

        with pytest.raises(TypeError, match="expected HostTierSpec"):
            serve.host_tier_cache_family(_BrokenCache())
    finally:
        for t in built:
            t.close()


def test_v41_host_tier_startup_binds_without_manual_runner_for(monkeypatch):
    """Regression (HIGH): DeepSeek-V4.1 with `window_planes=1` (where
    `supports_cuda_graph` is False) AND `window_planes=0` (`--no-cuda-graph`,
    explicit `--num-gpu-blocks`, `tnd.LLM`, and `_measure_memory`) must bind its
    `V41PagedRunner` arenas via `prepare_kv_cache` so `host_tier_cache_family`,
    `attach_kv_host_tier`, and `enable_kv_host_tier` work before any forward
    WITHOUT calling `v41_model._runner_for(arena)` manually."""
    import torch
    from unittest import mock
    serve = pytest.importorskip("tnd.serve")
    from test_deepseek_v41_serve_wiring import _tiny
    from test_memory_probe import FakeGPU, GIB as MP_GIB, MIB as MP_MIB
    from test_model_runner_kv_host_tier_copy import FakeGpu
    from tnd.kv_cache import ArenaOwnedKVCache
    from tnd.kv_host_tier import WindowPlanePolicy, build_host_tier, host_tier_spec_for
    from tnd.model_runner import GenerationModelRunner
    from tnd.models.deepseek_v41_model import V41Model
    from tnd.models.deepseek_v41_serve import V41ServeModel, hf_config_for

    for name in ("TND_EP_WORLD_SIZE", "TND_TP_WORLD_SIZE", "TND_NODE_SERVER_PROCS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(serve, "measure_host_link_gbs", lambda dev=None: 50.0)
    raw, cfg, hasher = _tiny()
    bs = int(cfg.window_size)
    room = (64 * GIB, 48 * GIB)
    prices = {1: 5.0, 101: 15.0}
    built: list = []

    def _make_v41(wp: int):
        inner = V41Model(cfg, hasher, max_batch_size=1, max_seq_len=256, eager_caches=False)
        model = V41ServeModel(inner)
        if wp:
            model.set_window_planes(wp)
        return model

    def _make_arena(model, num_blocks: int = 6):
        return ArenaOwnedKVCache(
            num_layers=cfg.n_layers, num_kv_heads=1, head_dim=cfg.head_dim,
            num_blocks=num_blocks, block_size=bs, dtype=torch.bfloat16, device="cpu",
            arena_bytes_per_block=model.kv_bytes_per_block(bs),
        )

    class _StubRunner:
        def __init__(self, kv_cache, model, spec):
            self.kv_cache = kv_cache
            self.model = model
            self.kv_spec = spec
            self.device = "cpu"
            self.kv_host_tier = None
            self._graph_runner = types.SimpleNamespace(_replay_cost=prices)

        def enable_kv_host_tier(self, gib, min_pools=0.0, share=1, **kw):
            tier = build_host_tier(
                self.kv_cache, gib=gib, max_copy_per_step=2, model=self.model,
                device="cpu", meminfo=room, spec=self.kv_spec, min_pools=min_pools,
                share=share, gpu=FakeGpu(), pin_host=False, **kw,
            )
            self.kv_host_tier = tier
            if tier is not None:
                built.append(tier)
            return tier

    try:
        for wp in (0, 1):
            # 1. Direct attach_kv_host_tier (--kv-host-tier-gib auto) on a brand-new
            #    V41ServeModel (_runner is None, no prior host_tier_cache_family call,
            #    no manual _runner_for).
            m_direct = _make_v41(wp)
            arena_direct = _make_arena(m_direct, num_blocks=6)
            assert m_direct._runner is None
            env_direct = {}
            r_direct = _StubRunner(arena_direct, m_direct, m_direct.kv_cache_spec(bs))
            serve.attach_kv_host_tier(
                r_direct, _args(kv_host_tier_gib="auto", max_num_seqs=4), env_direct,
            )
            assert m_direct._runner is not None
            assert r_direct.kv_host_tier is not None
            assert int(env_direct["TND_KV_HOST_SLOTS"]) > 0
            assert env_direct["TND_KV_HOST_ARM"] == "gate"
            if wp:
                assert int(env_direct["TND_KV_HOST_PLANE_SLOTS"]) > 0
            else:
                assert env_direct["TND_KV_HOST_PLANE_SLOTS"] == "0"

            # 2. Direct host_tier_cache_family on a brand-new V41ServeModel (_runner is None).
            m_fam = _make_v41(wp)
            arena_fam = _make_arena(m_fam, num_blocks=6)
            assert m_fam._runner is None
            assert serve.host_tier_cache_family(arena_fam, m_fam) == "v41"
            assert m_fam._runner is not None

            # 3. Real GenerationModelRunner.__init__ startup order on CPU
            #    (enable_cuda_graph=False, explicit num_gpu_blocks=6) — exercises
            #    BaseModelRunner.__init__ -> prepare_kv_cache, serve.attach_kv_host_tier,
            #    and GenerationModelRunner.enable_kv_host_tier (tnd.LLM path).
            m_run = _make_v41(wp)
            hf = hf_config_for(raw, "tiny-v41")
            with mock.patch("tnd.model_runner_base.load_model", return_value=(m_run, hf)):
                runner = GenerationModelRunner(
                    "tiny-v41",
                    device="cpu",
                    num_gpu_blocks=6,
                    block_size=bs,
                    enable_cuda_graph=False,
                    max_batch_size=4,
                    max_blocks_per_seq=4,
                )
            # Arenas MUST already be bound right after __init__ with zero forwards!
            assert isinstance(runner.kv_cache, ArenaOwnedKVCache)
            assert runner.model._runner is not None
            assert runner.model._runner.num_blocks == 6
            assert runner.model._runner.window_planes == wp
            assert serve.host_tier_cache_family(runner.kv_cache, runner.model) == "v41"

            # Real GenerationModelRunner.enable_kv_host_tier (tnd.LLM path), also
            # verified after unbind_kv_cache() to prove lazy rebind works too.
            orig_build = build_host_tier
            with monkeypatch.context() as mp:
                mp.setattr(
                    "tnd.kv_host_tier.build_host_tier",
                    lambda *a, **kw: orig_build(
                        *a, meminfo=room, gpu=FakeGpu(), pin_host=False,
                        **{k: v for k, v in kw.items()
                           if k not in ("meminfo", "gpu", "pin_host")},
                    ),
                )
                env_run = {}
                serve.attach_kv_host_tier(
                    runner, _args(kv_host_tier_gib="auto", max_num_seqs=4), env_run,
                )
                assert runner.kv_host_tier is not None
                built.append(runner.kv_host_tier)
                assert int(env_run["TND_KV_HOST_SLOTS"]) > 0
                if wp:
                    assert int(env_run["TND_KV_HOST_PLANE_SLOTS"]) > 0
                else:
                    assert env_run["TND_KV_HOST_PLANE_SLOTS"] == "0"
                runner.kv_host_tier.close()
                runner.kv_host_tier = None
                built.pop()

                # Simulate an unbound runner calling enable_kv_host_tier directly (tnd.LLM)
                runner.model.unbind_kv_cache()
                assert runner.model._runner is None
                tier_llm = runner.enable_kv_host_tier(0.01, max_copy_per_step=2)
                assert tier_llm is not None
                built.append(tier_llm)
                assert runner.model._runner is not None
                assert tier_llm.host_slots("blocks") > 0
                if wp:
                    assert tier_llm.host_slots("planes") > 0

        # 4. Real GenerationModelRunner._measure_memory serving-pool build path with
        #    wp=1 (supports_cuda_graph=False): probe pool is unbound by _release_kv,
        #    then serving pool is built and prepare_kv_cache binds V41PagedRunner
        #    before any serving forward runs.
        m_probe = _make_v41(wp=1)
        assert not m_probe.supports_cuda_graph
        per_block = m_probe.kv_bytes_per_block(bs)
        gpu = FakeGPU(
            total=16 * MP_GIB, used=8 * MP_GIB, b0=16 * MP_MIB, b1=1024,
            ctx=512, graphs=0, per_block=per_block,
        )
        r = GenerationModelRunner.__new__(GenerationModelRunner)
        r.device = "cuda"
        r.max_batch_size, r.max_blocks_per_seq, r.max_num_batched_tokens = 4, 8, 128
        r.gpu_memory_utilization = 0.9
        r._max_prefill_tokens = bs
        r._engine_vocab_size = cfg.vocab_size
        r._graph_host = None
        r._prefill_graph_runner = None
        r._kv_grower = None
        r.kv_host_tier = None
        r.config = hf_config_for(raw, "tiny-v41")
        r.model = m_probe
        r.kv_spec = m_probe.kv_cache_spec(bs)
        r._kvb = types.SimpleNamespace(
            block_size=bs, arena_bytes_per_block=per_block,
            sizing_config=r.config, size_dtype=torch.bfloat16, v4_ratios=None,
        )
        r._forward_impl = lambda batch, params: gpu.forward(batch)
        r._setup_graphs = lambda probe=False: None
        r._kv_space = lambda *a, **kw: None

        def _release_probe():
            m_probe.unbind_kv_cache()
            r.kv_cache = None
            gpu.release()

        def _build_probe(n, space=None):
            # Cap arenas to tiny CPU size (still matching r.num_gpu_blocks) while
            # FakeGPU accounts for the real per-block bytes.
            r.kv_cache = _make_arena(m_probe, num_blocks=min(int(n), 8))
            gpu.build(int(n))

        r._release_kv = _release_probe
        r._build_kv_cache = _build_probe
        r.num_gpu_blocks = 2
        _build_probe(2)
        m_probe.prepare_kv_cache(r.kv_cache)
        assert m_probe._runner is not None and m_probe._runner.num_blocks == 2
        ps = gpu.patches()
        for p in ps:
            p.start()
        try:
            with mock.patch.object(r, "_probe_cache", return_value=(None, None, None)):
                r._measure_memory()
        finally:
            for p in ps:
                p.stop()
        assert m_probe._runner is not None
        assert m_probe._runner.num_blocks == r.kv_cache.num_blocks
        assert m_probe._runner.window_planes == 1
        spec_after_probe = host_tier_spec_for(r.kv_cache, m_probe)
        assert spec_after_probe.family == "v41"
        assert isinstance(spec_after_probe.plane_policy, WindowPlanePolicy)
        assert spec_after_probe.plane_policy.gpu_planes == 1

        # 5. An arena model WITHOUT prepare_kv_cache that raises RuntimeError still
        #    resolves cleanly to "other".
        class _UnreadyModel:
            def host_tier_spec(self, kv_cache=None):
                raise RuntimeError("not bound yet")

        bare_arena = _make_arena(_make_v41(0), num_blocks=4)
        assert serve.host_tier_cache_family(bare_arena, _UnreadyModel()) == "other"
    finally:
        for t in built:
            t.close()


def test_host_tier_kv_cache_none_guards(monkeypatch):
    """Regression (MEDIUM): `serve._host_tier_spec_or_none` must return None
    whenever `kv_cache is None` (even when `model` is passed), and
    `TndQwen3XMoeForCausalLM.host_tier_spec(None)` must raise `ValueError`
    rather than `AttributeError`."""
    import torch
    serve = pytest.importorskip("tnd.serve")
    from test_qwen3_x_moe_state_checkpoint import BLOCK, CFG, SLOTS
    from tnd.kv_host_tier import HostTierSpec, PoolTensor, v4_host_tier_spec
    from tnd.models.qwen3_x_moe import STATE_CHECKPOINTS_ENV, TndQwen3XMoeForCausalLM

    for name in ("TND_EP_WORLD_SIZE", "TND_TP_WORLD_SIZE"):
        monkeypatch.delenv(name, raising=False)

    # 1. Qwen3.5/3.6 model: host_tier_spec(None) / missing .cache raises ValueError;
    #    serve.host_tier_cache_family(None, qm) == "other".
    monkeypatch.setenv(STATE_CHECKPOINTS_ENV, "1")
    qm = TndQwen3XMoeForCausalLM(types.SimpleNamespace(**CFG))
    qm.allocate_request_state(SLOTS, "cpu", block_size=BLOCK)
    qm.declare_state_checkpoint_entry()
    with pytest.raises(ValueError, match="live kv_cache"):
        qm.host_tier_spec(None)
    with pytest.raises(ValueError, match="live kv_cache"):
        qm.host_tier_spec(types.SimpleNamespace(cache=None))
    assert serve.host_tier_cache_family(None, qm) == "other"
    assert serve.default_kv_host_tier(_args(), None, model=qm)[0] == 0.0
    ok_qm, _ = serve.measure_dense_host_tier(
        types.SimpleNamespace(kv_cache=None, model=qm, device="cpu"), 8_192,
    )
    assert not ok_qm

    # 2. V4 model (both a stub declaring HostTierSpec and a v4_host_tier_spec-backed
    #    model that would otherwise mis-size block_size=1 when kv_cache is None):
    #    serve.host_tier_cache_family(None, v4_model) == "other".
    v4_buf = torch.empty((2, 6, 32), dtype=torch.bfloat16)
    v4_stub = types.SimpleNamespace(
        host_tier_spec=lambda kv=None: HostTierSpec(
            family="v4",
            spaces={"blocks": [PoolTensor("entries", lambda: v4_buf, axis=1)]},
            logical_gpu_blocks=6,
        )
    )
    comp = types.SimpleNamespace(
        entries=v4_buf, num_blocks=6, ring_of=None, plane_of=None,
        _indexer_keyed=torch.zeros((2, 6), dtype=torch.bool),
    )
    v4_real_like = types.SimpleNamespace(
        _comps={4: comp}, _win=None, _window_planes=0,
    )
    v4_real_like.host_tier_spec = lambda kv=None: v4_host_tier_spec(kv, v4_real_like)

    for v4_model in (v4_stub, v4_real_like):
        assert serve.host_tier_cache_family(None, v4_model) == "other"
        assert serve.default_kv_host_tier(_args(), None, model=v4_model)[0] == 0.0
        ok_v4, _ = serve.measure_dense_host_tier(
            types.SimpleNamespace(kv_cache=None, model=v4_model, device="cpu"), 8_192,
        )
        assert not ok_v4
