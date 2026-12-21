"""Host-RAM tier for the KV prefix cache: the runner side (spill to host RAM and
restore on a prefix hit; the C++ BlockManager keeps the index).

Terms:

- **Pool tensor**: one GPU tensor that holds KV per block, e.g. the dense
  `PagedKVCache.cache` `[layers, 2, blocks, heads, block_size, head_dim]`. Its
  *block axis* is the dimension the block id indexes (2 there).
- **Index space**: the ids one list of copies uses. KV blocks are one space.
  DeepSeek-V4 window planes are a second space with their own ids on both sides.
  Qwen3.5/3.6 state checkpoint planes (the conv window and recurrent state of the
  linear layers, `StateCheckpointPlanes`) are the same second space. They carry a
  **tag** per plane, the token count it was saved at (`_Space.tag`): the tier
  writes it into the host slot when it spills the plane and puts it back when it
  restores one, so a restored plane reads as saved at that position.
- **Host slot**: one block's worth of every pool tensor of a space, in pinned host
  memory. `KVHostTier` keeps, per pool tensor, a host tensor
  `[host_slots, *block_shape]`.
- **Spill**: copy GPU blocks to host slots. **Restore**: copy host slots into GPU
  blocks.

The C++ `BlockManager` decides the copies; this module executes them. A step's
batch dict carries int32 arrays (plan §2.B): `spill_blocks` / `spill_slots`,
`restore_slots` / `restore_blocks`, and for window planes `spill_planes` /
`spill_plane_slots`, `restore_plane_slots` / `restore_planes`. An absent or
empty array means no copy.

Order inside one step (plan §1 rules 1 and 2), all of it before the forward:

1. Spill. The *forward stream* (the current stream when `run_step` is called)
   gathers the spilled blocks into a GPU staging buffer with `index_select`. The
   step's KV writes come later on the same stream, so the gather reads the old
   owner's bytes. The *spill stream* waits for the gather and copies staging to
   the host slots.
2. Restore. The *restore stream* copies host slots into a second staging buffer.
   The forward stream waits for that copy and `index_copy_`s staging into the
   pool. The forward reads the pool later on the same stream.

The host never waits on the GPU in a step. `_upload_idx` keeps a ring of pinned
index buffers (`_IDX_RING` at first); when the ring wraps onto a buffer a queued
copy still reads, a new buffer joins the ring instead of the host waiting
(`counters["idx_grows"]`). Before 2026-11-22 the host waited there
(`counters["idx_waits"]`, now always 0). Every other ordering is a GPU event
between two streams:

- A restore of a host slot whose spill is still in flight waits for that spill
  (`_Space.last_spill`, one tick per spill chunk).
- A spill into a host slot that an earlier restore still reads waits for that
  restore (`_Space.last_restore`). The forward stream already orders this: its
  scatter waits for every restore, and every later gather comes after that
  scatter. The explicit wait keeps it correct if that order ever changes; the
  mutation test of it cannot fail for that reason.
- A staging buffer is not overwritten before the copy reading it ends: the
  spill staging is a ring of two, and the restore staging is reused only after
  the forward stream's `index_copy_` of the previous chunk.

Staging size. Each index space has three
GPU staging buffers (two spill, one restore) of `_Space.cap` rows. A list longer
than `cap` is copied in chunks inside the same step, so `cap` bounds GPU memory,
not what a step may copy. `stage_rows` sizes `cap` per space from the GPU pool:
all staging together takes at most `STAGE_POOL_SHARE` (1 %) of the pool and at
most `STAGE_MAX_BYTES`. A step that spills more than two chunks makes the
forward stream wait for the D2H copy of chunk k-2 before it gathers chunk k: that
wait is the price of small staging (measured in the plan, §5).

Host memory (plan §3.3). `LazyPinnedHost` reserves each host tensor as an
anonymous `mmap`. By default (the "start" pin policy, since 2026-11-24) every
slot is registered with `cudaHostRegister` before the server reports ready
(`KVHostTier._pin_before_ready`: pieces of `PIN_START_PIECE`, faulted in and
registered by several threads at once), so no registration overlaps a served
step (on 4x B300 EP4, 2026-11-24, the lazy rule pinned 16.85 GiB of planes per rank while cells ran
and every decode step of the group waited 4.6 ms on average for it). The lazy
rule below stays as an A/B override (`TND_KV_HOST_PIN_POLICY=lazy`): it
registers in slot order, a chunk at a time, as the slots in use grow.
The C++ `HostSlotPool` names low slots first, so the registered prefix covers
every slot a copy list names. A background thread registers the next chunk
ahead of the highest slot seen; a step waits only when a copy names a slot past
what is registered (counted in `LazyPinnedHost.counters["sync_waits"]`).
A registration holds the CUDA driver, so every CUDA call of the step thread
waits while one runs. The thread therefore faults each piece in first
(`_prefault`: MADV_POPULATE_WRITE, else memset, both with the GIL released), asks
for huge pages (MADV_HUGEPAGE), and registers at most `PIN_MAX_CHUNK` per call.
Pinned memory comes from `cudaHostRegister`, not from
`torch.empty(pin_memory=True)`: torch's caching host allocator rounds every
request up to a power of two, which would pin up to 2x the RAM asked for.

Mapped copies (`KVHostTier._map_space`). Where the device reads registered host
memory at its host address (cudaDevAttrCanUseHostPointerForRegisteredMem), each
host tensor is also a CUDA tensor, and a chunk copies with one index kernel per
pool tensor: `index_copy_` from staging into the host slots on the spill stream,
`index_select` from the host slots into staging on the restore stream. The host
work of a chunk is then a fixed number of launches, whatever the slot order; a
memcpy per run of slots made it one call per run per tensor, and a returning
conversation's slots are scattered over the LRU. Without the attribute the
memcpy runs stay.

Both calls sit outside every captured CUDA graph: `GenerationModelRunner` runs
`run_step` before it dispatches the forward.

Rotated-out conversations (`KVHostTier.spill_conversation`). When the scheduler rotates a conversation
out at a turn boundary, `BlockManager::host_spill_conversation` gives each of
its cached blocks a host slot and lists them (``rotate_blocks`` /
``rotate_slots``, one ``rotate_lens`` entry per conversation). The blocks stay
cached on the GPU, so nothing has to be copied in that step. `run_step` only
queues the list. `after_launch`, which the runner calls once the step's forward
is dispatched, copies the queue in staging-sized chunks on the *spill stream*:
the gather as well as the copy to the host, so no copy is ahead of a decode row
in the forward stream. A later eviction of such a block finds its content on
the host and copies nothing.

A queued copy must still read its block before a new owner writes it. The C++
core names such a block in ``rotate_flush`` in the step that reuses it;
`run_step` then issues that block's copy at once and makes the forward stream
wait for the spill stream's gather (a GPU event). A restore of a slot whose copy
is queued issues the copy first in the same way. Both are counted as forced
copies: they are the part of a rotation that did run on the step path.
"""
from __future__ import annotations

import collections
import logging
import mmap
import os
import queue
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np
import torch

logger = logging.getLogger(__name__)

GIB = 1 << 30

# Batch-dict keys, per index space: (spill ids, spill slots, restore slots, restore ids).
BLOCK_KEYS = ("spill_blocks", "spill_slots", "restore_slots", "restore_blocks")
PLANE_KEYS = ("spill_planes", "spill_plane_slots", "restore_plane_slots", "restore_planes")

# Pinned index buffers in flight at once (one per copy chunk). A buffer is
# rewritten only after the H2D copy that read it has finished. Small staging
# means more chunks per step (a 136-block spill is 14 chunks of 10 on V4), so
# the ring holds 64.
_IDX_RING = 64
# Spill tick / restore tick events kept per space. A wait on an event that has
# since been re-recorded waits on a later copy of the same stream, which is a
# superset, so a small ring stays correct.
_EV_RING = 8

# Diagnostics of the host tier's copies on a GPU (TND_KV_HOST_DIAG=1, off by default):
#   * a watchdog thread that logs, once per episode, when the step thread has stayed in
#     one phase (launch, after the launch, collect) for more than DIAG_STALL_S, with every
#     Python thread's stack (faulthandler). "after_launch" means the C++ loop holds the
#     thread outside Python.
#   * per step with copies: CUDA events on the forward, spill and restore streams, read a
#     few steps later with no wait, and one log line when a step's copies took longer than
#     DIAG_SLOW_MS on the GPU or restored DIAG_BIG_RESTORE blocks or more.
DIAG = os.environ.get("TND_KV_HOST_DIAG", "") == "1"
DIAG_STALL_S = 1.0
DIAG_SLOW_MS = 200.0
DIAG_BIG_RESTORE = 256


class _StallWatchdog:
    """One daemon thread; `mark(phase)` is one tuple store, no lock."""

    def __init__(self) -> None:
        self.phase = ("start", time.monotonic(), "")
        self._reported = None
        self._thread = None

    def mark(self, phase: str, info: str = "") -> None:
        self.phase = (phase, time.monotonic(), info)
        if self._thread is None:
            import threading
            self._thread = threading.Thread(target=self._run, name="tnd-kv-host-diag",
                                            daemon=True)
            self._thread.start()

    def _run(self) -> None:
        import faulthandler
        import sys
        while True:
            time.sleep(0.2)
            ph, t, info = self.phase
            if time.monotonic() - t <= DIAG_STALL_S or self._reported == (ph, t):
                continue
            self._reported = (ph, t)
            logger.warning("kv host tier diag: STALL: the step thread has been in '%s' (%s) "
                           "for %.1f s; Python stacks follow", ph, info,
                           time.monotonic() - t)
            try:
                faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
                sys.stderr.flush()
            except Exception:  # noqa: BLE001 - diagnostics only
                pass


STALL_WATCHDOG = _StallWatchdog()


def diag_mark(phase: str, info: str = "") -> None:
    """Step-thread phase for the stall watchdog (no-op unless TND_KV_HOST_DIAG=1)."""
    if DIAG:
        STALL_WATCHDOG.mark(phase, info)
# A log line of the copy counters every this many steps that copied anything.
LOG_EVERY_COPY_STEPS = 256
# Host block slots per host plane slot: the floor of `host_plane_slots` (V4
# planes). One conversation with a long prefix needs a plane about this often
# (115 blocks for a 14.7k-token prefix); it was the only rule before.
PLANE_EVERY = 32
# `--kv-host-tier-gib auto` holds at most this many GPU pools of evicted blocks.
# A bound, not a measured optimum: pinning is paid at start for every byte, and
# an unbounded `auto` took all free RAM. An explicit GiB value is not capped by it.
AUTO_POOL_MULTIPLE = 8
# GPU staging, all buffers of all spaces together: at most this share of the GPU
# pool's bytes, and at most STAGE_MAX_BYTES.
STAGE_POOL_SHARE = 0.01
STAGE_MAX_BYTES = 96 << 20
# Staging buffers per space: two spill (a ring) and one restore.
STAGE_BUFFERS = 3
# Lazy pinning: the background thread keeps registered max(PIN_FIRST_CHUNK, half
# the bytes in use) past the highest slot seen, one registration at most
# PIN_MAX_CHUNK. Pinned bytes stay under 1.5 x the bytes in use + PIN_FIRST_CHUNK.
# A cudaHostRegister call holds the CUDA driver while it runs, so every CUDA
# call of the step thread waits for it. One registration of 1 GiB stalled
# another thread for up to 25 ms on an RTX 5080 PC; 64 MiB pieces for at most
# 6.4 ms (plan §5.3). 256 MiB pieces took 0.15-2.5 s each on 4x B300 (run
#, four tiers registering at once), with decode launch_prep at
# 11-18 ms against 0.9-1.5 ms on the rank that never armed.
# So the pieces are 64 MiB, and their pages are faulted in before the call
# (`_prefault`), outside the driver.
PIN_FIRST_CHUNK = 64 << 20
PIN_MAX_CHUNK = 64 << 20
# A host buffer this small is registered whole at the first use of its space.
PIN_WHOLE_BYTES = 64 << 20
# Restore cost: an EWMA over sampled restore chunks; pushed to the C++ engine when
# it moves by more than this fraction.
RESTORE_COST_PUSH_DELTA = 0.10
# Rotation lists of a batch dict (blocks space only): `KVHostTier.spill_conversation`.
ROTATE_KEYS = ("rotate_blocks", "rotate_slots", "rotate_lens", "rotate_flush")
# The step period the budgets below are taken from: the shortest of this many
# recent gaps between two `run_step` calls. The shortest, so an idle gap between
# requests does not read as a long step.
STEP_PERIOD_WINDOW = 16
# UNMEASURED. Host time one `after_launch` may spend issuing queued conversation
# copies, as a share of the measured step period. The copies are issued while
# the GPU runs the step's forward, and stop as soon as that forward has
# finished; this share bounds them when the forward outlasts it. To measure: the
# rotation A/B through autobench (qwen3moe-hosttier-h200, 32-256 sessions), ITL
# p99 and the "off the step path" times of the window log at two shares.
# A/B override: TND_KV_HOST_PUMP_SHARE.
PUMP_STEP_SHARE = 0.25
# UNMEASURED. Under the "arm" pin policy one cudaHostRegister call may hold the
# CUDA driver for at most this share of the measured step period; the piece
# size follows from the registration rate measured so far, and never exceeds
# PIN_MAX_CHUNK. To measure: the same A/B, "longest registration" in the pin
# log against ITL p99. A/B override: TND_KV_HOST_PIN_SHARE.
PIN_STEP_SHARE = 0.10
# How host memory is pinned (`build_host_tier` ``pin_policy``):
#   "lazy"  on first use, a read-ahead past the highest slot seen (DeepSeek-V4's
#           rule since the lazy pin landed; unchanged).
#   "arm"   the first chunk when the tier is built, every slot from the first
#           copy list on, by the background thread, in pieces bounded by
#           PIN_STEP_SHARE of the step period. A step never registers the
#           read-ahead itself.
#   "start" every slot before the server reports ready (`KVHostTier._pin_before_ready`).
#           THE DEFAULT on every family and layout since 2026-11-24: a registration holds the
#           CUDA driver, and under "lazy" one rank's pinning stopped every rank of
#           an EP group (4x B300 EP4: decode steps 15.8 ms while pinning against
#           11.6 ms after; replicas: prompt-step host prep p90/p99 208/369 ms).
#           "lazy" and "arm" remain A/B overrides (`TND_KV_HOST_PIN_POLICY`).
PIN_POLICIES = ("lazy", "arm", "start")
PIN_POLICY_ENV = "TND_KV_HOST_PIN_POLICY"
# Pinning before ready: one registration per PIN_START_PIECE bytes of a large
# host buffer (a buffer of at most PIN_WHOLE_BYTES is one registration), run on
# up to PIN_START_MAX_THREADS threads at once (`pin_start_threads`;
# TND_KV_HOST_PIN_THREADS overrides). No step runs yet, so the piece is sized for
# the rate, not for a step's stall. Rates UNMEASURED at start-up: the start-up
# line logs bytes, seconds, calls, threads and the longest call.
PIN_START_PIECE = 512 << 20
PIN_START_MAX_THREADS = 8


def default_pin_policy(env=None) -> str:
    """The pin policy of a host tier: "start" (every slot pinned before ready),
    unless ``TND_KV_HOST_PIN_POLICY`` names another of `PIN_POLICIES` (an A/B
    override). An unknown value is refused, not ignored."""
    raw = str((os.environ if env is None else env).get(PIN_POLICY_ENV, "") or "").strip().lower()
    if not raw:
        return "start"
    if raw not in PIN_POLICIES:
        raise ValueError(f"{PIN_POLICY_ENV}={raw!r}: expected one of {PIN_POLICIES}")
    return raw


def pin_start_threads(env=None) -> int:
    """Threads that pin before ready: ``TND_KV_HOST_PIN_THREADS``, else the CPUs
    this process may run on, at most PIN_START_MAX_THREADS."""
    raw = str((os.environ if env is None else env).get("TND_KV_HOST_PIN_THREADS", "") or "").strip()
    if raw:
        return max(1, int(raw))
    try:
        cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpus = os.cpu_count() or 1
    return max(1, min(PIN_START_MAX_THREADS, cpus))


# Counters a window line is the difference of (`KVHostTier.window_line`).
WINDOW_KEYS = ("steps", "spilled", "restored", "spill_bytes", "restore_bytes", "host_s",
               "pin_waits", "pin_wait_s", "conv_forced", "forced_bytes", "forced_s",
               "conversations", "conv_queued", "conv_copied", "conv_bytes", "conv_dropped",
               "pumps", "pump_s", "pump_pin_defers", "pin_bytes", "pin_fault_s",
               "pin_register_s")


def window_line(d: dict, *, seconds: float, step_max_s: float, pump_max_s: float,
                backlog: int, step_period_s: float, restore_us: float,
                register_max_s: float) -> str:
    """One log line for one window of tier work: what was copied, and the host
    wall time it took on the step path against off it. ``d``: the window's
    counter differences (`WINDOW_KEYS`).

    "On the step path" is host time inside `run_step`, before the step's
    forward is dispatched: eviction spills, restores, forced copies of rotated
    blocks, and waits for pinning. A decode row of that step waits for all of
    it. "Off the step path" is host time in `pump` (after the forward was
    dispatched) and in the pin thread. The step period beside them says how
    large either is against one step. Host wall time only: the copies' GPU
    time is not in this line (restores carry a sampled us/block)."""
    mib = 1.0 / (1 << 20)
    steps = max(1, int(d["steps"]))
    return (
        f"kv host tier window: {seconds:.1f} s, {int(d['steps'])} copy steps, step period "
        f"{1e3 * step_period_s:.2f} ms | on the step path: {int(d['spilled'])} blocks spilled "
        f"({d['spill_bytes'] * mib:.1f} MiB), {int(d['restored'])} restored "
        f"({d['restore_bytes'] * mib:.1f} MiB), {int(d['conv_forced'])} rotated blocks forced "
        f"({d['forced_bytes'] * mib:.1f} MiB, {1e3 * d['forced_s']:.3f} ms); host "
        f"{1e3 * d['host_s']:.3f} ms total, {1e3 * d['host_s'] / steps:.3f} ms/step, longest "
        f"step {1e3 * step_max_s:.3f} ms; {int(d['pin_waits'])} steps waited "
        f"{1e3 * d['pin_wait_s']:.3f} ms for pinning | off the step path: "
        f"{int(d['conv_copied'])} rotated blocks copied ({d['conv_bytes'] * mib:.1f} MiB) of "
        f"{int(d['conv_queued'])} queued in {int(d['conversations'])} conversations, "
        f"{int(d['conv_dropped'])} dropped, {int(backlog)} waiting; {int(d['pumps'])} pumps "
        f"{1e3 * d['pump_s']:.3f} ms, longest {1e3 * pump_max_s:.3f} ms, "
        f"{int(d['pump_pin_defers'])} stopped for pinning; pinned {d['pin_bytes'] * mib:.1f} MiB "
        f"(fault-in {1e3 * d['pin_fault_s']:.1f} ms, register {1e3 * d['pin_register_s']:.1f} ms, "
        f"longest registration so far {1e3 * register_max_s:.1f} ms) | restore "
        f"{restore_us:.1f} us/block")


def _share_override(var: str, default: float, env=None) -> float:
    """``default``, or the A/B value of ``var`` (a share in (0, 1])."""
    env = os.environ if env is None else env
    raw = env.get(var)
    if not raw:
        return float(default)
    v = float(raw)
    if not 0.0 < v <= 1.0:
        raise ValueError(f"{var}={raw}: need a share in (0, 1]")
    return v


# --- sizing (CPU only) --------------------------------------------------------

def host_reserve_bytes(mem_total: int) -> int:
    """Host RAM `auto` leaves to everything else: max(16 GiB, 20 % of RAM)."""
    return max(16 * GIB, int(0.2 * mem_total))


def read_meminfo(path: str = "/proc/meminfo") -> tuple[int, int]:
    """``(MemTotal, MemAvailable)`` in bytes, or ``(0, 0)`` when unreadable."""
    total = avail = 0
    try:
        with open(path) as f:
            for line in f:
                key, _, rest = line.partition(":")
                if key == "MemTotal":
                    total = int(rest.split()[0]) * 1024
                elif key == "MemAvailable":
                    avail = int(rest.split()[0]) * 1024
    except OSError:
        return 0, 0
    return total, avail


def read_cgroup_memory(root: str = "/sys/fs/cgroup") -> tuple[int, int]:
    """``(limit, in use)`` in bytes of this container's memory cgroup, or
    ``(0, 0)`` when there is no limit or it cannot be read. cgroup v2 first
    (``memory.max``, ``memory.current``), then v1. ``/proc/meminfo`` reports the
    whole host inside a container, so the limit has to come from here: on a Vast
    B200 node MemAvailable read 1.7 TB under a 677 GiB limit, and a tier sized
    from MemAvailable was OOM-killed while it pinned its memory (2026-11-16)."""
    for lim_name, cur_name in (("memory.max", "memory.current"),
                               ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes")):
        try:
            with open(os.path.join(root, lim_name)) as f:
                raw = f.read().strip()
            if raw == "max":
                return 0, 0
            limit = int(raw)
            with open(os.path.join(root, cur_name)) as f:
                used = int(f.read().strip())
        except (OSError, ValueError):
            continue
        if limit <= 0 or limit >= 1 << 60:   # v1 writes a huge number for "no limit"
            return 0, 0
        return limit, max(0, used)
    return 0, 0


def host_memory(meminfo: tuple[int, int] | None = None,
                cgroup: tuple[int, int] | None = None) -> tuple[int, int]:
    """``(total, available)`` host bytes this process may use: /proc/meminfo, cut
    to the memory cgroup's limit and to what the limit has left."""
    total, avail = meminfo if meminfo is not None else read_meminfo()
    limit, used = cgroup if cgroup is not None else read_cgroup_memory()
    if limit > 0:
        total = min(total, limit) if total > 0 else limit
        left = max(0, limit - used)
        avail = min(avail, left) if avail > 0 else left
    return total, avail


def parse_host_tier_gib(value) -> float | None:
    """``--kv-host-tier-gib``: None (unset) and "auto" give None (size from free
    RAM); a number gives itself; negative numbers are refused."""
    if value is None:
        return None
    if isinstance(value, str):
        v = value.strip().lower()
        if v == "auto":
            return None
        value = float(v)
    value = float(value)
    if value < 0 or value != value:
        raise ValueError(f"kv host tier size {value!r} GiB: need a number >= 0 or 'auto'")
    return value


def resolve_host_tier_bytes(gib: float | None, *, mem_total: int, mem_available: int,
                            auto_cap: int | None = None, share: int = 1) -> int:
    """Host bytes for the tier. ``gib`` None = auto: MemAvailable minus
    `host_reserve_bytes(MemTotal)`, never below 0, and never above ``auto_cap``
    when one is given (`build_host_tier` passes `AUTO_POOL_MULTIPLE` GPU pools, or
    the sessions' overflow past the GPU pool when that is larger).
    A given ``gib`` is used as is, but never past MemAvailable minus the reserve:
    pinning more would leave the process to the OOM killer. ``mem_total`` and
    ``mem_available`` come from `host_memory`, which honours the cgroup limit.

    ``share``: how many processes of one server size their tier from this
    node's RAM at the same time (the EP ranks on one node,
    `tnd._ep_load_agree.ranks_on_this_node`). Each reads the same MemAvailable
    before any of them pins, so each takes ``1 / share`` of the room: on a node
    of 4 ranks with 400 GiB of room, 100 GiB each, not 400 GiB each."""
    room = max(0, int(mem_available) - host_reserve_bytes(int(mem_total)))
    room //= max(1, int(share))
    if gib is None:
        return room if auto_cap is None else min(room, max(0, int(auto_cap)))
    want = int(gib * GIB)
    if want > room:
        logger.warning(
            "kv host tier: %.1f GiB asked, %.1f GiB available after the %.1f GiB reserve%s; "
            "using %.1f GiB", gib, mem_available / GIB, host_reserve_bytes(mem_total) / GIB,
            f", shared by {int(share)} processes on this node" if int(share) > 1 else "",
            room / GIB)
        return room
    return want


def host_tier_size_reason(gib: float | None, *, mem_total: int, mem_available: int,
                          auto_cap: int | None = None, share: int = 1) -> str:
    """The bound that `resolve_host_tier_bytes` took, with its numbers, for the log.
    (gpt-oss, 1x H100) pinned 171.61 GiB on a host showing 892 GiB
    free, and no line said whether the room, the cap or the share set it."""
    reserve = host_reserve_bytes(int(mem_total))
    whole = max(0, int(mem_available) - reserve)
    room = whole // max(1, int(share))
    nums = (f"MemTotal {int(mem_total) / GIB:.1f} GiB and MemAvailable "
            f"{int(mem_available) / GIB:.1f} GiB (cut to the memory cgroup), reserve "
            f"{reserve / GIB:.1f} GiB = max(16 GiB, 20 % of MemTotal, UNMEASURED)")
    if int(share) > 1:
        nums += f", room {whole / GIB:.1f} GiB split by {int(share)} processes on this node"
    if gib is not None:
        bound = "asked" if int(gib * GIB) <= room else "host room (the asked size does not fit)"
        return f"{bound}: {gib:g} GiB asked, room {room / GIB:.1f} GiB; {nums}"
    if auto_cap is not None and int(auto_cap) < room:
        return (f"auto cap: {int(auto_cap) / GIB:.1f} GiB (GPU pools or session overflow, "
                f"plus planes) under room {room / GIB:.1f} GiB; {nums}")
    cap = "none" if auto_cap is None else f"{int(auto_cap) / GIB:.1f} GiB"
    return f"host room: {room / GIB:.1f} GiB, under the auto cap {cap}; {nums}"


def session_host_tokens(sessions: int, session_len: int) -> int:
    """KV tokens of ``sessions`` sessions at ``session_len`` tokens each: what
    the GPU pool plus the host tier must hold so none of them is recomputed.
    ``sessions``: the rows the engine runs at once (``max_num_seqs``), each a
    session that can come back. ``session_len``: a session at its real length,
    the per-sequence context cap (``max_blocks_per_seq x block_size``), not the
    pool's share per row. 0 when either is not positive."""
    if int(sessions) <= 0 or int(session_len) <= 0:
        return 0
    return int(sessions) * int(session_len)


def session_overflow_blocks(session_tokens: int, gpu_blocks: int, block_size: int) -> int:
    """Blocks of ``session_tokens`` the GPU pool of ``gpu_blocks`` cannot hold."""
    need = -(-max(0, int(session_tokens)) // max(1, int(block_size)))
    return max(0, need - max(0, int(gpu_blocks)))


def host_slots_for(nbytes: int, bytes_per_slot: int) -> int:
    """Whole host slots in ``nbytes``."""
    if bytes_per_slot <= 0:
        raise ValueError(f"bytes per host slot must be > 0, got {bytes_per_slot}")
    return max(0, int(nbytes) // int(bytes_per_slot))


# The values the C++ serve loop takes from TND_PLANE_TAIL_BLOCKS
# (csrc/server/serve_loop.cpp): `strtol(s, &end, 10)` that reads to the end of
# the string, so leading C whitespace and one sign are accepted and nothing may
# follow the digits; the value must lie in [0, 2**20].
_TAIL_BLOCKS_RE = re.compile(r"[ \t\n\v\f\r]*[+-]?[0-9]+")
_TAIL_BLOCKS_MAX = 1 << 20


def serve_loop_tail_blocks(raw) -> int | None:
    """The tail count the C++ serve loop sets from ``TND_PLANE_TAIL_BLOCKS``
    = ``raw``, or None when it ignores the value (unset, empty, or rejected)."""
    if raw is None or raw == "" or not _TAIL_BLOCKS_RE.fullmatch(str(raw)):
        return None
    n = int(str(raw).lstrip(" \t\n\v\f\r"))
    return n if 0 <= n <= _TAIL_BLOCKS_MAX else None


def plane_tail_blocks(env=None) -> tuple[int | None, str]:
    """``(n, source)``: the tail planes the C++ serve loop's engine keeps per
    finished request (``BlockManager::set_plane_tail_blocks``):
    ``TND_PLANE_TAIL_BLOCKS`` when the serve loop accepts it
    (`serve_loop_tail_blocks`), else the engine's own default, which
    ``tnd._paged_core`` exports as ``DEFAULT_PLANE_TAIL_BLOCKS``. ``n`` is None
    when neither is known (a core build without the export). Only the C++
    serve loop reads the variable: an in-process engine (`tnd.LLM`) does not,
    so its caller passes the engine's own ``plane_tail_blocks()`` instead."""
    env = os.environ if env is None else env
    n = serve_loop_tail_blocks(env.get("TND_PLANE_TAIL_BLOCKS"))
    if n is not None:
        return n, "TND_PLANE_TAIL_BLOCKS"
    try:
        from tnd import _paged_core
        return int(_paged_core.DEFAULT_PLANE_TAIL_BLOCKS), "the engine's default"
    except (ImportError, AttributeError):
        return None, "unknown: this engine build does not export its default"


def host_plane_slots(conversations: int, tail_blocks: int, host_bytes: int,
                     per_plane: int, per_block: int) -> tuple[int, int, int]:
    """``(slots, wanted, bound)``: host plane slots for DeepSeek-V4's window planes.

    The planes a finished conversation's next turn ends its hit at live on the
    host's live list: the end plane on its deepest cached block and up to
    ``tail_blocks`` tail planes (``BlockManager::host_spill_plane``). So
    ``wanted = conversations x (1 + tail_blocks)``. Interior planes take only
    free or reuse-first slots and are not counted.

    The count never falls below the older rule, `plane_slots_per_blocks`: one
    plane slot per `PLANE_EVERY` block slots. Few conversations with long
    prefixes need that one; many conversations need ``wanted``. The larger wins.

    The planes are taken first; the block slots get the rest of ``host_bytes``.
    ``bound = host_bytes // (per_plane + per_block)`` keeps at least one block
    slot beside each plane slot: a plane is of use only with the blocks before
    it. ``slots = max(1, min(max(wanted, per blocks), bound))``."""
    wanted = max(1, int(conversations)) * (1 + max(0, int(tail_blocks)))
    bound = host_slots_for(int(host_bytes), int(per_plane) + int(per_block))
    floor = plane_slots_per_blocks(host_bytes, per_plane, per_block)
    return max(1, min(max(wanted, floor), bound)), wanted, bound


def plane_slots_per_blocks(host_bytes: int, per_plane: int, per_block: int) -> int:
    """Host plane slots by the older rule: one per `PLANE_EVERY` block slots,
    when ``host_bytes`` is split in that ratio. 0 when the room holds fewer
    than `PLANE_EVERY` such blocks."""
    slots = host_slots_for(int(host_bytes), int(per_block) + int(per_plane) / PLANE_EVERY)
    return slots // PLANE_EVERY


def host_state_plane_slots(session_tokens: int, block_size: int, gpu_blocks: int,
                           host_bytes: int, per_plane: int, per_block: int) -> tuple[int, int, int]:
    """``(slots, wanted, bound)``: host plane slots for Qwen3.5/3.6 state checkpoints.

    A session the host keeps is its prompt's blocks and one plane: the state at
    the end of the prompt, which is where the next turn resumes. A session of
    ``session_tokens`` tokens takes ``ceil(session_tokens / block_size)`` blocks.
    The tier holds at most `AUTO_POOL_MULTIPLE` GPU pools of blocks, so
    ``wanted = AUTO_POOL_MULTIPLE x gpu_blocks // blocks a session`` planes: one per
    session those blocks hold. A plane with no blocks behind it restores
    nothing, and a block chain with no plane resumes nothing.

    ``bound = host_bytes // (per_plane + blocks a session x per_block)`` is the
    number of whole sessions the host room holds. ``slots = max(1, min(wanted,
    bound))``. The block slots get the rest of ``host_bytes``.

    Both caps are UNMEASURED: the factor `AUTO_POOL_MULTIPLE` bounds the pinned
    RAM and is not a measured optimum, and the room is MemAvailable minus
    `host_reserve_bytes` (max(16 GiB, 20 % of RAM)), also unmeasured. The session
    length comes from the caller (the model names the run it measured it on).
    1x H200 (plan W5.4): 8 pools hold 18.1 M tokens, a session is 21,654 tokens, so
    ``wanted`` = 834 planes (50 GiB) beside 345 GiB of blocks."""
    sess_blocks = session_blocks(session_tokens, block_size)
    wanted = wanted_state_planes(session_tokens, block_size, gpu_blocks)
    bound = host_slots_for(int(host_bytes), int(per_plane) + sess_blocks * int(per_block))
    return max(1, min(wanted, bound)), wanted, bound


def session_blocks(session_tokens: int, block_size: int) -> int:
    """Blocks of one session of ``session_tokens`` tokens (at least 1)."""
    return -(-max(1, int(session_tokens)) // max(1, int(block_size)))


def wanted_state_planes(session_tokens: int, block_size: int, gpu_blocks: int) -> int:
    """Host plane slots the tier wants for state checkpoints, before the host room bounds
    them (`host_state_plane_slots`): one per session that `AUTO_POOL_MULTIPLE` GPU pools
    of blocks hold. At least 1."""
    return max(1, (AUTO_POOL_MULTIPLE * max(0, int(gpu_blocks)))
               // session_blocks(session_tokens, block_size))


def stage_rows(bytes_per_slot: dict[str, int], pool_bytes: int,
               override: dict[str, int] | None = None) -> dict[str, int]:
    """Staging rows (`_Space.cap`) per index space. The budget is
    min(`STAGE_MAX_BYTES`, `STAGE_POOL_SHARE` x ``pool_bytes``), split evenly
    over the spaces and their `STAGE_BUFFERS` buffers; at least one row per
    space. ``override``: rows asked for by name (the A/B environment variables),
    used as given."""
    spaces = {k: int(v) for k, v in bytes_per_slot.items() if int(v) > 0}
    if not spaces:
        return {}
    budget = min(STAGE_MAX_BYTES, int(STAGE_POOL_SHARE * max(0, int(pool_bytes))))
    per_buf = budget // (STAGE_BUFFERS * len(spaces))
    rows = {k: max(1, per_buf // v) for k, v in spaces.items()}
    for k, v in (override or {}).items():
        if k in rows and v:
            rows[k] = int(v)
    return rows


def staging_bytes(bytes_per_slot: dict[str, int], rows: dict[str, int]) -> int:
    """GPU bytes the staging buffers of ``rows`` take."""
    return sum(STAGE_BUFFERS * int(rows.get(k, 0)) * int(v) for k, v in bytes_per_slot.items())


def copy_runs(slots: np.ndarray) -> list[tuple[int, int, int]]:
    """Split a slot list into runs of consecutive slots: ``(first list position,
    first slot, length)``. One run is one memcpy per pool tensor."""
    n = int(slots.shape[0])
    if n == 0:
        return []
    cuts = np.flatnonzero(np.diff(slots) != 1) + 1
    starts = np.concatenate(([0], cuts))
    ends = np.concatenate((cuts, [n]))
    return [(int(a), int(slots[a]), int(b - a)) for a, b in zip(starts, ends)]


# --- bounds check (host arrays only, no GPU read) -------------------------------

def copy_check_on(env=None) -> bool:
    """``TND_KV_HOST_CHECK=1``: the deep check of every copy chunk
    (`KVHostTier._check_chunk`). Every chunk is always bounds-checked on the host
    before it is launched: lengths, block ids against each pool tensor, host
    slots against the slot count and the registered slots. The override adds two
    checks for a fault hunt: no id written twice in one chunk (a sort of the
    ids) and, on a growable pool, no block past the blocks that have memory."""
    env = os.environ if env is None else env
    return str(env.get("TND_KV_HOST_CHECK", "") or "").strip().lower() in ("1", "true", "on")


def check_copy_indices(space: str, what: str, blocks, slots, *, pool, host_slots: int,
                       mapped_blocks: int | None = None, pinned_slots: int | None = None,
                       cap: int | None = None, unique: bool = True) -> None:
    """Raise `IndexError` when one chunk of a copy list would read or write
    outside its tensors. Nothing is launched before it, so the error names the
    id instead of the device faulting later in an unrelated kernel.

    ``what``: "spill" or "restore". ``blocks`` / ``slots``: the chunk's GPU ids
    and host slots. ``pool``: ``(name, shape, block axis, unit)`` of each live
    pool tensor of the space. The bounds:

    - the two lists have one length, at most ``cap`` (the staging rows);
    - with ``unique``, no id twice in ``slots`` of a spill or ``blocks`` of a
      restore (two writes of one row in one kernel: the winner is not defined).
      It sorts the ids; every other bound is one min and one max;
    - every block id is in ``[0, shape[axis] // unit)`` of every pool tensor.
      Pool tensors of one space can differ in length (a DeepSeek-V4 plane ring
      has ``planes + stages + 1`` rows, its window arena ``planes x block_size
      + 1``), so each tensor is checked on its own;
    - ``mapped_blocks`` (a growable pool, `tnd.kv_growth.KvSpace.blocks`):
      every block id is below it. The pool tensor is shaped for the reserved
      capacity and only the first ``mapped_blocks`` blocks have memory, so
      torch's own index check, which reads the shape, passes an id in the
      unmapped tail;
    - every slot is in ``[0, host_slots)``;
    - ``pinned_slots`` (a mapped copy, `KVHostTier._map_space`): every slot is
      below it. The CUDA view of the host tensor spans every reserved slot and
      only the registered prefix can be read by a kernel.

    The message carries the space, the tensor name and shape, the id, and the
    computed offset: the row along the block axis (``id x unit``) and the
    element offset of the block inside one slab of that axis."""
    blocks = np.asarray(blocks).astype(np.int64, copy=False).reshape(-1)
    slots = np.asarray(slots).astype(np.int64, copy=False).reshape(-1)
    head = f"kv host tier [{space}] {what}"
    if blocks.shape != slots.shape:
        raise IndexError(f"{head}: {blocks.shape[0]} blocks but {slots.shape[0]} slots")
    n = int(blocks.shape[0])
    if n == 0:
        return
    if cap is not None and n > int(cap):
        raise IndexError(f"{head}: a chunk of {n} rows is past the {int(cap)} staging rows")
    if unique:
        written, wname = (slots, "host slot") if what == "spill" else (blocks, "block")
        uniq, counts = np.unique(written, return_counts=True)
        if uniq.shape[0] != n:
            dup = int(uniq[counts > 1][0])
            raise IndexError(f"{head}: {wname} {dup} is written {int(counts[counts > 1][0])} "
                             f"times in one chunk")
    lo, hi = int(blocks.min()), int(blocks.max())
    for name, shape, axis, unit in pool:
        unit = max(1, int(unit))
        nblk = int(shape[axis]) // unit
        bad = lo if lo < 0 else hi if hi >= nblk else None
        if bad is None:
            continue
        row = 1
        for d in shape[axis + 1:]:
            row *= int(d)
        at = int(np.flatnonzero(blocks == bad)[0])
        raise IndexError(
            f"{head}: block {bad} (list position {at}, host slot {int(slots[at])}) is outside "
            f"[0, {nblk}) of {name} with shape {tuple(shape)}, block axis {axis}, {unit} "
            f"row(s) per block: computed row {bad * unit} of {int(shape[axis])}, element "
            f"offset {bad * unit * row} in a slab of {int(shape[axis]) * row}")
    if mapped_blocks is not None and hi >= int(mapped_blocks):
        at = int(np.flatnonzero(blocks == hi)[0])
        name, shape, axis, unit = pool[0]
        raise IndexError(
            f"{head}: block {hi} (list position {at}, host slot {int(slots[at])}) has no "
            f"memory: the pool maps {int(mapped_blocks)} blocks of the "
            f"{int(shape[axis]) // max(1, int(unit))} that {name} with shape {tuple(shape)} "
            f"reserves; computed row {hi * max(1, int(unit))} on axis {axis}")
    slo, shi = int(slots.min()), int(slots.max())
    if slo < 0 or shi >= int(host_slots):
        bad = slo if slo < 0 else shi
        at = int(np.flatnonzero(slots == bad)[0])
        raise IndexError(f"{head}: host slot {bad} (list position {at}, block "
                         f"{int(blocks[at])}) is outside [0, {int(host_slots)})")
    if pinned_slots is not None and shi >= int(pinned_slots):
        at = int(np.flatnonzero(slots == shi)[0])
        raise IndexError(
            f"{head}: host slot {shi} (list position {at}, block {int(blocks[at])}) is past "
            f"the {int(pinned_slots)} registered slots of {int(host_slots)}; a mapped copy "
            f"would read host memory the device cannot reach")


# --- the pool tensors of one index space ---------------------------------------

# The index spaces the tier copies. A pool builder may also list "requests":
# tensors indexed by a request slot (`v4_pool_tensors`), which a block's content
# never includes, so nothing copies them.
COPIED_SPACES = ("blocks", "planes")


def copied_spaces(spaces: dict) -> dict:
    """``spaces`` without the index spaces the tier never copies."""
    return {k: v for k, v in spaces.items() if k in COPIED_SPACES}


@dataclass
class PoolTensor:
    """One GPU pool tensor. ``get`` returns the live tensor each step (a pool that
    is reallocated by `PagedKVCache.resize` is read again). ``axis``: the block
    axis. ``unit``: entries per block along that axis (1 for every pool here;
    the V4/V4.1 window arenas have ``block_size``)."""
    name: str
    get: Callable[[], torch.Tensor]
    axis: int
    unit: int = 1

    def copy_dtype(self) -> torch.dtype:
        """Dtype used for host/staging buffers and indexed block copies.

        1-byte floating-point dtypes (``float8_e4m3fn``, ``float8_e5m2``, ...) map
        to ``torch.uint8`` because PyTorch CPU lacks ``index_select`` /
        ``index_copy_`` kernels for float8 while raw byte copies are bit-exact on
        both CPU and CUDA. ``bool``, ``int8``, and ``uint8`` stay unchanged."""
        dt = self.get().dtype
        if dt.is_floating_point and dt.itemsize == 1:
            return torch.uint8
        return dt

    def blocks_view(self) -> torch.Tensor:
        """The pool as ``[blocks, *block_shape]``, a view (strided when the block
        axis is not the first). 1-byte float8 tensors are viewed as ``uint8``
        (zero-copy) so CPU and CUDA ``index_select`` / ``index_copy_`` both work."""
        t = self.get()
        if t.dtype.is_floating_point and t.element_size() == 1:
            t = t.view(torch.uint8)
        if self.unit != 1:
            # The V4/V4.1 window arenas end in one bin row past the last whole block;
            # it belongs to no block and is never copied.
            n = t.shape[self.axis] // self.unit
            t = t.narrow(self.axis, 0, n * self.unit)
            shape = list(t.shape)
            shape[self.axis:self.axis + 1] = [n, self.unit]
            t = t.view(shape)
        return t.movedim(self.axis, 0)

    def block_shape(self) -> tuple[int, ...]:
        return tuple(self.blocks_view().shape[1:])

    def block_bytes(self) -> int:
        t = self.get()
        n = 1
        for d in self.block_shape():
            n *= d
        return n * t.element_size()


@dataclass(frozen=True)
class WindowPlanePolicy:
    """Sizing metadata for sliding-window planes (DeepSeek-V4, DeepSeek-V4.1).

    ``gpu_planes``: live GPU plane count when distinct from the first plane
    tensor's row count (None reads ``spaces["planes"][0].blocks_view().shape[0]``).
    ``tail_blocks``: optional override for tail planes per conversation (None
    defers to the caller or ``plane_tail_blocks()``)."""
    gpu_planes: int | None = None
    tail_blocks: int | None = None


@dataclass(frozen=True)
class StateCheckpointPolicy:
    """Sizing and tag metadata for recurrent/linear state checkpoint planes.

    ``tags``: live 1-D int64 numpy array of token counts per GPU plane, copied
    into host slots on spill and restored on restore.
    ``session_tokens``: nominal session length used to size one host plane slot
    per session the host block slots hold.
    ``session_why``: human-readable provenance for ``session_tokens``."""
    tags: np.ndarray
    session_tokens: int
    session_why: str = ""


@dataclass(frozen=True)
class HostTierSpec:
    """Declarative host-RAM tier contract declared by a KV cache or model.

    Each cache or model returns one ``HostTierSpec`` from ``host_tier_spec``,
    replacing the hardcoded cache-class whitelist in ``pool_tensors_for``.

    ``family``: cache family tag (``"dense"``, ``"mla"``, ``"v4"``, ``"v41"``).
    ``spaces``: ``{"blocks": [...], "planes": [...], "requests": [...]}``. Only
      spaces in ``COPIED_SPACES`` (``"blocks"``, ``"planes"``) are copied.
    ``logical_gpu_blocks``: logical blocks owned by ``BlockManager`` (excluding
      spare / trash blocks). None falls back to ``spaces["blocks"][0]`` rows.
    ``mapped_blocks``: optional ``() -> int`` returning live mapped blocks in a
      growable ``KvSpace`` pool.
    ``plane_policy``: ``WindowPlanePolicy`` or ``StateCheckpointPolicy`` when
      ``"planes"`` is present, else ``None``.
    ``unpriced_marks``: tensor names carrying host-tier coverage metadata not
      priced in ``CacheSpec`` (e.g., DeepSeek-V4's ``_indexer_keyed`` marks).
    ``refill_tokens``: suffix tokens re-prefilled after a prefix hit to refill
      an uncopied ephemeral ring (e.g., gpt-oss window ring; 0 otherwise)."""
    family: str
    spaces: dict[str, list[PoolTensor]]
    logical_gpu_blocks: int | None = None
    mapped_blocks: Callable[[], int] | None = None
    plane_policy: WindowPlanePolicy | StateCheckpointPolicy | None = None
    unpriced_marks: frozenset[str] = field(default_factory=frozenset)
    refill_tokens: int = 0

    def __post_init__(self) -> None:
        if "blocks" not in self.spaces or not self.spaces["blocks"]:
            raise ValueError(f"HostTierSpec({self.family!r}): non-empty 'blocks' space required")
        has_planes = bool(self.spaces.get("planes"))
        if isinstance(self.plane_policy, StateCheckpointPolicy) and not has_planes:
            raise ValueError(
                f"HostTierSpec({self.family!r}): StateCheckpointPolicy requires a non-empty "
                "'planes' space"
            )
        if self.logical_gpu_blocks is not None and int(self.logical_gpu_blocks) <= 0:
            raise ValueError(
                f"HostTierSpec({self.family!r}): logical_gpu_blocks must be > 0, "
                f"got {self.logical_gpu_blocks}"
            )
        if int(self.refill_tokens) < 0:
            raise ValueError(
                f"HostTierSpec({self.family!r}): refill_tokens must be >= 0, "
                f"got {self.refill_tokens}"
            )
        if not isinstance(self.unpriced_marks, frozenset):
            object.__setattr__(self, "unpriced_marks", frozenset(self.unpriced_marks))

    def copied_spaces(self) -> dict[str, list[PoolTensor]]:
        return copied_spaces(self.spaces)

    def gpu_blocks(self) -> int:
        if self.logical_gpu_blocks is not None:
            return int(self.logical_gpu_blocks)
        return int(self.spaces["blocks"][0].blocks_view().shape[0])

    def bytes_per_block(self) -> int:
        return sum(t.block_bytes() for t in self.spaces["blocks"])

    def bytes_per_plane(self) -> int:
        return sum(t.block_bytes() for t in self.spaces.get("planes", ()))

    def tags(self) -> dict[str, np.ndarray]:
        if isinstance(self.plane_policy, StateCheckpointPolicy):
            return {"planes": self.plane_policy.tags}
        return {}


_CUDART = None


def _cudart_ctypes():
    """The libcudart this process already loaded (torch's), through ctypes, or
    None. ctypes releases the GIL around a foreign call; torch's
    ``torch.cuda.cudart().cudaHostRegister`` binding does not (measured: a
    4 GiB registration in a thread stalled the main thread's Python for
    191 ms), so a background registration through it would stall the step."""
    global _CUDART
    if _CUDART is not None:
        return _CUDART or None
    import ctypes
    lib = False
    try:
        with open("/proc/self/maps") as f:
            paths = sorted({ln.split()[-1] for ln in f if "libcudart" in ln and "/" in ln})
        for path in paths:
            try:
                cand = ctypes.CDLL(path)
                cand.cudaHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
                cand.cudaHostRegister.restype = ctypes.c_int
                cand.cudaHostUnregister.argtypes = [ctypes.c_void_p]
                cand.cudaHostUnregister.restype = ctypes.c_int
                cand.cudaSetDevice.argtypes = [ctypes.c_int]
                cand.cudaSetDevice.restype = ctypes.c_int
                cand.cudaThreadExchangeStreamCaptureMode.argtypes = [ctypes.POINTER(ctypes.c_int)]
                cand.cudaThreadExchangeStreamCaptureMode.restype = ctypes.c_int
                lib = cand
                break
            except (OSError, AttributeError):
                continue
    except OSError:
        pass
    _CUDART = lib
    return lib or None


def _cuda_register(ptr: int, nbytes: int) -> int:
    lib = _cudart_ctypes()
    if lib is not None:
        return int(lib.cudaHostRegister(ptr, nbytes, 0))
    return int(torch.cuda.cudart().cudaHostRegister(ptr, nbytes, 0))


def _cuda_unregister(ptr: int) -> int:
    lib = _cudart_ctypes()
    if lib is not None:
        return int(lib.cudaHostUnregister(ptr))
    return int(torch.cuda.cudart().cudaHostUnregister(ptr))


# cudaDevAttrCanUseHostPointerForRegisteredMem: the device reads registered host
# memory at its host address, so one CUDA view spans every registration.
_ATTR_HOST_PTR_FOR_REGISTERED = 91
_WORDS = ((8, torch.int64, "<i8"), (4, torch.int32, "<i4"), (2, torch.int16, "<i2"),
          (1, torch.uint8, "|u1"))


def _word_of(row_bytes: int):
    """``(bytes, torch dtype, typestr)`` of the widest word that divides a row."""
    for w in _WORDS:
        if row_bytes % w[0] == 0:
            return w
    return _WORDS[-1]


def host_pointer_mapping_reason(device_index: int, ptr: int) -> str:
    """"" when the device reads registered host memory at its host address
    (``ptr`` is registered), else why not. Mapped copies need it: a kernel reads
    and writes host slots through one view that spans many registrations."""
    import ctypes
    lib = _cudart_ctypes()
    if lib is None:
        return "no libcudart through ctypes"
    try:
        lib.cudaDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int,
                                               ctypes.c_int]
        lib.cudaDeviceGetAttribute.restype = ctypes.c_int
        lib.cudaHostGetDevicePointer.argtypes = [ctypes.POINTER(ctypes.c_void_p),
                                                 ctypes.c_void_p, ctypes.c_uint]
        lib.cudaHostGetDevicePointer.restype = ctypes.c_int
    except AttributeError:
        return "libcudart has no cudaHostGetDevicePointer"
    v = ctypes.c_int(0)
    if lib.cudaDeviceGetAttribute(ctypes.byref(v), _ATTR_HOST_PTR_FOR_REGISTERED,
                                  int(device_index)) != 0 or v.value != 1:
        return "the device cannot use host pointers for registered memory"
    dp = ctypes.c_void_p(0)
    if lib.cudaHostGetDevicePointer(ctypes.byref(dp), ptr, 0) != 0:
        return "cudaHostGetDevicePointer failed"
    if int(dp.value or 0) != int(ptr):
        return "the device pointer of registered memory differs from its host pointer"
    return ""


class _CudaArray:
    """A ``__cuda_array_interface__`` over a raw device address (no ownership)."""

    def __init__(self, ptr: int, shape: tuple[int, ...], typestr: str):
        self.__cuda_array_interface__ = {"data": (int(ptr), False), "shape": tuple(shape),
                                         "typestr": typestr, "strides": None, "version": 2}


def word_view(t: torch.Tensor, rows: int) -> torch.Tensor:
    """A contiguous ``[rows, ...]`` tensor seen as ``[rows, row words]``."""
    rb = (t.numel() * t.element_size()) // max(1, rows)
    w = _word_of(rb)
    return t.reshape(-1).view(torch.uint8).view(rows, rb).view(w[1])


# Reserve address space without committing swap for it. Python's mmap module
# only exports MAP_NORESERVE from 3.13 on; 0x4000 is its Linux value.
_MAP_NORESERVE = getattr(mmap, "MAP_NORESERVE", 0x4000 if os.uname().sysname == "Linux" else 0)
_LINUX = os.uname().sysname == "Linux"
# madvise advice values (Linux uapi): MADV_HUGEPAGE asks for 2 MiB pages (not applied
# since 2026-11-23, see LazyPinnedHost); MADV_POPULATE_WRITE (Linux 5.14) faults a
# range in, writable, without touching it from Python.
_MADV_HUGEPAGE = getattr(mmap, "MADV_HUGEPAGE", 14 if _LINUX else None)
_MADV_POPULATE_WRITE = 23 if _LINUX else None
# MADV_COLLAPSE (Linux 6.1): turn a faulted-in range into 2 MiB pages. The kernel
# allocates (and compacts) with the address-space lock dropped (khugepaged's
# collapse path), so the step thread's mmap does not wait behind it.
_MADV_COLLAPSE = 25 if _LINUX else None
_HUGE = 2 << 20
_LIBC = None

# The page-size chooser (`LazyPinnedHost._choose_collapse`). A chunk whose collapse made at least
# this share of its 2 MiB units counts as 2 MiB pages (its registration rate, the
# restores read from its slots); a chunk at most 1 - this share as 4 KiB pages.
HUGE_SHARE = 0.9
# After the chooser kept 4 KiB pages, the pin thread collapses one chunk again once
# this many more bytes are pinned, so a slow or refused collapse costs one probe
# interval and the decision follows the node's fragmentation, not one early sample.
COLLAPSE_PROBE_BYTES = 4 << 30
# Restore samples of each page size before the restore term counts (`KVHostTier.
# _restore_gain_per_byte`).
RESTORE_KIND_SAMPLES = 4
# Each page-size cost is the median of this many recent samples, so one outlier
# (a compaction during one collapse) moves no decision.
PAGE_COST_SAMPLES = 5


def _collapse_mode(env=None) -> str:
    """``TND_KV_HOST_COLLAPSE``: unset or ``auto``, the chooser (`LazyPinnedHost.
    _choose_collapse`); ``0``, 4 KiB pages only; ``1``, every background chunk
    collapsed (the rule before the chooser, without its stop). Overrides for A/Bs."""
    raw = (os.environ if env is None else env).get("TND_KV_HOST_COLLAPSE", "").strip().lower()
    modes = {"": "auto", "auto": "auto", "0": "off", "1": "on"}
    if raw not in modes:
        raise ValueError(f"TND_KV_HOST_COLLAPSE={raw!r}: need auto, 0 or 1")
    return modes[raw]


def _libc():
    """libc through ctypes, or None. A ctypes call releases the GIL, so a fault-in
    on the pin thread does not stall the step thread's Python."""
    global _LIBC
    if _LIBC is None:
        import ctypes
        import ctypes.util
        try:
            lib = ctypes.CDLL(ctypes.util.find_library("c") or None, use_errno=True)
            lib.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            lib.madvise.restype = ctypes.c_int
            _LIBC = lib
        except (OSError, AttributeError):
            _LIBC = False
    return _LIBC or None

def _numa_node_via_nvml(device_index: int | None) -> int | None:
    """The NUMA node of CUDA device `device_index`, or None when NVML cannot say.

    NVML reports each device's PCI bus id, so this maps the device the process
    actually opened, not an assumed index order.
    """
    try:
        import pynvml
    except Exception:
        return None
    try:
        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(int(device_index))
            # Older pynvml returns bytes, newer returns str (run
            # logged "'str' object has no attribute 'decode'").
            bus = pynvml.nvmlDeviceGetPciInfo(handle).busId
            if isinstance(bus, bytes):
                bus = bus.decode()
            dom, rest = bus.split(":", 1)
            path = f"/sys/bus/pci/devices/{dom[-4:]}:{rest}".lower() + "/numa_node"
            with open(path) as fh:
                return int(fh.read().strip())
        finally:
            pynvml.nvmlShutdown()
    except Exception as exc:
        logger.info("kv host tier: NVML NUMA lookup failed: %s", exc)
        return None


def _gpu_numa_node(device_index: int | None) -> int:
    """Resolve a CUDA-visible device index to the physical GPU's NUMA node."""
    if not sys.platform.startswith("linux"):
        logger.info("kv host tier: NUMA binding skipped on non-Linux platform")
        return -1
    if device_index is None:
        logger.info("kv host tier: NUMA binding skipped without a GPU device")
        return -1
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        gpu = device_index
    else:
        devices = [entry.strip() for entry in visible.split(",")]
        if device_index < 0 or device_index >= len(devices) or not devices[device_index].isdigit():
            logger.warning("kv host tier: NUMA binding skipped: cannot resolve GPU %s "
                           "from CUDA_VISIBLE_DEVICES=%r", device_index, visible)
            return -1
        gpu = int(devices[device_index])
    # CUDA enumerates by PCI bus id (CUDA_DEVICE_ORDER=PCI_BUS_ID is the
    # default) while nvidia-smi orders by its own index, so an ordinal is not
    # an index. Resolve through NVML when it is importable; otherwise fall
    # back to the repo's index convention and say that the identity is assumed.
    # NVML is indexed like nvidia-smi, so it takes the same index the rest of
    # this repo derives from CUDA_VISIBLE_DEVICES (apply_cpu_affinity does the
    # same). Both therefore assume that a digit in CUDA_VISIBLE_DEVICES names an
    # nvidia-smi index, which is exact when it does and off otherwise.
    by_nvml = _numa_node_via_nvml(gpu)
    if by_nvml is not None:
        return by_nvml
    logger.warning("kv host tier: NVML unavailable; assuming CUDA ordinal %d equals "
                   "nvidia-smi index %d for the NUMA lookup", device_index, gpu)
    try:
        from tnd.serve import _probe_gpu_numa_nodes
        node = _probe_gpu_numa_nodes().get(gpu, -1)
    except Exception as exc:
        logger.warning("kv host tier: NUMA binding skipped: GPU NUMA probe failed: %s", exc)
        return -1
    if node < 0:
        logger.info("kv host tier: NUMA binding skipped: GPU %d has no known NUMA node", gpu)
    return node


def _numa_free_bytes(node: int) -> int | None:
    """Conservative headroom: MemFree only, not potentially busy reclaimable pages."""
    try:
        with open(f"/sys/devices/system/node/node{node}/meminfo") as fh:
            for line in fh:
                fields = line.split()
                if len(fields) == 5 and fields[2] == "MemFree:" and fields[4] == "kB":
                    return int(fields[3]) * 1024
    except (OSError, ValueError):
        pass
    return None


def _bind_numa(mm: mmap.mmap, length: int, node: int) -> str:
    """Set a policy on a fresh mapping before fault-in; return the installed policy."""
    if not sys.platform.startswith("linux") or node < 0:
        return "unbound"
    import ctypes
    import ctypes.util

    available = _numa_free_bytes(node)
    logger.info("kv host tier: NUMA node %d headroom: required %d bytes (mapping size; "
                "rank pin-before-ready bytes unavailable), available %s bytes "
                "(MemFree only)", node, length,
                available if available is not None else "unknown")
    strict = os.environ.get("TND_KV_HOST_NUMA_STRICT") == "1"
    if strict:
        logger.warning("kv host tier: strict NUMA bind node %d, required %d bytes, "
                       "available %s bytes; a short node can kill the process during fault",
                       node, length, available if available is not None else "unknown")
    elif available is None or available < length:
        logger.warning("kv host tier: strict NUMA bind downgraded to preferred for node %d: %s",
                       node, "headroom unknown" if available is None else "headroom short")
    try:
        library = ctypes.util.find_library("numa")
        if not library:
            logger.warning("kv host tier: NUMA binding skipped: libnuma not found")
            return "unbound"
        lib = ctypes.CDLL(library, use_errno=True)
        mbind = lib.mbind
        mbind.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int,
                          ctypes.POINTER(ctypes.c_ulong), ctypes.c_ulong, ctypes.c_uint]
        mbind.restype = ctypes.c_long
        bits = ctypes.sizeof(ctypes.c_ulong) * 8
        mask = (ctypes.c_ulong * (node // bits + 1))()
        mask[node // bits] = 1 << (node % bits)
        ptr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
        if mbind(ptr, length, 2 if strict else 1, mask, node + 1, 0) != 0:
            error = ctypes.get_errno()
            logger.warning("kv host tier: NUMA policy failed for node %d: %s",
                           node, os.strerror(error))
            return "unbound"
    except Exception as exc:
        logger.warning("kv host tier: NUMA binding failed for node %d: %s", node, exc)
        return "unbound"
    logger.info("kv host tier: memory on NUMA node %d (GPU on %d)", node, node)
    if strict:
        return "bound"
    logger.info("kv host tier: NUMA policy is preferred; pages may fall back to another node")
    return "preferred"


# The first slice of a fault-in before its rate and the step period are measured
# (`KVHostTier._prefault_slice_bytes` takes over then): one 2 MiB unit, the size a
# populate call held the address-space lock for about 1 ms on 1x B200.
PREFAULT_FIRST_SLICE = 2 << 20


def _prefault(ptr: int, nbytes: int, slice_bytes: int = PREFAULT_FIRST_SLICE) -> str:
    """Fault ``[ptr, ptr + nbytes)`` in before it is registered, so the
    registration pins resident pages and does not allocate and zero them while
    it holds the CUDA driver. ``MADV_POPULATE_WRITE`` where the kernel has it,
    else a ``memset`` of the range (ctypes: the GIL is released either way).
    Returns how: "populate", "memset" or "none" (no libc).

    In slices of ``slice_bytes``: one populate call holds the process's
    address-space lock (``mmap_lock``) for its whole range, and every ``mmap``
    and ``munmap`` of every other thread waits behind it, the step thread's
    Python arenas and pinned buffers included. Measured on 1x B200 (Linux
    6.8, a standalone mmap-lock probe):
    one 64 MiB populate held it 19 ms (4 KiB pages) and up to 6.2 s with
    ``MADV_HUGEPAGE`` (synchronous compaction); in 2 MiB slices a 1 MiB
    mmap + munmap waited at most 1.6 ms."""
    if nbytes <= 0:
        return "none"
    lib = _libc()
    if lib is None:
        return "none"
    page = mmap.PAGESIZE
    start = ptr // page * page
    end = _align_up(ptr + nbytes, page)
    step = max(page, _align_up(int(slice_bytes or end - start), page))
    import ctypes
    if _MADV_POPULATE_WRITE is not None:
        a = start
        while a < end:
            n = min(step, end - a)
            if lib.madvise(a, n, _MADV_POPULATE_WRITE) != 0:
                error = ctypes.get_errno()
                if error == 12:  # ENOMEM: do not retry the failed fault by touching memory.
                    logger.warning("kv host tier: MADV_POPULATE_WRITE failed: %s",
                                   os.strerror(error))
                    return "none"
                logger.info("kv host tier: MADV_POPULATE_WRITE failed: %s; using memset",
                            os.strerror(error))
                break
            a += n
        else:
            return "populate"
        if a > start:       # a later slice failed: finish by touching the rest
            ptr, nbytes = a, end - a
    for o in range(0, nbytes, step):
        ctypes.memset(ptr + o, 0, min(step, nbytes - o))
    return "memset"


def _collapse(ptr: int, nbytes: int, stop=None) -> tuple[int, float]:
    """``(bytes made huge, seconds)``: MADV_COLLAPSE of the whole 2 MiB units in
    ``[ptr, ptr + nbytes)``, one unit per call, after `_prefault`. Measured on
    1x B200 (a standalone mmap-lock probe):
    64 MiB faulted in with 4 KiB pages then collapsed in 24 ms, all of it became
    huge pages, a concurrent 1 MiB mmap + munmap waited at most 2.6 ms, and the
    registration of the piece took 1.3 ms against 4.1 ms with 4 KiB pages (it
    holds the CUDA driver that long). A mapped restore of 1,600 x 1 MiB rows ran
    33 ms with either page size (``mapbench.py``). Stops at a unit the kernel
    refuses, at a unit that took as long as the whole range would at the first
    unit's rate (compaction under fragmented memory, the case where one fault-in
    took 33 s on the node), or before the next unit once ``stop()`` is true (a
    step waits for pinning); the rest stays 4 KiB. The caller's page-size chooser
    reads the result as a measurement and decides the next chunk; nothing here
    turns the collapse off for good."""
    lib = _libc()
    if lib is None or _MADV_COLLAPSE is None or nbytes <= 0:
        return 0, 0.0
    a = _align_up(ptr, _HUGE)
    end = (ptr + nbytes) // _HUGE * _HUGE
    t0 = time.perf_counter()
    done = 0
    budget = None
    while a < end:
        if stop is not None and stop():
            break
        t1 = time.perf_counter()
        if lib.madvise(a, _HUGE, _MADV_COLLAPSE) != 0:
            break
        d = time.perf_counter() - t1
        done += _HUGE
        a += _HUGE
        if budget is None:
            budget = max(d, 1e-4) * (end - ptr) / _HUGE  # first unit's rate over the range
        if d > budget:
            break
    return done, time.perf_counter() - t0


def _align_up(n: int, a: int) -> int:
    return (n + a - 1) // a * a


def _setup_pin_thread(name: str, device_index, register, unregister, log: bool = True) -> None:
    """Make the calling thread ready to register host memory: the tier's device,
    and, with the real CUDA register, the relaxed stream-capture mode and one
    page registered and dropped (the thread's first CUDA calls, ~70 ms, off any
    step). Used by the lazy policy's pin thread and by the threads that pin
    before ready."""
    if device_index is not None:
        # The calling thread's current device is per thread; register under
        # the tier's device, as the step thread would.
        torch.cuda.set_device(device_index)
    if register not in (_cuda_register,):
        return
    # torch captures graphs in the global capture mode, which forbids "unsafe"
    # calls such as cudaHostRegister in every other thread and fails the
    # capture. This thread opts out (relaxed = 2), so a registration while
    # another thread captures leaves the capture alone.
    lib = _cudart_ctypes()
    if lib is not None:
        import ctypes
        mode = ctypes.c_int(2)
        lib.cudaThreadExchangeStreamCaptureMode(ctypes.byref(mode))
        if log:
            logger.info("kv host tier [%s]: pin thread registers through ctypes libcudart "
                        "(the GIL is released during each registration)", name)
    elif log:
        logger.warning("kv host tier [%s]: no libcudart through ctypes; the pin thread "
                       "registers through torch's binding, which holds the GIL during each "
                       "registration", name)
    page = mmap.mmap(-1, mmap.PAGESIZE, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    pt = torch.frombuffer(page, dtype=torch.uint8)
    if register(pt.data_ptr(), mmap.PAGESIZE) == 0:
        unregister(pt.data_ptr())
    del pt


class LazyPinnedHost:
    """The host tensors of one index space, ``[slots, *shape]`` each, pinned on
    first use (module docstring, "Host memory").

    State, per space: ``pinned`` slots (every tensor's bytes of slots
    ``[0, pinned)`` are registered), ``target`` (what the background thread
    registers up to), ``busy`` (a registration is running, outside the lock).
    `ensure(hwm)` is the step's only call: it returns at once when ``hwm <=
    pinned`` and raises ``target`` to ``hwm`` plus the read-ahead
    (max(`PIN_FIRST_CHUNK`, hwm / 2) worth of slots); otherwise it waits for the
    running registration, or registers the missing range itself, and counts the
    wait. The background thread registers toward ``target`` in pieces of at
    most `PIN_MAX_CHUNK`. The first spill waits for one `PIN_FIRST_CHUNK`.

    ``register`` / ``unregister``: ``(ptr, nbytes) -> error code`` and ``(ptr)
    -> error code`` (cudaHostRegister / cudaHostUnregister by default; tests
    pass fakes). ``register=None`` pins nothing (the pageable arm of the copy
    microbenchmark). A failed registration is logged once; the slots stay
    usable as pageable memory (a copy to them is slower and synchronous to the
    host, still correct).

    One copy must stay inside one registration: cudaMemcpyAsync on a range
    that spans two cudaHostRegister calls fails with "invalid argument". So
    every registration of a large buffer starts and ends on a slot boundary
    that is also page-aligned (a multiple of ``align`` slots, the largest
    PAGE / gcd(row bytes, PAGE) of the large buffers: a power of two), small
    buffers are registered whole, and `split` cuts a run of slots where a
    registration starts."""

    def __init__(self, shapes: list[tuple[tuple[int, ...], torch.dtype]], slots: int,
                 register=_cuda_register, unregister=_cuda_unregister,
                 background: bool = True, name: str = "", device_index: int | None = None,
                 prefault=None, collapse=None):
        self.name = name
        self.device_index = device_index
        self.slots = int(slots)
        self._register = register
        self._unregister = unregister
        self.tensors: list[torch.Tensor] = []
        self._bufs = []   # [mmap, flat uint8 tensor, row bytes, registered end, length, NUMA policy]
        page = mmap.PAGESIZE
        flags = mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | _MAP_NORESERVE
        numa_node = _gpu_numa_node(device_index)
        for shape, dtype in shapes:
            elem = torch.empty((), dtype=dtype).element_size()
            row = elem
            for d in shape:
                row *= int(d)
            n = self.slots * row
            length = max(page, _align_up(n, page))
            mm = mmap.mmap(-1, length, flags=flags)
            policy = _bind_numa(mm, length, numa_node)
            # No MADV_HUGEPAGE (it was here until 2026-11-23): with the kernel's THP
            # defrag on "madvise", every fault-in of an advised range compacts memory
            # synchronously while it holds the address-space lock. On 1x B200 one
            # 64 MiB fault-in then took 6.2 s and the step thread's mmap waited as
            # long; served cells stalled 2-35 s (`_prefault`).
            flat = torch.frombuffer(mm, dtype=torch.uint8)
            self.tensors.append(flat[:n].view(dtype).view(self.slots, *[int(d) for d in shape]))
            self._bufs.append([mm, flat, row, 0, length, policy])
        self.row_bytes = sum(b[2] for b in self._bufs)
        import math
        self.align = max([page // math.gcd(b[2], page) for b in self._bufs
                          if b[4] > PIN_WHOLE_BYTES] or [1])
        self.bounds: list[int] = []   # slot where each registration after the first starts
        # The "arm" pin policy (`KVHostTier`): ``pin_all`` makes the first use
        # raise the target to every slot; ``chunk_bytes()`` gives the most bytes
        # one registration may take (None: PIN_MAX_CHUNK).
        self.pin_all = False
        self.chunk_bytes = None
        self.pinned = 0
        self.target = 0
        self.busy = False
        self.broken = False
        self._regs: list[int] = []
        self._cv = threading.Condition()
        self._closed = False
        self.counters = {"sync_waits": 0, "sync_wait_s": 0.0, "chunks": 0,
                         "registered_bytes": 0, "register_s": 0.0, "fault_s": 0.0,
                         "register_max_s": 0.0, "collapsed_bytes": 0, "collapse_tried_bytes": 0,
                         "collapse_s": 0.0, "chunks_ahead": 0, "chunks_collapsed": 0,
                         "collapse_aborted": 0}
        # Faults pages in before each registration (`_prefault`); tests pass a fake.
        # ``slice_bytes()``: the most bytes one fault-in call may take
        # (`KVHostTier._prefault_slice_bytes`); None: PREFAULT_FIRST_SLICE.
        self.slice_bytes = None
        # MADV_COLLAPSE after the fault-in (`_collapse`, called as
        # ``collapse(ptr, nbytes, stop)``); tests pass a fake or None.
        self._collapse = (collapse if collapse is not None else _collapse) if register is not None else None
        # The page-size chooser (`_choose_collapse`). ``need``: the most slots a
        # step asked for (`request`, `ensure`); ``_waiters``: steps waiting in
        # `ensure`. ``page_cost``: recent samples (median read, `_cost`) of the
        # seconds per byte of a registration of 4 KiB / 2 MiB pages, of a collapse
        # per byte tried, and the share of a collapse's units made 2 MiB. ``huge_runs``: slot ranges
        # [lo, hi) registered as 2 MiB pages, in pinning order. ``restore_gain()``:
        # restore seconds saved per byte made 2 MiB (`KVHostTier`), or None.
        self.collapse_mode = _collapse_mode()
        self.need = 0
        self._waiters = 0
        self.page_cost = {k: collections.deque(maxlen=PAGE_COST_SAMPLES)
                          for k in ("reg_4k", "reg_2m", "collapse_s", "collapse_share")}
        self.page_why = ""
        self.huge_runs: list[list[int]] = []
        self._huge_np = None
        self.restore_gain = None
        self._next_probe = 0
        if register is None:
            self._prefault = None
        elif prefault is not None:
            self._prefault = prefault
        else:
            self._prefault = lambda p, n: _prefault(
                p, n, self.slice_bytes() if self.slice_bytes is not None else PREFAULT_FIRST_SLICE)
        self.prefault_how = ""
        self._thread = None
        self._ready = threading.Event()
        if background and register is not None and self.slots > 0:
            self._thread = threading.Thread(target=self._run, name=f"tnd-kv-pin-{name}",
                                            daemon=True)
            self._thread.start()
            # The thread's first CUDA calls (device, one page registered) take
            # ~70 ms and stalled the main thread for up to 326 ms when they came
            # with a real registration; do them now, at start, not on a step.
            self._ready.wait(timeout=10)

    # -- facts --
    def reserved_bytes(self) -> int:
        return self.slots * self.row_bytes

    def pinned_bytes(self) -> int:
        return int(self.counters["registered_bytes"])

    def _slots_of(self, nbytes: int) -> int:
        return _align_up(max(1, int(nbytes) // max(1, self.row_bytes)), self.align)

    def _ahead(self, hwm: int) -> int:
        """Slots registered past ``hwm`` ahead of need."""
        if self.pin_all and hwm > 0:
            return self.slots
        return max(self._slots_of(PIN_FIRST_CHUNK), _align_up(hwm // 2, self.align))

    def _piece_slots(self) -> int:
        """Slots one background registration takes."""
        n = PIN_MAX_CHUNK
        if self.chunk_bytes is not None:
            n = max(1, min(PIN_MAX_CHUNK, int(self.chunk_bytes())))
        return self._slots_of(n)

    def request(self, hwm: int) -> bool:
        """Ask for slots ``[0, hwm)`` without waiting: raise the background
        thread's target and return whether they are registered now. True as
        well when nothing is pinned here (no registration, or one failed: the
        slots are pageable). With no background thread it registers now."""
        hwm = min(int(hwm), self.slots)
        if self._register is None or self.broken or hwm <= 0:
            return True
        if self._thread is None:
            self.ensure(hwm)
            return True
        with self._cv:
            self.need = max(self.need, hwm)
            want = min(self.slots, hwm + self._ahead(hwm))
            if want > self.target:
                self.target = want
                self._cv.notify_all()
            return self.pinned >= hwm

    def split(self, runs: list[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
        """``runs`` (list position, first slot, length) cut where a registration
        starts, so no copy spans two registrations."""
        if not self.bounds:
            return runs
        import bisect
        out = []
        for i0, s0, ln in runs:
            end = s0 + ln
            k = bisect.bisect_right(self.bounds, s0)
            while k < len(self.bounds) and self.bounds[k] < end:
                cut = self.bounds[k]
                out.append((i0, s0, cut - s0))
                i0 += cut - s0
                s0 = cut
                k += 1
            out.append((i0, s0, end - s0))
        return out

    # -- the step's call --
    def ensure(self, hwm: int) -> float:
        """Slots ``[0, hwm)`` registered before return. Returns the seconds this
        call waited (0.0 on the normal path)."""
        hwm = min(int(hwm), self.slots)
        if self._register is None or self.broken:
            return 0.0
        with self._cv:
            self.need = max(self.need, hwm)
            if hwm <= self.pinned:
                want = min(self.slots, hwm + self._ahead(hwm))
                if want > self.target:
                    self.target = want
                    self._cv.notify_all()
                return 0.0
            t0 = time.perf_counter()
            self.target = max(self.target, min(self.slots, hwm + self._ahead(hwm)))
            # A running collapse stops before its next 2 MiB unit (`_step_waits`).
            self._waiters += 1
            try:
                while self.pinned < hwm and not self.broken:
                    if self.busy:
                        self._cv.wait()
                        continue
                    self._register_step_locked(hwm)
            finally:
                self._waiters -= 1
            waited = time.perf_counter() - t0
            self.counters["sync_waits"] += 1
            self.counters["sync_wait_s"] += waited
            self._cv.notify_all()
        return waited

    # -- page size --
    def _sample(self, key: str, x: float) -> None:
        self.page_cost[key].append(float(x))

    def _cost(self, key: str):
        """The median of ``key``'s recent samples, or None before the first."""
        v = sorted(self.page_cost[key])
        if not v:
            return None
        m = len(v) // 2
        return v[m] if len(v) % 2 else 0.5 * (v[m - 1] + v[m])

    def _step_waits(self) -> bool:
        return self._waiters > 0

    def page_gain_cost(self) -> tuple[float, float]:
        """``(gain, cost)`` of 2 MiB pages in seconds per byte, from this space's
        own measurements. Gain: the registration time saved (the 4 KiB rate
        minus the 2 MiB rate; a registration holds the CUDA driver, so the step
        thread's CUDA calls can wait behind it) plus the restore time saved
        (``restore_gain()``, measured by `KVHostTier` from restores of 2 MiB and
        of 4 KiB slots). Cost: the collapse's seconds per byte it made 2 MiB
        pages. That is the pin thread's added time; it also bounds the time the
        collapse holds the address-space lock and the CPU it takes from a
        quota. Unmeasured terms count 0 (gain) or infinite (cost)."""
        r4 = self._cost("reg_4k") or 0.0
        r2 = self._cost("reg_2m")
        gain = max(0.0, r4 - (r4 if r2 is None else r2))
        if self.restore_gain is not None:
            try:
                gain += max(0.0, float(self.restore_gain()))
            except Exception:   # noqa: BLE001 - a broken probe must not stop pinning
                self.restore_gain = None
        col, share = self._cost("collapse_s"), self._cost("collapse_share") or 0.0
        cost = col / share if col is not None and share > 1e-3 else float("inf")
        return gain, cost

    def _choose_collapse(self) -> bool:
        """Whether the background thread makes its next chunk 2 MiB pages (the
        reason goes to ``page_why``). Called with the lock held, before the chunk.

        1. Behind the step's demand (a step waits in `ensure`, or the step asked
           for slots past ``pinned``): 4 KiB. A collapse there makes the step
           wait for it; on 1x B200 it added 40-90 ms of pinning waits per
           copy burst (plan §4.3).
        2. Ahead of demand: 2 MiB pages when their measured gain is at least
           their measured cost (`page_gain_cost`). The first chunk ahead
           probes the collapse; a 4 KiB chunk measures the other side.
        3. After a 4 KiB decision, one probe chunk per COLLAPSE_PROBE_BYTES
           pinned. A slow or refused unit costs one interval, never the run.

        ``TND_KV_HOST_COLLAPSE`` 0 or 1 overrides the chooser (`_collapse_mode`)."""
        if self._collapse is None or self.collapse_mode == "off":
            self.page_why = "4 KiB (TND_KV_HOST_COLLAPSE=0)" if self._collapse is not None else "4 KiB"
            return False
        if self.collapse_mode == "on":
            self.page_why = "2 MiB (TND_KV_HOST_COLLAPSE=1)"
            return True
        if self._waiters or self.pinned < self.need:
            self.page_why = "4 KiB: behind the step's demand"
            return False
        self.counters["chunks_ahead"] += 1
        pc = self.page_cost
        reg = self.counters["registered_bytes"]
        if not pc["collapse_s"]:
            why = "2 MiB: first probe"
        elif not pc["reg_4k"]:
            self.page_why = "4 KiB: measuring its registration"
            return False
        else:
            gain, cost = self.page_gain_cost()
            vs = f"gain {gain * GIB:.3f} {'>=' if gain >= cost else '<'} cost {cost * GIB:.3f} s/GiB"
            if gain >= cost:
                why = "2 MiB: " + vs
            elif reg >= self._next_probe:
                why = "2 MiB: probe again (" + vs + ")"
            else:
                self.page_why = "4 KiB: " + vs
                return False
        self._next_probe = reg + COLLAPSE_PROBE_BYTES
        self.page_why = why
        return True

    def _mark_huge(self, lo: int, hi: int) -> None:
        if self.huge_runs and self.huge_runs[-1][1] == lo:
            self.huge_runs[-1][1] = hi
        else:
            self.huge_runs.append([lo, hi])
        self._huge_np = None

    def huge_share(self, slots) -> float:
        """The share of ``slots`` registered as 2 MiB pages (`huge_runs`)."""
        s = np.asarray(slots, dtype=np.int64).reshape(-1)
        with self._cv:
            if not self.huge_runs or s.size == 0:
                return 0.0
            if self._huge_np is None:
                a = np.asarray(self.huge_runs, dtype=np.int64)
                self._huge_np = (a[:, 0].copy(), a[:, 1].copy())
            lo, hi = self._huge_np
        i = np.searchsorted(lo, s, side="right") - 1
        inside = (i >= 0) & (s < hi[np.maximum(i, 0)])
        return float(inside.mean())

    def page_size_line(self) -> str:
        """The page-size part of the at-exit line (`tnd.serve`)."""
        c = self.counters
        gain, cost = self.page_gain_cost()

        def rate(k):
            v = self._cost(k)
            return "n/a" if v is None else f"{v * GIB:.3f}"

        return (f"2 MiB pages {c['collapsed_bytes'] / GIB:.2f} of {c['collapse_tried_bytes'] / GIB:.2f} "
                f"GiB tried, collapse {c['collapse_s']:.2f} s; chooser {self.collapse_mode}: "
                f"{c['chunks_collapsed']} of {c['chunks_ahead']} chunks ahead of demand collapsed, "
                f"{c['collapse_aborted']} stopped for a waiting step; s/GiB registration 4 KiB "
                f"{rate('reg_4k')}, 2 MiB {rate('reg_2m')}, collapse {rate('collapse_s')} per GiB tried "
                f"(made {self._cost('collapse_share') or 0.0:.2f}); gain {gain * GIB:.3f} against cost "
                f"{cost * GIB:.3f} s/GiB; last: {self.page_why or 'none'}")

    # -- registration --
    def _fault_piece(self, b, ptr: int, n: int) -> bool:
        try:
            how = self._prefault(ptr, n)
        except Exception as exc:
            logger.warning("kv host tier [%s]: prefault failed: %s; NUMA policy stays %s",
                           self.name, exc, b[5])
            return False
        self.prefault_how = how
        if how == "none" or how is False:
            logger.warning("kv host tier [%s]: prefault failed (%s); NUMA policy stays %s",
                           self.name, how, b[5])
            return False
        logger.info("kv host tier [%s]: prefault succeeded (%s); NUMA policy stays %s",
                    self.name, how, b[5])
        return True

    def _register_step_locked(self, at_least: int = 0, collapse: bool = False) -> None:
        """Register one chunk (at least up to ``at_least`` slots). Called with
        the lock held; releases it around the registration calls. ``collapse``:
        the background thread's call, which may make the chunk 2 MiB pages
        (`_choose_collapse`)."""
        piece = self._piece_slots()      # the slots this chunk is meant to take
        step_goal = min(self.target, self.pinned + piece)
        goal = min(self.slots, _align_up(max(at_least, step_goal), self.align))
        if goal <= self.pinned:
            return
        huge = bool(collapse) and self._choose_collapse()
        why = self.page_why if collapse else "4 KiB: a step's own registration"
        self.busy = True
        start = self.pinned
        pieces = []
        for b in self._bufs:
            if b[4] <= PIN_WHOLE_BYTES or goal >= self.slots:
                end = b[4]
            else:
                end = goal * b[2]          # page-aligned: goal is a multiple of align
            if end > b[3]:
                pieces.append((b, b[1].data_ptr() + b[3], end - b[3], end))
        self._cv.release()
        err, done = 0, []
        fault_s = reg_s = col_s = 0.0
        tried = made = 0
        stopped = False
        try:
            # Fault every piece in first, outside the lock and outside the CUDA
            # driver; only then register. A registration of resident pages
            # holds the driver for the pinning alone.
            if self._prefault is not None:
                t0 = time.perf_counter()
                for b, ptr, n, _end in pieces:
                    if not self._fault_piece(b, ptr, n):
                        err = -1
                        break
                fault_s = time.perf_counter() - t0
                # 2 MiB pages, off the address-space lock (`_collapse`), on the
                # background thread only, and only while no step waits: a step
                # that waits (`ensure`) stops it before the next 2 MiB unit.
                if huge and err == 0:
                    for _b, ptr, n, _end in pieces:
                        whole = (n // _HUGE) * _HUGE
                        if self._step_waits():
                            stopped = True
                            break
                        m, cs = self._collapse(ptr, n, self._step_waits)
                        tried += whole
                        made += m
                        col_s += cs
                        if m < whole and self._step_waits():
                            stopped = True
                            break
            for b, ptr, n, end in pieces:
                if err:
                    break
                t1 = time.perf_counter()
                err = int(self._register(ptr, n))
                d = time.perf_counter() - t1
                reg_s += d
                if d > self.counters["register_max_s"]:
                    self.counters["register_max_s"] = d
                if err != 0:
                    break
                done.append((b, ptr, n, end))
        finally:
            self._cv.acquire()
        dt = fault_s + col_s + reg_s
        nbytes = 0
        for b, ptr, n, end in done:
            b[3] = end
            self._regs.append(ptr)
            self.counters["registered_bytes"] += n
            nbytes += n
        self.counters["register_s"] += reg_s
        self.counters["fault_s"] += fault_s
        self.counters["chunks"] += 1
        # The chooser's measurements, from the background thread's chunks only: a
        # step's own registration covers the few slots it lacks, and a call's
        # fixed cost over few bytes reads as a high rate per byte (1x B200: a
        # median of 0.254 s/GiB over the last 4 KiB chunks against 0.076 s/GiB
        # over the run). A collapse a waiting step stopped measures nothing (a
        # part of the chunk is 2 MiB, a part 4 KiB).
        kind = "4k" if collapse and not huge else None
        if huge:
            c = self.counters
            c["collapse_tried_bytes"] += tried
            c["collapsed_bytes"] += made
            c["collapse_s"] += col_s
            if stopped:
                c["collapse_aborted"] += 1
            elif tried:
                c["chunks_collapsed"] += 1
                self._sample("collapse_s", col_s / tried)
                self._sample("collapse_share", made / tried)
                kind = ("2m" if made >= HUGE_SHARE * tried
                        else "4k" if made <= (1.0 - HUGE_SHARE) * tried else None)
        # A registration rate counts only from a chunk of at least half the piece
        # this chunk was meant to take (``piece``, from `_piece_slots` before the
        # chunk): the last chunk before the target is a remainder, and its
        # per-call cost over few bytes read 0.246 s/GiB in a served run whose
        # 4 KiB average was 0.072 s/GiB (plan §4.4). The piece, not the largest
        # chunk so far: under the "arm" policy the first chunk is PIN_MAX_CHUNK
        # (nothing measured yet) and every later piece follows the step period
        # (~12.8 MiB), so a running maximum dropped every later sample (plan §3.1).
        if err == 0 and nbytes and kind is not None and 2 * (goal - start) >= piece:
            self._sample("reg_" + kind, reg_s / nbytes)
        # Slots on 2 MiB pages are marked whether or not the chunk gave a rate:
        # the restore term of the gain (`huge_share`) reads them.
        if err == 0 and nbytes and kind == "2m":
            self._mark_huge(start, goal)
        self.busy = False
        if err != 0:
            self.broken = True
            if err != -1:
                logger.warning("kv host tier [%s]: cudaHostRegister failed (error %d) at %.2f GiB "
                               "pinned; slots past it stay pageable (slower, host-synchronous copies)",
                               self.name, err, self.pinned_bytes() / GIB)
        else:
            prev = self.pinned
            if start > 0:
                self.bounds.append(start)
            self.pinned = goal
            if prev == 0 or self.pinned_bytes() >= 2 * max(1, self._logged_bytes):
                self._logged_bytes = self.pinned_bytes()
                c = self.counters
                logger.info("kv host tier [%s]: %.2f GiB pinned (slots %d of %d; this chunk "
                            "%.1f ms: fault-in %.1f ms (%s), collapse %.1f ms, register %.1f ms; "
                            "so far fault-in %.1f s, register %.1f s, longest registration "
                            "%.1f ms; 2 MiB pages %.2f of %.2f GiB tried, collapse %.1f s; "
                            "page size: %s)",
                            self.name, self.pinned_bytes() / GIB, self.pinned, self.slots,
                            dt * 1e3, fault_s * 1e3, self.prefault_how or "off", col_s * 1e3,
                            reg_s * 1e3, c["fault_s"], c["register_s"],
                            1e3 * c["register_max_s"], c["collapsed_bytes"] / GIB,
                            c["collapse_tried_bytes"] / GIB, c["collapse_s"],
                            why)
        self._cv.notify_all()

    _logged_bytes = 0

    # -- pinning before ready (the "start" policy; `KVHostTier._pin_before_ready`) --
    def start_pieces(self, piece_bytes: int) -> tuple[list, list[int]]:
        """``(pieces, cuts)``: the registrations that pin every slot, as
        ``[(buffer, ptr, nbytes, end)]``, and the slots where a registration of a
        large buffer starts (`split` cuts copies there). A buffer of at most
        PIN_WHOLE_BYTES is one piece; a larger one is cut every ``piece_slots``
        slots, a multiple of ``align``, so every cut is a slot boundary on a page.
        Nothing is registered here."""
        piece_slots = max(self.align, self._slots_of(piece_bytes))
        cuts = list(range(piece_slots, self.slots, piece_slots))
        pieces, large = [], False
        for b in self._bufs:
            base = b[1].data_ptr()
            if b[4] <= PIN_WHOLE_BYTES:
                pieces.append((b, base, b[4], b[4]))
                continue
            large = True
            edges = [0] + [c * b[2] for c in cuts] + [b[4]]
            for lo, hi in zip(edges, edges[1:]):
                if hi > lo:
                    pieces.append((b, base + lo, hi - lo, hi))
        return pieces, (cuts if large else [])

    def finish_start(self, results: list, cuts: list[int]) -> bool:
        """Record `start_pieces`' registrations, ``[(piece, err, fault_s,
        register_s)]``. All made: every slot is pinned and no background thread
        runs. One failed: each registration made is undone and the space is
        ``broken`` (its slots stay pageable: slower, host-synchronous copies),
        logged once. Returns whether every slot is pinned."""
        with self._cv:
            if any(err != 0 for _p, err, _f, _r in results):
                bad = next(err for _p, err, _f, _r in results if err != 0)
                for (b, ptr, n, end), err, _f, _r in results:
                    if err == 0 and self._unregister is not None:
                        self._unregister(ptr)
                self.broken = True
                logger.warning("kv host tier [%s]: cudaHostRegister failed (error %d) while "
                               "pinning before ready; every registration of this space was "
                               "undone and its slots stay pageable (slower, host-synchronous "
                               "copies)", self.name, bad)
                self._cv.notify_all()
                return False
            c = self.counters
            for (b, ptr, n, end), _err, f, r in results:
                b[3] = max(b[3], end)
                self._regs.append(ptr)
                c["registered_bytes"] += n
                c["register_s"] += r
                c["fault_s"] += f
                c["chunks"] += 1
                c["register_max_s"] = max(c["register_max_s"], r)
            self.bounds = list(cuts)
            self.pinned = self.target = self.need = self.slots
            self._cv.notify_all()
        return True

    def _run(self) -> None:
        try:
            _setup_pin_thread(self.name, self.device_index, self._register, self._unregister)
        finally:
            self._ready.set()
        with self._cv:
            while not self._closed:
                if self.busy or self.broken or self.target <= self.pinned:
                    self._cv.wait()
                    continue
                self._register_step_locked(collapse=True)

    def close(self) -> None:
        """Stop the thread and unregister everything registered."""
        with self._cv:
            self._closed = True
            self._cv.notify_all()
            while self.busy:
                self._cv.wait()
        if self._thread is not None:
            self._thread.join(timeout=30)
        if self._unregister is not None:
            for ptr in self._regs:
                self._unregister(ptr)
        self._regs = []
        self.tensors = []
        self._bufs = []


def _pinned_ring_bytes(nbytes: int, gpu) -> torch.Tensor:
    """``nbytes`` of page-locked host memory for an index ring, from the pinned allocator
    (whole pages, nothing else on them). On a fake GPU (CPU tests) the bytes are pageable."""
    return torch.empty(int(nbytes), dtype=torch.uint8, pin_memory=gpu is torch.cuda)


def _pinned_empty(shape, dtype, pin: bool = True):
    """``(tensor, backing)``: a host tensor registered with cudaHostRegister (see
    the module docstring). ``pin=False`` leaves it pageable (the microbenchmark's
    comparison arm only)."""
    elem = torch.empty((), dtype=dtype).element_size()
    n = 1
    for d in shape:
        n *= int(d)
    raw = torch.empty(max(1, n * elem), dtype=torch.uint8)
    if not pin:
        return raw[: n * elem].view(dtype).view(tuple(int(d) for d in shape)), None
    err = torch.cuda.cudart().cudaHostRegister(raw.data_ptr(), raw.numel(), 0)
    if int(err) != 0:
        raise RuntimeError(f"cudaHostRegister of {raw.numel()} bytes failed: {err}")
    return raw[: n * elem].view(dtype).view(tuple(int(d) for d in shape)), raw


@dataclass
class _Space:
    """One index space: its pool tensors, host tensors, staging and hazard ticks."""
    name: str
    keys: tuple[str, str, str, str]
    tensors: list[PoolTensor]
    host_slots: int
    cap: int
    host: list[torch.Tensor] = field(default_factory=list)
    lazy: "LazyPinnedHost | None" = None
    out_stage: list[list[torch.Tensor]] = field(default_factory=list)   # [2][tensor]
    in_stage: list[torch.Tensor] = field(default_factory=list)          # [tensor]
    out_free: list = field(default_factory=list)      # event per out ring buffer
    in_free: object = None                            # event: last index_copy_ done
    spill_ev: list = field(default_factory=list)      # ring of spill chunk events
    restore_ev: list = field(default_factory=list)    # ring of restore chunk events
    last_spill: np.ndarray | None = None              # host slot -> spill tick, -1 none
    last_restore: np.ndarray | None = None            # host slot -> restore tick
    spill_tick: int = 0
    restore_tick: int = 0
    out_ring: int = 0
    idx_gpu: torch.Tensor | None = None               # [cap] int64
    # Mapped copies (`KVHostTier._map_space`): per pool tensor, the host tensor
    # as a CUDA tensor of words ``[slots, row words]``, and the staging buffers
    # seen as the same words. None: copies run as memcpy runs.
    host_dev: list | None = None
    out_stage_w: list = field(default_factory=list)   # [2][tensor] word views
    in_stage_w: list = field(default_factory=list)    # [tensor] word views
    slot_gpu: list = field(default_factory=list)      # [2] int64 [cap], spill ring
    rslot_gpu: torch.Tensor | None = None             # int64 [cap], restore
    map_tried: bool = False
    restored: int = 0                                 # blocks restored into this space
    # Detached async restore-ahead state: gather_ev recorded on fwd after spill
    # gather for reused-GPU-block WAR; in_stage_lock serializes rare mixed
    # sync+async reuse of the pre-allocated in_stage buffer (0 extra GPU VRAM).
    gather_ev: object = None
    in_stage_lock: threading.Lock = field(default_factory=threading.Lock)
    async_idx_gpu: torch.Tensor | None = None
    async_rslot_gpu: torch.Tensor | None = None
    # State checkpoint planes (Qwen3.5/3.6): ``live_tag`` is the model's tag per pool
    # block id (`StateCheckpointPlanes.tokens`, the live array), ``tag`` its copy per host
    # slot (-1: none). A spill writes ``tag[slot] = live_tag[block]``; a restore writes
    # ``live_tag[block] = tag[slot]``. Both run on the host when the copy is queued.
    # None: this space carries no tag.
    live_tag: np.ndarray | None = None
    tag: np.ndarray | None = None

    def bytes_per_slot(self) -> int:
        return sum(t.block_bytes() for t in self.tensors)

    #: `bytes_per_slot` as counted when the space was allocated (the window log).
    slot_bytes: int = 0


class KVHostTier:
    """Pinned host copies of evicted KV blocks, and the per-step copies.

    ``spaces``: ``{"blocks": [PoolTensor, ...], "planes": [...]}``; the planes
    space is optional. ``host_slots``: host slots per space.
    ``max_copy_per_step``: staging rows, one int for every space or a dict per
    space (`stage_rows`). Any list is copied in chunks of that many rows inside
    the same step, so the core's per-step bounds need not match it.
    ``lazy_pin``: host memory pinned on first use (`LazyPinnedHost`); False
    pins every slot here (the microbenchmark's reference arm).
    ``cost_sink``: called with the measured restore time per block (us) when it
    moves (`restore_cost_us`); `tnd.serve` passes the engine's
    ``set_host_restore_cost``.
    ``tags``: ``{space name: live int64 array}``, one entry per pool block id of that
    space (`TndQwen3XMoeForCausalLM.host_tier_tags`). The tier copies the entry of each
    plane it spills into the plane's host slot and back at the restore (`_Space.tag`).
    """

    def __init__(self, spaces: dict[str, list[PoolTensor]], host_slots: dict[str, int],
                 max_copy_per_step, device=None, pin_host: bool = True,
                 lazy_pin: bool = True, register=None, cost_sink=None, gpu=None,
                 check: bool | None = None, mapped_blocks=None, pin_policy: str = "start",
                 tags: dict[str, np.ndarray] | None = None):
        # Every stream, event and driver call of this class goes through
        # ``self._gpu``: `torch.cuda` in serving. A CPU test passes a stand-in
        # (tests/test_model_runner_kv_host_tier_copy.py), so the real copy path runs on
        # CPU tensors in the host's issue order.
        self._gpu = gpu if gpu is not None else torch.cuda
        # The deep check (`_check_chunk`), off by default: an A/B override,
        # ``TND_KV_HOST_CHECK=1``. The cheap bounds run on every chunk either way.
        self.check = copy_check_on() if check is None else bool(check)
        # ``() -> blocks`` that have memory in a growable pool (`KvSpace.blocks`).
        self.mapped_blocks = mapped_blocks
        if pin_policy not in PIN_POLICIES:
            raise ValueError(f"pin_policy must be one of {PIN_POLICIES}, got {pin_policy!r}")
        self.pin_policy = pin_policy
        if pin_policy == "start":
            lazy_pin = False
        self.pump_share = _share_override("TND_KV_HOST_PUMP_SHARE", PUMP_STEP_SHARE)
        self.pin_share = _share_override("TND_KV_HOST_PIN_SHARE", PIN_STEP_SHARE)
        # The step period: the shortest recent gap between two `run_step` calls.
        self._step_t = 0.0
        self._periods: collections.deque = collections.deque(maxlen=STEP_PERIOD_WINDOW)
        self.step_period_s = 0.0
        # Rotated-out conversations waiting for their copy (`spill_conversation`):
        # [blocks, slots, next row], rows sorted by slot.
        self._conv: collections.deque = collections.deque()
        self._conv_slot_q: np.ndarray | None = None      # host slot -> its copy is queued
        self._conv_block_of: np.ndarray | None = None    # host slot -> the block queued for it
        self._conv_slot_of = np.full(0, -1, dtype=np.int64)   # block -> the slot queued for it
        # [2] int64 [cap], spill-stream block ids of a conversation chunk. Made in
        # `_alloc_space` with the other device index buffers, never on a step.
        self._conv_idx_gpu: list | None = None
        self._conv_ev = None                             # last conversation chunk, spill stream
        self._busy_ev = None                             # the forward `after_launch` follows
        caps = max_copy_per_step if isinstance(max_copy_per_step, dict) else None
        if caps is None and int(max_copy_per_step) <= 0:
            raise ValueError(f"max_copy_per_step must be > 0, got {max_copy_per_step}")
        self.device = torch.device(device if device is not None else "cuda")
        self.pin_host = bool(pin_host)
        self.lazy_pin = bool(lazy_pin)
        self._register = register
        self.cost_sink = cost_sink
        keys = {"blocks": BLOCK_KEYS, "planes": PLANE_KEYS}
        self.spaces: list[_Space] = []
        for name, tensors in copied_spaces(spaces).items():
            n = int(host_slots.get(name, 0))
            if n <= 0 or not tensors:
                continue
            cap = int(caps.get(name, 0)) if caps is not None else int(max_copy_per_step)
            if cap <= 0:
                raise ValueError(f"kv host tier [{name}]: staging rows must be > 0, got {cap}")
            sp = _Space(name=name, keys=keys[name], tensors=list(tensors), host_slots=n, cap=cap)
            live = (tags or {}).get(name)
            if live is not None:
                pool_n = int(tensors[0].blocks_view().shape[0])
                if (not isinstance(live, np.ndarray) or live.ndim != 1
                        or live.shape[0] != pool_n or live.dtype != np.int64):
                    raise ValueError(
                        f"kv host tier [{name}]: the tag must be an int64 numpy array with one "
                        f"entry per pool block ({pool_n}); got "
                        f"{getattr(live, 'shape', None)} {getattr(live, 'dtype', type(live))}")
                sp.live_tag = live
                sp.tag = np.full(n, -1, dtype=np.int64)
            self.spaces.append(sp)
        # The blocks space's rows; kept for callers that read one number.
        self.cap = self.spaces[0].cap if self.spaces else int(
            max(caps.values()) if caps else max_copy_per_step)
        self.idx_cap = max([sp.cap for sp in self.spaces] or [self.cap])
        self.spill_stream = self._gpu.Stream(device=self.device)
        self.restore_stream = self._gpu.Stream(device=self.device)
        self._idx_pin = []     # ring of (pinned int64 [cap] numpy view, tensor, event or None)
        # Tests only: GPU cycles each copy stream sleeps before its copies, so a
        # missing event wait shows up as wrong bytes instead of a lucky race.
        self.delay_cycles = {"spill": 0, "restore": 0}
        self.counters = {"spilled": 0, "restored": 0, "spill_chunks": 0,
                         "restore_chunks": 0, "idx_waits": 0, "idx_grows": 0, "steps": 0,
                         "pin_waits": 0, "pin_wait_s": 0.0, "host_s": 0.0,
                         "mapped_chunks": 0, "run_copies": 0, "checked_chunks": 0,
                         # Rotation: conversations and blocks queued, blocks copied
                         # by `pump` (off the step path) and by a forced copy (on
                         # it), rows dropped before their copy, chunks, `pump` calls
                         # and their host time, pumps that stopped for pinning.
                         "conversations": 0, "conv_queued": 0, "conv_copied": 0,
                         "conv_forced": 0, "conv_dropped": 0, "conv_chunks": 0,
                         "pumps": 0, "pump_s": 0.0, "pump_pin_defers": 0,
                         # Bytes behind the block counts, and the host time of
                         # forced copies (part of host_s): the window log.
                         "spill_bytes": 0, "restore_bytes": 0, "conv_bytes": 0,
                         "forced_bytes": 0, "forced_s": 0.0,
                         # Detached async restore-ahead telemetry.
                         "restore_ahead_jobs": 0, "restore_ahead_blocks": 0,
                         "restore_ahead_planes": 0, "restore_ahead_avg_ms": 0.0,
                         "restore_ahead_in_flight": 0, "steps_waited_on_restore": 0}
        # Detached async restore-ahead worker state.
        self._restore_lock = threading.Lock()
        self._restore_queue: queue.Queue = queue.Queue()
        self._restore_in_flight: dict[int, list] = {}
        self._restore_thread: threading.Thread | None = None
        self._restore_stream = None
        self._restore_closed = False
        self._restore_ahead_done_count = 0
        self._restore_ahead_total_ms = 0.0
        self._restore_worker_error: BaseException | None = None
        self._async_idx_pin: list = []
        self._async_idx_raw: torch.Tensor | None = None
        self._async_idx_next = 0
        # The window log (`log_window`): the counters at the last line, and the
        # longest single step and pump since.
        self._win = None
        self._win_t = time.perf_counter()
        self._win_step_max = 0.0
        self._win_pump_max = 0.0
        self._win_events = 0
        # Mapped copies (`_map_space`): False turns them off (the memcpy-run arm
        # of the copy tests and microbenchmark).
        self.mapped = True
        self._logged_restore = False
        # Restore cost: (start, end, blocks) of sampled restore chunks not read yet.
        self._cost_pending: list = []
        self.restore_cost_us = 0.0      # EWMA, microseconds per block (H2D copy)
        self.restore_cost_samples = 0
        # The same samples split by the page size of the slots read: [EWMA us/block,
        # samples] of chunks with at least HUGE_SHARE of their slots on 2 MiB pages
        # ("2m") or at most 1 - HUGE_SHARE ("4k"). The page-size chooser's restore
        # term (`_restore_gain_per_byte`).
        self.restore_kind_us = {"4k": [0.0, 0], "2m": [0.0, 0]}
        # Spill GPU time: (start, end, blocks) of sampled spill chunks not read yet.
        self._spill_cost_pending: list = []
        self.spill_gpu_us = 0.0         # EWMA, microseconds per block (D2H copy)
        self.spill_gpu_samples = 0
        self._cost_pushed = 0.0
        # Spill cost: host time per
        # spilled block on the step path, every space's spill calls of a step
        # over the step's spilled blocks; EWMA like the restore cost, pushed to
        # ``spill_cost_sink`` (the engine's set_host_spill_cost) when it moves.
        self.spill_cost_sink = None
        self.spill_cost_us = 0.0
        self.spill_cost_samples = 0
        self._spill_cost_pushed = 0.0
        self._diag_q: collections.deque = collections.deque()
        for s in self.spaces:
            self._alloc_space(s)
        if self.spaces:
            # Every device buffer `_alloc_space` made is written by a side stream later (the
            # spill, restore and async restore streams) and read by the forward stream. Each
            # came from the caching allocator's pool of the current stream, which hands out a
            # block freed by an earlier op of that stream even while a kernel still queued on
            # the stream reads it. Stream order protects a write from that stream only. A write
            # from another stream has no such order, so it could overwrite the earlier
            # tensor's data under the queued reader. Draining the current stream once, here,
            # leaves no reader behind; each buffer lives as long as the tier, so nothing
            # recycles one afterwards. A lazy allocation on the first pump did not drain
            # (the first pump's block ids
            # landed in a queued step's index list, `index_copy_(): index out of bounds`).
            self._gpu.current_stream(self.device).synchronize()
        # Every slot, before the server reports ready: no registration overlaps a
        # served step (the "start" policy, and the lazy_pin=False reference arm).
        self.start_pin: dict | None = None
        if self.pin_host and not self.lazy_pin and self.spaces:
            self.start_pin = self._pin_before_ready()
        # The index ring comes from the pinned allocator (`cudaHostAlloc`: whole pages of its
        # own), not from `cudaHostRegister` on a heap buffer. A registered heap buffer of
        # ~26 KB is 64-byte aligned, and CUDA pins the whole first and last page it touches.
        # Any other heap object on those pages then reads as pinned: a `non_blocking` copy of
        # a temporary there (`torch.from_numpy(ids).to(dev, non_blocking=True)` in the
        # runner) runs after the temporary is freed and can carry garbage indices to the GPU.
        raw = _pinned_ring_bytes(_IDX_RING * self.idx_cap * 8, self._gpu)
        self._idx_raw = raw
        allidx = raw.view(torch.int64).view(_IDX_RING, self.idx_cap)
        for i in range(_IDX_RING):
            self._idx_pin.append([allidx[i].numpy(), allidx[i], None])
        self._idx_next = 0

    # -- allocation --
    def _alloc_space(self, s: _Space) -> None:
        dev = self.device
        shapes = [(t.block_shape(), t.copy_dtype()) for t in s.tensors]
        reg = None
        if self.pin_host:
            reg = self._register if self._register is not None else _cuda_register
        unreg = _cuda_unregister if self._gpu is torch.cuda else (lambda ptr: 0)
        s.lazy = LazyPinnedHost(shapes, s.host_slots, register=reg, unregister=unreg,
                                background=self.lazy_pin, name=s.name,
                                device_index=None if self._gpu is not torch.cuda
                                else dev.index if dev.index is not None
                                else torch.cuda.current_device())
        s.host = list(s.lazy.tensors)
        s.slot_bytes = s.bytes_per_slot()
        s.lazy.slice_bytes = lambda lazy=s.lazy: self._prefault_slice_bytes(lazy)
        if s.name == "blocks":    # the space whose restores are sampled
            s.lazy.restore_gain = lambda sp=s: self._restore_gain_per_byte(sp)
        if self.pin_host and not self.lazy_pin:
            pass                          # every space at once, below (`_pin_before_ready`)
        elif self.pin_host and self.pin_policy == "arm":
            # The first chunk now, off any step; every slot from the first copy
            # list on, in pieces bounded by the step period (`_pin_piece_bytes`).
            s.lazy.chunk_bytes = lambda lazy=s.lazy: self._pin_piece_bytes(lazy)
            s.lazy.request(1)
            s.lazy.pin_all = True
        for shape, dtype in shapes:
            s.in_stage.append(torch.empty((s.cap, *shape), dtype=dtype, device=dev))
        for _ in range(2):
            s.out_stage.append([torch.empty((s.cap, *shape), dtype=dtype, device=dev)
                                for shape, dtype in shapes])
            s.out_free.append(self._gpu.Event())
        s.in_free = self._gpu.Event()
        s.spill_ev = [self._gpu.Event() for _ in range(_EV_RING)]
        s.restore_ev = [self._gpu.Event() for _ in range(_EV_RING)]
        s.last_spill = np.full(s.host_slots, -1, dtype=np.int64)
        s.last_restore = np.full(s.host_slots, -1, dtype=np.int64)
        s.idx_gpu = torch.empty(s.cap, dtype=torch.int64, device=dev)
        s.slot_gpu = [torch.empty(s.cap, dtype=torch.int64, device=dev) for _ in range(2)]
        s.rslot_gpu = torch.empty(s.cap, dtype=torch.int64, device=dev)
        s.async_idx_gpu = torch.empty(s.cap, dtype=torch.int64, device=dev)
        s.async_rslot_gpu = torch.empty(s.cap, dtype=torch.int64, device=dev)
        if s.name == "blocks":
            # The conversation copies (`_conv_chunk`) upload their block ids here on the spill
            # stream. Two buffers, one per staging ring entry, as `slot_gpu`.
            self._conv_idx_gpu = [torch.empty(s.cap, dtype=torch.int64, device=dev)
                                  for _ in range(2)]
        s.out_stage_w = [[word_view(st, s.cap) for st in ring] for ring in s.out_stage]
        s.in_stage_w = [word_view(st, s.cap) for st in s.in_stage]
        logger.info("kv host tier [%s]: %d host slots x %.3f MiB = %.2f GiB reserved, %.2f GiB "
                    "pinned now%s; staging %d rows x %d buffers (%.1f MiB GPU)", s.name,
                    s.host_slots, s.bytes_per_slot() / 2**20,
                    s.host_slots * s.bytes_per_slot() / GIB, s.lazy.pinned_bytes() / GIB,
                    (" (pinned on first use)" if self.lazy_pin else " (pinned before ready, below)")
                    if self.pin_host else "",
                    s.cap, STAGE_BUFFERS, STAGE_BUFFERS * s.cap * s.bytes_per_slot() / 2**20)
        logger.info("kv host tier [%s]: pins in multiples of %d slots (%.1f MiB)", s.name,
                    s.lazy.align, s.lazy.align * s.bytes_per_slot() / 2**20)

    def _pin_before_ready(self) -> dict:
        """Register every slot of every space now, before the server reports ready.
        Each large host buffer is cut
        into `PIN_START_PIECE` registrations (`LazyPinnedHost.start_pieces`); every
        piece is faulted in and registered on a pool of `pin_start_threads`
        threads, all spaces at once. Logs one line: bytes, wall seconds, fault-in
        and register seconds summed over the threads, calls, the longest call and
        the rate. Returns those numbers."""
        from concurrent.futures import ThreadPoolExecutor
        jobs = []
        for s in self.spaces:
            pieces, cuts = s.lazy.start_pieces(PIN_START_PIECE)
            jobs.append((s, pieces, cuts))
        tasks = [(s, p) for s, pieces, _c in jobs for p in pieces]
        threads = max(1, min(pin_start_threads(), len(tasks)))
        first = self.spaces[0].lazy

        def setup():
            _setup_pin_thread("start", first.device_index, first._register, first._unregister,
                              log=False)

        def work(task):
            s, (b, ptr, n, _end) = task
            lz = s.lazy
            t0 = time.perf_counter()
            fault_ok = lz._prefault is None or lz._fault_piece(b, ptr, n)
            t1 = time.perf_counter()
            err = (-1 if not fault_ok else
                   int(lz._register(ptr, n)) if lz._register is not None else 0)
            return err, t1 - t0, time.perf_counter() - t1

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=threads, initializer=setup,
                                thread_name_prefix="tnd-kv-pin-start") as ex:
            out = list(ex.map(work, tasks))
        wall = time.perf_counter() - t0
        k = 0
        per_space = {}
        for s, pieces, cuts in jobs:
            res = [(p, *out[k + i]) for i, p in enumerate(pieces)]
            k += len(pieces)
            ok = s.lazy.finish_start(res, cuts)
            per_space[s.name] = s.lazy.pinned_bytes() if ok else 0
        nbytes = sum(n for (_s, (_b, _p, n, _e)) in tasks)
        stats = {"bytes": nbytes, "pinned_bytes": sum(per_space.values()), "wall_s": wall,
                 "fault_s": sum(o[1] for o in out), "register_s": sum(o[2] for o in out),
                 "longest_s": max((o[2] for o in out), default=0.0), "calls": len(tasks),
                 "threads": threads, "piece_bytes": PIN_START_PIECE,
                 "failed": sum(1 for o in out if o[0] != 0)}
        logger.info("kv host tier: pinned %.2f GiB before ready in %.1f s (%s): %d calls of up "
                    "to %d MiB on %d threads; fault-in %.1f s and register %.1f s summed over "
                    "the threads, longest call %.1f ms; %.2f GiB/s%s",
                    stats["pinned_bytes"] / GIB, wall,
                    ", ".join(f"{n} {b / GIB:.2f} GiB" for n, b in per_space.items()),
                    stats["calls"], PIN_START_PIECE >> 20, threads, stats["fault_s"],
                    stats["register_s"], 1e3 * stats["longest_s"],
                    stats["pinned_bytes"] / GIB / wall if wall > 0 else 0.0,
                    f"; {stats['failed']} call(s) failed" if stats["failed"] else "")
        return stats

    def stop_restore_worker(self) -> None:
        """Stop and join the background restore worker thread and synchronize
        its stream, leaving spaces and counters intact for exit telemetry."""
        t = None
        with self._restore_lock:
            self._restore_closed = True
            t = self._restore_thread
            self._restore_thread = None
        if t is not None:
            self._restore_queue.put(None)
            t.join(timeout=30)
        if self._restore_stream is not None:
            self._restore_stream.synchronize()
            self._restore_stream = None

    def close(self) -> None:
        """Unregister and drop the pinned memory. Waits for the copy streams
        and joins the background restore worker thread."""
        self.stop_restore_worker()
        if not self.spaces and not self._idx_pin and self._async_idx_raw is None:
            return
        self.spill_stream.synchronize()
        self.restore_stream.synchronize()
        if self._async_idx_raw is not None:
            self._async_idx_raw = None
            self._async_idx_pin = []
        if self.spaces:
            self.log_window()           # the last, partial window
            logger.info("kv host tier: closing with %.2f GiB pinned of %.2f GiB reserved; "
                        "%d steps waited %.1f ms in total for pinning",
                        self.pinned_bytes() / GIB, self.reserved_bytes() / GIB,
                        self.counters["pin_waits"], 1e3 * self.counters["pin_wait_s"])
        for s in self.spaces:
            s.host_dev = None          # views of memory about to be unregistered
            s.async_idx_gpu = None
            s.async_rslot_gpu = None
            s.gather_ev = None
            if s.lazy is not None:
                s.lazy.close()
            s.host.clear()
        if self._idx_pin:
            self._idx_raw = None
            self._idx_pin = []
        self.spaces = []

    # -- facts --
    def space(self, name: str) -> _Space | None:
        for s in self.spaces:
            if s.name == name:
                return s
        return None

    def host_slots(self, name: str = "blocks") -> int:
        s = self.space(name)
        return s.host_slots if s is not None else 0

    def bytes_per_slot(self, name: str = "blocks") -> int:
        s = self.space(name)
        return s.bytes_per_slot() if s is not None else 0

    def pinned_bytes(self) -> int:
        """Host bytes registered now (grows with use under lazy pinning)."""
        return sum(s.lazy.pinned_bytes() for s in self.spaces if s.lazy is not None)

    def reserved_bytes(self) -> int:
        """Host bytes the slots can grow into."""
        return sum(s.host_slots * s.bytes_per_slot() for s in self.spaces)

    def cap_of(self, name: str) -> int:
        s = self.space(name)
        return s.cap if s is not None else 0

    def staging_bytes(self) -> int:
        """GPU bytes of every staging buffer."""
        return sum(STAGE_BUFFERS * s.cap * s.bytes_per_slot() for s in self.spaces)

    # -- the step --
    def run_step(self, batch: dict) -> bool:
        """Run this step's copies from the batch dict. Returns whether any ran.
        Spills of every space run before any restore."""
        t_host = time.perf_counter()
        if self._step_t:
            self._periods.append(t_host - self._step_t)
            self.step_period_s = min(self._periods)
        self._step_t = t_host
        forced = self._rotation_lists(batch)
        lists = []
        any_work = False
        for s in self.spaces:
            k = s.keys
            sb, ss, rs, rb = (batch.get(k[0]), batch.get(k[1]),
                              batch.get(k[2]), batch.get(k[3]))
            has_s = sb is not None and len(sb) > 0
            has_r = rs is not None and len(rs) > 0
            lists.append((s, sb if has_s else None, ss if has_s else None,
                          rs if has_r else None, rb if has_r else None))
            any_work = any_work or has_s or has_r
        if not any_work:
            if forced:
                self._step_done(time.perf_counter() - t_host, False)
            return forced
        self.counters["steps"] += 1
        if self._conv_slot_q is not None:
            for s, _, ss, rs, _ in lists:
                if s.name != "blocks":
                    continue
                if ss is not None:
                    # The host reused these slots for other content: a copy
                    # still queued for one of them has no reader any more.
                    self._conv_slot_q[np.asarray(ss)] = False
                if rs is not None:
                    self._conv_force(s, np.asarray(rs).astype(np.int64, copy=False))
        # Lazy pinning: every slot named this step must be registered. The C++
        # pool names low slots first, so the highest one is the high-water mark.
        mapped = {}
        for s, sb, ss, rs, _ in lists:
            if s.lazy is None:
                continue
            hwm = 0
            if ss is not None:
                hwm = int(np.max(ss)) + 1
            if rs is not None:
                hwm = max(hwm, int(np.max(rs)) + 1)
            if hwm:
                w = s.lazy.ensure(hwm)
                if w:
                    self.counters["pin_waits"] += 1
                    self.counters["pin_wait_s"] += w
            # A mapped copy may name only registered slots: a kernel that reads
            # an unregistered host address faults. After a failed registration
            # the slots past it are pageable, and that step copies by memcpy.
            with self._restore_lock:
                if not s.map_tried and s.lazy.pinned > 0:
                    self._map_space(s)
                mapped[s.name] = s.host_dev is not None and hwm <= s.lazy.pinned
        self._read_restore_cost()
        self._read_spill_cost()
        dg = self._diag_begin(lists, mapped) if DIAG else None
        t_spill = time.perf_counter()
        n_spill = 0
        for s, sb, ss, _, _ in lists:
            if sb is not None:
                self.spill(sb, ss, space=s.name, mapped=mapped.get(s.name, False))
                if s.name == "blocks":
                    n_spill += len(sb)
        t_rest = time.perf_counter()
        if n_spill:
            self._note_spill_cost(1e6 * (t_rest - t_spill) / n_spill)
        for s, _, _, rs, rb in lists:
            if rs is not None:
                self.restore(rs, rb, space=s.name, mapped=mapped.get(s.name, False))
        if dg is not None:
            self._diag_end(dg, t_spill, t_rest)
        c = self.counters
        first_restore = c["restored"] > 0 and not self._logged_restore
        self._step_done(time.perf_counter() - t_host, c["steps"] == 1 or first_restore)
        if first_restore:
            self._logged_restore = True
        if c["steps"] == 1 or first_restore or c["steps"] % LOG_EVERY_COPY_STEPS == 0:
            # Host-side counts of the copies enqueued so far; no GPU read.
            logger.info("kv host tier: %d steps with copies; %d blocks spilled, %d restored; "
                        "%.2f GiB pinned; restore %.1f us/block (from 4 KiB slots %s, from "
                        "2 MiB slots %s), spill %.1f us/block (GPU); "
                        "%d steps waited for pinning; "
                        "step host time %.3f ms/step (%d mapped chunks, %d memcpy runs, "
                        "%d index-ring grows)",
                        c["steps"], c["spilled"], c["restored"], self.pinned_bytes() / GIB,
                        self.restore_cost_us, self._kind_text("4k"), self._kind_text("2m"),
                        self.spill_gpu_us, c["pin_waits"],
                        1e3 * c["host_s"] / c["steps"],
                        c["mapped_chunks"], c["run_copies"], c["idx_grows"])
        return True

    # -- the window log --
    def _step_done(self, dt: float, now: bool) -> None:
        """Account one step's host time on the step path; close the window
        every `LOG_EVERY_COPY_STEPS` steps and pumps, or ``now``."""
        self.counters["host_s"] += dt
        if dt > self._win_step_max:
            self._win_step_max = dt
        self._win_events += 1
        if now or self._win_events >= LOG_EVERY_COPY_STEPS:
            self.log_window()

    def window_counters(self) -> dict:
        """The counters a window line is the difference of: `counters`, and the
        pin threads' bytes and times summed over the spaces. Host values only."""
        with self._restore_lock:
            c = dict(self.counters)
        lz = [s.lazy.counters for s in self.spaces if s.lazy is not None]
        c["pin_bytes"] = sum(x["registered_bytes"] for x in lz)
        c["pin_fault_s"] = sum(x["fault_s"] for x in lz)
        c["pin_register_s"] = sum(x["register_s"] for x in lz)
        return c

    def log_window(self) -> str:
        """Log and return the line of the window since the last call
        (`window_line`), then start the next window. "" when nothing happened
        in it. No GPU read."""
        now = time.perf_counter()
        cur = self.window_counters()
        old = self._win or {k: 0 for k in WINDOW_KEYS}
        d = {k: cur[k] - old[k] for k in WINDOW_KEYS}
        line = ""
        if any(d[k] for k in ("steps", "conv_forced", "conv_queued", "pumps", "pin_bytes")):
            line = window_line(
                d, seconds=now - self._win_t, step_max_s=self._win_step_max,
                pump_max_s=self._win_pump_max, backlog=self.conversation_backlog(),
                step_period_s=self.step_period_s, restore_us=self.restore_cost_us,
                register_max_s=max([s.lazy.counters["register_max_s"] for s in self.spaces
                                    if s.lazy is not None] or [0.0]))
            logger.info("%s", line)
        self._win, self._win_t = cur, now
        self._win_step_max = self._win_pump_max = 0.0
        self._win_events = 0
        return line

    def spill(self, blocks, slots, space: str = "blocks", mapped: bool = False) -> None:
        """Copy GPU ``blocks[i]`` to host slot ``slots[i]``. The gather runs on the
        current stream now; the D2H copies run on the spill stream. ``mapped``:
        one scatter kernel per pool tensor writes the host slots (`_map_space`;
        every slot must be registered), else one memcpy per run of slots."""
        s = self._space_or_raise(space)
        blocks = np.asarray(blocks)
        slots = np.asarray(slots).astype(np.int64, copy=False)
        if blocks.shape != slots.shape:
            raise ValueError(f"spill: {blocks.shape[0]} blocks but {slots.shape[0]} slots")
        mapped = bool(mapped) and s.host_dev is not None
        for a in range(0, int(blocks.shape[0]), s.cap):
            # Sample the first chunk of the blocks space for the spill's GPU time.
            timed = a == 0 and s.name == "blocks" and len(self._spill_cost_pending) < 8
            self._spill_chunk(s, blocks[a:a + s.cap], slots[a:a + s.cap], mapped, timed=timed)

    def restore(self, slots, blocks, space: str = "blocks", mapped: bool = False) -> None:
        """Copy host slot ``slots[i]`` into GPU ``blocks[i]``. The H2D copies run on
        the restore stream; the scatter into the pool runs on the current stream,
        so anything enqueued after this call reads the restored bytes. ``mapped``:
        one gather kernel per pool tensor reads the host slots, else one memcpy
        per run of slots."""
        s = self._space_or_raise(space)
        blocks = np.asarray(blocks)
        slots = np.asarray(slots).astype(np.int64, copy=False)
        if blocks.shape != slots.shape:
            raise ValueError(f"restore: {slots.shape[0]} slots but {blocks.shape[0]} blocks")
        mapped = bool(mapped) and s.host_dev is not None
        for a in range(0, int(blocks.shape[0]), s.cap):
            # Sample the first chunk of the blocks space for the restore cost.
            with self._restore_lock:
                timed = a == 0 and s.name == "blocks" and len(self._cost_pending) < 8
            self._restore_chunk(s, slots[a:a + s.cap], blocks[a:a + s.cap], timed=timed,
                                mapped=mapped)

    # -- rotated-out conversations --
    def spill_conversation(self, blocks, slots) -> int:
        """Queue the copy of one rotated-out conversation: GPU ``blocks[i]`` to
        host slot ``slots[i]`` (the block chain and the slots
        `BlockManager::host_spill_conversation` listed for it). Returns the
        rows queued. Launches nothing: `pump` copies the queue later, on the
        spill stream. The blocks must stay cached on the GPU until then; a
        block that gets a new owner first must be named in a batch's
        ``rotate_flush`` (the C++ core does that), which `run_step` handles.

        The rows are sorted by host slot, so a run of slots the host pool
        handed out together is one memcpy per pool tensor per staging chunk,
        whatever order the pool returned them in."""
        s = self._space_or_raise("blocks")
        blocks = np.array(blocks, dtype=np.int64).reshape(-1)
        slots = np.array(slots, dtype=np.int64).reshape(-1)
        if blocks.shape != slots.shape:
            raise ValueError(f"spill_conversation: {blocks.shape[0]} blocks but "
                             f"{slots.shape[0]} slots")
        n = int(blocks.shape[0])
        if n == 0:
            return 0
        self._check_slots(s, slots)
        # The lists are copied later, by `pump`, in chunks. A bad id raises here, in the step
        # that carries the list, and not in a kernel of whichever step the pump runs behind.
        live = int(self.mapped_blocks()) if self.mapped_blocks is not None else None
        check_copy_indices(
            s.name, "spill", blocks, slots,
            pool=[(t.name, tuple(t.get().shape), t.axis, t.unit) for t in s.tensors],
            host_slots=s.host_slots, mapped_blocks=live, unique=False)
        order = np.argsort(slots, kind="stable")
        blocks, slots = blocks[order], slots[order]
        if self._conv_slot_q is None:
            self._conv_slot_q = np.zeros(s.host_slots, dtype=bool)
            self._conv_block_of = np.full(s.host_slots, -1, dtype=np.int64)
        hi = int(blocks.max())
        if hi >= self._conv_slot_of.shape[0]:
            grown = np.full(max(hi + 1, 2 * self._conv_slot_of.shape[0]), -1, dtype=np.int64)
            grown[:self._conv_slot_of.shape[0]] = self._conv_slot_of
            self._conv_slot_of = grown
        self._conv_slot_q[slots] = True
        self._conv_block_of[slots] = blocks
        self._conv_slot_of[blocks] = slots
        self._conv.append([blocks, slots, 0])
        self.counters["conversations"] += 1
        self.counters["conv_queued"] += n
        if s.lazy is not None:
            s.lazy.request(int(slots[-1]) + 1)     # pinned by the background thread
        return n

    def conversation_backlog(self) -> int:
        """Rows of queued conversations `pump` has not reached yet."""
        return sum(int(b.shape[0]) - pos for b, _, pos in self._conv)

    def after_launch(self) -> int:
        """The runner's call once a step's forward is dispatched: copy queued
        conversations while the GPU runs that forward (`pump`). Returns the
        blocks copied. Nothing but a length check when no conversation waits."""
        if not self._conv:
            return 0
        if self._busy_ev is None:
            self._busy_ev = self._gpu.Event()
        self._busy_ev.record(self._gpu.current_stream(self.device))
        return self.pump(busy=self._busy_ev)

    def pump(self, budget_s: float | None = None, busy=None) -> int:
        """Issue queued conversation copies on the spill stream, one staging
        chunk at a time, oldest conversation first. Stops when the queue is
        empty, when ``budget_s`` of host time is spent (None: `pump_share` of
        the measured step period), when ``busy`` (an event recorded after the
        step's forward) has completed, or when the next chunk's host slots are
        not registered yet (the background thread is asked for them and the
        chunk waits for the next call). At least one chunk is tried per call,
        so the queue always drains. Returns the blocks copied."""
        if not self._conv:
            return 0
        t0 = time.perf_counter()
        if budget_s is None:
            budget_s = self.pump_share * self.step_period_s
        s = self._space_or_raise("blocks")
        done = 0
        while self._conv:
            ent = self._conv[0]
            blocks, slots, pos = ent
            if pos >= blocks.shape[0]:
                self._conv.popleft()
                continue
            end = min(int(blocks.shape[0]), pos + s.cap)
            b, sl = blocks[pos:end], slots[pos:end]
            keep = self._conv_slot_q[sl] & (self._conv_block_of[sl] == b)
            b, sl = b[keep], sl[keep]
            if b.shape[0]:
                if s.lazy is not None and not s.lazy.request(int(sl[-1]) + 1):
                    self.counters["pump_pin_defers"] += 1
                    break
                self._conv_chunk(s, b, sl)
                self._conv_slot_q[sl] = False
                self.counters["conv_copied"] += int(b.shape[0])
                done += int(b.shape[0])
            self.counters["conv_dropped"] += (end - pos) - int(b.shape[0])
            ent[2] = end
            if time.perf_counter() - t0 >= budget_s:
                break
            if busy is not None and busy.query():
                break
        dt = time.perf_counter() - t0
        self.counters["pumps"] += 1
        self.counters["pump_s"] += dt
        self.counters["conv_bytes"] += done * s.slot_bytes
        if dt > self._win_pump_max:
            self._win_pump_max = dt
        self._win_events += 1
        if self._win_events >= LOG_EVERY_COPY_STEPS or not self._conv:
            self.log_window()       # also when a rotation has drained
        return done

    def _pin_piece_bytes(self, lazy: "LazyPinnedHost") -> int:
        """The "arm" pin policy: bytes one registration may take so that it
        holds the CUDA driver for at most `pin_share` of the step period, from
        the registration rate measured so far. PIN_MAX_CHUNK before either is
        measured, and never more."""
        c = lazy.counters
        if c["register_s"] <= 0 or self.step_period_s <= 0:
            return PIN_MAX_CHUNK
        rate = c["registered_bytes"] / c["register_s"]
        return int(min(PIN_MAX_CHUNK, max(1.0, rate * self.pin_share * self.step_period_s)))

    def _restore_gain_per_byte(self, s: _Space) -> float:
        """Restore seconds that 2 MiB pages save per byte of ``s`` they cover:
        (restore us/block from 4 KiB slots - from 2 MiB slots) x the restores per
        slot so far (``s.restored`` / the slots a step asked for) / the slot's
        bytes. 0 until each kind has RESTORE_KIND_SAMPLES samples, and when 2 MiB
        slots restore no faster."""
        k4, k2 = self.restore_kind_us["4k"], self.restore_kind_us["2m"]
        if (k4[1] < RESTORE_KIND_SAMPLES or k2[1] < RESTORE_KIND_SAMPLES or s.lazy is None
                or s.slot_bytes <= 0):
            return 0.0
        d = 1e-6 * (k4[0] - k2[0])
        if d <= 0:
            return 0.0
        return d * (s.restored / max(1, s.lazy.need)) / s.slot_bytes

    def _prefault_slice_bytes(self, lazy: "LazyPinnedHost") -> int:
        """Bytes one fault-in call may take: it holds the address-space lock,
        so the step thread's next mmap can wait that long. The `pin_share` of
        the step period at the fault-in rate measured so far (the rule of
        `_pin_piece_bytes`), at least PREFAULT_FIRST_SLICE, at most
        PIN_MAX_CHUNK; PREFAULT_FIRST_SLICE before either is measured."""
        c = lazy.counters
        if c["fault_s"] <= 0 or c["registered_bytes"] <= 0 or self.step_period_s <= 0:
            return PREFAULT_FIRST_SLICE
        rate = c["registered_bytes"] / c["fault_s"]
        return int(min(PIN_MAX_CHUNK, max(PREFAULT_FIRST_SLICE,
                                          rate * self.pin_share * self.step_period_s)))

    def _rotation_lists(self, batch: dict) -> bool:
        """Take a batch's rotation lists: queue each conversation, and finish
        the copy of every block ``rotate_flush`` names before this step writes
        it. Returns whether anything was launched."""
        rb = batch.get(ROTATE_KEYS[0])
        if rb is not None and len(rb) > 0:
            rs = np.asarray(batch.get(ROTATE_KEYS[1]))
            rb = np.asarray(rb)
            lens = batch.get(ROTATE_KEYS[2])
            lens = [int(rb.shape[0])] if lens is None or len(lens) == 0 else [int(x) for x in lens]
            if sum(lens) != int(rb.shape[0]) or rs.shape != rb.shape:
                raise ValueError(f"rotation lists disagree: {rb.shape[0]} blocks, "
                                 f"{rs.shape[0]} slots, lengths sum to {sum(lens)}")
            a = 0
            for ln in lens:
                self.spill_conversation(rb[a:a + ln], rs[a:a + ln])
                a += ln
        fl = batch.get(ROTATE_KEYS[3])
        if fl is None or len(fl) == 0 or self._conv_slot_q is None:
            return False
        fl = np.asarray(fl).astype(np.int64, copy=False)
        fl = fl[(fl >= 0) & (fl < self._conv_slot_of.shape[0])]
        slots = self._conv_slot_of[fl]
        ok = slots >= 0
        s = self._space_or_raise("blocks")
        n = self._conv_force(s, slots[ok], blocks=fl[ok])
        with self._restore_lock:
            ev = self._conv_ev
        if ev is not None and not ev.query():
            # A copy of one of these blocks may be in flight on the spill
            # stream: the step's KV writes wait for it. A GPU event, no host wait.
            self._gpu.current_stream(self.device).wait_event(ev)
            return True
        return n > 0

    def _conv_force(self, s: _Space, slots: np.ndarray, blocks: np.ndarray | None = None) -> int:
        """Issue now the queued conversation copies into ``slots`` (and, with
        ``blocks``, only where the queue holds that block for the slot). On the
        step path: a restore is about to read the slot, or the block is about
        to be written. Returns the blocks copied."""
        if self._conv_slot_q is None or slots.shape[0] == 0:
            return 0
        q = self._conv_slot_q[slots]
        if blocks is not None:
            q &= self._conv_block_of[slots] == blocks
        if not q.any():
            return 0
        t0 = time.perf_counter()
        sl = np.unique(slots[q])
        b = self._conv_block_of[sl]
        if s.lazy is not None:
            w = s.lazy.ensure(int(sl[-1]) + 1)
            if w:
                self.counters["pin_waits"] += 1
                self.counters["pin_wait_s"] += w
        for a in range(0, int(sl.shape[0]), s.cap):
            self._conv_chunk(s, b[a:a + s.cap], sl[a:a + s.cap])
        self._conv_slot_q[sl] = False
        self.counters["conv_forced"] += int(sl.shape[0])
        self.counters["forced_bytes"] += int(sl.shape[0]) * s.slot_bytes
        self.counters["forced_s"] += time.perf_counter() - t0
        return int(sl.shape[0])

    def _conv_chunk(self, s: _Space, blocks: np.ndarray, slots: np.ndarray) -> None:
        """One staging chunk of a conversation: gather and copy to the host, both
        on the spill stream. It shares the spill staging ring with eviction
        spills: this chunk's stream already holds every earlier use of the
        buffer, and a later gather on the forward stream waits for
        ``out_free`` as it does after any spill.

        Every device buffer it writes (``_conv_idx_gpu``, ``slot_gpu``) exists since
        `_alloc_space`. A buffer allocated here, on the first pump, comes from the
        forward stream's allocator pool and can be a block a queued forward kernel still
        reads; the spill stream's write into it then races that kernel."""
        n = int(blocks.shape[0])
        if n == 0:
            return
        hwm = int(slots.max()) + 1
        with self._restore_lock:
            if s.lazy is not None and not s.map_tried and s.lazy.pinned > 0:
                self._map_space(s)
            mapped = s.host_dev is not None and s.lazy is not None and hwm <= s.lazy.pinned
        self._check_chunk(s, "spill", blocks, slots, mapped)
        sp = self.spill_stream
        r = s.out_ring
        s.out_ring ^= 1
        stage = s.out_stage[r]
        idx = self._upload_idx(self._conv_idx_gpu[r], blocks, sp)
        sidx = self._upload_idx(s.slot_gpu[r], slots, sp) if mapped else None
        # Write-after-read: an earlier restore may still read one of these slots.
        with self._restore_lock:
            m = int(s.last_restore[slots].max())
            if m >= 0:
                sp.wait_event(s.restore_ev[m % _EV_RING])
        with torch.inference_mode(), self._gpu.stream(sp):
            if self.delay_cycles["spill"]:
                self._gpu._sleep(self.delay_cycles["spill"])
            for t, st in zip(s.tensors, stage):
                torch.index_select(t.blocks_view(), 0, idx, out=st[:n])
            if mapped:
                for hv, stw in zip(s.host_dev, s.out_stage_w[r]):
                    hv.index_copy_(0, sidx, stw[:n])
                with self._restore_lock:
                    self.counters["mapped_chunks"] += 1
            else:
                runs = s.lazy.split(copy_runs(slots))
                for i0, s0, ln in runs:
                    for h, st in zip(s.host, stage):
                        h[s0:s0 + ln].copy_(st[i0:i0 + ln], non_blocking=True)
                with self._restore_lock:
                    self.counters["run_copies"] += len(runs) * len(stage)
        conv_ev = self._gpu.Event()
        conv_ev.record(sp)
        with self._restore_lock:
            self._conv_ev = conv_ev
            tick = s.spill_tick
            s.spill_tick += 1
            s.spill_ev[tick % _EV_RING].record(sp)
            s.out_free[r].record(sp)
            s.last_spill[slots] = tick
        self.counters["conv_chunks"] += 1

    def _map_space(self, s: _Space) -> None:
        """Build ``s.host_dev``: each host tensor as a CUDA tensor at its host
        address, so a step copies a list of scattered slots with one index
        kernel per pool tensor instead of one memcpy per run of slots. Runs
        once per space, after its first registration. Off (memcpy runs stay)
        when the device cannot use host pointers for registered memory, or the
        view cannot be made; the reason is logged once."""
        s.map_tried = True
        if not self.mapped or not self.pin_host or s.lazy is None or not s.host:
            return
        dev = self.device.index if self.device.index is not None else torch.cuda.current_device()
        why = host_pointer_mapping_reason(dev, s.host[0].data_ptr())
        views = []
        if not why:
            try:
                with torch.inference_mode(False):
                    for h in s.host:
                        rb = (h.numel() * h.element_size()) // max(1, s.host_slots)
                        w = _word_of(rb)
                        v = torch.as_tensor(_CudaArray(h.data_ptr(), (s.host_slots, rb // w[0]),
                                                       w[2]), device=torch.device("cuda", dev))
                        if (v.dtype != w[1] or v.data_ptr() != h.data_ptr()
                                or v.device.index != dev):
                            raise RuntimeError(f"view came back as {v.dtype} on {v.device} at "
                                               f"{v.data_ptr():#x}")
                        views.append(v)
            except Exception as e:  # noqa: BLE001 - fall back to memcpy runs
                why = f"the CUDA view failed ({e})"
        if why:
            logger.warning("kv host tier [%s]: copies stay one memcpy per run of host slots: %s",
                           s.name, why)
            return
        s.host_dev = views
        logger.info("kv host tier [%s]: copies run as one index kernel per pool tensor over "
                    "mapped host memory (%d tensors), not one memcpy per run of slots",
                    s.name, len(views))

    # -- internals --
    def _space_or_raise(self, name: str) -> _Space:
        s = self.space(name)
        if s is None:
            raise KeyError(f"kv host tier has no space {name!r}")
        return s

    def _upload_idx(self, dst_buf: torch.Tensor, ids: np.ndarray, stream) -> torch.Tensor:
        """``ids`` to ``dst_buf[:n]`` on ``stream``, through a pinned ring buffer.

        The host never waits here. When the next buffer is still read by a copy
        in flight (more chunks queued than the ring holds), a new pinned buffer
        joins the ring at that place (counted in ``counters["idx_grows"]``), so
        the ring grows to the largest burst once and a step keeps queueing."""
        n = int(ids.shape[0])
        ent = self._idx_pin[self._idx_next]
        if ent[2] is not None and not ent[2].query():
            with torch.inference_mode(False):
                buf = torch.empty(self.idx_cap, dtype=torch.int64,
                                  pin_memory=self._gpu is torch.cuda)
            ent = [buf.numpy(), buf, None]
            self._idx_pin.insert(self._idx_next, ent)
            with self._restore_lock:
                self.counters["idx_grows"] += 1
        self._idx_next = (self._idx_next + 1) % len(self._idx_pin)
        np.copyto(ent[0][:n], ids, casting="unsafe")
        dst = dst_buf[:n]
        with torch.inference_mode(), self._gpu.stream(stream):
            dst.copy_(ent[1][:n], non_blocking=True)
        if ent[2] is None:
            ent[2] = self._gpu.Event()
        ent[2].record(stream)
        return dst

    def _spill_chunk(self, s: _Space, blocks: np.ndarray, slots: np.ndarray,
                     mapped: bool = False, timed: bool = False) -> None:
        n = int(blocks.shape[0])
        if n == 0:
            return
        self._check_slots(s, slots)
        self._check_chunk(s, "spill", blocks, slots, mapped)
        self._tag_spill(s, blocks, slots)
        fwd = self._gpu.current_stream(self.device)
        idx = self._upload_idx(s.idx_gpu, blocks, fwd)
        r = s.out_ring
        s.out_ring ^= 1
        stage = s.out_stage[r]
        # The D2H copies of this buffer's previous use must be done before the
        # gather overwrites it (and, mapped, before its slot list is rewritten).
        fwd.wait_event(s.out_free[r])
        sidx = self._upload_idx(s.slot_gpu[r], slots, fwd) if mapped else None
        with torch.inference_mode():
            for t, st in zip(s.tensors, stage):
                torch.index_select(t.blocks_view(), 0, idx, out=st[:n])
        gathered = self._gpu.Event()
        gathered.record(fwd)
        sp = self.spill_stream
        sp.wait_event(gathered)
        # Write-after-read: an earlier restore may still read one of these slots.
        with self._restore_lock:
            s.gather_ev = gathered
            m = int(s.last_restore[slots].max())
            if m >= 0:
                sp.wait_event(s.restore_ev[m % _EV_RING])
        with torch.inference_mode(), self._gpu.stream(sp):
            if self.delay_cycles["spill"]:
                self._gpu._sleep(self.delay_cycles["spill"])
            if timed:
                t_a = self._gpu.Event(enable_timing=True)
                t_a.record(sp)
            if mapped:
                # One scatter per pool tensor: GPU staging rows straight into
                # the host slots, however scattered the slots are.
                for hv, stw in zip(s.host_dev, s.out_stage_w[r]):
                    hv.index_copy_(0, sidx, stw[:n])
                with self._restore_lock:
                    self.counters["mapped_chunks"] += 1
            else:
                runs = s.lazy.split(copy_runs(slots))
                for i0, s0, ln in runs:
                    for h, st in zip(s.host, stage):
                        h[s0:s0 + ln].copy_(st[i0:i0 + ln], non_blocking=True)
                with self._restore_lock:
                    self.counters["run_copies"] += len(runs) * len(stage)
            if timed:
                t_b = self._gpu.Event(enable_timing=True)
                t_b.record(sp)
                self._spill_cost_pending.append((t_a, t_b, n))
        with self._restore_lock:
            tick = s.spill_tick
            s.spill_tick += 1
            s.spill_ev[tick % _EV_RING].record(sp)
            s.out_free[r].record(sp)
            s.last_spill[slots] = tick
        self.counters["spilled"] += n
        self.counters["spill_bytes"] += n * s.slot_bytes
        self.counters["spill_chunks"] += 1

    def _tag_spill(self, s: _Space, blocks: np.ndarray, slots: np.ndarray) -> None:
        """A plane's tag goes with its bytes: each host slot keeps the tag its plane has
        now (`_Space.tag`). Host work at the moment the gather is queued, so the tag is the
        one the gathered bytes were saved at: the runner queues a step's spills before its
        saves (`GenerationModelRunner._step_copies`). No-op for a space with no tag."""
        if s.tag is None:
            return
        with self._restore_lock:
            s.tag[slots] = s.live_tag[blocks]

    def _tag_restore(self, s: _Space, slots: np.ndarray, blocks: np.ndarray,
                     queued: bool) -> None:
        """A restored plane gets the tag of its host slot. ``queued`` False: the copy is not
        queued yet, so the plane reads as saved at no position (-1) until it is, and a copy
        that fails leaves it unreadable. True: the copy is queued, the tag is put back. The
        stream order of the copy and of the forward that reads the plane does the rest.
        No-op for a space with no tag."""
        if s.tag is None:
            return
        with self._restore_lock:
            s.live_tag[blocks] = s.tag[slots] if queued else -1

    def _kind_text(self, kind: str) -> str:
        v = self.restore_kind_us[kind]
        return f"{v[0]:.1f} ({v[1]} samples)" if v[1] else "n/a"

    def _read_spill_cost(self) -> None:
        """Fold finished spill samples into `spill_gpu_us` (the D2H copy of the
        sampled chunk on the spill stream, per block; event queries, no wait)."""
        while self._spill_cost_pending and self._spill_cost_pending[0][1].query():
            a, b, n = self._spill_cost_pending.pop(0)
            us = 1e3 * a.elapsed_time(b) / max(1, n)
            self.spill_gpu_samples += 1
            k = min(self.spill_gpu_samples, 16)
            self.spill_gpu_us += (us - self.spill_gpu_us) / k

    def _read_restore_cost(self) -> None:
        """Fold finished restore samples into `restore_cost_us` (event queries,
        no wait) and push the value to `cost_sink` when it moved."""
        ready = []
        with self._restore_lock:
            while self._cost_pending and self._cost_pending[0][1].query():
                ready.append(self._cost_pending.pop(0))
        for a, b, n, share in ready:
            us = 1e3 * a.elapsed_time(b) / max(1, n)
            self.restore_cost_samples += 1
            k = min(self.restore_cost_samples, 16)
            self.restore_cost_us += (us - self.restore_cost_us) / k
            kind = "2m" if share >= HUGE_SHARE else "4k" if share <= 1.0 - HUGE_SHARE else None
            if kind is not None:
                v = self.restore_kind_us[kind]
                v[1] += 1
                v[0] += (us - v[0]) / min(v[1], 16)
        if self.cost_sink is not None and self.restore_cost_samples >= 4:
            old = self._cost_pushed
            if old <= 0 or abs(self.restore_cost_us - old) > RESTORE_COST_PUSH_DELTA * old:
                self._cost_pushed = self.restore_cost_us
                try:
                    self.cost_sink(float(self.restore_cost_us))
                except Exception as e:  # noqa: BLE001 - a missing binding must not stop a step
                    logger.warning("kv host tier: restore cost sink failed (%s); not pushed again", e)
                    self.cost_sink = None

    # -- diagnostics (TND_KV_HOST_DIAG=1) --
    def _diag_begin(self, lists, mapped) -> dict:
        """Events and sizes of this step's copies (the record of `_diag_end`)."""
        ev = lambda: self._gpu.Event(enable_timing=True)  # noqa: E731
        d = {"step": self.counters["steps"], "e0": ev(), "spill": {}, "restore": {},
             "mapped": dict(mapped), "t0": time.perf_counter()}
        d["e0"].record(self._gpu.current_stream(self.device))
        for s, sb, ss, rs, _ in lists:
            if sb is not None:
                a = np.asarray(ss)
                d["spill"][s.name] = (len(sb), int(a.min()), int(a.max()))
            if rs is not None:
                a = np.asarray(rs)
                d["restore"][s.name] = (len(rs), int(a.min()), int(a.max()))
        d["pinned"] = {s.name: (s.lazy.pinned if s.lazy is not None else -1) for s in self.spaces}
        return d

    def _diag_end(self, d: dict, t_spill: float, t_rest: float) -> None:
        ev = lambda: self._gpu.Event(enable_timing=True)  # noqa: E731
        d["es"], d["er"], d["ef"] = ev(), ev(), ev()
        d["es"].record(self.spill_stream)
        d["er"].record(self.restore_stream)
        d["ef"].record(self._gpu.current_stream(self.device))
        d["host_ms"] = (1e3 * (t_rest - t_spill), 1e3 * (time.perf_counter() - t_rest))
        self._diag_q.append(d)
        self._diag_poll()

    def _diag_poll(self) -> None:
        """Log the finished steps' GPU spans (event queries, no wait)."""
        q = self._diag_q
        while q and q[0]["ef"].query() and q[0]["es"].query() and q[0]["er"].query():
            d = q.popleft()
            sp = d["e0"].elapsed_time(d["es"])
            rp = d["e0"].elapsed_time(d["er"])
            fw = d["e0"].elapsed_time(d["ef"])
            nres = sum(v[0] for v in d["restore"].values())
            if max(sp, rp, fw) >= DIAG_SLOW_MS or nres >= DIAG_BIG_RESTORE:
                logger.warning(
                    "kv host tier diag: copy step %d: spill %s, restore %s (n, slot min, max); "
                    "GPU ms from the step's start: spill stream done %.1f, restore stream done "
                    "%.1f, forward stream (scatters) done %.1f; host ms spill %.1f restore %.1f; "
                    "mapped %s; pinned slots %s", d["step"], d["spill"], d["restore"], sp, rp, fw,
                    d["host_ms"][0], d["host_ms"][1], d["mapped"], d["pinned"])

    def _note_spill_cost(self, us: float) -> None:
        """Fold one step's host time per spilled block into `spill_cost_us` and
        push it to `spill_cost_sink` when it moved by more than
        `RESTORE_COST_PUSH_DELTA` (the restore cost's rule)."""
        self.spill_cost_samples += 1
        k = min(self.spill_cost_samples, 16)
        self.spill_cost_us += (us - self.spill_cost_us) / k
        if self.spill_cost_sink is None or self.spill_cost_samples < 4:
            return
        old = self._spill_cost_pushed
        if old <= 0 or abs(self.spill_cost_us - old) > RESTORE_COST_PUSH_DELTA * old:
            self._spill_cost_pushed = self.spill_cost_us
            try:
                self.spill_cost_sink(float(self.spill_cost_us))
            except Exception as e:  # noqa: BLE001 - a missing binding must not stop a step
                logger.warning("kv host tier: spill cost sink failed (%s); not pushed again", e)
                self.spill_cost_sink = None

    def _restore_chunk(self, s: _Space, slots: np.ndarray, blocks: np.ndarray,
                       timed: bool = False, mapped: bool = False) -> None:
        n = int(blocks.shape[0])
        if n == 0:
            return
        self._check_slots(s, slots)
        self._check_chunk(s, "restore", blocks, slots, mapped)
        self._tag_restore(s, slots, blocks, queued=False)
        fwd = self._gpu.current_stream(self.device)
        rs = self.restore_stream
        with s.in_stage_lock:
            # Read-after-write: a spill into one of these slots may still be in flight.
            with self._restore_lock:
                m = int(s.last_spill[slots].max())
                if m >= 0:
                    rs.wait_event(s.spill_ev[m % _EV_RING])
            # The previous scatter (forward or detached restore) reads in_stage.
            rs.wait_event(s.in_free)
            with torch.inference_mode(), self._gpu.stream(rs):
                if self.delay_cycles["restore"]:
                    self._gpu._sleep(self.delay_cycles["restore"])
                sidx = self._upload_idx(s.rslot_gpu, slots, rs) if mapped else None
                if timed:
                    t_a = self._gpu.Event(enable_timing=True)
                    t_a.record(rs)
                if mapped:
                    # One gather per pool tensor: the host slots straight into the
                    # GPU staging rows, however scattered the slots are.
                    for hv, stw in zip(s.host_dev, s.in_stage_w):
                        torch.index_select(hv, 0, sidx, out=stw[:n])
                    with self._restore_lock:
                        self.counters["mapped_chunks"] += 1
                else:
                    runs = s.lazy.split(copy_runs(slots)) if s.lazy is not None else copy_runs(slots)
                    for i0, s0, ln in runs:
                        for h, st in zip(s.host, s.in_stage):
                            st[i0:i0 + ln].copy_(h[s0:s0 + ln], non_blocking=True)
                    with self._restore_lock:
                        self.counters["run_copies"] += len(runs) * len(s.in_stage)
                if timed:
                    t_b = self._gpu.Event(enable_timing=True)
                    t_b.record(rs)
                    share = s.lazy.huge_share(slots) if s.lazy is not None else 0.0
                    with self._restore_lock:
                        self._cost_pending.append((t_a, t_b, n, share))
            with self._restore_lock:
                tick = s.restore_tick
                s.restore_tick += 1
                ev = s.restore_ev[tick % _EV_RING]
                ev.record(rs)
                s.last_restore[slots] = tick
            idx = self._upload_idx(s.idx_gpu, blocks, fwd)
            fwd.wait_event(ev)
            with torch.inference_mode():
                for t, st in zip(s.tensors, s.in_stage):
                    t.blocks_view().index_copy_(0, idx, st[:n])
            s.in_free.record(fwd)
        self._tag_restore(s, slots, blocks, queued=True)
        with self._restore_lock:
            s.restored += n
            self.counters["restored"] += n
            self.counters["restore_bytes"] += n * s.slot_bytes
            self.counters["restore_chunks"] += 1

    # -- detached async restore-ahead --
    def start_restore_worker(self) -> None:
        """Start the background restore worker thread if not already running."""
        with self._restore_lock:
            if self._restore_closed or self._restore_thread is not None:
                return
            t = threading.Thread(
                target=self._restore_worker_loop, name="tnd-kv-restore", daemon=True)
            self._restore_thread = t
            t.start()

    def enqueue_restore(self, req_id: int, restore_slots, restore_blocks,
                        restore_plane_slots=(), restore_planes=(),
                        prereq: dict | None = None) -> None:
        """Queue one detached host-tier restore job for the background worker
        and return immediately without waiting on any GPU stream.

        ``prereq`` carries spills emitted in a 0-scheduled-row step; those run
        first so spill-before-restore ordering holds on reused GPU blocks."""
        if self._restore_closed:
            raise RuntimeError("kv host tier is closed")
        self.start_restore_worker()
        if prereq:
            self.run_step(prereq)
        b_slots = np.array(() if restore_slots is None else restore_slots, dtype=np.int64).reshape(-1)
        b_blocks = np.array(() if restore_blocks is None else restore_blocks, dtype=np.int64).reshape(-1)
        p_slots = np.array(() if restore_plane_slots is None else restore_plane_slots, dtype=np.int64).reshape(-1)
        p_blocks = np.array(() if restore_planes is None else restore_planes, dtype=np.int64).reshape(-1)
        if b_slots.shape != b_blocks.shape:
            raise ValueError(f"enqueue_restore: {b_slots.shape[0]} block slots but "
                             f"{b_blocks.shape[0]} blocks")
        if p_slots.shape != p_blocks.shape:
            raise ValueError(f"enqueue_restore: {p_slots.shape[0]} plane slots but "
                             f"{p_blocks.shape[0]} planes")
        if b_slots.size > 0 and self._conv_slot_q is not None:
            self._conv_force(self._space_or_raise("blocks"), b_slots)
        t0 = time.perf_counter()
        rid = int(req_id)
        with self._restore_lock:
            if self._restore_closed:
                raise RuntimeError("kv host tier is closed")
            gather_evs = {s.name: s.gather_ev for s in self.spaces if s.gather_ev is not None}
            conv_ev = self._conv_ev
            self._restore_in_flight[rid] = [None, int(b_slots.size), int(p_slots.size), t0]
            self.counters["restore_ahead_jobs"] += 1
            self.counters["restore_ahead_in_flight"] = len(self._restore_in_flight)
        self._restore_queue.put((rid, b_slots, b_blocks, p_slots, p_blocks, gather_evs, conv_ev, t0))

    def poll_completed_restores(self) -> list[int]:
        """Non-blocking poll of all in-flight detached restores via event.query().
        Returns completed req_ids and updates restore-ahead telemetry."""
        done: list[int] = []
        now = time.perf_counter()
        with self._restore_lock:
            if self._restore_worker_error is not None:
                err, self._restore_worker_error = self._restore_worker_error, None
                raise err
            if not self._restore_in_flight:
                return []
            for rid, ent in list(self._restore_in_flight.items()):
                ev = ent[0]
                if ev is not None and ev.query():
                    done.append(rid)
                    self._restore_in_flight.pop(rid, None)
                    dt_ms = 1e3 * (now - ent[3])
                    self._restore_ahead_done_count += 1
                    self._restore_ahead_total_ms += dt_ms
                    self.counters["restore_ahead_avg_ms"] = (
                        self._restore_ahead_total_ms / self._restore_ahead_done_count)
            self.counters["restore_ahead_in_flight"] = len(self._restore_in_flight)
        if done:
            self._read_restore_cost()
        return done

    def _ensure_async_restore_resources(self) -> None:
        """Lazily initialize the worker thread's CUDA context, dedicated stream,
        and private pinned index ring (worker thread only; reuses pre-allocated
        GPU staging buffers so zero GPU VRAM is allocated during serving)."""
        if self._restore_stream is None:
            if self._gpu is torch.cuda and self.device.type == "cuda":
                dev_idx = (self.device.index if self.device.index is not None
                           else torch.cuda.current_device())
                torch.cuda.set_device(dev_idx)
                lib = _cudart_ctypes()
                if lib is not None:
                    import ctypes
                    mode = ctypes.c_int(2)  # cudaStreamCaptureModeRelaxed
                    lib.cudaThreadExchangeStreamCaptureMode(ctypes.byref(mode))
            self._restore_stream = self._gpu.Stream(device=self.device)
        if not self._async_idx_pin:
            with torch.inference_mode(False):
                raw = _pinned_ring_bytes(_IDX_RING * self.idx_cap * 8, self._gpu)
            self._async_idx_raw = raw
            allidx = raw.view(torch.int64).view(_IDX_RING, self.idx_cap)
            for i in range(_IDX_RING):
                self._async_idx_pin.append([allidx[i].numpy(), allidx[i], None])
            self._async_idx_next = 0

    def _upload_async_idx(self, dst_buf: torch.Tensor, ids: np.ndarray, stream) -> torch.Tensor:
        """Worker-thread private version of `_upload_idx` (no contention with step thread)."""
        n = int(ids.shape[0])
        ent = self._async_idx_pin[self._async_idx_next]
        if ent[2] is not None and not ent[2].query():
            with torch.inference_mode(False):
                buf = torch.empty(self.idx_cap, dtype=torch.int64,
                                  pin_memory=self._gpu is torch.cuda)
            ent = [buf.numpy(), buf, None]
            self._async_idx_pin.insert(self._async_idx_next, ent)
            with self._restore_lock:
                self.counters["idx_grows"] += 1
        self._async_idx_next = (self._async_idx_next + 1) % len(self._async_idx_pin)
        np.copyto(ent[0][:n], ids, casting="unsafe")
        dst = dst_buf[:n]
        with torch.inference_mode(), self._gpu.stream(stream):
            dst.copy_(ent[1][:n], non_blocking=True)
        if ent[2] is None:
            ent[2] = self._gpu.Event()
        ent[2].record(stream)
        return dst

    def _restore_chunk_async(self, s: _Space, slots: np.ndarray, blocks: np.ndarray,
                             *, mapped: bool, timed: bool) -> None:
        """Copy one staging chunk from host slots to reserved GPU blocks/planes
        entirely on `_restore_stream` without ever waiting on the forward stream."""
        n = int(blocks.shape[0])
        if n == 0:
            return
        self._check_slots(s, slots)
        self._check_chunk(s, "restore", blocks, slots, mapped)
        self._tag_restore(s, slots, blocks, queued=False)
        rs = self._restore_stream
        with s.in_stage_lock:
            # Read-after-write: wait ONLY for any in-flight spill touching these host slots.
            with self._restore_lock:
                m = int(s.last_spill[slots].max())
                if m >= 0:
                    rs.wait_event(s.spill_ev[m % _EV_RING])
            # Wait for any prior scatter reading s.in_stage (no-op when prior user was rs).
            rs.wait_event(s.in_free)
            # GPU KV cache tensors are allocated inside torch.inference_mode() on the
            # main thread, and inference_mode is thread-local: enter inference_mode
            # here so index_copy_/copy_ on inference tensors succeed on the worker thread.
            with torch.inference_mode(), self._gpu.stream(rs):
                if self.delay_cycles["restore"]:
                    self._gpu._sleep(self.delay_cycles["restore"])
                sidx = self._upload_async_idx(s.async_rslot_gpu, slots, rs) if mapped else None
                bidx = self._upload_async_idx(s.async_idx_gpu, blocks, rs)
                if timed:
                    t_a = self._gpu.Event(enable_timing=True)
                    t_a.record(rs)
                if mapped:
                    for hv, stw in zip(s.host_dev, s.in_stage_w):
                        torch.index_select(hv, 0, sidx, out=stw[:n])
                    with self._restore_lock:
                        self.counters["mapped_chunks"] += 1
                else:
                    runs = s.lazy.split(copy_runs(slots)) if s.lazy is not None else copy_runs(slots)
                    for i0, s0, ln in runs:
                        for h, st in zip(s.host, s.in_stage):
                            st[i0:i0 + ln].copy_(h[s0:s0 + ln], non_blocking=True)
                    with self._restore_lock:
                        self.counters["run_copies"] += len(runs) * len(s.in_stage)
                # Scatter directly into exclusively reserved GPU blocks on _restore_stream.
                for t, st in zip(s.tensors, s.in_stage):
                    t.blocks_view().index_copy_(0, bidx, st[:n])
                if timed:
                    t_b = self._gpu.Event(enable_timing=True)
                    t_b.record(rs)
                    share = s.lazy.huge_share(slots) if s.lazy is not None else 0.0
                    with self._restore_lock:
                        self._cost_pending.append((t_a, t_b, n, share))
            s.in_free.record(rs)
            self._tag_restore(s, slots, blocks, queued=True)
            with self._restore_lock:
                tick = s.restore_tick
                s.restore_tick += 1
                ev = s.restore_ev[tick % _EV_RING]
                ev.record(rs)
                s.last_restore[slots] = tick
                s.restored += n
                self.counters["restored"] += n
                self.counters["restore_bytes"] += n * s.slot_bytes
                self.counters["restore_chunks"] += 1

    def _restore_worker_loop(self) -> None:
        while True:
            item = self._restore_queue.get()
            if item is None:
                self._restore_queue.task_done()
                break
            rid, b_slots, b_blocks, p_slots, p_blocks, gather_evs, conv_ev, _t0 = item
            try:
                self._ensure_async_restore_resources()
                rs = self._restore_stream
                for name, slots, blocks in (("blocks", b_slots, b_blocks),
                                            ("planes", p_slots, p_blocks)):
                    if slots.size == 0:
                        continue
                    s = self._space_or_raise(name)
                    hwm = int(slots.max()) + 1
                    if s.lazy is not None:
                        s.lazy.ensure(hwm)
                    # Async restore-ahead runs concurrently with active forward compute on
                    # the GPU's SMs. Prefer hardware Copy Engine DMA (`mapped=False` ->
                    # cudaMemcpyAsync) over SM-based zero-copy gather (`mapped=True`) so
                    # background H2D copies do not steal SMs from forward steps. Set
                    # TND_KV_HOST_RESTORE_AHEAD_CE=0 to force SM-mapped gather for A/B.
                    use_ce = os.environ.get("TND_KV_HOST_RESTORE_AHEAD_CE", "1").strip().lower() not in (
                        "0", "off", "false", "no",
                    )
                    with self._restore_lock:
                        if not use_ce and s.lazy is not None and not s.map_tried and s.lazy.pinned > 0:
                            self._map_space(s)
                        mapped = (not use_ce and s.host_dev is not None and
                                  (s.lazy is None or hwm <= s.lazy.pinned))
                    gev = gather_evs.get(name)
                    if gev is not None:
                        rs.wait_event(gev)
                    # Write-after-read: rotated conversation copies gather on spill_stream.
                    if name == "blocks" and conv_ev is not None:
                        rs.wait_event(conv_ev)
                    for a in range(0, int(slots.shape[0]), s.cap):
                        with self._restore_lock:
                            want_time = (a == 0 and name == "blocks" and
                                         len(self._cost_pending) < 8)
                        self._restore_chunk_async(
                            s, slots[a:a + s.cap], blocks[a:a + s.cap],
                            mapped=mapped, timed=want_time)
                done_ev = self._gpu.Event()
                done_ev.record(rs)
                with self._restore_lock:
                    ent = self._restore_in_flight.get(rid)
                    if ent is not None:
                        ent[0] = done_ev
                    self.counters["restore_ahead_blocks"] += int(b_slots.size)
                    self.counters["restore_ahead_planes"] += int(p_slots.size)
            except BaseException as exc:  # noqa: BLE001 - surface cleanly on poll
                logger.exception("kv host tier: async restore worker failed for req %d", rid)
                with self._restore_lock:
                    self._restore_worker_error = exc
            finally:
                self._restore_queue.task_done()

    def _check_chunk(self, s: _Space, what: str, blocks: np.ndarray, slots: np.ndarray,
                     mapped: bool) -> None:
        """The bounds check of one chunk, before any launch of it
        (`check_copy_indices`). Runs on every chunk: a bad id raises `IndexError`
        naming the space, the tensor, the id and its list position, where the
        device would assert later in a kernel of another call site (the traceback of
        a device assert names the next CUDA call, not the copy). Reads shapes and
        host arrays only: no GPU read, one min and one max per list, plus an O(1)
        check against ``mapped_blocks`` for growable pools.

        With ``check`` (``TND_KV_HOST_CHECK=1``) it also sorts the ids for a repeat
        (O(n log n)) and counts the chunk."""
        live = None
        if self.mapped_blocks is not None and s.name == "blocks":
            live = int(self.mapped_blocks())
        check_copy_indices(
            s.name, what, blocks, slots,
            pool=[(t.name, tuple(t.get().shape), t.axis, t.unit) for t in s.tensors],
            host_slots=s.host_slots, mapped_blocks=live,
            pinned_slots=(s.lazy.pinned if (mapped and s.lazy is not None) else None),
            cap=s.cap, unique=self.check)
        if self.check:
            with self._restore_lock:
                self.counters["checked_chunks"] += 1

    @staticmethod
    def _check_slots(s: _Space, slots: np.ndarray) -> None:
        if slots.size and (int(slots.min()) < 0 or int(slots.max()) >= s.host_slots):
            raise IndexError(f"kv host tier [{s.name}]: host slot out of range "
                             f"[0, {s.host_slots}): min {int(slots.min())}, "
                             f"max {int(slots.max())}")


# --- builders -------------------------------------------------------------------

def dense_pool_tensors(kv_cache) -> list[PoolTensor]:
    """The dense `PagedKVCache`: one tensor, block axis 2."""
    return [PoolTensor("kv", lambda: kv_cache.cache, axis=2)]


def host_tier_spec_for(kv_cache, model=None) -> HostTierSpec:
    """Resolve the declarative `HostTierSpec` for ``kv_cache`` (and optional ``model``).

    Queries ``kv_cache.host_tier_spec(model)`` first, falling back to
    ``model.host_tier_spec(kv_cache)`` when ``kv_cache`` does not implement the
    protocol (for example, standalone model-only callers). Raises
    ``NotImplementedError`` when neither object declares a host-tier contract:
    copying part of a block's state would restore a block the model cannot
    resume from."""
    fn = getattr(kv_cache, "host_tier_spec", None)
    if callable(fn):
        spec = fn(model)
        if not isinstance(spec, HostTierSpec):
            raise TypeError(
                f"{type(kv_cache).__name__}.host_tier_spec returned {type(spec).__name__}, "
                "expected HostTierSpec"
            )
        return spec
    mfn = getattr(model, "host_tier_spec", None)
    if callable(mfn):
        spec = mfn(kv_cache)
        if not isinstance(spec, HostTierSpec):
            raise TypeError(
                f"{type(model).__name__}.host_tier_spec returned {type(spec).__name__}, "
                "expected HostTierSpec"
            )
        return spec
    raise NotImplementedError(
        f"kv host tier: {type(kv_cache).__name__} does not implement host_tier_spec"
    )


def pool_tensors_for(kv_cache, model=None) -> dict[str, list[PoolTensor]]:
    """Backwards-compatible shim returning ``host_tier_spec_for(kv_cache, model).spaces``."""
    return host_tier_spec_for(kv_cache, model).spaces


def v4_host_tier_spec(kv_cache, model) -> HostTierSpec:
    """Declarative `HostTierSpec` for DeepSeek-V4 (`V4PagedKVCache` + `V4ForCausalLM`)."""
    spaces = v4_pool_tensors(kv_cache, model)
    unpriced = frozenset(t.name for t in spaces["blocks"] if t.name.endswith("_indexer_keyed"))
    space = getattr(kv_cache, "space", None)
    mapped = (lambda: space.blocks) if getattr(space, "blocks", None) is not None else None
    logical = None
    if kv_cache is not None and getattr(kv_cache, "num_blocks", None):
        logical = int(kv_cache.num_blocks)
    else:
        comps = getattr(model, "_comps", None) or {}
        if comps:
            first = next(iter(comps.values()))
            if getattr(first, "num_blocks", None):
                logical = int(first.num_blocks)
    win = getattr(model, "_win", None)
    plane_policy = (
        WindowPlanePolicy(gpu_planes=int(win.planes))
        if spaces.get("planes") and win is not None and getattr(win, "planes", 0)
        else (WindowPlanePolicy() if spaces.get("planes") else None)
    )
    return HostTierSpec(
        family="v4",
        spaces=spaces,
        logical_gpu_blocks=logical,
        mapped_blocks=mapped,
        plane_policy=plane_policy,
        unpriced_marks=unpriced,
    )


def v4_pool_tensors(kv_cache, model) -> dict[str, list[PoolTensor]]:
    """Every DeepSeek-V4 tensor a prefix hit on a block reads, grouped by the id
    that indexes it. The table below lists each entry.

    Index space "blocks" (block id, axis 1 behind a layer axis unless noted):

    - per compressor in ``model._comps`` (ratio 4, ratio 128, and the ratio-4
      indexer lane ``"index"``): ``entries`` (= ``kv_cache.pools[r]`` /
      ``kv_cache.index_pool``; a packed lane's pages), and the 1-byte
      ``_indexer_keyed`` mark (axis 0; the lane's is read by every selecting
      step, so a restore into a new block id must carry it);
    - the softmax ring ``m``, ``l``, ``acc`` of every compressor whose ring is
      per block (`V4PagedCompressor.ring_of` and ``plane_of`` None): the ratio-4
      compressor and its indexer lane unless their state is on the planes (W6),
      the ratio-128 one only without request slots. A ratio-4 entry straddles the
      block end, so the hit's last block's ring holds the entry the next token
      continues;
    - ``kv_cache.index_mx4_pool``, the MXFP4 indexer keys, when it exists (the
      keys themselves under ``TND_KV_STORAGE=model``, else the copies the
      DeepGEMM decode score reads);
    - without window planes: the window arenas ``model._win.arenas()``,
      ``block_size`` rows per block (one page per block for FP8 pages).

    Index space "planes" (window planes on): ``model._win.arenas()``,
    ``block_size`` rows (or one page) per plane, then, under W6 (index state kept
    only at resume points), the ratio-4 compressor's and its
    indexer lane's ``m``, ``l``, ``acc`` (``[L, planes + stages + 1, coff, W]``,
    one row per plane; `V4PagedCompressor.plane_of`). A hit resumes only at a
    block that has its plane, so the ring rides with the plane.

    Index space "requests" (listed, NEVER copied): the ``m``, ``l``, ``acc`` of a
    compressor with a per-request ring (ratio 128 with request slots,
    ``[L, 2 x (slots + 1), coff, W]``). A row of it is a REQUEST SLOT, not a
    block. A ratio-128 entry closes on its block's last token, so a hit at a
    block boundary has nothing open, and `V4ForCausalLM.bind_request_slots`
    empties the slot when the request starts there. Copying it by block id read
    and wrote other requests' rows, and past ``2 x (slots + 1)`` indexed out of
    the tensor (the CUDA assert of 2026-11-16).

    The model builds these arenas on its first forward (`V4ForCausalLM._window`),
    so the tier is built after it. Any ``kv_cache.pools`` / ``index_pool`` tensor
    that is not a compressor's ``entries`` is added too; in serving they are the
    same tensors."""
    comps = getattr(model, "_comps", None)
    win = getattr(model, "_win", None)
    if not comps or win is None:
        raise RuntimeError("DeepSeek-V4 host tier: the model has no arenas yet; build the "
                           "tier after the first forward (V4ForCausalLM._window)")
    blocks: list[PoolTensor] = []
    requests: list[PoolTensor] = []
    planes: list[PoolTensor] = []
    seen: set[int] = set()

    def add(dst, name, getter, axis, unit=1):
        t = getter()
        if t is None:
            return
        key = t.data_ptr()
        if key in seen:
            return
        seen.add(key)
        dst.append(PoolTensor(name, getter, axis=axis, unit=unit))

    keys = sorted(comps, key=lambda k: (isinstance(k, str), str(k)))
    def _entries(k):
        # a lane stored packed (plan-2026-11-17 S2): its pages, [L, blocks, bytes]
        c = model._comps[k]
        return c.packed.data if getattr(c, "packed", None) is not None else c.entries

    for k in keys:
        c = comps[k]
        add(blocks, f"comps[{k!r}].entries", (lambda k=k: _entries(k)), axis=1)
        if getattr(c, "ring_of", None) is not None:
            ring_space = requests
        elif getattr(c, "plane_of", None) is not None:
            ring_space = planes          # W6: one row per window plane (+ the trash row)
        else:
            ring_space = blocks
        for attr in ("m", "l", "acc"):
            add(ring_space, f"comps[{k!r}].{attr}",
                (lambda k=k, a=attr: getattr(model._comps[k], a)), axis=1)
        add(blocks, f"comps[{k!r}]._indexer_keyed",
            (lambda k=k: model._comps[k]._indexer_keyed), axis=0)
        if getattr(c, "mx4", None) is not None:
            add(blocks, f"comps[{k!r}].mx4", (lambda k=k: model._comps[k].mx4), axis=1)
    for r in sorted(getattr(kv_cache, "pools", {}) or {}):
        add(blocks, f"kv_cache.pools[{r}]", (lambda r=r: kv_cache.pools[r]), axis=1)
    if getattr(kv_cache, "index_pool", None) is not None:
        add(blocks, "kv_cache.index_pool", lambda: kv_cache.index_pool, axis=1)
    if getattr(kv_cache, "index_mx4_pool", None) is not None:
        add(blocks, "kv_cache.index_mx4_pool", lambda: kv_cache.index_mx4_pool, axis=1)
    names = ("pool", "scale", "rope")
    arenas = [(n, getattr(win, n)) for n in names if getattr(win, n, None) is not None]
    # FP8 window pages (plan-2026-11-17 S2): axis 1 is pages, one per block or plane
    w_unit = 1 if getattr(win, "page", None) is not None else win.block_size
    out = {"blocks": blocks}
    if getattr(win, "planes", 0):
        # the window first: `build_host_tier` counts the GPU planes on the first tensor
        window: list[PoolTensor] = []
        for n, _ in arenas:
            add(window, f"_win.{n} (plane)", (lambda n=n: getattr(model._win, n)), axis=1,
                unit=w_unit)
        out["planes"] = window + planes
    else:
        if planes:
            raise RuntimeError("DeepSeek-V4 host tier: a compressor keeps its state on window "
                               "planes but the window store has none")
        for n, _ in arenas:
            add(blocks, f"_win.{n}", (lambda n=n: getattr(model._win, n)), axis=1,
                unit=w_unit)
    out["requests"] = requests
    return out


def v4_planes_on(model) -> bool:
    win = getattr(model, "_win", None)
    return bool(win is not None and getattr(win, "planes", 0))


def check_against_spec(spaces_or_spec: dict | HostTierSpec, spec, block_size: int, *,
                       unpriced_marks: Iterable[str] | None = None) -> int | None:
    """Compare the bytes a block's and plane's tensors hold against `CacheSpec`
    (`tnd.kv_spec`). Returns the ``"blocks"`` difference (tensor bytes minus spec
    bytes, equal to the unpriced mark bytes), or None without a spec.

    Accepts either a `HostTierSpec` (reading ``unpriced_marks`` and
    ``plane_policy`` declaratively from it) or a legacy ``spaces`` dict. Both
    ``"blocks"`` (against ``spec.bytes_per_block``) and ``"planes"`` (against
    ``plane_bytes(spec, block_size)``) must match exact byte conservation modulo
    declared ``unpriced_marks``. When a model intentionally exposes a
    blocks-only host tier because no GPU state-checkpoint planes are resident or
    wired (``"planes"`` omitted and ``plane_policy`` is ``None`` or declares
    ``gpu_planes == 0``), plane conservation is skipped; whenever ``"planes"``
    is present, ``plane_policy`` declares active GPU planes, or ``spec`` places
    mandatory window lanes in ``"planes"``, plane conservation is strictly
    enforced. Any discrepancy raises ``RuntimeError``."""
    if spec is None or not block_size:
        return None
    if isinstance(spaces_or_spec, HostTierSpec):
        spaces = spaces_or_spec.spaces
        plane_policy = spaces_or_spec.plane_policy
        marks_set = (spaces_or_spec.unpriced_marks if unpriced_marks is None
                     else frozenset(unpriced_marks))
    else:
        spaces = spaces_or_spec
        plane_policy = None
        if unpriced_marks is not None:
            marks_set = frozenset(unpriced_marks)
        else:
            # Legacy dict callers (tests calling `check_against_spec(v4_pool_tensors(...), ...)`).
            marks_set = frozenset(
                t.name for t in spaces["blocks"] if t.name.endswith("_indexer_keyed")
            )
    block_tensors = spaces["blocks"]
    tensor_bytes = sum(t.block_bytes() for t in block_tensors)
    want = spec.bytes_per_block(block_size)
    diff = tensor_bytes - want
    marks = sum(t.block_bytes() for t in block_tensors if t.name in marks_set)
    if diff != marks:
        raise RuntimeError(
            f"kv host tier: a block's tensors hold {tensor_bytes} B but the cache spec says "
            f"{want} B (+{marks} B of coverage marks): "
            + ", ".join(f"{t.name}={t.block_bytes()}" for t in block_tensors))
    has_planes_space = "planes" in spaces
    plane_tensors = spaces.get("planes") or ()
    plane_want = 0
    spec_plane_kind = ""
    if hasattr(spec, "lanes"):
        from tnd.kv_spec import PLANE_STATE_CHECKPOINT, plane_bytes, plane_kind
        plane_want = plane_bytes(spec, block_size)
        spec_plane_kind = plane_kind(spec)
    else:
        PLANE_STATE_CHECKPOINT = "state_checkpoint"
    policy_active = (
        plane_policy is not None
        and getattr(plane_policy, "gpu_planes", None) != 0
    )
    explicit_zero_planes = (
        plane_policy is not None
        and getattr(plane_policy, "gpu_planes", None) == 0
    )
    allow_blocks_only = (
        not has_planes_space
        and not policy_active
        and (spec_plane_kind == PLANE_STATE_CHECKPOINT or explicit_zero_planes)
    )
    if (plane_tensors or plane_want) and not allow_blocks_only:
        plane_tensor_bytes = sum(t.block_bytes() for t in plane_tensors)
        plane_marks = sum(t.block_bytes() for t in plane_tensors if t.name in marks_set)
        if plane_tensor_bytes - plane_want != plane_marks:
            raise RuntimeError(
                f"kv host tier: a plane's tensors hold {plane_tensor_bytes} B but the cache spec "
                f"says {plane_want} B (+{plane_marks} B of coverage marks): "
                + ", ".join(f"{t.name}={t.block_bytes()}" for t in plane_tensors))
    return diff


def build_host_tier(kv_cache, *, gib: float | None, max_copy_per_step=None,
                    model=None, device=None, plane_slots: int | None = None,
                    meminfo: tuple[int, int] | None = None, spec=None,
                    min_pools: float = 0.0, lazy_pin: bool = True,
                    share: int = 1, session_tokens: int | None = None,
                    pin_policy: str = "start", plane_conversations: int | None = None,
                    plane_conversations_why: str = "",
                    tail_blocks: int | None = None, gpu=None,
                    pin_host: bool = True) -> KVHostTier | None:
    """Size and build the tier for ``kv_cache``, or None when the size is 0.
    Consumes `host_tier_spec_for(kv_cache, model)` so dense, MLA, DeepSeek-V4,
    DeepSeek-V4.1, and hybrid linear models share one sizing and validation path.

    ``gib``: `parse_host_tier_gib` output (None = auto). ``min_pools``: None as
    well when the resolved size holds fewer than this many GPU pools of blocks
    (`tnd.serve`'s default when no size is given). Allocates nothing then.
    ``max_copy_per_step``: staging rows (int for every space, or a dict); None
    sizes them from the pool (`stage_rows`, with the A/B variables of
    `stage_overrides`). Host memory is reserved here and pinned on first use
    unless ``lazy_pin`` is False. ``share``: processes on this node that size a
    tier at the same time (`resolve_host_tier_bytes`). ``session_tokens``: the
    tokens of every session the engine can hold at its real length
    (`session_host_tokens`); an auto size keeps only what of them the GPU pool
    cannot, so the tier stops growing once those sessions fit and its LRU drops
    dead sessions instead of pinning more RAM. None: no session bound.
    ``pin_policy``: one of `PIN_POLICIES`; "start" (every slot pinned here, before
    the server reports ready) is the default since 2026-11-24.

    Window planes (`WindowPlanePolicy`): ``plane_slots`` given is used as is.
    Otherwise `host_plane_slots` sizes them from ``plane_conversations`` and
    ``tail_blocks`` (falling back to the policy's ``gpu_planes`` /
    ``tail_blocks`` or `plane_tail_blocks`).

    State checkpoint planes (`StateCheckpointPolicy`): ``plane_slots`` given is
    used as is. Otherwise `host_state_plane_slots` gives one plane slot per
    session that `AUTO_POOL_MULTIPLE` GPU pools of blocks hold at the policy's
    ``session_tokens``, and the tier carries each plane's tag with it."""
    if gib is not None and gib == 0:
        return None
    total, avail = host_memory(meminfo)
    tier_spec = host_tier_spec_for(kv_cache, model)
    spaces = tier_spec.copied_spaces()
    per_block = tier_spec.bytes_per_block()
    check_against_spec(tier_spec, spec, int(getattr(kv_cache, "block_size", 0) or 0))
    # Logical GPU blocks managed by BlockManager (excludes trailing spare/trash
    # blocks; a growable pool reports its reserved capacity here while
    # `mapped_blocks` enforces live bounds on every chunk).
    gpu_blocks = tier_spec.gpu_blocks()
    per_plane = tier_spec.bytes_per_plane()
    bs = max(1, int(getattr(kv_cache, "block_size", 0) or 1))
    policy = tier_spec.plane_policy
    tags = tier_spec.tags()
    state_planes = bool(per_plane) and isinstance(policy, StateCheckpointPolicy)
    state_tokens, state_why = (
        (int(policy.session_tokens), policy.session_why) if state_planes else (0, "")
    )
    # Plane slots: the number the tier wants before the host budget bounds them
    # (`host_plane_slots` for window planes, `host_state_plane_slots` for state).
    want_planes, conv, conv_why, tail_why = 0, 0, "", ""
    if per_plane and plane_slots is not None:
        want_planes = int(plane_slots)
    elif state_planes:
        want_planes = wanted_state_planes(state_tokens, bs, gpu_blocks)
    elif per_plane:
        conv, conv_why = plane_conversations, plane_conversations_why
        if conv is None or int(conv) <= 0:
            if isinstance(policy, WindowPlanePolicy) and policy.gpu_planes is not None:
                conv = int(policy.gpu_planes)
            else:
                conv = int(spaces["planes"][0].blocks_view().shape[0])
            conv_why = "the GPU's window planes; no conversation count was given"
        conv = max(1, int(conv))
        if tail_blocks is None and isinstance(policy, WindowPlanePolicy) and policy.tail_blocks is not None:
            tail_blocks = int(policy.tail_blocks)
            tail_why = "given by the window-plane policy"
        elif tail_blocks is not None:
            tail_why = "given by the caller"
        else:
            tail_blocks, tail_why = plane_tail_blocks()
        if tail_blocks is None:
            tail_blocks, tail_why = 0, tail_why + "; end planes only"
        want_planes = conv * (1 + int(tail_blocks))
    # The bytes an auto size aims at: blocks plus the planes it wants; the planes
    # come on top of the block aim. The blocks are AUTO_POOL_MULTIPLE GPU pools,
    # or, when a session bound is given and needs more, what of those sessions
    # the GPU pool cannot hold; the host room bounds both, and the session rule
    # below shrinks the size when the sessions need less. The pool multiple used
    # to cap the session bound as well, and that cost gpt-oss its c256 cell (run
    #, 1x H100): 8 pools held 3.04 M tokens, the 256 sessions
    # needed about 4.5 M, returning turns hit the cache 13.4 % of the time (85.6 %
    # at c64), and TND fell from +41 % to -16.5 % requests against vLLM while
    # 1.36 TB of RAM stayed free.
    block_target = AUTO_POOL_MULTIPLE * gpu_blocks * per_block
    if gib is None and session_tokens is not None:
        block_target = max(block_target,
                           session_overflow_blocks(session_tokens, gpu_blocks, bs) * per_block)
    plane_target = want_planes * per_plane
    nbytes = resolve_host_tier_bytes(gib, mem_total=total, mem_available=avail,
                                     auto_cap=block_target + plane_target, share=share)
    logger.info("kv host tier: size %.2f GiB set by %s", nbytes / GIB,
                host_tier_size_reason(gib, mem_total=total, mem_available=avail,
                                      auto_cap=block_target + plane_target, share=share))
    if min_pools and nbytes < min_pools * gpu_blocks * per_block:
        logger.info("kv host tier off: %.1f GiB of host room holds under %g GPU pool(s) "
                    "(%.1f GiB each)", nbytes / GIB, min_pools, gpu_blocks * per_block / GIB)
        return None
    if gib is None and session_tokens is not None:
        need_blocks = session_overflow_blocks(session_tokens, gpu_blocks, bs)
        if need_blocks <= 0:
            logger.info("kv host tier off: the sessions' %d tokens fit the %d-token GPU pool",
                        int(session_tokens), gpu_blocks * bs)
            return None
        if state_planes and plane_slots is None:
            # one plane per session the overflowing blocks hold, never more than aimed at
            need_planes = min(want_planes, -(-need_blocks // session_blocks(state_tokens, bs)))
            need = int(need_blocks * per_block + need_planes * per_plane)
        else:
            need = int(need_blocks * per_block + plane_target)
        if need < nbytes:
            logger.info("kv host tier: sized from sessions, not from free RAM: %d session tokens "
                        "- %d GPU pool tokens = %d blocks = %.1f GiB (host room %.1f GiB)",
                        int(session_tokens), gpu_blocks * bs, need_blocks, need / GIB,
                        nbytes / GIB)
            nbytes = need
    if state_planes and plane_slots is None:
        # A hit resumes at the end of a session's prompt, where its one plane was saved,
        # and only with the blocks before it. One plane per session the blocks hold.
        plane_slots, _, bound = host_state_plane_slots(state_tokens, bs, gpu_blocks, nbytes,
                                                       per_plane, per_block)
        logger.info("kv host tier: %d state-checkpoint plane slots = max(1, min(wanted %d = %d "
                    "pools x %d GPU blocks // %d blocks a session of %d tokens (%s), bound %d = "
                    "%.2f GiB of host room // (%.1f MiB a plane + %d blocks x %d B))); the block "
                    "slots get the rest; the %d-pool cap and the host reserve max(16 GiB, 20 %% "
                    "of RAM) are UNMEASURED",
                    plane_slots, want_planes, AUTO_POOL_MULTIPLE, gpu_blocks,
                    session_blocks(state_tokens, bs), state_tokens, state_why, bound,
                    nbytes / GIB, per_plane / 2**20, session_blocks(state_tokens, bs), per_block,
                    AUTO_POOL_MULTIPLE)
    elif per_plane and plane_slots is None:
        # A hit resumes only at a block whose plane is on the GPU or the host.
        # The engine keeps end and tail planes on the host's live list
        # (BlockManager::host_spill_plane): one group of 1 + tail planes per
        # conversation. The planes are taken first, never scaled against the
        # block aim; the block slots get the rest of the room. The
        # per-conversation count is UNMEASURED as a host value: no served run
        # has compared plane slot counts yet.
        plane_slots, _, bound = host_plane_slots(conv, int(tail_blocks), nbytes, per_plane,
                                                  per_block)
        logger.info("kv host tier: %d plane slots = max(1, min(max(%d conversations (%s) x (1 + "
                    "%d tail planes a conversation, %s) = %d, one per %d block slots = %d), bound "
                    "%d = %.2f GiB of host room // (%d B a plane + %d B a block))); the block "
                    "slots get the rest; the per-conversation rule is UNMEASURED",
                    plane_slots, conv, conv_why, int(tail_blocks), tail_why, want_planes,
                    PLANE_EVERY, plane_slots_per_blocks(nbytes, per_plane, per_block), bound,
                    nbytes / GIB, per_plane, per_block)
    plane_bytes = per_plane * int(plane_slots or 0)
    slots = host_slots_for(max(0, nbytes - plane_bytes), per_block)
    if slots <= 0:
        logger.warning("kv host tier off: %.2f GiB of host RAM holds no %.2f MiB block",
                       nbytes / GIB, per_block / 2**20)
        return None
    host = {"blocks": slots}
    if per_plane and plane_slots:
        host["planes"] = int(plane_slots)
    if max_copy_per_step is None:
        per = {"blocks": per_block}
        pool_bytes = gpu_blocks * per_block
        if "planes" in host:
            per["planes"] = per_plane
            gpu_planes = (int(policy.gpu_planes)
                          if isinstance(policy, WindowPlanePolicy) and policy.gpu_planes is not None
                          else int(spaces["planes"][0].blocks_view().shape[0]))
            pool_bytes += gpu_planes * per_plane
        max_copy_per_step = stage_rows(per, pool_bytes, stage_overrides())
        logger.info("kv host tier: staging %s rows = %.1f MiB GPU, %.2f %% of the %.2f GiB pool",
                    max_copy_per_step, staging_bytes(per, max_copy_per_step) / 2**20,
                    100.0 * staging_bytes(per, max_copy_per_step) / max(1, pool_bytes),
                    pool_bytes / GIB)
    # A growable pool (`tnd.kv_growth.KvSpace`) is shaped for its capacity;
    # `_check_chunk` checks how many blocks have memory on every chunk.
    mapped_blocks = tier_spec.mapped_blocks
    if mapped_blocks is None:
        space = getattr(kv_cache, "space", None)
        if getattr(space, "blocks", None) is not None:
            mapped_blocks = lambda: space.blocks
    return KVHostTier(spaces, host, max_copy_per_step=max_copy_per_step, device=device,
                      pin_host=pin_host, lazy_pin=lazy_pin, gpu=gpu,
                      mapped_blocks=mapped_blocks, pin_policy=pin_policy,
                      tags=tags if state_planes else None)


def spill_bounds(tier: KVHostTier) -> tuple[int, int]:
    """``(block bound, plane bound)`` per step for the C++ core. No bound in
    practice: the host slot counts, which no step can exceed (every slot it
    names is pinned until the hand-over). The runner copies any list in
    staging-sized chunks, so a bound would only drop spills
    (the 64-spill bound cut turn-2 hits from 98.2 % to 58.9 % in a replay). ``TND_KV_HOST_MAX_SPILL`` /
    ``TND_KV_HOST_PLANE_MAX_SPILL`` set a bound for an A/B run."""
    b = int(os.environ.get("TND_KV_HOST_MAX_SPILL", "0") or 0)
    p = int(os.environ.get("TND_KV_HOST_PLANE_MAX_SPILL", "0") or 0)
    return (b if b > 0 else max(1, tier.host_slots("blocks")),
            p if p > 0 else max(1, tier.host_slots("planes")))


def enable_on_engine(core, tier: KVHostTier, max_spill_per_step: int | None = None,
                     arm: str = "start") -> bool:
    """Tell the C++ engine (``EngineCore``) how many host slots exist. ``arm``
    "start": on now, every eviction spills; "gate": on now, an eviction spills
    while the spill is expected to pay (``set_host_spill_gate``); "demand": on at the first KvDemand
    check that finds demand above the pool (``arm_host_tier_on_demand``). An
    engine without the binding leaves the tier idle."""
    name = "arm_host_tier_on_demand" if arm == "demand" else "enable_host_tier"
    fn = getattr(core, name, None)
    if fn is None:
        logger.warning("kv host tier: this engine has no %s binding; the tier "
                       "is allocated but the scheduler will not use it", name)
        return False
    bound, pbound = spill_bounds(tier)
    if max_spill_per_step:
        bound = int(max_spill_per_step)
    # Plane slots are always passed: the core reads a missing count as "as many as
    # the block slots" (-1), and a dense model has none.
    try:
        fn(tier.host_slots("blocks"), bound, tier.host_slots("planes"), pbound)
    except TypeError:   # an engine built before the plane bound
        fn(tier.host_slots("blocks"), bound, tier.host_slots("planes"))
    if arm == "gate":
        gate = getattr(core, "set_host_spill_gate", None)
        if gate is None:
            logger.warning("kv host tier: this engine has no set_host_spill_gate binding; "
                           "every eviction spills (the start arm)")
        else:
            gate(True)
    return True


def stage_overrides() -> dict[str, int]:
    """Staging rows asked for by environment (A/B only):
    TND_KV_HOST_TIER_STAGE_BLOCKS, TND_KV_HOST_TIER_STAGE_PLANES. Unset: none,
    `stage_rows` sizes them from the pool."""
    out = {}
    for name, var in (("blocks", "TND_KV_HOST_TIER_STAGE_BLOCKS"),
                      ("planes", "TND_KV_HOST_TIER_STAGE_PLANES")):
        raw = os.environ.get(var)
        if raw:
            v = int(raw)
            if v <= 0:
                raise ValueError(f"{var}={v}: need > 0")
            out[name] = v
    return out


def default_max_spill_per_step():
    """Staging rows from TND_KV_HOST_TIER_STAGE_BLOCKS, or None (sized from the
    pool by `build_host_tier`)."""
    return stage_overrides().get("blocks")
