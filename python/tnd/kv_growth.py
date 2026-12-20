"""A KV pool that grows into memory proven free, without moving.

`KvSpace` owns every array of one KV pool that has a block axis: the K/V cache,
and on DeepSeek-V4 the window, the entry and indexer pools and the compressor
state. Each array is shaped for `capacity` blocks and gets one reserved address
range of that size. Physical memory is mapped only for the first `blocks` blocks
of every slab, plus a fixed tail past the capacity (V4's trash block). `grow`
maps more at the end of each slab. The tensor's address never changes, so
captured CUDA graphs and every kernel pointer stay valid.

`Grower` is the policy. At the first step and every `every` steps it reads free
memory. It grows the pool into what is free beyond what one prompt step needs,
and caps the prompt rows per step at what free memory can carry. What it keeps
free depends on who chose `gpu_memory_utilization`:

* the operator, or a server whose collectives allocate after startup (EP, TP):
  the measured margin of one prompt step AND the GPU share outside
  `gpu_memory_utilization`;
* nobody (auto-config chose it): only the measured margin of one prompt step
  (`tnd.memory_probe.step_margin`).

Either way the server grows once, right after the last graph capture and before
the first request (`Grower.settle`), and the allocator's cache never pays for the
margin (`Grower._room`).

The arithmetic runs without CUDA (tests/test_kv_growth.py). The mapping goes
through libtnd_alloc's `tnd_vmm_arena_*` (csrc/alloc/tnd_alloc_c_api.h).
"""
from __future__ import annotations

import ctypes
import logging
import math
import os
import weakref
from dataclasses import dataclass

import torch

logger = logging.getLogger(__name__)

GIB = float(1 << 30)


def kv_full(space, shape, axis: int, dtype, device, fill=0, unit: int = 1) -> torch.Tensor:
    """A KV array: from ``space`` when the pool can grow, else plain torch
    (``space`` None, the fixed pool). ``axis``: the block axis; ``unit``: entries
    per block along it (the V4 window: ``block_size`` slots)."""
    if space is not None:
        return space.tensor(shape, axis, dtype, fill=fill, unit=unit)
    if fill == 0:
        return torch.zeros(shape, dtype=dtype, device=device)
    return torch.full(shape, fill, dtype=dtype, device=device)


# --- the mapping library ------------------------------------------------------

class _Cai:
    """A device range as ``__cuda_array_interface__``, so torch wraps it without
    copying. Lives as long as the tensor wrapping it."""

    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,), "typestr": "|u1", "data": (ptr, False),
            "version": 3, "strides": None,
        }


class _CommitStats(ctypes.Structure):
    """``tnd_vmm_commit_stats`` (csrc/alloc/tnd_alloc_c_api.h): 4 x uint64, 32 bytes."""
    _fields_ = [("granules", ctypes.c_uint64), ("create_ns", ctypes.c_uint64),
                ("map_ns", ctypes.c_uint64), ("set_access_ns", ctypes.c_uint64)]


class VmmLib:
    """ctypes binding of ``tnd_vmm_arena_*`` in libtnd_alloc.so."""

    def __init__(self, path: str):
        lib = ctypes.CDLL(path)
        lib.tnd_vmm_arena_reserve.argtypes = [
            ctypes.c_int, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_size_t)]
        lib.tnd_vmm_arena_reserve.restype = ctypes.c_int
        lib.tnd_vmm_arena_commit.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
        lib.tnd_vmm_arena_commit.restype = ctypes.c_int
        lib.tnd_vmm_arena_release.argtypes = [ctypes.c_void_p]
        lib.tnd_vmm_arena_release.restype = None
        # Added after the three above: a libtnd_alloc.so without it still maps.
        self._stats = None
        if hasattr(lib, "tnd_vmm_arena_commit_stats"):
            lib.tnd_vmm_arena_commit_stats.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(_CommitStats)]
            lib.tnd_vmm_arena_commit_stats.restype = ctypes.c_int
            self._stats = lib.tnd_vmm_arena_commit_stats
        # Added 2026-11-23 (one driver allocation per run of granules): absent in
        # an older libtnd_alloc.so, which then logs no run count.
        self._runs = None
        if hasattr(lib, "tnd_vmm_arena_commit_runs"):
            lib.tnd_vmm_arena_commit_runs.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
            lib.tnd_vmm_arena_commit_runs.restype = ctypes.c_int
            self._runs = lib.tnd_vmm_arena_commit_runs
        self._lib = lib

    def reserve(self, device: torch.device, nbytes: int) -> tuple[int, int]:
        base, gran = ctypes.c_void_p(), ctypes.c_size_t()
        rc = self._lib.tnd_vmm_arena_reserve(_index(device), nbytes, ctypes.byref(base),
                                            ctypes.byref(gran))
        if rc:
            raise OSError(rc, f"tnd_vmm_arena_reserve({nbytes}): {os.strerror(rc)}")
        return int(base.value), int(gran.value)

    def commit(self, base: int, offset: int, nbytes: int) -> None:
        rc = self._lib.tnd_vmm_arena_commit(base, offset, nbytes)
        if rc:
            raise OSError(rc, f"tnd_vmm_arena_commit: {os.strerror(rc)}")

    def commit_stats(self, base: int) -> tuple[int, int, int, int] | None:
        """``(granules, create_ns, map_ns, set_access_ns)``: the granules the arena at
        ``base`` has backed since it was reserved, and the driver time spent in
        cuMemCreate, cuMemMap and cuMemSetAccess doing it. None when libtnd_alloc.so
        predates ``tnd_vmm_arena_commit_stats``, or does not know ``base``."""
        if self._stats is None:
            return None
        st = _CommitStats()
        if self._stats(base, ctypes.pointer(st)):
            return None
        return int(st.granules), int(st.create_ns), int(st.map_ns), int(st.set_access_ns)

    def commit_runs(self, base: int) -> int | None:
        """The driver allocations (runs of granules, csrc/alloc/vmm_backing_runs.h) the
        arena at ``base`` has made since it was reserved. None when libtnd_alloc.so
        predates ``tnd_vmm_arena_commit_runs`` or does not know ``base``."""
        if self._runs is None:
            return None
        n = ctypes.c_uint64()
        if self._runs(base, ctypes.byref(n)):
            return None
        return int(n.value)

    def wrap(self, base: int, nbytes: int, device: torch.device) -> torch.Tensor:
        # torch asks the driver which device owns ``base``; an unmapped address
        # answers "host memory" and torch refuses it. Back the first granule
        # (a no-op when the first blocks already cover it).
        self.commit(base, 0, 1)
        cai = _Cai(base, nbytes)
        # Unmapped when the last tensor over the range dies. No finalizer at
        # exit: the driver frees everything with the process.
        f = weakref.finalize(cai, self._release, base, device)
        f.atexit = False
        return torch.as_tensor(cai, device=device)

    def _release(self, base: int, device: torch.device) -> None:
        try:
            torch.cuda.synchronize(device)
        except Exception:  # noqa: BLE001 -- a dead context frees the range itself
            pass
        self._lib.tnd_vmm_arena_release(base)


def _index(device) -> int:
    d = torch.device(device)
    return d.index if d.index is not None else torch.cuda.current_device()


def load_vmm_lib() -> VmmLib | None:
    """The binding, or None when libtnd_alloc.so is missing or predates the
    ``tnd_vmm_arena_*`` entry points."""
    from tnd.vmm_allocator import _find_libtnd_alloc
    path = _find_libtnd_alloc()
    if path is None:
        return None
    try:
        return VmmLib(str(path))
    except (OSError, AttributeError) as e:
        logger.info("KV growth: %s has no tnd_vmm_arena_* (%s)", path, e)
        return None


# --- the space ----------------------------------------------------------------

@dataclass
class _Array:
    """One array of the pool, laid out as ``slabs`` slabs of ``slab`` bytes.
    Block b of slab k starts at byte ``k * slab + b * block_bytes``; ``tail``
    bytes from ``k * slab + tail_at`` are mapped from the start (past the
    capacity)."""
    base: int
    slabs: int
    slab: int
    block_bytes: int
    tail_at: int
    tail: int
    view: torch.Tensor
    axis: int
    per: int            # entries along the axis per block
    fill: object


def _granules(a: _Array, n: int, g: int) -> int:
    """Granules array ``a`` has mapped with ``n`` blocks: every slab's first ``n``
    blocks and its tail, each rounded out to granules, overlaps counted once
    (two neighbouring slabs can share a granule)."""
    spans = []
    for k in range(a.slabs):
        o = k * a.slab
        if n:
            spans.append((o // g, -(-(o + n * a.block_bytes) // g)))
        if a.tail:
            spans.append(((o + a.tail_at) // g, -(-(o + a.tail_at + a.tail) // g)))
    spans.sort()
    total, end = 0, -1
    for lo, hi in spans:
        if lo >= end:
            total += hi - lo
        elif hi > end:
            total += hi - end
        end = max(end, hi)
    return total


class KvSpace:
    """Every growable array of one KV pool: shaped for ``capacity`` blocks,
    mapped for ``blocks`` of them."""

    def __init__(self, capacity: int, blocks: int, device, lib):
        if not 0 <= blocks <= capacity:
            raise ValueError(f"blocks={blocks} must be within capacity={capacity}")
        self.capacity = int(capacity)
        self.blocks = int(blocks)
        self.device = torch.device(device)
        self.lib = lib
        self.granule = 0
        self.arrays: list[_Array] = []
        self._timed = (0, 0, 0, 0)  # the library's totals at the last `log_map_timing`
        self._runs_timed = 0        # driver allocations at the last `log_map_timing`

    def tensor(self, shape, axis: int, dtype, fill=0, unit: int = 1) -> torch.Tensor:
        """A full-shape tensor over a fresh reservation; ``shape[axis]`` is
        ``capacity * unit`` plus a tail. The first ``blocks`` blocks and the
        tail of every slab are mapped and set to ``fill``."""
        shape = tuple(int(d) for d in shape)
        tail_n = shape[axis] - self.capacity * unit
        if tail_n < 0:
            raise ValueError(f"axis {axis} of {shape} holds fewer than capacity "
                             f"{self.capacity} x {unit} entries")
        elem = torch.empty(0, dtype=dtype).element_size()
        row = elem
        for d in shape[axis + 1:]:
            row *= d
        slabs = 1
        for d in shape[:axis]:
            slabs *= d
        slab = shape[axis] * row
        nbytes = slabs * slab
        base, gran = self.lib.reserve(self.device, nbytes)
        if self.granule and gran != self.granule:
            raise RuntimeError(f"granularity changed from {self.granule} to {gran}")
        self.granule = gran
        flat = self.lib.wrap(base, -(-nbytes // gran) * gran, self.device)
        view = flat.view(dtype)[: nbytes // elem].view(shape)
        a = _Array(base=base, slabs=slabs, slab=slab, block_bytes=unit * row,
                   tail_at=self.capacity * unit * row, tail=tail_n * row,
                   view=view, axis=axis, per=unit, fill=fill)
        for k in range(slabs):
            o = k * slab
            if a.tail:
                self.lib.commit(base, o + a.tail_at, a.tail)
            if self.blocks:
                self.lib.commit(base, o, self.blocks * a.block_bytes)
        if a.tail:
            _fill(view.narrow(axis, self.capacity * unit, tail_n), fill)
        if self.blocks:
            _fill(view.narrow(axis, 0, self.blocks * unit), fill)
        self.arrays.append(a)
        return view

    def mapped_bytes(self, n: int | None = None) -> int:
        """Bytes mapped with ``n`` blocks (default: now)."""
        n = self.blocks if n is None else int(n)
        return sum(_granules(a, n, self.granule) for a in self.arrays) * self.granule

    def fit(self, nbytes: int) -> int:
        """The most blocks (from ``blocks`` up to ``capacity``) whose mapping
        fits in ``nbytes`` bytes in all."""
        lo, hi = self.blocks, self.capacity
        if self.mapped_bytes(lo) > nbytes:
            return lo
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.mapped_bytes(mid) <= nbytes:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def grow(self, n: int) -> None:
        """Map blocks ``blocks .. n - 1`` of every array and set them to the
        array's fill value. The tensors and their addresses do not change."""
        n, old = int(n), self.blocks
        if n <= old:
            return
        if n > self.capacity:
            raise ValueError(f"cannot grow past the capacity: {n} > {self.capacity}")
        for a in self.arrays:
            for k in range(a.slabs):
                self.lib.commit(a.base, k * a.slab + old * a.block_bytes,
                                (n - old) * a.block_bytes)
        # The arrays were made inside the runner's inference mode, and an in-place
        # write to an inference tensor outside it raises. `Grower.settle` runs from
        # the server's startup, outside any forward.
        with torch.inference_mode():
            for a in self.arrays:
                _fill(a.view.narrow(a.axis, old * a.per, (n - old) * a.per), a.fill)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.blocks = n

    def log_map_timing(self) -> None:
        """Log what the driver's mapping calls cost since the last call (or since the
        space was made): granules backed, the time in cuMemCreate, cuMemMap and
        cuMemSetAccess, and the mean per granule. The library keeps one counter set per
        array; this sums them. Logs nothing when no granule was backed since, or when
        the library has no counters (an older libtnd_alloc.so, or a test's fake).

        With a library that counts them, the line also names the driver allocations
        (runs of granules) the granules took: one per granule before 2026-11-23,
        up to 512 granules (1 GiB) per run since (csrc/alloc/vmm_backing_runs.h)."""
        stats = getattr(self.lib, "commit_stats", None)
        if stats is None:
            return
        total = [0, 0, 0, 0]
        for a in self.arrays:
            s = stats(a.base)
            if s is None:
                return
            for i, v in enumerate(s):
                total[i] += v
        granules, create, map_, access = (t - p for t, p in zip(total, self._timed))
        self._timed = tuple(total)
        runs_of = getattr(self.lib, "commit_runs", None)
        runs_now = None
        if runs_of is not None:
            per = [runs_of(a.base) for a in self.arrays]
            runs_now = None if any(r is None for r in per) else sum(per)
        runs = None
        if runs_now is not None:
            runs, self._runs_timed = runs_now - self._runs_timed, runs_now
        if granules <= 0:
            return
        spent = create + map_ + access
        logger.info("KV map timing: %d granules%s in %.3f s (%.2f ms/granule): create %.3f s, "
                    "map %.3f s, set_access %.3f s",
                    granules, f" ({runs} driver allocations)" if runs is not None else "",
                    spent / 1e9, spent / 1e6 / granules, create / 1e9, map_ / 1e9,
                    access / 1e9)


def _fill(t: torch.Tensor, value) -> None:
    if value == 0:
        t.zero_()
    else:
        t.fill_(value)


# --- the policy ---------------------------------------------------------------

def growth_bytes(free: int, cached: int, total: int, util: float, transient: int) -> int:
    """Bytes the pool may still map (plan §4.3): free device memory, less the
    part of the prompt-step transient the allocator's cache cannot hold, less
    the share of the GPU outside the budget. Negative: nothing.

    `Grower._room` passes ``cached=0`` since 2026-11-23: after a release the
    cache is graph-pool memory an eager prompt step cannot use."""
    return int(free - max(0, transient - cached) - total * (1.0 - util))


def kv_growth_keeps_util_share(args, env=None) -> tuple[bool, str]:
    """``(keep, why)``: whether the KV pool, once every graph is captured, keeps the GPU
    share outside ``gpu_memory_utilization`` free (`Grower`). ``args`` needs
    ``gpu_memory_utilization`` (None when nobody gave one) and may carry
    ``expert_parallel_size`` / ``tensor_parallel_size``.

    The share is there for what startup cannot measure. After the last capture the only
    thing a one-GPU server still allocates is one prompt step's transient, and that was
    measured (`tnd.memory_probe.step_margin`). So the share is kept only when:

    * the operator set ``--gpu-memory-utilization``: it is then a cap (another process may
      own the rest of the GPU). A value the auto-config plan added is not the operator's:
      ``tnd-serve`` lists the flags it added in ``TND_AUTOCONFIG_ARGS``;
    * expert or tensor parallelism: their collectives may allocate buffers after startup,
      and that memory is not measured.

    On one B200 (V4-Flash, ``--model`` only) the share is 8.92 GiB of 178.35."""
    env = os.environ if env is None else env
    from tnd.config import ep_world_size, tp_world_size
    ep = max(int(getattr(args, "expert_parallel_size", 1) or 1), ep_world_size())
    tp = max(int(getattr(args, "tensor_parallel_size", 1) or 1), tp_world_size())
    if ep > 1 or tp > 1:
        return True, (f"{'EP' if ep > 1 else 'TP'} {max(ep, tp)}: collective buffers allocated "
                      f"after startup are not measured")
    util = getattr(args, "gpu_memory_utilization", None)
    planned = {s.strip() for s in str(env.get("TND_AUTOCONFIG_ARGS", "")).split(",") if s.strip()}
    if util is not None and "gpu-memory-utilization" not in planned:
        return True, f"gpu_memory_utilization {util} was set by the operator"
    return False, ("gpu_memory_utilization chosen by auto-config" if util is not None
                   else "no gpu_memory_utilization given")


def first_map_blocks(blocks: int, setup_bytes: int, block_bytes: int, keep_util_share: bool) -> int:
    """Blocks to map before the serving graphs are captured, of the ``blocks`` the
    memory probe priced.

    The probe prices the captures at ``setup_bytes``, measured on its small pool.
    When the pool keeps the GPU share outside ``util`` (EP, TP, an operator's util),
    nothing past that share is free, so captures that take more than the price come
    out of the one prompt step `Grower.settle` must keep. On 4x B300 EP4 the
    captures took 1.5 GiB over their 13.39 GiB price: 5.69 GiB of prompt room was
    left where a 16,384-row step needs 7.26 GiB. So under the kept share the first
    map leaves the captures' price unmapped once more, and settle maps what is free
    beyond one prompt step and the share after the last capture. Mapping is one
    driver allocation per run of up to 1 GiB (csrc/alloc/vmm_backing_runs.h), so
    the second map costs seconds. Without the share, settle may grow into the share
    and the probe's count stands. At least one block."""
    blocks = int(blocks)
    if not keep_util_share or setup_bytes <= 0 or block_bytes <= 0:
        return blocks
    return max(1, blocks - -(-int(setup_bytes) // int(block_bytes)))


def measured_growth_bytes(free: int, keep: int) -> int:
    """Bytes the pool may still map when nothing outside the budget is kept:
    free device memory less ``keep``, the measured margin of one prompt step (`tnd.memory_probe.step_margin`).

    The allocator's cache is NOT counted towards ``keep``. After a release it is
    mostly free blocks inside CUDA-graph pools, and an eager step cannot allocate
    from a graph pool. Negative: nothing."""
    return int(free - keep)


#: The prompt budget per step from the memory the KV pool leaves
#: (the dynamic prompt budget):
#: rungs of this many rows, from `budget_floor_rows` up to the probe's rows.
BUDGET_RUNG_ROWS = 2048


def dynamic_budget_on(env=None) -> bool:
    """``TND_PROMPT_BUDGET_DYNAMIC`` (default on): the engine picks each step's prompt
    rows from the memory the KV pool leaves, and the pool may grow into the prompt
    step's margin, down to the floor rung (`Grower.attach_budget`). ``0``: the
    budget fixed at startup, and the pool never grows into that margin."""
    env = os.environ if env is None else env
    return str(env.get("TND_PROMPT_BUDGET_DYNAMIC", "1")) != "0"


def budget_floor_rows(top_rows: int, env=None) -> int:
    """The prompt rows per step the KV growth must always leave room for when no step
    price exists: ``TND_PROMPT_BUDGET_FLOOR`` when set, else half the startup budget, at
    least one rung. 1x B200, V4-Flash: 8,192 of 16,384 (16,384 against 8,192 measured
    +5 % on the no-cache cell at c32 and +7.5 % at c128, 2026-11-22). A server that has
    the start-up step-price table takes `priced_floor_rows` instead
    (`Grower.set_step_price`); this half is the floor until the table arrives and the
    floor of a model that has none."""
    env = os.environ if env is None else env
    raw = env.get("TND_PROMPT_BUDGET_FLOOR")
    floor = int(raw) if raw else int(top_rows) // 2
    return max(BUDGET_RUNG_ROWS, min(int(top_rows), floor))


#: The floor rung when no step price exists (`Grower.attach`'s ``no_price_floor``):
#: half the startup budget (`budget_floor_rows`; measured on V4-Flash), or the top rung.
NO_PRICE_FLOOR_HALF = "half"
NO_PRICE_FLOOR_TOP = "top"
NO_PRICE_FLOORS = (NO_PRICE_FLOOR_HALF, NO_PRICE_FLOOR_TOP)

_TOP_WHY = ("the top rung, a hybrid linear-attention model's chunk is not halved without a price "
            "(1x H200, Qwen3.6-35B-A3B: the 2026-12-15 run had 8,192 rows 10-14 % cheaper per "
            "prompt token than 4,096; the 2026-12-16 run ran 4,096 rows for want of an 8,192 "
            "price: 21.9k fresh prompt tok/s at c128, vLLM 47.2k with 8,192-row chunks)")


def no_price_floor_rows(top_rows: int, mode: str = NO_PRICE_FLOOR_HALF) -> tuple[int, str]:
    """``(floor rows, why)``: the floor when no step price exists to choose it.

    ``"half"``: `budget_floor_rows` (the env value is not read: `Grower._choose_floor` has
    taken it already), the floor measured on DeepSeek-V4-Flash, 1x B200. ``"top"``: the top
    rung, for a hybrid linear-attention model (Qwen3.6): its 8,192-row chunk is the faster one
    where a price exists, so KV growth does not cut it for want of one. A mode other than
    these raises ``ValueError``. Neither is above ``top_rows``: `budget_floor_rows` never goes
    below one rung (2,048), so a ladder topped under it takes its top."""
    if mode == NO_PRICE_FLOOR_HALF:
        return min(int(top_rows), budget_floor_rows(top_rows, env={})), "half the startup budget"
    if mode == NO_PRICE_FLOOR_TOP:
        return int(top_rows), _TOP_WHY
    raise ValueError(f"no_price_floor must be one of {NO_PRICE_FLOORS}, not {mode!r}")


def _usable_ms(ms) -> float | None:
    """``ms`` as a float when it is a finite positive step time, else None."""
    try:
        v = float(ms)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) and v > 0 else None


def priced_floor_rows(ladder, top_rows: int, step_ms, pool_bytes: int,
                      no_price_floor: str = NO_PRICE_FLOOR_HALF) -> tuple[int, str]:
    """``(floor rows, reason)``: the smallest prompt chunk the KV growth may cut the step to,
    from the measured price of a step, so growth never trades a chunk that is measurably
    faster for a small gain in KV.

    ``ladder``: ``[(rows, bytes)]`` as `budget_ladder` returns it, ``top_rows`` its top rung.
    ``step_ms(rows)``: the measured ms of a step with that many prompt tokens (None where
    unpriced). ``pool_bytes``: the mapped KV pool.

    For each rung ``r`` below the top, walking down from it:

    * ``loss(r) = (step_ms(r) / r) / (step_ms(top) / top) - 1``: the extra time each prompt
      token takes at ``r`` rows;
    * ``gain(r) = (bytes(top) - bytes(r)) / pool_bytes``: the KV that cutting the step to ``r``
      frees, as a share of the pool.

    The floor is the lowest rung reached while ``loss <= gain``; the walk stops at the first
    rung where the loss is larger, or where the rung has no price. No rung passes: the top.
    1x H200, Qwen3.6-35B-A3B (2026-12-15, build d9cf641): the half-budget
    floor cut the chunk from 8,192 to 4,096 rows for 0.37 GiB (+1.5 % of the pool) while the
    start-up price table had 8,192 rows 10-14 % cheaper per prompt token than 4,096. With
    that loss against that gain the walk stops at once and keeps 8,192.

    No ladder, no pool size or no price at the top rung: `no_price_floor_rows` for
    ``no_price_floor`` (``"half"``, half the budget, by default; ``"top"``, the top rung, for a
    hybrid linear-attention model), and a reason that says why. The floor is a rung, never
    below `BUDGET_RUNG_ROWS` and never above ``top_rows``."""
    top = int(top_rows)
    rungs = sorted((int(r), int(b)) for r, b in ladder if 0 < int(r) <= top)
    fallback, fallback_why = no_price_floor_rows(top, no_price_floor)
    if not rungs or int(pool_bytes) <= 0:
        return fallback, f"no ladder or pool size to price a floor: {fallback_why}"
    top_rung, top_bytes = rungs[-1]
    top_ms = _usable_ms(step_ms(top_rung))
    if top_ms is None:
        return fallback, f"no step price at the {top_rung}-row top rung: {fallback_why}"
    top_cost = top_ms / top_rung
    floor = top_rung
    reason = f"{top_rung} rows is the only rung"
    for rows, nbytes in reversed(rungs[:-1]):
        ms = _usable_ms(step_ms(rows))
        if ms is None:
            reason = f"stopped at the {rows}-row rung: no step price there"
            break
        loss = (ms / rows) / top_cost - 1.0
        gain = (top_bytes - nbytes) / float(pool_bytes)
        if loss > gain:
            reason = (f"stopped at the {rows}-row rung: each prompt token takes {100 * loss:.1f} % "
                      f"more time than at {top_rung} rows, and the {rows}-row step frees "
                      f"{100 * gain:.1f} % of the KV pool")
            break
        floor = rows
        reason = (f"every rung down to {rows} rows: at {rows} rows each prompt token takes "
                  f"{100 * loss:.1f} % more time than at {top_rung} rows, and the step frees "
                  f"{100 * gain:.1f} % of the KV pool")
    return min(top, max(BUDGET_RUNG_ROWS, floor)), reason


def budget_ladder(top_rows: int, extra_rows: int, margin) -> list[tuple[int, int]]:
    """``[(rows, bytes)]``: every rung of `BUDGET_RUNG_ROWS` up to ``top_rows`` (which
    is a rung too), with the bytes a step of that many prompt rows needs free:
    ``margin(rows, rows + extra_rows)``, the measured step margin
    (`tnd.memory_probe.step_margin`; ``extra_rows``: the decode rows a step carries
    beside the prompt)."""
    top = int(top_rows)
    rows = list(range(BUDGET_RUNG_ROWS, top, BUDGET_RUNG_ROWS)) + [top]
    return [(r, int(margin(r, r + int(extra_rows)))) for r in rows if r > 0]


class Grower:
    """Grows a `KvSpace` between steps and keeps the prompt-row cap current.

    ``probe``: step 1's `tnd.memory_probe.MemoryProbe`. ``rows``: the prompt
    rows per step to keep room for (default the probe's; fewer is the
    "grow into the reserve" arm of step 4, plan §4.3). ``set_blocks(n)``: the
    runner's block count, which bounds the ids a batch may carry. ``mem(release)``
    returns ``(free, total, cached)``, after ``synchronize`` + ``empty_cache``
    when ``release``. ``attach`` hands over the engine's ``grow(n) -> bool`` and
    ``cap(rows)``; until then the pool stays as it is.

    ``keep_util_share``: True keeps the GPU share outside ``util`` free as well;
    False keeps only the measured margin of one prompt step
    (`measured_growth_bytes`; `_room` for both). ``attach`` may change it: the server decides once
    it knows who set ``util`` (`tnd.serve.kv_growth_keeps_util_share`)."""

    every = 1024            # forward calls between checks

    def __init__(self, space: KvSpace, probe, util: float, set_blocks, mem, rows: int | None = None,
                 keep_util_share: bool = True, block_size: int = 0, step_rows: int = 0):
        from tnd.memory_probe import prefill_reserve_at, step_margin
        self.space = space
        self.probe = probe
        self.util = float(util)
        self.rows = int(rows or probe.rows)
        self.transient = prefill_reserve_at(self.rows, probe)
        self.step_rows = max(int(step_rows or 0), self.rows)
        # the probe's margin; `measured_serve_step` may raise `keep` above it
        self.margin = step_margin(self.rows, probe, self.step_rows)
        self.keep = self.margin
        self.serve_step = None  # (transient, persistent) of the serving steps, once measured
        self.keep_util_share = bool(keep_util_share)
        self.block_size = int(block_size)
        self.set_blocks = set_blocks
        self.mem = mem
        self.grow_engine = None
        self.cap_engine = None
        self.cap = None
        self.steps = 0
        self.refused = None     # estimate of the last release that bought nothing
        # the engine's prompt budget per step (`attach_budget`); None: fixed budget
        self.budget = None
        self.ladder: list = []  # [(rows, bytes)] handed to the engine (`attach_budget`)
        # the floor when no step price exists (`attach`, `no_price_floor_rows`)
        self.no_price_floor = NO_PRICE_FLOOR_HALF
        self.floor_rows = 0     # the floor rung's rows, and what it needs free (`_choose_floor`)
        self.floor_bytes = 0
        self.block_bytes = 0
        self.chunk_blocks = 1
        self.demand_grows = 0
        # bytes ``keep`` holds above the probe's top rung, added to every rung (`attach_budget`)
        self.serve_extra = 0
        self.share = 0          # bytes outside `util` the budget's room leaves (`_kept_share`)
        # What serving takes outside the pool after
        # the settle, and the room it is owed (`_grow_for_demand`, `note_capture`)
        self.held_settle = None  # device bytes outside the pool at the settle (`_held`)
        self.reserve = 0         # bytes a demand growth leaves above the floor rung
        self.capture_cost = 0    # the most device bytes one recording took while serving
        self.captures = 0        # recordings while serving that took device memory
        self.room_free = None    # free bytes of the room last handed to the engine
        self.stuck = False       # the engine was told the pool cannot grow (grow_room 0)
        self._room_args = 5      # `set_prompt_memory_room` takes the reserve (an older engine: 4)

    def measured_serve_step(self, costs) -> int:
        """Keep what the serving steps measured (`GenerationModelRunner._measure_serve_step`):
        ``costs`` holds one `tnd.memory_probe.serve_step_cost` pair per step. ``keep``
        becomes the larger of their transient and the probe's margin, plus what they left
        allocated (`tnd.memory_probe.serve_margin`). Returns the new ``keep``. Call before
        `attach`, which grows the pool beyond it."""
        from tnd.memory_probe import serve_margin
        self.keep, transient, persistent = serve_margin(self.margin, costs)
        self.serve_step = (transient, persistent)
        return self.keep

    def attach(self, grow, cap=None, keep_util_share: bool | None = None, why: str = "",
               budget=None, no_price_floor: str = NO_PRICE_FLOOR_HALF) -> None:
        """Hand over the engine. With the util share dropped the pool grows here,
        before the first request (`settle`), and with ``budget`` (the engine's
        ``set_prompt_memory_ladder`` / ``set_prompt_memory_room`` /
        ``prompt_memory_decision``) the engine then picks each step's prompt rows
        (`attach_budget`).

        ``no_price_floor``: the budget's floor rung while no step price exists
        (`no_price_floor_rows`): ``"half"`` the startup budget, or ``"top"`` for a hybrid
        linear-attention model, whose full chunk the growth then never cuts for want of a price."""
        no_price_floor_rows(self.rows, no_price_floor)      # a bad mode raises before any growth
        self.no_price_floor = no_price_floor
        self.grow_engine, self.cap_engine = grow, cap
        if keep_util_share is not None:
            self.keep_util_share = bool(keep_util_share)
        if self.keep_util_share:
            logger.info("KV growth: %d of %d blocks mapped (%.2f GiB); the pool grows now and "
                        "between steps into memory free beyond %.2f GiB for one prompt step "
                        "(%d rows) and the %.0f %% of the GPU outside the budget%s",
                        self.space.blocks, self.space.capacity, self.space.mapped_bytes() / GIB,
                        max(self.keep, self.transient) / GIB, self.rows, 100 * (1 - self.util),
                        f" ({why})" if why else "")
        else:
            served = ("" if self.serve_step is None else
                      "; serving steps: transient %.2f GiB, left allocated %.2f GiB"
                      % (self.serve_step[0] / GIB, self.serve_step[1] / GIB))
            logger.info("KV growth: %d of %d blocks mapped (%.2f GiB); the pool grows into "
                        "memory free beyond %.2f GiB, the measured margin of one step (probe: "
                        "live peak %.2f GiB at %d rows, scaled to the %d rows a step can carry, "
                        "%.2f GiB%s); the %.0f %% outside the budget is not kept%s",
                        self.space.blocks, self.space.capacity, self.space.mapped_bytes() / GIB,
                        self.keep / GIB, self.transient / GIB, self.rows, self.step_rows,
                        self.margin / GIB, served, 100 * (1 - self.util),
                        f" ({why})" if why else "")
        self.space.log_map_timing()     # the initial map, every array
        self._set_cap(self.rows)
        # Grow once now, after the last capture and before the first request, with
        # the share outside util kept or not (`_room`). Before 2026-11-23 a kept
        # share waited for step 1: on 4x B300 EP4 that growth (2,911 granules) held
        # the first step for 110.8 s on every rank.
        self.settle()
        if budget is not None and dynamic_budget_on():
            self.attach_budget(budget)

    def attach_budget(self, budget) -> None:
        """The engine picks each step's prompt rows from the memory the KV pool
        leaves (`csrc/core/prompt_memory_budget.h`). It gets the ladder of measured
        step margins, from `BUDGET_RUNG_ROWS` to the probe's rows, and the room:
        free device bytes beyond the mapped pool. When the KV the engine needs
        outgrows the pool, it sizes the step for the room left after the growth
        and asks for the growth; `tick` maps it at the next forward. The pool never
        takes the room below the floor rung (`_choose_floor`: ``TND_PROMPT_BUDGET_FLOOR``,
        else the start-up step price (`set_step_price`), and until it comes, or where it has
        none at the top rung, the no-price floor: half the budget, or the top rung for a hybrid
        model (`no_price_floor_rows`)).

        When the pool keeps the GPU share outside ``util`` (`kv_growth_keeps_util_share`:
        expert or tensor parallelism, or an operator's ``--gpu-memory-utilization``), the
        room is the free memory less that share (`_kept_share`), so neither a step nor a
        growth takes it. Before 2026-11-23 the budget was attached only without the
        share, so an EP rank kept its startup budget; under EP the ranks also take the smallest rows over the group (convoy
        wire v6, `SchedulerCore::set_group_prompt_cap`).

        Every rung also pays ``serve_extra``: what ``keep`` holds above the probe's top rung.
        ``keep`` is what the settle leaves free (`measured_serve_step`, `_settle_probe_cache`):
        the measured serving steps, whose decode rows each take logits and sampling buffers,
        and the state a start from the probe cache has not made yet. The probe's rungs price
        prompt rows only. That part does not shrink with the prompt rows, so it is the same
        on every rung, and the floor's price (`priced_floor_rows`) reads only differences
        between rungs, so the floor does not move. Before 2026-12-16 the rungs left it out, so
        a demand growth took the room down to the probe's floor rung. 1x H200, Qwen3-30B-A3B,
        the settle kept 1.47 GiB (664 decode rows beside a 1,024-token
        prompt), the floor rung was 0.14 GiB, and the growth took 1.34 GiB. Then 21 steps
        ran out of memory in 88 s (2 MiB asked, 1.69 MiB free), and the next GEMM failed
        with ``CUBLAS_STATUS_EXECUTION_FAILED``, so the server exited."""
        from tnd.memory_probe import step_margin
        extra = max(0, self.step_rows - self.rows)
        ladder = budget_ladder(self.rows, extra,
                               lambda r, sr: step_margin(r, self.probe, sr))
        self.serve_extra = max(0, int(self.keep) - int(ladder[-1][1])) if ladder else 0
        if self.serve_extra:
            ladder = [(r, b + self.serve_extra) for r, b in ladder]
        self.ladder = ladder
        floor, rule = self._choose_floor(None)
        budget.set_prompt_memory_ladder(ladder, floor)
        self.floor_rows = floor
        self.floor_bytes = self._floor_bytes(floor)
        sp = self.space
        k = min(1024, sp.capacity - sp.blocks)
        if k > 0:       # what the next blocks cost, granule rounding included
            self.block_bytes = max(1, -(-(sp.mapped_bytes(sp.blocks + k) - sp.mapped_bytes()) // k))
        else:           # a full reservation: the average
            self.block_bytes = max(1, -(-sp.mapped_bytes() // max(1, sp.blocks)))
        gib = float(os.environ.get("TND_PROMPT_BUDGET_GROW_GIB", "1") or 1)
        self.chunk_blocks = max(1, int(gib * GIB) // self.block_bytes)
        self.budget = budget
        free, total, _ = self.mem(False)
        self.share = self._kept_share(total)
        self._publish_room(free)
        room = max(0, free - self.share)
        logger.info("prompt budget per step: the engine picks %d-%d rows from the memory the "
                    "KV pool leaves (room %.2f GiB%s; a %d-row step needs %.2f GiB, the %d-row "
                    "floor %.2f GiB: %s%s); the pool may grow into that margin by %.2f GiB when "
                    "the KV it needs outgrows %d blocks, %.2f GiB at a time "
                    "(TND_PROMPT_BUDGET_DYNAMIC=0 keeps %d fixed)",
                    ladder[0][0], self.rows, room / GIB,
                    (f", the {self.share / GIB:.2f} GiB outside util {self.util:g} kept"
                     if self.share else ""),
                    self.rows, ladder[-1][1] / GIB,
                    floor, self.floor_bytes / GIB, rule,
                    (f"; every rung counts {self.serve_extra / GIB:.2f} GiB the serving steps "
                     "measured beyond the probe (decode rows, state not made yet)"
                     if self.serve_extra else ""),
                    max(0, room - self.floor_bytes) / GIB,
                    sp.blocks, self.chunk_blocks * self.block_bytes / GIB, self.rows)

    def _floor_bytes(self, floor: int) -> int:
        """What a step of the ``floor`` rung needs free: the bytes of the smallest rung at or
        above it, the top rung's when it is above them all (as the engine reads the ladder)."""
        return next((b for r, b in self.ladder if r >= floor), self.ladder[-1][1])

    def _choose_floor(self, step_ms) -> tuple[int, str]:
        """``(floor rows, rule)``: the rung the pool's growth must leave room for, and what
        chose it, in this order: ``TND_PROMPT_BUDGET_FLOOR`` when set, else the start-up step
        price (`priced_floor_rows`, when ``step_ms`` is given), else the no-price floor
        (`no_price_floor_rows`: half the budget, or the top rung for a hybrid model)."""
        raw = os.environ.get("TND_PROMPT_BUDGET_FLOOR")
        if raw:
            return budget_floor_rows(self.rows), f"TND_PROMPT_BUDGET_FLOOR={raw}"
        if step_ms is not None:
            rows, why = priced_floor_rows(self.ladder, self.rows, step_ms,
                                          self.space.mapped_bytes(), self.no_price_floor)
            return rows, f"start-up step price, {why}"
        rows, why = no_price_floor_rows(self.rows, self.no_price_floor)
        return rows, f"{why}, no step price yet"

    def set_step_price(self, step_ms) -> int | None:
        """Re-derive the floor rung from the start-up step-price table, which comes after
        `attach_budget`: `GenerationModelRunner.price_mixed_routes` times dummy steps on the
        settled pool, so the first floor is the no-price one (`no_price_floor_rows`).
        ``step_ms(rows)``: the measured ms of a step with that many prompt tokens (None where
        unpriced). When the floor moves, the engine gets the ladder again with the new floor
        rung and `floor_bytes` follows, so `_grow_for_demand` and `capture_room` leave the new
        floor's room. ``TND_PROMPT_BUDGET_FLOOR`` still wins. Returns the floor in rows; None
        when no budget is attached (a fixed budget has no floor).

        1x H200, Qwen3.6 (2026-12-15): the half-budget floor let the
        growth cut the chunk from 8,192 to 4,096 rows for +1.5 % of the pool's KV, while the
        price table had 8,192 rows 10-14 % cheaper per prompt token."""
        if self.budget is None:
            return None
        floor, rule = self._choose_floor(step_ms)
        before = self.floor_rows
        if floor != before:
            self.budget.set_prompt_memory_ladder(self.ladder, floor)
            self.floor_rows = floor
            self.floor_bytes = self._floor_bytes(floor)
        logger.info("prompt budget floor: %d rows%s (%s); the pool's growth leaves room for a "
                    "%d-row step, %.2f GiB",
                    floor, "" if floor == before else f", was {before}", rule, floor,
                    self.floor_bytes / GIB)
        return floor

    def _kept_share(self, total: int) -> int:
        """Bytes of a ``total``-byte GPU outside ``util`` that the budget's room leaves
        free: the share when the pool keeps it (`keep_util_share`), else 0."""
        return int(total * (1.0 - self.util)) if self.keep_util_share else 0

    def _publish_room(self, free: int, grow_room: int | None = None) -> None:
        sp = self.space
        self.stuck = grow_room == 0
        if grow_room is None:
            grow_room = sp.capacity - sp.blocks
        self.room_free = int(free)
        args = (int(max(0, free - self.share)), int(self.block_bytes), int(grow_room),
                int(self.chunk_blocks))
        if self._room_args == 5:
            try:
                self.budget.set_prompt_memory_room(*args, int(self.reserve))
                return
            except TypeError:
                # an engine built before the reserve: its growth may take the room down
                # to the floor rung; `_grow_for_demand` still maps no further
                self._room_args = 4
                logger.warning("prompt budget: the engine takes no reserve; a growth it asks "
                               "for may stop at the floor rung, the runner maps none past "
                               "the reserve")
        self.budget.set_prompt_memory_room(*args)

    def _held(self, free: int, total: int) -> int:
        """Device bytes outside the KV pool that a release did not return (``free`` read
        after ``empty_cache``): weights, graphs and their pools, kernels loaded, library
        workspaces, and every tensor still live."""
        return int(total) - int(free) - int(self.space.mapped_bytes())

    def _grow_for_demand(self, want: int) -> None:
        """Map the ``want`` blocks the engine asked for (`attach_budget`). The step
        in flight was formed with that growth counted; the release
        (`device_memory`, with ``release``) waits for the step before it. Then the
        room goes back to the engine. When nothing can be mapped, the engine is
        told there is no room to grow, so it stops asking (each ask costs a
        device sync).

        The pool leaves the floor rung's bytes free, plus ``reserve``: the device bytes
        serving has taken outside the pool since the settle (`_held`, read after this
        release). Serving keeps allocating after a growth: graph recordings for new batch
        sizes, kernels and buffers a new shape uses first. Before 2026-11-24 the growth
        stopped at the floor exactly, and the next such allocation left the room a few MiB
        under it for the rest of the run: 1x B200, V4-Flash, a start whose room read 3.28
        GiB against the 8,192-row floor's 3.30 ran every prompt step after the first cell
        at 6,144 rows (`tr_gate1`, q_mt 407.7 against 432.6-434.3 out tok/s,
        2026-11-24). Those allocations are one-time and come
        early: by the time the KV outgrows the room, serving has made most of them, so
        the reserve is what it took so far. Recordings that come later take the reserve
        down to the floor and no further (`capture_room`)."""
        sp = self.space
        free, total, cached = self.mem(True)
        mapped = sp.mapped_bytes()
        if self.held_settle is not None:
            self.reserve = max(0, self._held(free, total) - self.held_settle)
        n = min(sp.blocks + int(want),
                sp.fit(mapped + max(0, free - self.share - self.floor_bytes - self.reserve)))
        old = sp.blocks
        grew = False
        if n > old:
            free -= self._grow(n, mapped)
            grew = sp.blocks > old
        if grew:
            self.demand_grows += 1
            self._publish_room(free)
            logger.info("prompt budget: the KV the engine needs outgrew the pool; %d -> %d "
                        "blocks, room left for a prompt step %.2f GiB: the floor %.2f GiB and a "
                        "reserve of %.0f MiB, what serving took outside the pool since the "
                        "settle (growth %d)",
                        old, sp.blocks, max(0, free - self.share) / GIB, self.floor_bytes / GIB,
                        self.reserve / (1 << 20), self.demand_grows)
        else:
            self._publish_room(free, grow_room=0)
            logger.info("prompt budget: the pool cannot grow past %d blocks (room %.2f GiB, "
                        "floor %.2f GiB, reserve %.0f MiB); the engine stops asking", sp.blocks,
                        max(0, free - self.share) / GIB, self.floor_bytes / GIB,
                        self.reserve / (1 << 20))
        self._set_cap(self._rows_that_fit(free + cached))

    def note_capture(self, nbytes: int) -> None:
        """A graph recording while serving took ``nbytes`` of device memory (negative: a
        drop gave it back; `tnd.graph_family.PlannerHost`). The engine's room shrinks by it
        now, not at the next release read, and the largest such cost is what `capture_room`
        keeps above the floor rung for the next recording. Before 2026-11-24 the room was
        read again only when the engine asked to grow, so a recording after the last read
        went unseen by the budget."""
        nbytes = int(nbytes)
        if nbytes > 0:
            self.captures += 1
            self.capture_cost = max(self.capture_cost, nbytes)
        if self.budget is None or self.room_free is None or nbytes == 0:
            return
        self._publish_room(self.room_free - nbytes, grow_room=0 if self.stuck else None)
        logger.info("prompt budget: a graph recording while serving %s %.1f MiB of device memory; "
                    "room left for a prompt step %.2f GiB (floor %.2f GiB, reserve %.0f MiB, the "
                    "next recording priced at %.1f MiB)", "took" if nbytes > 0 else "gave back",
                    abs(nbytes) / (1 << 20), max(0, self.room_free - self.share) / GIB,
                    self.floor_bytes / GIB, self.reserve / (1 << 20),
                    self.capture_cost / (1 << 20))

    def _room(self, free: int, cached: int, total: int) -> int:
        """Bytes the pool may still map: free memory beyond one prompt step's measured
        margin (``keep``), and beyond the GPU share outside ``util`` when it is kept.

        The allocator's cache never pays for the margin (``cached`` is not used).
        After a release it is mostly free blocks in CUDA-graph pools, and an eager
        prompt step cannot allocate from a graph pool (`measured_growth_bytes`).
        Before 2026-11-23 the kept-share path (`growth_bytes`) let the cache pay
        for the transient. On 4x B300 EP4 (V4-Flash) the step-1 growth then took
        the whole 5.69 GiB of prompt room on every rank, the dynamic budget found
        no rung that fit and ran every prompt step at its smallest rung, 2,048
        rows."""
        if self.keep_util_share:
            return growth_bytes(free, 0, total, self.util, max(self.keep, self.transient))
        return measured_growth_bytes(free, self.keep)

    def capture_room(self, free: int, cached: int, total: int | None = None,
                     keep_util_share: bool | None = None) -> int:
        """Device bytes a CUDA-graph capture may take now: what this grower would
        leave free for the pool's growth, counting the allocator's cache (a capture
        into a graph pool reuses that pool's free blocks) -- the same estimate
        `settle` logs as ``refused``. So a capture and the pool's growth stop at one
        floor: ``keep`` (one prompt step), plus the GPU share outside ``util`` when
        it is kept (`_room`). ``keep_util_share``: the choice `attach` will make,
        for a capture before it (load time); None reads this grower's. Negative:
        no room."""
        if total is None:
            total = self.mem(False)[1]
        if keep_util_share is None or keep_util_share == self.keep_util_share:
            room = int(self._room(int(free) + int(cached), 0, int(total)))
        else:
            saved = self.keep_util_share
            self.keep_util_share = bool(keep_util_share)
            try:
                room = int(self._room(int(free) + int(cached), 0, int(total)))
            finally:
                self.keep_util_share = saved
        if getattr(self, "budget", None) is not None and self.room_free is not None:
            # With the engine's prompt budget the floor is the floor rung, not ``keep``,
            # and the cache does not pay for it: the recording's memory outside the
            # allocator (its executable, kernels its warm-ups load) comes out of free
            # memory. So a recording may take the room the engine was given down to the
            # floor rung, at the cost of the largest recording seen so far.
            room = min(room, int(self.room_free - self.share - self.floor_bytes
                                 - self.capture_cost))
        return room

    def settle(self) -> None:
        """Grow once, now: after every graph capture and before the first
        request. The pool takes what the captures left free beyond ``keep``. The
        line it logs is the startup's last word on the pool."""
        before = self.space.blocks
        self.check(force=True)
        free, total, cached = self.mem(False)
        # what serving later takes outside the pool is measured from here
        # (`_grow_for_demand`'s reserve)
        self.held_settle = self._held(free, total)
        # The estimate counts the graph pools' cache; the exact headroom does not.
        # Remember it, so the first `tick` does not release again for nothing.
        self.refused = self._room(free + cached, 0, total)
        bs = self.block_size
        logger.info("KV pool after the graph captures: %d -> %d blocks%s (%.2f GiB mapped); "
                    "free %.2f GiB, kept %.2f GiB for one prompt step, allocator cache %.2f GiB, "
                    "GPU total %.2f GiB",
                    before, self.space.blocks,
                    f" ({before * bs} -> {self.space.blocks * bs} tokens)" if bs else "",
                    self.space.mapped_bytes() / GIB, free / GIB, self.keep / GIB, cached / GIB,
                    total / GIB)

    def tick(self) -> None:
        self.steps += 1
        if self.budget is not None:
            # one engine call a step; a growth only when the engine asked for one
            want = int(self.budget.prompt_memory_decision()[1])
            if want > 0:
                self._grow_for_demand(want)
        if self.grow_engine is not None and (self.steps - 1) % self.every == 0:
            self.check()

    def check(self, force: bool = False) -> None:
        """``force``: release and take the exact headroom even when the estimate
        says it buys nothing (`settle`)."""
        sp = self.space
        free, total, cached = self.mem(False)
        est = self._room(free + cached, 0, total)
        mapped = sp.mapped_bytes()
        if force or (sp.fit(mapped + est) > sp.blocks
                     and (self.refused is None or est > self.refused)):
            free, total, cached = self.mem(True)
            x = self._room(free, cached, total)
            n = sp.fit(mapped + x)
            if n > sp.blocks:
                free -= self._grow(n, mapped)
                if self.budget is not None:
                    # the engine sizes its steps from the room: hand it the new one
                    self._publish_room(free)
            else:
                self.refused = est
        self._set_cap(self._rows_that_fit(free + cached))

    def _grow(self, n: int, mapped: int) -> int:
        old = self.space.blocks
        try:
            self.space.grow(n)
        except OSError as e:
            logger.warning("KV growth: mapping %d -> %d blocks failed (%s); the pool stays "
                           "at %d blocks", old, n, e, old)
            self.refused = float("inf")
            self.space.log_map_timing()     # the granules mapped before the failure
            return 0
        cost = self.space.mapped_bytes() - mapped
        self.set_blocks(n)
        if not self.grow_engine(n):
            self.set_blocks(old)
            logger.warning("KV growth: the engine refused %d blocks; it keeps %d", n, old)
            self.refused = float("inf")
            self.space.log_map_timing()
            return cost
        logger.info("KV growth: %d -> %d blocks (+%d, %.2f GiB mapped) at step %d",
                    old, n, n - old, cost / GIB, self.steps)
        self.space.log_map_timing()
        return cost

    def _rows_that_fit(self, avail: int) -> int:
        """The prompt rows whose probe price fits ``avail`` after ``serve_extra``, the part
        of a serving step that does not shrink with its prompt rows (`attach_budget`)."""
        from tnd.memory_probe import prefill_rows_within
        return prefill_rows_within(max(0, int(avail) - self.serve_extra), self.rows, self.probe)

    def _set_cap(self, rows: int) -> None:
        """Cap prompt steps at ``rows`` when that is below the probe's rows (memory
        cannot carry them, or this grower keeps room for fewer); lift the cap
        (0) once the probe's rows fit again. Unchanged: no engine call."""
        want = int(rows) if rows < self.probe.rows else 0
        if self.cap_engine is None or want == (self.cap or 0):
            return
        if want:
            logger.warning("KV growth: prompt steps capped at %d rows (the transient was "
                           "measured at %d rows; below that it is a linear model)",
                           want, self.probe.rows)
        else:
            logger.info("KV growth: free memory carries %d prompt rows again; cap lifted",
                        self.probe.rows)
        self.cap_engine(want)
        self.cap = want


def device_memory(device):
    """``mem`` for `Grower`: ``(free, total, allocator cached)`` on ``device``."""
    def mem(release: bool):
        if release:
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info(device)
        cached = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        return int(free), int(total), int(cached)
    return mem
