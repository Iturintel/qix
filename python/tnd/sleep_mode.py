"""Sleep and wake for one serving rank: the GPU memory side.

Plan

The C++ server owns the state machine and the routes (`csrc/server/sleep_control.h`):
POST /sleep drains the rank, waits for the driver to park, drops the prefix cache and
then calls `SleepHandler.release(level)`. POST /wake_up calls `SleepHandler.restore(level)`
and opens the rank again. This module holds the memory policy only.

Levels follow vLLM's `/sleep?level=`:

* level 1: the weights are copied to host memory and their GPU storage is freed; the
  KV cache is dropped.
* level 2: the weights and the KV cache are dropped. Wake reloads the weights from the
  model source with the call the runner made at start (`reload`).

A weight's storage is freed with ``untyped_storage().resize_(0)`` and given back with
``resize_(nbytes)``. The ``Parameter`` objects and every view of a storage stay the same
Python objects, so modules need no rebinding. Their device addresses change, so every
CUDA graph that read them is stale: the runner drops its graphs with the KV cache
(`GenerationModelRunner._release_kv`) and captures them again on wake
(`rebuild_kv_after_sleep`).

The runner protocol (``GenerationModelRunner`` has it; tests use a fake):

* ``runner.model``: the ``nn.Module`` whose parameters and buffers are the weights;
* ``runner.release_kv_for_sleep()``: drop the KV cache and everything bound to it;
* ``runner.rebuild_kv_after_sleep()``: rebuild the KV cache at the block count it had
  and capture the graphs again.

Only parameters and buffers are parked. A model that holds other tensors, or keys
caches on a weight's address, is refused (`unparked_state_reason`).
"""
from __future__ import annotations

import logging
import time
from typing import Callable, Optional

import torch

logger = logging.getLogger(__name__)


def _unique_storages(model: torch.nn.Module) -> list[tuple[str, torch.UntypedStorage]]:
    """Every storage behind the model's parameters and buffers, once each, named by the
    first tensor that uses it. Storages of size 0 (already freed, meta) are skipped."""
    seen: set[int] = set()
    out: list[tuple[str, torch.UntypedStorage]] = []
    tensors = list(model.named_parameters(remove_duplicate=False)) + list(
        model.named_buffers(remove_duplicate=False))
    for name, t in tensors:
        if t is None or t.is_meta:
            continue
        st = t.untyped_storage()
        key = st.data_ptr()
        if st.nbytes() == 0 or key in seen:
            continue
        seen.add(key)
        out.append((name, st))
    return out


# Model code that keys a cache on a weight's device address (``data_ptr()``). A sleep
# frees every weight storage and gives it back at a new address, so such a cache may
# answer for a tensor that now lives elsewhere, or another tensor may land on an old
# address and hit a stale entry. Read 2026-11-27: `deepseek_v4_fp8_linear.Fp8BlockLinear`
# (`mx_scale`, `dg_scale`), `deepseek_v4_attention` (two scale caches) and the V4 kernels
# `v4_dense_select`, `v4_mhc_fused`, `v4_compress_prefill`; only the DeepSeek-V4 / V4.1
# model files and `Fp8BlockLinear` reach them. None of them has a reset hook, so a model
# built from these modules cannot sleep.
_ADDRESS_KEYED_MODULES = ("tnd.models.deepseek_v4",)    # covers deepseek_v41_* too
_ADDRESS_KEYED_CLASSES = ("Fp8BlockLinear",)


def _tensors_in(value):
    """The tensors in one module attribute: the value itself, or the items of a list,
    tuple or dict one level down."""
    if isinstance(value, torch.Tensor):
        yield "", value
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            if isinstance(v, torch.Tensor):
                yield f"[{i}]", v
    elif isinstance(value, dict):
        for k, v in value.items():
            if isinstance(v, torch.Tensor):
                yield f"[{k!r}]", v


def unparked_state_reason(model: torch.nn.Module) -> Optional[str]:
    """Why sleep would leave this model wrong or holding memory, or None.

    * A module from the address-keyed list above: its caches outlive the sleep.
    * A tensor held as a plain module attribute (a prepared or repacked weight, a
      scale table): ``WeightParking`` frees only parameters and buffers, so such a
      tensor is neither freed nor counted, and one derived from a weight's address
      would go stale. A view of a parameter or buffer storage is fine: the storage
      object stays, so the view follows it.

    Read on the live model: a cache built lazily on the first forward shows up only
    after it, so `SleepHandler.release` asks again before it frees anything."""
    parked = {st.data_ptr() for _, st in _unique_storages(model)}
    found: list[str] = []
    for mname, mod in model.named_modules():
        cls = type(mod)
        if cls.__module__.startswith(_ADDRESS_KEYED_MODULES) or cls.__name__ in _ADDRESS_KEYED_CLASSES:
            return (f"{cls.__module__}.{cls.__name__} ({mname or 'the model'}) keys caches on "
                    "weight device addresses, and a sleep moves every weight")
        for attr, value in vars(mod).items():
            if attr in ("_parameters", "_buffers", "_modules"):
                continue
            for suffix, t in _tensors_in(value):
                if t.is_meta or t.untyped_storage().nbytes() == 0:
                    continue
                if t.untyped_storage().data_ptr() in parked:
                    continue
                found.append(f"{mname + '.' if mname else ''}{attr}{suffix}")
    if found:
        more = f" and {len(found) - 3} more" if len(found) > 3 else ""
        return ("the model holds tensors outside its parameters and buffers ("
                + ", ".join(found[:3]) + more + "); a sleep would neither free them nor "
                "keep them in step with the weights")
    return None


def _empty_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


class WeightParking:
    """Free the GPU storage of a model's weights and give it back.

    ``park(keep_host=True)`` copies each storage into (pinned, when CUDA is present)
    host memory first. ``unpark()`` restores from that copy; ``unpark(source=model2)``
    copies from a freshly loaded model instead, one storage at a time, freeing each
    source storage as it goes so the peak is one model plus one storage."""

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self._parked: list[tuple[str, torch.UntypedStorage, int]] = []
        self._host: dict[str, torch.UntypedStorage] = {}

    @property
    def parked(self) -> bool:
        return bool(self._parked)

    def bytes_parked(self) -> int:
        return sum(n for _, _, n in self._parked)

    def park(self, keep_host: bool) -> int:
        if self._parked:
            raise RuntimeError("weights are already parked")
        pin = torch.cuda.is_available()
        parked: list[tuple[str, torch.UntypedStorage, int]] = []
        host: dict[str, torch.UntypedStorage] = {}
        for name, st in _unique_storages(self.model):
            n = st.nbytes()
            if keep_host:
                h = torch.empty(n, dtype=torch.uint8, device="cpu", pin_memory=pin)
                hs = h.untyped_storage()
                hs.copy_(st)
                host[name] = hs
            parked.append((name, st, n))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        # Free only after every copy succeeded: a failed copy leaves the model whole.
        for _, st, _ in parked:
            st.resize_(0)
        self._parked, self._host = parked, host
        _empty_cache()
        return self.bytes_parked()

    def unpark(self, source: Optional[torch.nn.Module] = None) -> int:
        if not self._parked:
            return 0
        src: dict[str, torch.UntypedStorage] = {}
        if source is not None:
            src = {n: st for n, st in _unique_storages(source)}
        elif not self._host:
            raise RuntimeError("weights were dropped (level 2): unpark needs a source model")
        restored = 0
        for name, st, n in self._parked:
            from_st = self._host.get(name) if source is None else src.get(name)
            if from_st is None:
                raise RuntimeError(f"no saved or reloaded storage for {name!r}")
            if from_st.nbytes() != n:
                raise RuntimeError(f"{name!r}: the reloaded storage holds {from_st.nbytes()} "
                                   f"bytes, the parked one {n}")
            st.resize_(n)
            st.copy_(from_st)
            restored += n
            if source is not None:
                from_st.resize_(0)  # the source's copy is no longer needed
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._parked, self._host = [], {}
        return restored


class SleepHandler:
    """What `_tnd_server.Server.set_sleep_handler` calls. ``reload`` returns a freshly
    loaded model with the same structure (level 2 wake); None makes level 2 refuse."""

    def __init__(self, runner, reload: Optional[Callable[[], torch.nn.Module]] = None):
        self.runner = runner
        self.reload = reload
        self.parking = WeightParking(runner.model)
        self.level = 0
        self.kv_released = False

    def release(self, level: int) -> None:
        if level not in (1, 2):
            raise ValueError(f"level must be 1 or 2, got {level}")
        if level == 2 and self.reload is None:
            raise RuntimeError("level 2 needs a reload from the model source, and this "
                               "server has none; use level 1")
        # Asked again here, before anything is freed: a cache built on a forward after
        # start-up (`unparked_state_reason`). The C++ side then calls `restore`, which
        # finds nothing released and does nothing, and the rank stays awake.
        why = unparked_state_reason(self.runner.model)
        if why is not None:
            raise RuntimeError(f"this model cannot sleep: {why}")
        t0 = time.perf_counter()
        free0 = _free_bytes()
        self.runner.release_kv_for_sleep()
        self.kv_released = True
        weights = self.parking.park(keep_host=(level == 1))
        self.level = level
        logger.info("sleep: level %d, weights %.2f GiB %s, KV cache dropped; GPU free "
                    "%s -> %s; %.2f s", level, weights / 2**30,
                    "copied to host" if level == 1 else "dropped",
                    _gib(free0), _gib(_free_bytes()), time.perf_counter() - t0)

    def restore(self, level: int) -> None:
        t0 = time.perf_counter()
        if self.parking.parked:
            if level == 2 or self.level == 2:
                fresh = self.reload()
                try:
                    self.parking.unpark(source=fresh)
                finally:
                    del fresh
                    _empty_cache()
            else:
                self.parking.unpark()
        if self.kv_released:
            self.runner.rebuild_kv_after_sleep()
            self.kv_released = False
        self.level = 0
        logger.info("wake: level %d restored, KV cache rebuilt; %.2f s", level,
                    time.perf_counter() - t0)


def _free_bytes() -> Optional[int]:
    if not torch.cuda.is_available():
        return None
    return int(torch.cuda.mem_get_info()[0])


def _gib(b: Optional[int]) -> str:
    return "n/a" if b is None else f"{b / 2**30:.2f} GiB"


def sleep_unavailable_reason(runner, *, tp_size: int, ep: bool) -> Optional[str]:
    """Why this server cannot sleep, or None. Sleep frees the memory of the process
    that serves HTTP; under tensor or expert parallelism the other ranks hold memory
    this call cannot reach. The features listed below bind state to the KV pool that
    `rebuild_kv_after_sleep` does not rebuild yet."""
    if tp_size > 1:
        return f"tensor parallelism ({tp_size} ranks): the follower ranks cannot sleep yet"
    if ep:
        return "expert parallelism: the EP convoy ranks leave and stay together"
    if not hasattr(runner, "release_kv_for_sleep") or not hasattr(runner, "rebuild_kv_after_sleep"):
        return f"{type(runner).__name__} has no sleep hooks"
    if getattr(runner, "kv_host_tier", None) is not None:
        return "the KV host tier is on; rebuilding it after a sleep is not built"
    if getattr(runner, "window_ring_layout", lambda: None)() is not None:
        return "the window KV ring is on; rebuilding it after a sleep is not built"
    if getattr(runner, "needs_request_slots", lambda: False)():
        return "the model keeps per-request state slots; rebuilding them after a sleep is not built"
    model = getattr(runner, "model", None)
    if isinstance(model, torch.nn.Module):
        return unparked_state_reason(model)
    return None
