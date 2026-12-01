"""tnd.model_runner_memlog — one-line GPU memory ledger at the init milestones.

Why this exists: on 2026-09-22 a DeepSeek-V4-Flash EP8 rank on H100-80 (run
1790058506) logged ``used_after_weights=32.3 GB free=46.9 GB`` when the KV pool
was sized, and by CUDA-graph capture the same rank held 79.16 GiB of 79.18.
**~31.7 GB appeared between those two points and no log said whose it was.**
The run died — NCCL could not allocate its channel buffers, all nine graph
captures failed, the first forward OOMed on 506 MiB — and the only way to find
the consumer was to buy another node.

A stage ledger removes that round trip. Each call prints both sides of the
split that mattered there:

  * ``torch``    — ``torch.cuda.memory_allocated``, live tensors only.
  * ``reserved`` — ``memory_reserved``, what the caching allocator holds.
  * ``device``   — ``total - free`` from ``cuda.mem_get_info``, the truth the
    driver reports. Everything outside the torch allocator (raw ``cudaMalloc``
    like the EpDispatcher slabs, the CUDA context, NCCL channel buffers,
    cuBLAS workspaces) shows up ONLY in this column.

``device - reserved`` is therefore the non-torch footprint, which is exactly
the number that was invisible. Deltas are against the previous stage on the
same device, so a jump names the stage that caused it.

Never raises and never synchronises on a device that has none: a probe that
can break init is worse than no probe.
"""
from __future__ import annotations

import logging
import time

logger = logging.getLogger(__name__)

_GIB = 1024 ** 3

# Last (torch, reserved, device_used) seen per device index, for the deltas.
_last: dict[int, tuple[int, int, int]] = {}

# `time.monotonic()` at process start, set by `tnd.serve`. With it every ledger row also says how many
# seconds into start-up it was, so a 2,075 s start-up (autobench run 20261121204315, 4x B300, V4-Flash)
# splits by milestone instead of being one number. 0.0 means unset: the row carries no time.
_t_origin: float = 0.0


def set_clock_origin(t_monotonic: float) -> None:
    """Record the process start, so each ledger row carries its start-up second."""
    global _t_origin
    _t_origin = float(t_monotonic)


def log_gpu_memory(stage: str, device=None) -> None:
    """Print the ``[TND-MEM]`` ledger row for ``stage``.

    ``stage`` is a short, stable label ("after weights", "after kv",
    "after ep attach", ...) — it is what a reader greps for, so keep it
    identical run to run.
    """
    try:
        import torch

        if not torch.cuda.is_available():
            return
        dev = torch.cuda.current_device() if device is None else device
        idx = dev if isinstance(dev, int) else torch.device(dev).index
        if idx is None:
            idx = torch.cuda.current_device()

        allocated = int(torch.cuda.memory_allocated(idx))
        reserved = int(torch.cuda.memory_reserved(idx))
        free, total = torch.cuda.mem_get_info(idx)
        device_used = int(total) - int(free)
        non_torch = device_used - reserved

        prev = _last.get(idx)
        if prev is None:
            delta = ""
        else:
            delta = (
                " | delta torch %+.2f reserved %+.2f device %+.2f GiB" % (
                    (allocated - prev[0]) / _GIB,
                    (reserved - prev[1]) / _GIB,
                    (device_used - prev[2]) / _GIB,
                )
            )
        _last[idx] = (allocated, reserved, device_used)

        at = " | t+%.0f s" % (time.monotonic() - _t_origin) if _t_origin else ""
        logger.info(
            "[TND-MEM] %-18s gpu%d: torch %.2f, reserved %.2f, device %.2f, "
            "non-torch %.2f, free %.2f of %.2f GiB%s%s",
            stage, idx, allocated / _GIB, reserved / _GIB,
            device_used / _GIB, non_torch / _GIB,
            int(free) / _GIB, int(total) / _GIB, delta, at,
        )
    except Exception as e:  # noqa: BLE001 — a probe must never break init
        logger.debug("[TND-MEM] %s: probe failed (%s)", stage, e)


def reset_gpu_memory_ledger() -> None:
    """Forget the per-device baselines (tests; a second runner in-process)."""
    _last.clear()
