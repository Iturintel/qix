"""Wire ``CudaVmmPool`` underneath PyTorch tensors via ``torch.cuda.MemPool``
+ ``use_mem_pool`` (T-TRT-KV-VMM-ENGINE / spec §2.5).

Architecture
============
The plan calls for ``CUDAPluggableAllocator`` to route PyTorch tensor
allocations through ``libtnd_alloc.so`` (and thus ``CudaVmmPool``). The
naive implementation —
``torch.cuda.change_current_allocator(plug_alloc)`` — hard-requires
that NO CUDA tensor exists in the process yet, which is brittle when a
user calls ``torch.cuda.is_available()`` or constructs ANY CUDA tensor
before ``LLM(...)``. PyTorch 2.5+ exposes the right primitive:

    pool = torch.cuda.MemPool(pluggable_allocator)
    with torch.cuda.use_mem_pool(pool):
        kv_cache_tensor = torch.empty(...)   # backed by CudaVmmPool

This is SCOPED — only allocations made inside the context use the
plug allocator. There is no "must be first" restriction; you can
construct ``LLM`` at any point in a process's lifetime, including
after the user has already done CUDA work, and the KV cache still
lands on ``CudaVmmPool``.

The pool object itself is process-singleton (we hold it on this
module so a future LLM teardown can reuse it). Idempotent.
"""
from __future__ import annotations

import contextlib
import logging
import os
from pathlib import Path
from typing import Generator, Optional

import torch

logger = logging.getLogger(__name__)

# Process singletons. Held on the module so subsequent LLM() constructions
# reuse the same pool without re-dlopen'ing libtnd_alloc.so.
_PLUG_ALLOCATOR = None
_MEM_POOL = None


def _find_libtnd_alloc() -> Optional[Path]:
    """Locate libtnd_alloc.so. Search order:

    1. ``TND_ALLOC_LIB_PATH`` env override (matches existing preload contract).
    2. The build tree relative to this file (developer / in-tree build).
    3. Debian/Ubuntu system paths.

    Returns the first path that exists, or None.
    """
    env = os.environ.get("TND_ALLOC_LIB_PATH")
    if env and Path(env).exists():
        return Path(env)

    here = Path(__file__).resolve()
    # python/tnd/vmm_allocator.py -> repo root is ../..
    repo_root = here.parent.parent.parent
    candidates = [
        repo_root / "build" / "csrc" / "alloc" / "libtnd_alloc.so",
        repo_root / "build" / "libtnd_alloc.so",
        Path("/usr/lib/x86_64-linux-gnu/libtnd_alloc.so"),
        Path("/usr/lib64/libtnd_alloc.so"),
        Path("/usr/local/lib/libtnd_alloc.so"),
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def _resolve_lib_path(lib_path: Optional[str]) -> str:
    if lib_path is None:
        located = _find_libtnd_alloc()
        if located is None:
            raise RuntimeError(
                "vmm_allocator: cannot locate libtnd_alloc.so. Build the alloc "
                "target with `cmake --build build --target tnd_alloc`, set "
                "TND_ALLOC_LIB_PATH, or pass lib_path explicitly."
            )
        lib_path = str(located)
    if not Path(lib_path).exists():
        raise RuntimeError(f"vmm_allocator: {lib_path!r} does not exist")
    return lib_path


def get_vmm_mempool(lib_path: Optional[str] = None):
    """Return the process-singleton ``torch.cuda.MemPool`` backed by
    ``libtnd_alloc.so`` / ``CudaVmmPool``. Idempotent.

    The pool wraps a ``CUDAPluggableAllocator`` whose `alloc` / `free`
    entry points are ``tnd_vmm_alloc`` / ``tnd_vmm_free`` exported from
    ``libtnd_alloc.so``. Caller is expected to enter
    ``torch.cuda.use_mem_pool(pool)`` to scope allocations.

    Raises:
        RuntimeError if CUDA is not available, torch is too old, or
        libtnd_alloc.so cannot be located.
    """
    global _PLUG_ALLOCATOR, _MEM_POOL
    if _MEM_POOL is not None:
        return _MEM_POOL

    if not torch.cuda.is_available():
        raise RuntimeError(
            "vmm_allocator: CUDA not available — VMM allocator is a GPU path."
        )

    # MemPool was added in PyTorch 2.5. Be specific in the error so a too-old
    # torch produces an actionable message.
    if not hasattr(torch.cuda, "MemPool") or not hasattr(torch.cuda, "use_mem_pool"):
        raise RuntimeError(
            "vmm_allocator: torch.cuda.MemPool / use_mem_pool not available "
            f"(got torch=={torch.__version__}). Needs torch>=2.5. The "
            "older change_current_allocator path is not used here because "
            "it requires a clean CUDA state."
        )

    try:
        from torch.cuda.memory import CUDAPluggableAllocator
    except ImportError as e:
        raise RuntimeError(
            "vmm_allocator: torch.cuda.memory.CUDAPluggableAllocator not "
            f"available (torch=={torch.__version__}). {e}"
        ) from e

    resolved = _resolve_lib_path(lib_path)
    plug = CUDAPluggableAllocator(resolved, "tnd_vmm_alloc", "tnd_vmm_free")
    pool = torch.cuda.MemPool(plug.allocator())

    _PLUG_ALLOCATOR = plug
    _MEM_POOL = pool
    logger.info(
        "VMM mempool initialised (lib=%s). Use `with torch.cuda.use_mem_pool"
        "(pool): ...` to route allocations through CudaVmmPool.",
        resolved,
    )
    return pool


@contextlib.contextmanager
def vmm_alloc_context(lib_path: Optional[str] = None) -> Generator[None, None, None]:
    """Context manager that routes tensor allocations made inside it through
    ``CudaVmmPool``. Idempotent in nesting — the pool is a singleton.

    Usage::

        with vmm_alloc_context():
            kv = torch.empty((N, ...), device='cuda')

    On error (CUDA missing, library missing, torch too old) the contextmanager
    raises during ``__enter__`` — callers must handle that explicitly. Use
    ``maybe_vmm_alloc_context()`` for a non-fatal variant.
    """
    pool = get_vmm_mempool(lib_path)
    with torch.cuda.use_mem_pool(pool):
        yield


@contextlib.contextmanager
def maybe_vmm_alloc_context(
    enabled: bool,
    lib_path: Optional[str] = None,
) -> Generator[None, None, None]:
    """Conditional context — when ``enabled`` is False (or VMM setup fails)
    this is a no-op contextmanager. Use this in ``LLM.__init__`` so the kwarg
    cleanly toggles routing without try/except boilerplate at the call site::

        with maybe_vmm_alloc_context(use_vmm_allocator):
            self.kv_cache = PagedKVCache(...)

    A setup failure (missing lib, old torch, no CUDA) is logged at WARNING
    and the body runs with the default allocator. Tensors created inside are
    still functional; only the VMM-pool win is missed.
    """
    if not enabled:
        yield
        return
    try:
        pool = get_vmm_mempool(lib_path)
    except RuntimeError as e:
        logger.warning(
            "maybe_vmm_alloc_context: VMM setup failed (%s) — falling back "
            "to default allocator.", e,
        )
        yield
        return
    with torch.cuda.use_mem_pool(pool):
        yield


def is_installed() -> bool:
    """True iff the VMM mempool has been constructed in this process."""
    return _MEM_POOL is not None
