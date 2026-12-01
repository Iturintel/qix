"""Hermetic unit tests for the TND VMM allocator wedge.

Exercises tools/trtllm/tnd_vmm_allocator.py under CPU-only environments
by stubbing torch and mocking sys.modules/ctypes/environ.
"""

import importlib.util
import os
import sys
from pathlib import Path
from unittest import mock
import pytest


@pytest.fixture
def vmm_allocator(monkeypatch):
    """
    Loads tools/trtllm/tnd_vmm_allocator.py via importlib.util.
    Using module_from_spec + exec_module ensures we have an isolated,
    fresh instance of the module for each test case, resetting all
    module-level globals (such as _installed).
    """
    repo_root = Path(__file__).resolve().parent.parent
    module_path = repo_root / "tools" / "trtllm" / "tnd_vmm_allocator.py"

    spec = importlib.util.spec_from_file_location("tnd_vmm_allocator", str(module_path))
    assert spec is not None, "Failed to create spec for tnd_vmm_allocator"
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None, "Spec has no loader"
    spec.loader.exec_module(module)

    # Explicitly ensure _installed starts at False
    module._installed = False

    yield module

    # Clean up state on teardown to avoid leaking
    module._installed = False


def test_install_disabled(vmm_allocator, monkeypatch):
    """
    1. install() returns False when TND_VMM_ALLOCATOR is unset/"0"
    (and does NOT require/import torch).
    """
    # Mask torch to raise ImportError/ModuleNotFoundError if anything tries to import it
    monkeypatch.setitem(sys.modules, "torch", None)

    # Case A: TND_VMM_ALLOCATOR is unset
    monkeypatch.delenv("TND_VMM_ALLOCATOR", raising=False)
    assert vmm_allocator.install() is False
    assert vmm_allocator.installed() is False

    # Case B: TND_VMM_ALLOCATOR is set to "0"
    monkeypatch.setenv("TND_VMM_ALLOCATOR", "0")
    assert vmm_allocator.install() is False
    assert vmm_allocator.installed() is False


def test_install_nonexistent_lib(vmm_allocator, monkeypatch):
    """
    2. With TND_VMM_ALLOCATOR=1 and TND_ALLOC_LIB pointing at a nonexistent path
    -> raises RuntimeError mentioning the lib path (loud-fail, never returns False).
    """
    monkeypatch.setenv("TND_VMM_ALLOCATOR", "1")
    nonexistent_path = "/nonexistent/path/to/libtnd_alloc.so"
    monkeypatch.setenv("TND_ALLOC_LIB", nonexistent_path)

    # Stub torch
    mock_torch = mock.MagicMock()
    monkeypatch.setitem(sys.modules, "torch", mock_torch)

    with pytest.raises(RuntimeError) as exc_info:
        vmm_allocator.install()

    assert nonexistent_path in str(exc_info.value)
    assert "TND_VMM_ALLOCATOR=1 but the TND allocator library was not found at" in str(exc_info.value)
    assert vmm_allocator.installed() is False


def test_resolve_lib(vmm_allocator, monkeypatch):
    """
    3. _resolve_lib(): returns TND_ALLOC_LIB when set; else a path ending in
    /libtnd_alloc.so in the module's own directory.
    """
    # Case A: TND_ALLOC_LIB is set
    custom_path = "/custom/dir/libtnd_alloc_custom.so"
    monkeypatch.setenv("TND_ALLOC_LIB", custom_path)
    assert vmm_allocator._resolve_lib() == custom_path

    # Case B: TND_ALLOC_LIB is unset
    monkeypatch.delenv("TND_ALLOC_LIB", raising=False)
    resolved = vmm_allocator._resolve_lib()
    assert resolved.endswith("/libtnd_alloc.so")

    expected_dir = os.path.dirname(vmm_allocator.__file__)
    assert os.path.dirname(resolved) == expected_dir


def test_install_cuda_already_initialized(vmm_allocator, monkeypatch, tmp_path):
    """
    4. With TND_VMM_ALLOCATOR=1, a real existing dummy lib file, and a STUBBED
    torch whose torch.cuda.is_available()->True and torch.cuda.is_initialized()->True
    -> raises RuntimeError about CUDA already initialized.
    """
    monkeypatch.setenv("TND_VMM_ALLOCATOR", "1")

    # Create an actual dummy library file so path check passes
    dummy_lib = tmp_path / "libtnd_alloc.so"
    dummy_lib.touch()
    monkeypatch.setenv("TND_ALLOC_LIB", str(dummy_lib))

    # Stub torch
    mock_torch = mock.MagicMock()
    mock_torch.cuda.is_available.return_value = True
    mock_torch.cuda.is_initialized.return_value = True
    monkeypatch.setitem(sys.modules, "torch", mock_torch)

    with pytest.raises(RuntimeError) as exc_info:
        vmm_allocator.install()

    assert "CUDA is already initialized" in str(exc_info.value)
    assert "change_current_allocator must run before the first CUDA allocation" in str(exc_info.value)
    assert vmm_allocator.installed() is False


def test_install_torch_too_old(vmm_allocator, monkeypatch, tmp_path):
    """
    5. With the stub torch where is_initialized()->False but torch.cuda.memory
    has NO CUDAPluggableAllocator attr -> raises RuntimeError about torch too old.
    """
    monkeypatch.setenv("TND_VMM_ALLOCATOR", "1")

    # Create dummy lib file
    dummy_lib = tmp_path / "libtnd_alloc.so"
    dummy_lib.touch()
    monkeypatch.setenv("TND_ALLOC_LIB", str(dummy_lib))

    # Stub torch
    mock_torch = mock.MagicMock()
    mock_torch.cuda.is_available.return_value = True
    mock_torch.cuda.is_initialized.return_value = False
    mock_torch.__version__ = "1.13.0"

    # Remove CUDAPluggableAllocator attribute if it gets auto-created by MagicMock
    if hasattr(mock_torch.cuda.memory, "CUDAPluggableAllocator"):
        delattr(mock_torch.cuda.memory, "CUDAPluggableAllocator")

    monkeypatch.setitem(sys.modules, "torch", mock_torch)

    with pytest.raises(RuntimeError) as exc_info:
        vmm_allocator.install()

    assert "lacks torch.cuda.memory.CUDAPluggableAllocator" in str(exc_info.value)
    assert "needs torch>=2.0" in str(exc_info.value)
    assert vmm_allocator.installed() is False


def test_install_happy_path(vmm_allocator, monkeypatch, tmp_path):
    """
    6. Happy path: stub torch where is_initialized()->False and
    torch.cuda.memory.CUDAPluggableAllocator + change_current_allocator are recording mocks
    -> install() returns True, change_current_allocator was called once with the
    CUDAPluggableAllocator built from the resolved lib + "tnd_vmm_alloc"/"tnd_vmm_free";
    a second install() call returns True WITHOUT calling change_current_allocator again (idempotent);
    installed() is True.
    """
    monkeypatch.setenv("TND_VMM_ALLOCATOR", "1")

    # Create dummy lib file
    dummy_lib = tmp_path / "libtnd_alloc.so"
    dummy_lib.touch()
    monkeypatch.setenv("TND_ALLOC_LIB", str(dummy_lib))

    # Stub torch
    mock_torch = mock.MagicMock()
    mock_torch.cuda.is_available.return_value = True
    mock_torch.cuda.is_initialized.return_value = False

    # Mock CUDAPluggableAllocator construction
    mock_allocator_instance = mock.Mock()
    mock_torch.cuda.memory.CUDAPluggableAllocator.return_value = mock_allocator_instance

    monkeypatch.setitem(sys.modules, "torch", mock_torch)

    # First call
    assert vmm_allocator.install() is True
    assert vmm_allocator.installed() is True

    # Assert correct constructor call
    mock_torch.cuda.memory.CUDAPluggableAllocator.assert_called_once_with(
        str(dummy_lib), "tnd_vmm_alloc", "tnd_vmm_free"
    )

    # Assert correct registration call
    mock_torch.cuda.memory.change_current_allocator.assert_called_once_with(
        mock_allocator_instance
    )

    # Reset call counts to test idempotency
    mock_torch.cuda.memory.CUDAPluggableAllocator.reset_mock()
    mock_torch.cuda.memory.change_current_allocator.reset_mock()

    # Second call
    assert vmm_allocator.install() is True
    assert vmm_allocator.installed() is True

    # No new construction/registration calls
    mock_torch.cuda.memory.CUDAPluggableAllocator.assert_not_called()
    mock_torch.cuda.memory.change_current_allocator.assert_not_called()


def test_self_check_nonexistent_lib(vmm_allocator, capsys):
    """
    7. _self_check with a nonexistent path returns 1.
    """
    res = vmm_allocator._self_check("/nonexistent/path/libtnd_alloc.so")
    assert res == 1

    captured = capsys.readouterr()
    assert "FAIL: could not dlopen" in captured.out


def test_self_check_success_and_missing_symbols(vmm_allocator, monkeypatch, capsys):
    """
    Extra coverage: verify dynamic symbol validation logic inside _self_check,
    using mocked ctypes.CDLL.
    """
    import ctypes

    mock_cdll = mock.MagicMock()
    monkeypatch.setattr(ctypes, "CDLL", lambda path: mock_cdll)

    # Case A: Success (all symbols present)
    res = vmm_allocator._self_check("/dummy/libtnd_alloc.so")
    assert res == 0
    captured = capsys.readouterr()
    assert "OK: /dummy/libtnd_alloc.so exports tnd_vmm_alloc, tnd_vmm_free, tnd_alloc_init" in captured.out

    # Case B: Missing symbol
    if hasattr(mock_cdll, "tnd_alloc_init"):
        delattr(mock_cdll, "tnd_alloc_init")

    res = vmm_allocator._self_check("/dummy/libtnd_alloc.so")
    assert res == 1
    captured = capsys.readouterr()
    assert "FAIL: /dummy/libtnd_alloc.so is missing symbols: tnd_alloc_init" in captured.out


# ---------------------------------------------------------------------------
# Memory-stats compatibility shim (trt_accel_vmm).
#
# CUDAPluggableAllocator implements alloc/free only; every caching-allocator
# bookkeeping entry point is a hard TORCH_CHECK(false, ...). TRT-LLM calls
# torch.cuda.reset_peak_memory_stats() unconditionally during engine
# construction, so arming the wedge killed the arm before its first request.
# ---------------------------------------------------------------------------


# Python entry point -> the C++ method CUDAPluggableAllocator.cpp aborts in.
# Reproducing the REAL message text matters: the assertions below match on it,
# so a fixture that invented its own wording would still pass against a shim
# that never addressed the actual failure (INV-054 corollary 2).
_CXX_NAME = {
    "reset_peak_memory_stats": "resetPeakStats",
    "reset_accumulated_memory_stats": "resetAccumulatedStats",
    "memory_stats_as_nested_dict": "getDeviceStats",
    "memory_snapshot": "snapshot",
}


class _Raiser:
    """Stands in for a torch CUDA stats entry point backed by
    CUDAPluggableAllocator: calling it aborts, exactly as the C++ does."""

    def __init__(self, name):
        self.name = name
        self.calls = 0

    def __call__(self, *a, **kw):
        self.calls += 1
        raise RuntimeError(
            f"CUDAPluggableAllocator does not yet support {_CXX_NAME[self.name]}. "
            "If you need it, please file an issue describing your use case."
        )


def _fake_torch():
    """A torch stub whose stats functions raise like the real pluggable
    allocator, and where `torch.cuda` holds SEPARATE bindings from
    `torch.cuda.memory` (torch re-exports via `from .memory import *`, so a
    shim that patches only one namespace leaves the caller's path unfixed)."""
    import types

    mem = types.ModuleType("torch.cuda.memory")
    cuda = types.ModuleType("torch.cuda")
    torch = types.ModuleType("torch")

    for name in ("reset_peak_memory_stats", "reset_accumulated_memory_stats",
                 "memory_stats_as_nested_dict", "memory_snapshot"):
        setattr(mem, name, _Raiser(name))
        setattr(cuda, name, _Raiser(name))  # distinct object, as in real torch

    mem.CUDAPluggableAllocator = mock.MagicMock(return_value=mock.Mock())
    mem.change_current_allocator = mock.MagicMock()
    cuda.is_available = lambda: True
    cuda.is_initialized = lambda: False
    cuda.memory = mem
    torch.cuda = cuda
    torch.__version__ = "2.10.0+cu130"
    return torch


@pytest.fixture
def armed(vmm_allocator, monkeypatch, tmp_path):
    """TND_VMM_ALLOCATOR=1 with a resolvable dummy lib and the fake torch."""
    monkeypatch.setenv("TND_VMM_ALLOCATOR", "1")
    lib = tmp_path / "libtnd_alloc.so"
    lib.touch()
    monkeypatch.setenv("TND_ALLOC_LIB", str(lib))
    torch = _fake_torch()
    monkeypatch.setitem(sys.modules, "torch", torch)
    return vmm_allocator, torch


def test_stats_shim_neutralises_the_call_that_killed_the_arm(armed, monkeypatch):
    """The exact TRT-LLM call site: py_executor_creator.log_memory_usage ->
    torch.cuda.reset_peak_memory_stats(). Must not raise once armed."""
    monkeypatch.delenv("TND_VMM_STATS_SHIM", raising=False)
    vmm, torch = armed

    # Precondition: without the shim this is the RuntimeError from the run.
    with pytest.raises(RuntimeError, match="does not yet support resetPeakStats"):
        torch.cuda.reset_peak_memory_stats()

    assert vmm.install() is True
    assert torch.cuda.reset_peak_memory_stats() is None  # no longer aborts
    assert torch.cuda.memory.reset_peak_memory_stats() is None


def test_stats_shim_patches_both_namespaces(armed, monkeypatch):
    """torch.cuda and torch.cuda.memory hold separate bindings; TRT-LLM calls
    through torch.cuda, so patching only torch.cuda.memory would not help."""
    monkeypatch.delenv("TND_VMM_STATS_SHIM", raising=False)
    vmm, torch = armed
    vmm.install()

    for ns in (torch.cuda, torch.cuda.memory):
        assert ns.reset_peak_memory_stats() is None
        assert ns.reset_accumulated_memory_stats() is None
        assert ns.memory_stats_as_nested_dict() == {}
        assert ns.memory_snapshot() == []


def test_stats_shim_zeroes_derived_getters_via_the_nested_dict(armed, monkeypatch):
    """memory_allocated / max_memory_reserved / ... all read memory_stats(),
    which reads memory_stats_as_nested_dict() and does .get(key, 0). Emptying
    the dict is therefore what zeroes every derived getter, including any torch
    adds later -- so the shim must return a MAPPING, not None."""
    monkeypatch.delenv("TND_VMM_STATS_SHIM", raising=False)
    vmm, torch = armed
    vmm.install()

    stats = torch.cuda.memory_stats_as_nested_dict()
    assert stats == {}
    assert stats.get("allocated_bytes.all.current", 0) == 0
    # Fresh object each call: a shared mutable default would let one caller's
    # writes leak into the next reader.
    assert torch.cuda.memory_stats_as_nested_dict() is not stats


def test_stats_shim_reports_what_it_patched(armed, monkeypatch):
    monkeypatch.delenv("TND_VMM_STATS_SHIM", raising=False)
    vmm, _ = armed
    assert vmm.stats_shimmed() == ()
    vmm.install()
    assert set(vmm.stats_shimmed()) == {
        "reset_peak_memory_stats", "reset_accumulated_memory_stats",
        "memory_stats_as_nested_dict", "memory_snapshot",
    }


def test_stats_shim_opt_out(armed, monkeypatch):
    """TND_VMM_STATS_SHIM=0 leaves stock torch behaviour (and therefore the
    crash) in place -- an escape hatch, not the default."""
    monkeypatch.setenv("TND_VMM_STATS_SHIM", "0")
    vmm, torch = armed
    assert vmm.install() is True
    assert vmm.stats_shimmed() == ()
    with pytest.raises(RuntimeError, match="does not yet support resetPeakStats"):
        torch.cuda.reset_peak_memory_stats()


def test_stats_shim_not_applied_when_the_swap_fails(vmm_allocator, monkeypatch, tmp_path):
    """A process that did NOT arm must keep stock torch stats. Patching on a
    failed swap would silently zero real numbers for the stock allocator."""
    monkeypatch.setenv("TND_VMM_ALLOCATOR", "1")
    monkeypatch.delenv("TND_VMM_STATS_SHIM", raising=False)
    lib = tmp_path / "libtnd_alloc.so"
    lib.touch()
    monkeypatch.setenv("TND_ALLOC_LIB", str(lib))

    torch = _fake_torch()
    torch.cuda.memory.change_current_allocator.side_effect = RuntimeError("swap refused")
    monkeypatch.setitem(sys.modules, "torch", torch)

    with pytest.raises(RuntimeError, match="swap refused"):
        vmm_allocator.install()

    assert vmm_allocator.stats_shimmed() == ()
    with pytest.raises(RuntimeError, match="does not yet support resetPeakStats"):
        torch.cuda.reset_peak_memory_stats()


def test_stats_shim_not_applied_when_wedge_disabled(vmm_allocator, monkeypatch):
    monkeypatch.delenv("TND_VMM_ALLOCATOR", raising=False)
    torch = _fake_torch()
    monkeypatch.setitem(sys.modules, "torch", torch)
    assert vmm_allocator.install() is False
    assert vmm_allocator.stats_shimmed() == ()
    with pytest.raises(RuntimeError, match="does not yet support resetPeakStats"):
        torch.cuda.reset_peak_memory_stats()
