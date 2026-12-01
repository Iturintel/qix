"""Freeze guard + transactional registration hook for RDMA-registered KV caches.

Plan item: the distributed foundations' verification
"Test 4 — KV cache freeze guard" (plus the registration-hook half of
"Test 5 — native caller chain mutation").

What this file proves, CPU-only (no GPU, no NIC, no C++ ``_tnd_distributed``):

  * ``PagedKVCache.freeze_for_rdma()`` latches ``_rdma_frozen``. An un-frozen
    cache has the attribute absent/false, so the guard cannot be a no-op that
    fires for every cache.
  * ``resize()`` on a frozen cache raises ``RuntimeError`` **before mutating
    anything** — not after reallocating and freeing the registered tensor. The
    frozen guard also wins over the pre-existing shrink ``ValueError``: the
    registered-tensor hazard is the more dangerous one and must be the one
    reported.
  * ``resize()`` before freeze is the untouched legacy path (grow preserves
    contents; shrink still raises ``ValueError``).
  * ``GenerationModelRunner._register_kv_for_rdma`` registers the actual tensor
    roots (not the wrapper object), seals exactly once, and rolls every prior
    registration back if a later one fails — so graph capture can never see a
    half-registered MR set.
  * ``ArenaOwnedKVCache`` is refused by the hook's ``isinstance`` guard BEFORE
    the ``hasattr(kv_cache, "cache")`` branch. That ordering matters: the
    subclass keeps a one-block dummy ``cache`` tensor (``kv_cache.py:263-267``),
    so the ``hasattr`` branch alone would register 2 KiB of nothing and report
    success.

``tnd.kv_cache`` imports torch, so the whole module is gated on torch being
importable (the repo convention for torch-touching CPU tests — see
``tests/test_attention_backend.py``). ``tnd.model_runner`` additionally drags
the CUDA extension and the model loader, so the hook tests skip with a reason on
a host that cannot import it; they never report a false pass.

    python -m pytest tests/test_kv_cache_freeze.py -v
"""
from __future__ import annotations

import os
import sys
import types
from unittest import mock

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "python"))

torch = pytest.importorskip("torch", reason="tnd.kv_cache imports torch")

import tnd.kv_cache as kv_cache  # noqa: E402
from tnd.kv_cache import ArenaOwnedKVCache, MLAPagedKVCache, PagedKVCache  # noqa: E402

_FREEZE_MSG = "Cannot resize an RDMA-registered KV cache"


# ---------------------------------------------------------------------------
# Fixtures / stub runner
# ---------------------------------------------------------------------------


def _paged(num_blocks: int = 4, block_size: int = 4) -> PagedKVCache:
    """Smallest CPU PagedKVCache: 2 layers x K,V x 4 blocks x 2 heads x 4 x 8."""
    return PagedKVCache(
        num_layers=2,
        num_kv_heads=2,
        head_dim=8,
        num_blocks=num_blocks,
        block_size=block_size,
        dtype=torch.float32,
        device="cpu",
    )


def _mla(num_blocks: int = 4, block_size: int = 4) -> MLAPagedKVCache:
    return MLAPagedKVCache(
        num_layers=2,
        num_blocks=num_blocks,
        block_size=block_size,
        kv_lora_rank=16,
        qk_rope_head_dim=8,
        dtype=torch.float32,
        device="cpu",
    )


def _arena_owned(num_blocks: int = 8) -> ArenaOwnedKVCache:
    return ArenaOwnedKVCache(
        num_layers=2,
        num_kv_heads=2,
        head_dim=8,
        num_blocks=num_blocks,
        block_size=4,
        dtype=torch.float32,
        device="cpu",
        arena_bytes_per_block=4096,
    )


class _KvRootsStub:
    """A KV cache handle exposing several distinct GPU roots.

    Only the attributes the hook reads (``cache``, ``pools``, ``index_pool``).
    Used to drive the real hook without materialising a V4 cache, which needs a
    model config and the V4 window/compressor arenas.
    """

    def __init__(self, cache, pools=None, index_pool=None):
        self.cache = cache
        self.pools = {} if pools is None else pools
        self.index_pool = index_pool


class _RunnerStub:
    """Stand-in for ``GenerationModelRunner``: exactly what the hook touches."""

    def __init__(self, kv_cache_obj, model=None):
        self.kv_cache = kv_cache_obj
        self.model = model
        self.device = "cpu"
        self.dtype = torch.float32


def _hook():
    """The real transactional hook, or skip with a reason.

    ``tnd.model_runner`` imports the CUDA extension, the CUDA-graph runner and
    the model loader. On an editing host that cannot import it, skipping is the
    honest outcome — a stubbed copy of the hook would test nothing.
    """
    try:
        from tnd.model_runner import GenerationModelRunner
    except Exception as exc:  # pragma: no cover - host without the ext/loader
        pytest.skip(f"tnd.model_runner not importable on this host: {exc}")
    method = getattr(GenerationModelRunner, "_register_kv_for_rdma", None)
    assert method is not None, (
        "GenerationModelRunner must define _register_kv_for_rdma (plan step 5); "
        "its absence is the hook being deleted"
    )
    return method


def _runner(stub_kv) -> _RunnerStub:
    return _RunnerStub(stub_kv)


def _attach(runner: _RunnerStub) -> _RunnerStub:
    """Bind the real (unbound) hook method onto the stub runner instance."""
    runner._register_kv_for_rdma = types.MethodType(_hook(), runner)
    return runner


# ---------------------------------------------------------------------------
# Freeze guard — PagedKVCache
# ---------------------------------------------------------------------------


def test_freeze_sets_flag():
    kv = _paged()
    assert not getattr(kv, "_rdma_frozen", False)
    kv.freeze_for_rdma()
    assert kv._rdma_frozen is True


def test_resize_after_freeze_raises_before_any_mutation():
    kv = _paged(num_blocks=4)
    before = kv.cache
    kv.freeze_for_rdma()

    with pytest.raises(RuntimeError, match=_FREEZE_MSG):
        kv.resize(6)

    # The registered tensor must not have been reallocated/freed on the way to
    # the error: block count, shape and buffer identity all unchanged.
    assert kv.num_blocks == 4
    assert kv.cache is before
    assert kv.cache.shape[2] == 4


def test_freeze_guard_wins_over_the_shrink_error():
    """A frozen cache asked to shrink reports the RDMA hazard, not ValueError.

    Both are errors; only one of them tells the operator that freeing the
    backing would strand the MR.
    """
    kv = _paged(num_blocks=4)
    kv.freeze_for_rdma()
    with pytest.raises(RuntimeError, match=_FREEZE_MSG):
        kv.resize(2)


def test_resize_before_freeze_is_the_legacy_path():
    kv = _paged(num_blocks=4)
    old = kv.cache
    kv.resize(6)

    assert kv.num_blocks == 6
    assert kv.cache.shape[2] == 6
    assert kv.cache[:, :, :4].equal(old)
    assert not getattr(kv, "_rdma_frozen", False)


def test_shrink_before_freeze_still_raises_value_error():
    kv = _paged(num_blocks=4)
    with pytest.raises(ValueError):
        kv.resize(2)
    assert kv.num_blocks == 4


def test_mla_cache_exposes_the_same_freeze_guard():
    kv = _mla()
    kv.freeze_for_rdma()
    assert kv._rdma_frozen is True
    # Freezing is a latch on the handle, never a copy/mutation of the arena.
    assert kv.cache.shape == (2, 4, 4, 24)


# ---------------------------------------------------------------------------
# Transactional registration hook — GenerationModelRunner._register_kv_for_rdma
# ---------------------------------------------------------------------------


def test_standard_cache_root_is_registered_then_sealed():
    kv = _paged()
    runner = _attach(_runner(kv))

    with mock.patch.object(kv_cache, "rdma_enabled", return_value=True), \
            mock.patch.object(kv_cache, "register_kv_cache", return_value="h0") as reg, \
            mock.patch.object(kv_cache, "seal_registrations") as seal:
        runner._register_kv_for_rdma()

    # The TENSOR is registered, not the wrapper object.
    assert reg.call_args_list[0].args[0] is kv.cache
    assert reg.call_args_list[0].args[1] == "kv_cache"
    seal.assert_called_once_with()
    assert runner._rdma_sealed is True


def test_registration_is_transactional_on_failure():
    """A failure mid-way deregisters every prior handle and seals nothing."""
    kv = _KvRootsStub(cache=torch.zeros(4), pools={4: torch.zeros(8)})
    runner = _attach(_runner(kv))

    boom = RuntimeError("ibv_reg_mr failed")
    with mock.patch.object(kv_cache, "rdma_enabled", return_value=True), \
            mock.patch.object(kv_cache, "register_kv_cache",
                              side_effect=["h0", boom]) as reg, \
            mock.patch.object(kv_cache, "deregister_kv_cache") as dereg, \
            mock.patch.object(kv_cache, "seal_registrations") as seal:
        with pytest.raises(RuntimeError, match="ibv_reg_mr failed"):
            runner._register_kv_for_rdma()

    assert reg.call_count == 2
    dereg.assert_called_once_with("h0")
    seal.assert_not_called()
    assert not getattr(runner, "_rdma_sealed", False)


def test_arena_owned_cache_is_refused_before_any_registration():
    """The isinstance guard runs BEFORE the hasattr('cache') branch."""
    kv = _arena_owned()
    assert hasattr(kv, "cache"), "ArenaOwnedKVCache keeps a 1-block dummy cache"
    runner = _attach(_runner(kv))

    with mock.patch.object(kv_cache, "rdma_enabled", return_value=True), \
            mock.patch.object(kv_cache, "register_kv_cache") as reg, \
            mock.patch.object(kv_cache, "seal_registrations") as seal:
        with pytest.raises(RuntimeError, match="ArenaOwnedKVCache"):
            runner._register_kv_for_rdma()

    reg.assert_not_called()
    seal.assert_not_called()
    assert not getattr(runner, "_rdma_sealed", False)


def test_rdma_disabled_is_a_noop():
    """The CPU-only default touches no adapter function and stays unsealed."""
    kv = _paged()
    runner = _attach(_runner(kv))

    with mock.patch.object(kv_cache, "rdma_enabled", return_value=False), \
            mock.patch.object(kv_cache, "register_kv_cache") as reg, \
            mock.patch.object(kv_cache, "seal_registrations") as seal:
        runner._register_kv_for_rdma()

    reg.assert_not_called()
    seal.assert_not_called()
    assert not getattr(runner, "_rdma_sealed", False)
