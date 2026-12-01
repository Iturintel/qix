"""Rank-context binding: CUDA-ordinal divergence, inert default, fail-closed.

Plan item: the distributed foundations design
Verification "Test 5 — native caller chain mutation" (rank-context half) and the
frozen-ready ordering item "TND_DISTRIBUTED_MANIFEST set but native lib not
loaded -> serve() raises".

No GPU, no C++ and no torch build required: ``tnd.serve`` imports only the
stdlib at module scope and imports torch lazily, so the rank-device entry point
is driven with a recording fake ``torch`` and a fake adapter module injected into
``sys.modules['tnd.kv_cache']``. The two tests that must exercise the *real*
adapter skip with a reason when torch is absent, so a green run on an editing
host can never be mistaken for proof that the adapter works.

What this file proves:

  * ``TND_DISTRIBUTED_MANIFEST`` unset (or empty) is the CPU-only default: the
    entry point returns ``None``, ``args.device`` is untouched, no CUDA device is
    set and the adapter module is never consulted — byte-identical to pre-RDMA.
  * With the manifest set, the device is ``cuda:<RankContext.cuda_ordinal>``, NOT
    ``cuda:<tp_rank>``. With ``CUDA_VISIBLE_DEVICES=3`` the process-visible
    ordinal is 0 while the local/TP rank is 3: the two coordinates diverge and
    the ordinal is the one that reaches ``torch.cuda.set_device``.
  * With the manifest set but no native library, the entry point raises instead
    of silently binding no device (fail-closed placement).
  * The capture-entry gate is sealed by the registration hook; an unsealed
    runner with RDMA enabled fails it, so deleting the hook cannot pass
    silently.

    python -m pytest tests/test_distributed_rank_context_binding.py -v
"""
from __future__ import annotations

import os
import sys
import types
from unittest import mock

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "python"))

import tnd  # noqa: E402
import tnd.serve as serve  # noqa: E402

_MANIFEST_ENV = "TND_DISTRIBUTED_MANIFEST"


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class _Args:
    """The slice of ``serve.main()``'s namespace the entry point reads."""

    def __init__(self, device: str = "cuda", tp_size: int = 4, tp_rank: int = 3):
        self.device = device
        self.tensor_parallel_size = tp_size
        self.tp_rank = tp_rank


class _RecordingCuda:
    def __init__(self) -> None:
        self.set_device_calls: list[int] = []

    def set_device(self, index) -> None:
        self.set_device_calls.append(int(index))


class _FakeTorch(types.ModuleType):
    """Records ``torch.cuda.set_device`` without needing a torch install."""

    def __init__(self) -> None:
        super().__init__("torch")
        self.cuda = _RecordingCuda()


class _FakeAdapter:
    """Stand-in for the ``distributed_ops`` adapter section of kv_cache.py."""

    def __init__(self, ctx=None, error: Exception | None = None) -> None:
        self.calls: list = []
        self._ctx = ctx
        self._error = error

    def rdma_enabled(self) -> bool:
        self.calls.append("rdma_enabled")
        return True

    def build_rank_context(self, manifest_path: str):
        self.calls.append(("build_rank_context", manifest_path))
        if self._error is not None:
            raise self._error
        return self._ctx


def _install_adapter(monkeypatch, adapter: _FakeAdapter) -> _FakeAdapter:
    """Make ``from tnd import kv_cache as distributed_ops`` resolve to ``adapter``.

    Both spellings are patched: the package attribute (what ``from X import Y``
    reads when it is already set) and ``sys.modules`` (what the import statement
    falls back to).
    """
    monkeypatch.setitem(sys.modules, "tnd.kv_cache", adapter)
    monkeypatch.setattr(tnd, "kv_cache", adapter, raising=False)
    return adapter


def _install_fake_torch(monkeypatch) -> _FakeTorch:
    fake = _FakeTorch()
    monkeypatch.setitem(sys.modules, "torch", fake)
    return fake


def _rank_ctx(**kw):
    """A RankContext-shaped object; only the fields the entry point reads."""
    base = dict(
        global_rank=3,
        world_size=4,
        local_rank=3,
        local_world_size=4,
        group_rank=3,
        cuda_ordinal=0,
        gpu_uuid="GPU-00000000-0000-0000-0000-000000000003",
        node_id="node-0",
        node_ip="10.0.0.1",
        epoch_id="eg-2026-09-20T00:00:00Z-node-0-init",
    )
    base.update(kw)
    return types.SimpleNamespace(**base)


def _bind(args, **kw):
    """Call the real serve.py entry point; it is the only rank-device authority."""
    fn = getattr(serve, "_bind_rank_context_device", None)
    assert fn is not None, (
        "serve.py must expose _bind_rank_context_device(args, manifest_path=None) "
        "(plan step 3: RankContext.cuda_ordinal replaces the cuda:<tp_rank> "
        "conflation at serve.py:1837)"
    )
    return fn(args, **kw)


def _generation_hook():
    """The real registration hook, or skip with a reason."""
    try:
        from tnd.model_runner import GenerationModelRunner
    except Exception as exc:  # pragma: no cover - host without the ext/loader
        pytest.skip(f"tnd.model_runner not importable on this host: {exc}")
    method = getattr(GenerationModelRunner, "_register_kv_for_rdma", None)
    assert method is not None, "GenerationModelRunner must define _register_kv_for_rdma"
    return method


def _capture_gate_fails(runner, ops) -> bool:
    """The capture-entry gate, mirroring the production expression.

    Production (``GenerationModelRunner.__init__``)::

        if distributed_ops.rdma_enabled() and not getattr(self, '_rdma_sealed', False):
            raise RuntimeError(...)

    It is an inline statement inside a model-loading ``__init__`` and cannot be
    invoked without a GPU model, so the expression is asserted here as the
    contract: unsealed + RDMA-enabled MUST fail. The ``False`` default is the
    load-bearing part — with a ``True`` default a deleted hook would satisfy the
    gate and the gate would prove nothing.
    """
    return bool(ops.rdma_enabled() and not getattr(runner, "_rdma_sealed", False))


# ---------------------------------------------------------------------------
# Default (manifest unset) — the path must be byte-identical
# ---------------------------------------------------------------------------


def test_manifest_unset_leaves_device_and_torch_untouched(monkeypatch):
    monkeypatch.delenv(_MANIFEST_ENV, raising=False)
    adapter = _install_adapter(monkeypatch, _FakeAdapter(ctx=_rank_ctx()))
    fake_torch = _install_fake_torch(monkeypatch)
    args = _Args(device="cuda", tp_size=4, tp_rank=3)

    assert _bind(args) is None

    assert args.device == "cuda"
    assert fake_torch.cuda.set_device_calls == []
    assert adapter.calls == []


def test_empty_manifest_is_treated_as_unset(monkeypatch):
    monkeypatch.setenv(_MANIFEST_ENV, "")
    adapter = _install_adapter(monkeypatch, _FakeAdapter(ctx=_rank_ctx()))
    fake_torch = _install_fake_torch(monkeypatch)
    args = _Args(device="cuda", tp_size=4, tp_rank=3)

    assert _bind(args) is None

    assert args.device == "cuda"
    assert fake_torch.cuda.set_device_calls == []
    assert adapter.calls == []


# ---------------------------------------------------------------------------
# Manifest set — the ordinal, not the rank
# ---------------------------------------------------------------------------


def test_manifest_set_binds_cuda_ordinal_not_tp_rank(monkeypatch):
    monkeypatch.setenv(_MANIFEST_ENV, "/etc/tnd/mesh.json")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    ctx = _rank_ctx(local_rank=3, group_rank=3, cuda_ordinal=0)
    adapter = _install_adapter(monkeypatch, _FakeAdapter(ctx=ctx))
    fake_torch = _install_fake_torch(monkeypatch)
    args = _Args(device="cuda", tp_size=4, tp_rank=3)

    got = _bind(args)

    assert got is ctx
    assert adapter.calls == [("build_rank_context", "/etc/tnd/mesh.json")]
    # CUDA_VISIBLE_DEVICES=3 => visible ordinal 0 while local/TP rank is 3.
    assert args.device == "cuda:0"
    assert fake_torch.cuda.set_device_calls == [0]
    assert args.device != f"cuda:{args.tp_rank}"
    assert args.device != f"cuda:{ctx.local_rank}"


def test_explicit_manifest_path_argument_is_built(monkeypatch):
    monkeypatch.setenv(_MANIFEST_ENV, "/etc/tnd/mesh.json")
    ctx = _rank_ctx(cuda_ordinal=1)
    adapter = _install_adapter(monkeypatch, _FakeAdapter(ctx=ctx))
    _install_fake_torch(monkeypatch)
    args = _Args(device="cuda", tp_size=4, tp_rank=3)

    assert _bind(args, manifest_path="/tmp/override.json") is ctx
    assert adapter.calls == [("build_rank_context", "/tmp/override.json")]
    assert args.device == "cuda:1"


# ---------------------------------------------------------------------------
# Fail-closed placement
# ---------------------------------------------------------------------------


def test_manifest_set_without_native_lib_raises(monkeypatch):
    """The adapter's own fail-closed RuntimeError must reach the caller."""
    monkeypatch.setenv(_MANIFEST_ENV, "/etc/tnd/mesh.json")
    adapter = _install_adapter(
        monkeypatch,
        _FakeAdapter(error=RuntimeError("tnd_distributed_native not loaded")),
    )
    fake_torch = _install_fake_torch(monkeypatch)
    args = _Args(device="cuda", tp_size=4, tp_rank=3)

    with pytest.raises(RuntimeError, match="not loaded"):
        _bind(args)

    # Never partially bound: the device is exactly what it was before the call.
    assert args.device == "cuda"
    assert fake_torch.cuda.set_device_calls == []
    assert adapter.calls == [("build_rank_context", "/etc/tnd/mesh.json")]


def test_real_adapter_is_inert_without_the_native_module():
    pytest.importorskip("torch", reason="tnd.kv_cache imports torch")
    import tnd.kv_cache as kv_cache

    with mock.patch.object(kv_cache, "_native", None):
        assert kv_cache.rdma_enabled() is False
        with pytest.raises(RuntimeError, match="not loaded"):
            kv_cache.build_rank_context("/etc/tnd/mesh.json")
        # Fail-closed, then inert: the no-argument helpers must not raise.
        kv_cache.seal_registrations()
        assert kv_cache.bind_thread(object()) is None
        kv_cache.unbind_thread(None)


# ---------------------------------------------------------------------------
# Seal-before-capture gate
# ---------------------------------------------------------------------------


def test_rdma_enabled_seals_the_mr_set_before_capture():
    pytest.importorskip("torch", reason="tnd.kv_cache imports torch")
    import tnd.kv_cache as kv_cache

    hook = _generation_hook()
    runner = types.SimpleNamespace(
        kv_cache=types.SimpleNamespace(cache=object(), pools={}, index_pool=None),
        model=None,
    )
    ops = mock.MagicMock()
    ops.rdma_enabled.return_value = True

    with mock.patch.object(kv_cache, "rdma_enabled", return_value=True), \
            mock.patch.object(kv_cache, "register_kv_cache", return_value="h0"), \
            mock.patch.object(kv_cache, "seal_registrations") as seal:
        hook(runner)

    seal.assert_called_once_with()
    assert runner._rdma_sealed is True
    assert _capture_gate_fails(runner, ops) is False


def test_missing_hook_fails_the_capture_gate():
    ops = mock.MagicMock()
    ops.rdma_enabled.return_value = True
    ops_off = mock.MagicMock()
    ops_off.rdma_enabled.return_value = False

    unsealed = types.SimpleNamespace()  # the hook never ran
    assert not getattr(unsealed, "_rdma_sealed", False)

    # Gate fires: unsealed + RDMA enabled => capture must not proceed.
    assert _capture_gate_fails(unsealed, ops) is True
    # ...and does NOT fire on the CPU-only default, so the guard cannot be
    # "always fails" boilerplate.
    assert _capture_gate_fails(unsealed, ops_off) is False
