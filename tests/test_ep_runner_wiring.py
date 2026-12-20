"""EP Phase 0 — runner wiring unit tests (CPU-testable; GPU parts skip-guarded).

Covers the two EP Phase 0 runner-wiring surfaces:

- ``python/tnd/_ep_runner.py`` — the ``GenerationModelRunner`` dispatcher
  create+attach wiring (``maybe_attach_ep_dispatcher``), the per-step
  ``max_tokens`` deduction, the idempotency contract with the frozen parity
  rig (``tests/test_ep_parity_deepseek.py`` attaches its own dispatcher
  first), the non-MoE loud abort, and the teardown ordering helper.
- ``python/tnd/serve.py`` — the NCCL 2.28.9 ``LD_PRELOAD`` re-exec guard
  (``_ep_nccl_preload_guard``).

Everything here runs on CPU with fake models; the only torch-touching test
(the EP-less-build abort) skips itself when a real EP build is registered,
and the real-factory integration test skips without CUDA + ``tnd_ep``.
Plan/contract: the EP phase 0 dispatcher design.
"""
from __future__ import annotations

import os
import sys

import pytest

_HERE = os.path.dirname(__file__)
_PYTHON_DIR = os.path.join(_HERE, "..", "python")
_BUILD_DIR = os.environ.get("TND_BUILD_DIR", os.path.join(_HERE, "..", "build"))
sys.path.insert(0, _PYTHON_DIR)
if os.path.isdir(_BUILD_DIR):
    sys.path.insert(0, _BUILD_DIR)

from tnd import _ep_runner  # noqa: E402
from tnd import serve as tnd_serve  # noqa: E402
from tnd.config import ep_expert_shard, ep_rank, ep_world_size  # noqa: E402

# DS-V2-Lite dims (benchmarks/tune_moe.py:17): E=64, top_k=6, hidden=2048.
_N_ROUTED, _TOP_K, _HIDDEN = 64, 6, 2048


# ----------------------------------------------------------------------
# Fakes — mirror the real EP surface with attribute probes, no torch.
# ----------------------------------------------------------------------
class _FakeMoE:
    """Stands in for ``DeepseekMoE``: EP attach hook + MoE dims."""

    def __init__(self, n_routed=_N_ROUTED, top_k=_TOP_K, hidden_size=_HIDDEN):
        self.n_routed = n_routed
        self.top_k = top_k
        self.hidden_size = hidden_size
        self._ep_dispatcher = None
        self.attach_calls = []

    def attach_ep_dispatcher(self, dispatcher) -> None:
        self.attach_calls.append(dispatcher)
        self._ep_dispatcher = dispatcher


class _FakeDenseMLP:
    """Stands in for ``DeepseekV2MLP``: no EP surface at all."""


class _FakeModel:
    """Stands in for ``TndDeepseekV2ForCausalLM``: a model-level
    ``attach_ep_dispatcher`` hook that walks the MoE layers (dense layers
    skipped by the probe, exactly like the real walk)."""

    def __init__(self, layers):
        self._layers = list(layers)
        self.hook_calls = []

    def modules(self):
        return [self, *self._layers]

    def attach_ep_dispatcher(self, dispatcher) -> None:
        self.hook_calls.append(dispatcher)
        for layer in self._layers:
            if hasattr(layer, "attach_ep_dispatcher"):
                layer.attach_ep_dispatcher(dispatcher)


class _FakeModelNoHook:
    """A model exposing MoE layers but NO model-level attach hook — the
    per-module fallback path."""

    def __init__(self, layers):
        self._layers = list(layers)

    def modules(self):
        return list(self._layers)


def _factory_recording(calls, sentinel):
    # Keyword names match tnd._ep_ops.make_ep_dispatcher: the runner calls it by keyword.
    def factory(world_size, rank, n_experts, top_k, hidden, max_tokens):
        calls.append((world_size, rank, n_experts, top_k, hidden, max_tokens))
        return sentinel
    return factory


def _factory_boom(*_args, **_kwargs):
    raise AssertionError("dispatcher factory must not run in this case")


# ----------------------------------------------------------------------
# 1. Env parsing via the config accessors (no re-parsing in the wiring).
# ----------------------------------------------------------------------
class TestEnvParsing:
    def test_accessors_and_shard(self, monkeypatch):
        monkeypatch.setenv("TND_EP_WORLD_SIZE", "2")
        monkeypatch.setenv("TND_EP_RANK", "1")
        assert ep_world_size() == 2
        assert ep_rank() == 1
        assert ep_expert_shard(_N_ROUTED) == (2, 1, 32)

    def test_world1_explicit_is_valid(self, monkeypatch):
        monkeypatch.setenv("TND_EP_WORLD_SIZE", "1")
        monkeypatch.delenv("TND_EP_RANK", raising=False)
        assert ep_expert_shard(_N_ROUTED) == (1, 0, _N_ROUTED)

    def test_rank_out_of_range_aborts(self, monkeypatch):
        monkeypatch.setenv("TND_EP_WORLD_SIZE", "2")
        monkeypatch.setenv("TND_EP_RANK", "2")
        with pytest.raises(RuntimeError, match="TND_EP_RANK"):
            ep_expert_shard(_N_ROUTED)

    def test_partial_shard_aborts(self, monkeypatch):
        monkeypatch.setenv("TND_EP_WORLD_SIZE", "3")
        monkeypatch.setenv("TND_EP_RANK", "0")
        with pytest.raises(RuntimeError, match="partial expert shard"):
            ep_expert_shard(_N_ROUTED)  # 64 % 3 != 0


# ----------------------------------------------------------------------
# 2. Trigger discipline: no env => the wiring never runs.
# ----------------------------------------------------------------------
class TestNoEnv:
    def test_no_env_never_runs(self, monkeypatch):
        monkeypatch.delenv("TND_EP_WORLD_SIZE", raising=False)
        assert not _ep_runner.ep_wiring_requested()
        layers = [_FakeMoE(), _FakeMoE()]
        model = _FakeModel(layers)
        got = _ep_runner.maybe_attach_ep_dispatcher(
            model, max_batch_size=8, max_num_batched_tokens=128,
            make_dispatcher=_factory_boom,
        )
        assert got is None
        assert model.hook_calls == []
        assert all(layer.attach_calls == [] for layer in layers)
        assert all(layer._ep_dispatcher is None for layer in layers)

    def test_env_presence_is_the_trigger(self, monkeypatch):
        monkeypatch.setenv("TND_EP_WORLD_SIZE", "1")
        assert _ep_runner.ep_wiring_requested()


# ----------------------------------------------------------------------
# 3. Idempotency: a pre-attached dispatcher (the rig) => complete no-op.
# ----------------------------------------------------------------------
class TestIdempotentAttach:
    def test_pre_attached_is_untouched(self, monkeypatch):
        monkeypatch.setenv("TND_EP_WORLD_SIZE", "2")
        monkeypatch.setenv("TND_EP_RANK", "0")
        existing = object()
        layers = [_FakeMoE(), _FakeMoE()]
        layers[0]._ep_dispatcher = existing  # the rig's own attach
        model = _FakeModel(layers)
        got = _ep_runner.maybe_attach_ep_dispatcher(
            model, max_batch_size=8, max_num_batched_tokens=128,
            make_dispatcher=_factory_boom,
        )
        assert got is existing  # handed back for observability only
        assert model.hook_calls == []
        assert layers[1].attach_calls == []
        assert layers[1]._ep_dispatcher is None

    def test_second_wiring_call_is_a_noop(self, monkeypatch):
        monkeypatch.setenv("TND_EP_WORLD_SIZE", "2")
        monkeypatch.setenv("TND_EP_RANK", "1")
        layers = [_FakeMoE(), _FakeMoE(), _FakeMoE()]
        model = _FakeModel(layers)
        calls, sentinel = [], object()
        kwargs = dict(
            max_batch_size=64, max_num_batched_tokens=8192,
            make_dispatcher=_factory_recording(calls, sentinel),
        )
        first = _ep_runner.maybe_attach_ep_dispatcher(model, **kwargs)
        second = _ep_runner.maybe_attach_ep_dispatcher(model, **kwargs)
        assert first is sentinel and second is sentinel
        assert calls == [(2, 1, _N_ROUTED, _TOP_K, _HIDDEN, 8192)]  # once


# ----------------------------------------------------------------------
# 4. Create + attach when nothing is attached.
# ----------------------------------------------------------------------
class TestAttach:
    def test_model_level_hook_path(self, monkeypatch):
        monkeypatch.setenv("TND_EP_WORLD_SIZE", "2")
        monkeypatch.setenv("TND_EP_RANK", "1")
        layers = [_FakeMoE(), _FakeMoE(), _FakeDenseMLP(), _FakeMoE()]
        model = _FakeModel(layers)
        calls, sentinel = [], object()
        got = _ep_runner.maybe_attach_ep_dispatcher(
            model, max_batch_size=64, max_num_batched_tokens=8192,
            make_dispatcher=_factory_recording(calls, sentinel),
        )
        assert got is sentinel
        # GLOBAL n_routed is passed; the dispatcher deduces the shard itself.
        assert calls == [(2, 1, _N_ROUTED, _TOP_K, _HIDDEN, 8192)]
        assert model.hook_calls == [sentinel]
        moe_layers = [m for m in layers if isinstance(m, _FakeMoE)]
        assert all(m._ep_dispatcher is sentinel for m in moe_layers)

    def test_per_module_fallback_without_model_hook(self, monkeypatch):
        monkeypatch.setenv("TND_EP_WORLD_SIZE", "4")
        monkeypatch.setenv("TND_EP_RANK", "3")
        layers = [_FakeMoE(), _FakeMoE()]
        model = _FakeModelNoHook(layers)
        calls, sentinel = [], object()
        got = _ep_runner.maybe_attach_ep_dispatcher(
            model, max_batch_size=8, max_num_batched_tokens=128,
            make_dispatcher=_factory_recording(calls, sentinel),
        )
        assert got is sentinel
        assert calls == [(4, 3, _N_ROUTED, _TOP_K, _HIDDEN, 128)]
        assert all(m.attach_calls == [sentinel] for m in layers)

    def test_world1_explicit_attaches(self, monkeypatch):
        # EP=1 through the EP ops is the plan's degenerate case (the rig's
        # baseline mode) — explicit env still wires the dispatcher.
        monkeypatch.setenv("TND_EP_WORLD_SIZE", "1")
        model = _FakeModel([_FakeMoE()])
        calls, sentinel = [], object()
        got = _ep_runner.maybe_attach_ep_dispatcher(
            model, max_batch_size=4, max_num_batched_tokens=64,
            make_dispatcher=_factory_recording(calls, sentinel),
        )
        assert got is sentinel
        assert calls == [(1, 0, _N_ROUTED, _TOP_K, _HIDDEN, 64)]

    def test_bad_shard_env_aborts_before_factory(self, monkeypatch):
        monkeypatch.setenv("TND_EP_WORLD_SIZE", "3")  # 64 % 3 != 0
        monkeypatch.setenv("TND_EP_RANK", "0")
        model = _FakeModel([_FakeMoE()])
        with pytest.raises(RuntimeError, match="partial expert shard"):
            _ep_runner.maybe_attach_ep_dispatcher(
                model, max_batch_size=8, max_num_batched_tokens=128,
                make_dispatcher=_factory_boom,
            )


# ----------------------------------------------------------------------
# 5. max_tokens deduction — tightest correct per-step T bound.
# ----------------------------------------------------------------------
class TestMaxTokensDeduction:
    def test_token_budget_is_the_bound(self):
        # The C++ scheduler budgets EVERY row (decode + prefill chunk) from
        # max_batched_tokens_, so typical configs deduce to it.
        assert _ep_runner._resolve_max_tokens(64, 8192) == 8192
        assert _ep_runner._resolve_max_tokens(256, 8192) == 8192

    def test_decode_side_bound_wins_when_larger(self):
        # Pathological mnt < max_batch_size: keep the decode side safe.
        assert _ep_runner._resolve_max_tokens(4096, 2048) == 4096

    def test_unsupplied_falls_back_to_scheduler_default(self):
        # 0 = "caller did not supply" => SchedulerConfig default (8192), the
        # engine's own default when its caller likewise supplied nothing.
        assert _ep_runner._resolve_max_tokens(128, 0) == 8192
        assert _ep_runner._resolve_max_tokens(16384, 0) == 16384

    def test_deduction_reaches_the_factory(self, monkeypatch):
        monkeypatch.setenv("TND_EP_WORLD_SIZE", "2")
        monkeypatch.setenv("TND_EP_RANK", "0")
        model = _FakeModel([_FakeMoE()])
        calls, sentinel = [], object()
        _ep_runner.maybe_attach_ep_dispatcher(
            model, max_batch_size=64, max_num_batched_tokens=2048,
            make_dispatcher=_factory_recording(calls, sentinel),
        )
        assert calls[0][-1] == 2048


# ----------------------------------------------------------------------
# 6. Env set + non-MoE model => loud abort (partial-shard rule).
# ----------------------------------------------------------------------
class TestNonMoEAbort:
    def test_dense_model_aborts(self, monkeypatch):
        monkeypatch.setenv("TND_EP_WORLD_SIZE", "2")
        monkeypatch.setenv("TND_EP_RANK", "0")
        model = _FakeModel([_FakeDenseMLP(), _FakeDenseMLP()])
        with pytest.raises(RuntimeError, match="no sparse MoE layers"):
            _ep_runner.maybe_attach_ep_dispatcher(
                model, max_batch_size=8, max_num_batched_tokens=128,
                make_dispatcher=_factory_boom,
            )

    def test_moduleless_object_aborts(self, monkeypatch):
        monkeypatch.setenv("TND_EP_WORLD_SIZE", "2")
        monkeypatch.setenv("TND_EP_RANK", "0")
        with pytest.raises(RuntimeError, match="no sparse MoE layers"):
            _ep_runner.maybe_attach_ep_dispatcher(
                object(), max_batch_size=8, max_num_batched_tokens=128,
                make_dispatcher=_factory_boom,
            )


# ----------------------------------------------------------------------
# 7. EP-less build (TND_ENABLE_EP=OFF) + env => loud abort, real resolution.
# ----------------------------------------------------------------------
class TestEpBuildMissing:
    def test_missing_ep_build_aborts(self, monkeypatch):
        from tnd import _ep_ops
        if _ep_ops.dispatcher_available():
            pytest.skip(
                "EP build registered — the real factory would init NCCL; "
                "covered by the GPU integration test instead"
            )
        monkeypatch.setenv("TND_EP_WORLD_SIZE", "2")
        monkeypatch.setenv("TND_EP_RANK", "0")
        model = _FakeModel([_FakeMoE()])
        with pytest.raises(RuntimeError, match="TND_ENABLE_EP"):
            _ep_runner.maybe_attach_ep_dispatcher(
                model, max_batch_size=8, max_num_batched_tokens=128,
            )  # no injected factory => the real tnd._ep_ops resolution


# ----------------------------------------------------------------------
# 8. Teardown: graph banks die before the dispatcher.
# ----------------------------------------------------------------------
class TestTeardown:
    def test_drops_graphs_then_detaches(self):
        dispatcher = object()
        layer = _FakeMoE()
        layer._ep_dispatcher = dispatcher
        model = _FakeModel([layer])

        class _Runner:
            pass

        runner = _Runner()
        runner.model = model
        runner._ep_dispatcher = dispatcher
        runner._graph_runner = object()
        runner._prefill_graph_runner = object()
        runner._verify_graph_runner = object()

        _ep_runner.teardown_ep_dispatcher(runner)

        assert runner._graph_runner is None
        assert runner._prefill_graph_runner is None
        assert runner._verify_graph_runner is None
        assert model.hook_calls == [None]  # detach idiom (the rig's attach(None))
        assert layer._ep_dispatcher is None
        assert runner._ep_dispatcher is None
        # Idempotent: second call is a no-op.
        _ep_runner.teardown_ep_dispatcher(runner)

    def test_a_v4_model_drops_its_own_graphs_and_each_layer_detaches(self):
        """DeepSeek-V4 owns graph banks that record the EP all-to-all (prefill,
        chunk 2+, selecting decode, verify) and has no model-level attach hook.
        One autobench run on 4 EP ranks: rank 0 printed degraded_batches= and then
        did not exit for 60 s (the dispatcher's ncclCommDestroy beside a live
        recording graph is the likely frame). The teardown drops the model's
        banks and detaches every layer, so the dispatcher dies inside teardown
        with no recording graph alive."""
        dispatcher = object()
        layers = [_FakeMoE(), _FakeMoE()]
        for layer in layers:
            layer._ep_dispatcher = dispatcher
        model = _FakeModelNoHook(layers)
        banks = ("_pf_graphs", "_chunk_graphs", "_select_graphs", "_verify_graphs")
        for attr in banks:
            setattr(model, attr, object())

        class _Runner:
            pass

        runner = _Runner()
        runner.model = model
        runner._ep_dispatcher = dispatcher
        runner._graph_runner = object()

        _ep_runner.teardown_ep_dispatcher(runner)

        assert all(getattr(model, attr) is None for attr in banks)
        assert all(layer._ep_dispatcher is None for layer in layers)
        assert runner._ep_dispatcher is None and runner._graph_runner is None

    def test_noop_when_never_wired(self):
        class _Runner:
            _ep_dispatcher = None

        runner = _Runner()
        runner._graph_runner = object()
        _ep_runner.teardown_ep_dispatcher(runner)
        assert runner._graph_runner is not None  # untouched on the no-op path


# ----------------------------------------------------------------------
# 9. serve.py NCCL 2.28.9 preload re-exec guard.
# ----------------------------------------------------------------------
_FAKE_LIB = "/fake/site-packages/nvidia/nccl/lib/libnccl.so.2"


class TestNcclPreloadGuard:
    def test_no_ep_env_no_exec(self, monkeypatch):
        monkeypatch.delenv("TND_EP_WORLD_SIZE", raising=False)
        # The guard also fires on TP — a suite run
        # under the TP env must not make this case look like a trigger.
        monkeypatch.delenv("TND_TP_WORLD_SIZE", raising=False)
        monkeypatch.delenv(tnd_serve._EP_NCCL_PRELOAD_SENTINEL, raising=False)
        execs = []
        monkeypatch.setattr(os, "execvpe", lambda *a: execs.append(a))
        tnd_serve._ep_nccl_preload_guard()
        assert execs == []

    def test_sentinel_set_no_exec(self, monkeypatch):
        monkeypatch.setenv("TND_EP_WORLD_SIZE", "2")
        monkeypatch.setenv(tnd_serve._EP_NCCL_PRELOAD_SENTINEL, "1")
        execs = []
        monkeypatch.setattr(os, "execvpe", lambda *a: execs.append(a))
        tnd_serve._ep_nccl_preload_guard()
        assert execs == []

    def test_already_preloaded_no_exec(self, monkeypatch):
        monkeypatch.setenv("TND_EP_WORLD_SIZE", "2")
        monkeypatch.delenv(tnd_serve._EP_NCCL_PRELOAD_SENTINEL, raising=False)
        monkeypatch.setenv("LD_PRELOAD", "/usr/lib/x86_64-linux-gnu/libnccl.so.2")
        execs = []
        monkeypatch.setattr(os, "execvpe", lambda *a: execs.append(a))
        tnd_serve._ep_nccl_preload_guard()
        assert execs == []

    def test_reexec_prepends_lib_and_sets_sentinel(self, monkeypatch):
        monkeypatch.setenv("TND_EP_WORLD_SIZE", "2")
        monkeypatch.delenv(tnd_serve._EP_NCCL_PRELOAD_SENTINEL, raising=False)
        monkeypatch.delenv("LD_PRELOAD", raising=False)
        monkeypatch.setattr(tnd_serve, "_find_ep_nccl_lib", lambda: _FAKE_LIB)
        execs = []
        monkeypatch.setattr(os, "execvpe", lambda *a: execs.append(a))
        tnd_serve._ep_nccl_preload_guard()
        assert len(execs) == 1
        exe, argv, env = execs[0]
        assert exe == sys.executable
        assert argv == [sys.executable, *sys.argv]
        assert env["LD_PRELOAD"] == _FAKE_LIB
        assert env[tnd_serve._EP_NCCL_PRELOAD_SENTINEL] == "1"
        assert env["TND_EP_WORLD_SIZE"] == "2"

    def test_reexec_keeps_existing_ld_preload_after_lib(self, monkeypatch):
        monkeypatch.setenv("TND_EP_WORLD_SIZE", "2")
        monkeypatch.delenv(tnd_serve._EP_NCCL_PRELOAD_SENTINEL, raising=False)
        monkeypatch.setenv("LD_PRELOAD", "/lib/libfoo.so")
        monkeypatch.setattr(tnd_serve, "_find_ep_nccl_lib", lambda: _FAKE_LIB)
        execs = []
        monkeypatch.setattr(os, "execvpe", lambda *a: execs.append(a))
        tnd_serve._ep_nccl_preload_guard()
        assert execs[0][2]["LD_PRELOAD"] == f"{_FAKE_LIB}:/lib/libfoo.so"

    def test_missing_lib_loud_abort_with_remedy(self, monkeypatch):
        monkeypatch.setenv("TND_EP_WORLD_SIZE", "2")
        monkeypatch.delenv(tnd_serve._EP_NCCL_PRELOAD_SENTINEL, raising=False)
        monkeypatch.delenv("LD_PRELOAD", raising=False)
        monkeypatch.setattr(tnd_serve, "_find_ep_nccl_lib", lambda: None)
        execs = []
        monkeypatch.setattr(os, "execvpe", lambda *a: execs.append(a))
        with pytest.raises(RuntimeError, match="nvidia-nccl-cu13==2.28.9"):
            tnd_serve._ep_nccl_preload_guard()
        assert execs == []

    def test_degenerate_world_one_does_not_trigger(self, monkeypatch):
        """TND_TP_WORLD_SIZE=1 opens no communicator (tp_group.h world==1 leg),
        so the guard must not re-exec — and must not abort when the pip NCCL
        closure is absent. The plan's degenerate TP=1 parity leg has to run on
        any box."""
        monkeypatch.delenv("TND_EP_WORLD_SIZE", raising=False)
        monkeypatch.setenv("TND_TP_WORLD_SIZE", "1")
        monkeypatch.delenv(tnd_serve._EP_NCCL_PRELOAD_SENTINEL, raising=False)
        monkeypatch.delenv("LD_PRELOAD", raising=False)
        monkeypatch.setattr(tnd_serve, "_find_ep_nccl_lib", lambda: None)
        execs = []
        monkeypatch.setattr(os, "execvpe", lambda *a: execs.append(a))
        tnd_serve._ep_nccl_preload_guard()   # must not raise
        assert execs == []

    def test_tp_world_two_triggers(self, monkeypatch):
        monkeypatch.delenv("TND_EP_WORLD_SIZE", raising=False)
        monkeypatch.setenv("TND_TP_WORLD_SIZE", "2")
        monkeypatch.delenv(tnd_serve._EP_NCCL_PRELOAD_SENTINEL, raising=False)
        monkeypatch.delenv("LD_PRELOAD", raising=False)
        monkeypatch.setattr(tnd_serve, "_find_ep_nccl_lib", lambda: _FAKE_LIB)
        execs = []
        monkeypatch.setattr(os, "execvpe", lambda *a: execs.append(a))
        tnd_serve._ep_nccl_preload_guard()
        assert len(execs) == 1
        assert execs[0][2]["LD_PRELOAD"] == _FAKE_LIB
        assert execs[0][2]["TND_TP_WORLD_SIZE"] == "2"

    def test_unparseable_world_size_still_triggers(self, monkeypatch):
        monkeypatch.delenv("TND_EP_WORLD_SIZE", raising=False)
        monkeypatch.setenv("TND_TP_WORLD_SIZE", "two")
        monkeypatch.delenv(tnd_serve._EP_NCCL_PRELOAD_SENTINEL, raising=False)
        monkeypatch.delenv("LD_PRELOAD", raising=False)
        monkeypatch.setattr(tnd_serve, "_find_ep_nccl_lib", lambda: None)
        monkeypatch.setattr(os, "execvpe", lambda *a: None)
        with pytest.raises(RuntimeError, match="nvidia-nccl-cu13==2.28.9"):
            tnd_serve._ep_nccl_preload_guard()

    def test_candidates_probe_site_paths_user_first(self):
        import site

        candidates = tnd_serve._ep_nccl_lib_candidates()
        assert candidates, "expected at least one site-path candidate"
        assert all(
            c.endswith(os.path.join("nvidia", "nccl", "lib", "libnccl.so.2"))
            for c in candidates
        )
        try:
            user = site.getusersitepackages()
        except Exception:  # noqa: BLE001
            user = None
        if isinstance(user, str) and user:
            assert candidates[0].startswith(user)


# ----------------------------------------------------------------------
# 10. GPU / real-build integration — skip-guarded.
# ----------------------------------------------------------------------
def _cuda_and_ep_build() -> bool:
    try:
        import torch
        if not torch.cuda.is_available():
            return False
        from tnd import _ep_ops
        return _ep_ops.dispatcher_available()
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(
    not _cuda_and_ep_build(),
    reason="needs CUDA + a TND_ENABLE_EP build (runs on the GPU box)",
)
class TestRealFactoryIntegration:
    def test_real_dispatcher_attach_world1(self, monkeypatch):
        """World=1 degenerate path through the REAL factory + fake model:
        the wiring resolves ``tnd._ep_ops.make_ep_dispatcher`` itself, the
        C++ ctor validates (E, N, k, hidden, max_tokens), and the model hook
        receives the live handle."""
        monkeypatch.setenv("TND_EP_WORLD_SIZE", "1")
        monkeypatch.setenv("TND_EP_RANK", "0")
        layer = _FakeMoE()
        model = _FakeModel([layer])
        dispatcher = _ep_runner.maybe_attach_ep_dispatcher(
            model, max_batch_size=4, max_num_batched_tokens=64,
        )
        assert dispatcher is not None
        assert layer._ep_dispatcher is dispatcher
        assert int(dispatcher.world_size()) == 1
        assert int(dispatcher.max_tokens()) == 64
