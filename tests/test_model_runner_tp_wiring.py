"""TP Phase 0 — runner wiring + rank-local KV sizing unit tests (CPU-only).

Covers the two TP Phase 0 runner surfaces (task T3 of dense tensor parallelism):

- ``python/tnd/_tp_runner.py`` — the ``GenerationModelRunner`` group
  create+attach wiring (``maybe_attach_tp_group``): env-presence trigger,
  idempotency with the parity rig's own attach, the loud aborts (no TP surface
  on the model, TP-less build at world > 1), and the teardown ordering helper
  (graph banks die before the group — ``ncclCommFinalize`` hangs on a live
  captured ``cudaGraphExec``).
- ``python/tnd/model_runner_base.py`` — the KV pool sized with the RANK-LOCAL
  KV-head count, and the AUTO block sizer charged per-block bytes for the
  sharded tensors rather than the full ones.

No CUDA, no torch device work, no model load: fake models + monkeypatched env,
mirroring ``tests/test_ep_runner_wiring.py``.

Run: ``PYTHONPATH=build python -m pytest tests/test_model_runner_tp_wiring.py -q``
"""
from __future__ import annotations

import copy
import os
import sys
from types import SimpleNamespace

import pytest

_HERE = os.path.dirname(__file__)
_PYTHON_DIR = os.path.join(_HERE, "..", "python")
_BUILD_DIR = os.environ.get("TND_BUILD_DIR", os.path.join(_HERE, "..", "build"))
sys.path.insert(0, _PYTHON_DIR)
if os.path.isdir(_BUILD_DIR):
    sys.path.insert(0, _BUILD_DIR)

from tnd import _tp_runner  # noqa: E402
from tnd.config import (  # noqa: E402
    _per_block_kv_bytes,
    tp_shard_dims,
    tp_wiring_requested,
)


def _qwen25_7b_cfg():
    """Qwen2.5-7B shape — the Phase 0 model (28 L, d=3584, H=28, H_kv=4,
    I=18944, V=151936)."""
    return SimpleNamespace(
        num_hidden_layers=28,
        num_attention_heads=28,
        num_key_value_heads=4,
        head_dim=128,
        hidden_size=3584,
        intermediate_size=18944,
        vocab_size=151936,
    )


# ----------------------------------------------------------------------
# Fakes — mirror the TP surface with attribute probes, no torch.
# ----------------------------------------------------------------------
class _FakeTpModel:
    """Stands in for ``TndLlamaForCausalLM``: a model-level ``attach_tp_group``
    hook that records the handle at ``model._tp_group`` (the idempotency probe
    the runner contract requires)."""

    def __init__(self):
        self._tp_group = None
        self.hook_calls = []

    def attach_tp_group(self, group) -> None:
        self.hook_calls.append(group)
        self._tp_group = group


class _FakeNoTpModel:
    """A model with no TP surface at all — e.g. an MoE/MLA model loaded under
    the TP env by mistake."""


def _factory_recording(calls, sentinel):
    def factory(world, rank, hidden):
        calls.append((world, rank, hidden))
        return sentinel
    return factory


def _factory_boom(*_args, **_kwargs):
    raise AssertionError("TpGroup factory must not run in this case")


# ----------------------------------------------------------------------
# 1. Trigger discipline: env PRESENCE, not value.
# ----------------------------------------------------------------------
class TestTrigger:
    def test_no_env_never_runs(self, monkeypatch):
        monkeypatch.delenv("TND_TP_WORLD_SIZE", raising=False)
        assert not tp_wiring_requested()
        model = _FakeTpModel()
        got = _tp_runner.maybe_attach_tp_group(
            model, config=_qwen25_7b_cfg(), make_group=_factory_boom,
        )
        assert got is None
        assert model.hook_calls == []
        assert model._tp_group is None

    def test_no_env_does_not_even_need_a_tp_model(self, monkeypatch):
        # Pre-TP behaviour is byte-identical: the wiring returns before it
        # probes the model at all.
        monkeypatch.delenv("TND_TP_WORLD_SIZE", raising=False)
        assert _tp_runner.maybe_attach_tp_group(
            _FakeNoTpModel(), config=_qwen25_7b_cfg(),
            make_group=_factory_boom,
        ) is None

    def test_world1_explicit_is_the_trigger(self, monkeypatch):
        monkeypatch.setenv("TND_TP_WORLD_SIZE", "1")
        assert tp_wiring_requested()


# ----------------------------------------------------------------------
# 2. Create + attach.
# ----------------------------------------------------------------------
class TestAttach:
    def test_attaches_with_deduced_geometry(self, monkeypatch):
        monkeypatch.setenv("TND_TP_WORLD_SIZE", "2")
        monkeypatch.setenv("TND_TP_RANK", "1")
        model = _FakeTpModel()
        calls, sentinel = [], object()
        got = _tp_runner.maybe_attach_tp_group(
            model, config=_qwen25_7b_cfg(),
            make_group=_factory_recording(calls, sentinel),
        )
        assert got is sentinel
        # hidden is the FULL width — collective payloads are [B, 3584].
        assert calls == [(2, 1, 3584)]
        assert model.hook_calls == [sentinel]
        assert model._tp_group is sentinel

    def test_world1_explicit_attaches_same_path(self, monkeypatch):
        # TP=1 through the TP ops is the plan's degenerate leg (rule 2): the
        # same call sites run, collectives are local no-ops.
        monkeypatch.setenv("TND_TP_WORLD_SIZE", "1")
        monkeypatch.delenv("TND_TP_RANK", raising=False)
        model = _FakeTpModel()
        calls, sentinel = [], object()
        got = _tp_runner.maybe_attach_tp_group(
            model, config=_qwen25_7b_cfg(),
            make_group=_factory_recording(calls, sentinel),
        )
        assert got is sentinel
        assert calls == [(1, 0, 3584)]


# ----------------------------------------------------------------------
# 3. Idempotency: the parity rig attaches its own group first.
# ----------------------------------------------------------------------
class TestIdempotentAttach:
    def test_pre_attached_is_untouched(self, monkeypatch):
        monkeypatch.setenv("TND_TP_WORLD_SIZE", "2")
        monkeypatch.setenv("TND_TP_RANK", "0")
        existing = object()
        model = _FakeTpModel()
        model._tp_group = existing  # the rig's own attach
        got = _tp_runner.maybe_attach_tp_group(
            model, config=_qwen25_7b_cfg(), make_group=_factory_boom,
        )
        assert got is existing  # handed back for observability only
        assert model.hook_calls == []

    def test_loader_geometry_is_not_a_group(self, monkeypatch):
        """DeepSeek's `shard_for_tp` left the loader's TpShard in `_tp_group`.
        The old check read that as an attached group and skipped the attach, so
        no collective ever ran and TP>1 output was garbage
        DeepSeek-V2-Lite on 2x RTX PRO 6000, GLM-5.2 on 8x H200). A TpShard
        must not stop the real group from being created and attached."""
        from tnd.config import tp_shard_dims
        monkeypatch.setenv("TND_TP_WORLD_SIZE", "2")
        monkeypatch.setenv("TND_TP_RANK", "0")
        model = _FakeTpModel()
        model._tp_group = tp_shard_dims(_qwen25_7b_cfg())  # what the loader left
        calls, sentinel = [], object()
        got = _tp_runner.maybe_attach_tp_group(
            model, config=_qwen25_7b_cfg(),
            make_group=_factory_recording(calls, sentinel),
        )
        assert got is sentinel
        assert calls == [(2, 0, 3584)]
        assert model.hook_calls == [sentinel]

    def test_second_wiring_call_is_a_noop(self, monkeypatch):
        monkeypatch.setenv("TND_TP_WORLD_SIZE", "4")
        monkeypatch.setenv("TND_TP_RANK", "3")
        model = _FakeTpModel()
        calls, sentinel = [], object()
        kwargs = dict(
            config=_qwen25_7b_cfg(),
            make_group=_factory_recording(calls, sentinel),
        )
        first = _tp_runner.maybe_attach_tp_group(model, **kwargs)
        second = _tp_runner.maybe_attach_tp_group(model, **kwargs)
        assert first is sentinel and second is sentinel
        assert calls == [(4, 3, 3584)]  # created once


# ----------------------------------------------------------------------
# 4. Loud aborts (Law 1: never a silent partial shard).
# ----------------------------------------------------------------------
class TestLoudAborts:
    def test_model_without_tp_surface_aborts(self, monkeypatch):
        monkeypatch.setenv("TND_TP_WORLD_SIZE", "2")
        monkeypatch.setenv("TND_TP_RANK", "0")
        with pytest.raises(RuntimeError, match="attach_tp_group"):
            _tp_runner.maybe_attach_tp_group(
                _FakeNoTpModel(), config=_qwen25_7b_cfg(),
                make_group=_factory_boom,
            )

    def test_indivisible_kv_heads_abort_before_factory(self, monkeypatch):
        # H_kv=4 with N=8: the KV cache shards BY KV head, so this is refused
        # rather than replicated (plan rule 4 / the TP ∈ {2,4} bound).
        monkeypatch.setenv("TND_TP_WORLD_SIZE", "8")
        monkeypatch.setenv("TND_TP_RANK", "0")
        with pytest.raises(RuntimeError, match="num_attention_heads|num_key_value_heads"):
            _tp_runner.maybe_attach_tp_group(
                _FakeTpModel(), config=_qwen25_7b_cfg(),
                make_group=_factory_boom,
            )

    def test_rank_out_of_range_aborts(self, monkeypatch):
        monkeypatch.setenv("TND_TP_WORLD_SIZE", "2")
        monkeypatch.setenv("TND_TP_RANK", "2")
        with pytest.raises(RuntimeError, match="TND_TP_RANK"):
            _tp_runner.maybe_attach_tp_group(
                _FakeTpModel(), config=_qwen25_7b_cfg(),
                make_group=_factory_boom,
            )


# ----------------------------------------------------------------------
# 5. TP-less build: abort at world > 1, run group-less at world == 1.
# ----------------------------------------------------------------------
def _tp_build_registered() -> bool:
    try:
        from tnd import _tp_ops
        return bool(_tp_ops.tp_ops_available())
    except Exception:  # noqa: BLE001 — no _tp_ops module / no torch classes
        return False


@pytest.mark.skipif(
    _tp_build_registered(),
    reason="TP build registered — the real factory would init NCCL; covered "
           "by the GPU integration test instead",
)
class TestTpBuildMissing:
    def test_world2_aborts(self, monkeypatch):
        monkeypatch.setenv("TND_TP_WORLD_SIZE", "2")
        monkeypatch.setenv("TND_TP_RANK", "0")
        model = _FakeTpModel()
        with pytest.raises(RuntimeError, match="TND_ENABLE_TP"):
            # no injected factory => the real tnd._tp_ops resolution
            _tp_runner.maybe_attach_tp_group(model, config=_qwen25_7b_cfg())
        assert model._tp_group is None

    def test_world1_attaches_the_degenerate_group(self, monkeypatch):
        # No tnd_tp library needed at world=1: _tp_ops hands back the local
        # group so the model's call sites still run (composition rule 2).
        monkeypatch.setenv("TND_TP_WORLD_SIZE", "1")
        monkeypatch.setenv("TND_TP_RANK", "0")
        model = _FakeTpModel()
        got = _tp_runner.maybe_attach_tp_group(model, config=_qwen25_7b_cfg())
        assert got is not None
        assert model.hook_calls == [got]
        assert (got.world_size, got.rank, got.hidden) == (1, 0, 3584)


# ----------------------------------------------------------------------
# 6. Teardown: graph banks die BEFORE the group.
# ----------------------------------------------------------------------
class _Runner:
    pass


class TestTeardown:
    def test_drops_graphs_then_detaches(self):
        group = object()
        model = _FakeTpModel()
        model._tp_group = group

        runner = _Runner()
        runner.model = model
        runner._tp_group = group
        runner._graph_runner = object()
        runner._prefill_graph_runner = object()
        runner._verify_graph_runner = object()

        _tp_runner.teardown_tp_group(runner)

        assert runner._graph_runner is None
        assert runner._prefill_graph_runner is None
        assert runner._verify_graph_runner is None
        assert model.hook_calls == [None]  # detach idiom (the rig's attach(None))
        assert model._tp_group is None
        assert runner._tp_group is None
        # Idempotent: second call is a no-op.
        _tp_runner.teardown_tp_group(runner)

    def test_noop_when_never_wired(self):
        runner = _Runner()
        runner._tp_group = None
        runner._graph_runner = object()
        _tp_runner.teardown_tp_group(runner)
        assert runner._graph_runner is not None  # untouched on the no-op path

    def test_noop_when_runner_has_no_attr(self):
        _tp_runner.teardown_tp_group(_Runner())  # must not raise


# ----------------------------------------------------------------------
# 7. Rank-local KV sizing (the model_runner_base derivation, as arithmetic).
# ----------------------------------------------------------------------
class TestRankLocalKvSizing:
    def test_kv_heads_shard_and_qo_heads_shard(self, monkeypatch):
        monkeypatch.setenv("TND_TP_WORLD_SIZE", "2")
        monkeypatch.setenv("TND_TP_RANK", "1")
        tp = tp_shard_dims(_qwen25_7b_cfg())
        assert (tp.num_kv_heads, tp.num_heads, tp.head_dim) == (2, 14, 128)

    def test_per_block_bytes_halve_at_tp2(self, monkeypatch):
        """The KV pool's per-block cost — what PagedKVCache actually allocates
        per rank — must be sized from the rank-local KV heads, else the AUTO
        sizer over-charges by N and half the freed memory goes unused."""
        cfg = _qwen25_7b_cfg()
        full = _per_block_kv_bytes(cfg, block_size=16, dtype_size=2)
        monkeypatch.setenv("TND_TP_WORLD_SIZE", "2")
        monkeypatch.setenv("TND_TP_RANK", "0")
        tp = tp_shard_dims(cfg)
        # The exact shim model_runner_base builds for the auto-sizer.
        sharded_cfg = copy.copy(cfg)
        sharded_cfg.num_key_value_heads = tp.num_kv_heads
        sharded_cfg.head_dim = tp.head_dim
        sharded = _per_block_kv_bytes(sharded_cfg, block_size=16, dtype_size=2)
        assert sharded * 2 == full
        assert sharded == 28 * 2 * 2 * 128 * 16 * 2

    def test_world1_sizing_is_identical_to_pre_tp(self, monkeypatch):
        cfg = _qwen25_7b_cfg()
        monkeypatch.setenv("TND_TP_WORLD_SIZE", "1")
        tp = tp_shard_dims(cfg)
        assert tp.num_kv_heads == cfg.num_key_value_heads
        assert tp.num_heads == cfg.num_attention_heads
        assert tp.head_dim == cfg.head_dim
