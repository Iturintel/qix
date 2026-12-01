"""TP Phase 0 — op-seam + NCCL-preload-guard unit tests (CPU-only, no NCCL).

Covers the two Python surfaces of plan task T1
(the TP phase 0 dense design):

- ``python/tnd/_tp_ops.py`` — the degenerate world=1 group that needs no
  ``tnd_tp`` library at all (the parity rig's TP=1 leg), the loud abort at
  world > 1 without one, and the collective counters the telemetry gate reads.
- ``python/tnd/serve.py`` — the NCCL 2.28.9 ``LD_PRELOAD`` re-exec guard, now
  triggered by ``TND_TP_WORLD_SIZE`` as well as ``TND_EP_WORLD_SIZE`` (a
  TP-only process would otherwise map torch's bundled 2.27.3 and hang in comm
  init — the EP T0 finding). The trigger logic is asserted by monkeypatching
  ``os.execvpe``; no process is ever spawned.

Everything here runs on CPU torch. ``tp_ops_available`` is monkeypatched to
False in the degenerate tests so they exercise the library-less path on a box
that *does* have a ``TND_ENABLE_TP=ON`` build too.
"""
from __future__ import annotations

import os
import sys

import pytest
import torch

_HERE = os.path.dirname(__file__)
_PYTHON_DIR = os.path.join(_HERE, "..", "python")
_BUILD_DIR = os.environ.get("TND_BUILD_DIR", os.path.join(_HERE, "..", "build"))
sys.path.insert(0, _PYTHON_DIR)
if os.path.isdir(_BUILD_DIR):
    sys.path.insert(0, _BUILD_DIR)

from tnd import _tp_ops  # noqa: E402
from tnd import serve as tnd_serve  # noqa: E402


@pytest.fixture
def no_tp_lib(monkeypatch):
    """Force the library-less path (deterministic on any build)."""
    monkeypatch.setattr(_tp_ops, "tp_ops_available", lambda: False)


# ----------------------------------------------------------------------
# 1. world == 1 degenerate group — no tnd_tp library required.
# ----------------------------------------------------------------------
class TestDegenerateGroup:
    def test_make_group_without_library(self, no_tp_lib):
        group = _tp_ops.make_tp_group(1, 0, 3584)
        assert isinstance(group, _tp_ops._LocalTpGroup)
        assert (group.world_size, group.rank, group.hidden) == (1, 0, 3584)
        assert _tp_ops.collective_counts(group) == (0, 0)

    def test_all_reduce_sum_is_identity(self, no_tp_lib):
        group = _tp_ops.make_tp_group(1, 0, 8)
        x = torch.randn(4, 8)
        out = _tp_ops.all_reduce_sum(group, x)
        assert out is x  # no copy at world=1
        assert torch.equal(out, x)

    def test_all_gather_is_identity(self, no_tp_lib):
        group = _tp_ops.make_tp_group(1, 0, 8)
        # [B_sampled, vocab_local] with vocab_local == vocab_padded at N=1.
        x = torch.randn(3, 128)
        out = _tp_ops.all_gather(group, x)
        assert out is x
        assert out.shape == (3, 128)

    def test_counters_track_the_step_budget(self, no_tp_lib):
        # One decode step of a 28-layer model: 2 AR/layer + 1 embed AR, 1 AG.
        group = _tp_ops.make_tp_group(1, 0, 3584)
        x = torch.zeros(2, 3584)
        for _ in range(57):
            _tp_ops.all_reduce_sum(group, x)
        _tp_ops.all_gather(group, torch.zeros(2, 64))
        assert _tp_ops.collective_counts(group) == (57, 1)


# ----------------------------------------------------------------------
# 2. Loud aborts (Law 1 — a partial/uncompleted shard never runs).
# ----------------------------------------------------------------------
class TestLoudAborts:
    def test_world_gt_1_without_library_names_the_build_flag(self, no_tp_lib):
        with pytest.raises(RuntimeError, match="TND_ENABLE_TP=ON"):
            _tp_ops.make_tp_group(2, 1, 3584)

    def test_bad_rank_aborts(self, no_tp_lib):
        with pytest.raises(RuntimeError, match="rank"):
            _tp_ops.make_tp_group(2, 2, 3584)

    def test_bad_world_aborts(self, no_tp_lib):
        with pytest.raises(RuntimeError, match="world"):
            _tp_ops.make_tp_group(0, 0, 3584)


# ----------------------------------------------------------------------
# 3. serve.py preload guard — TP triggers it too (plan T1).
# ----------------------------------------------------------------------
_FAKE_LIB = "/fake/site-packages/nvidia/nccl/lib/libnccl.so.2"


@pytest.fixture
def guard_env(monkeypatch):
    """Clean guard state + an exec recorder (the guard never really execs)."""
    for env in tnd_serve._NCCL_PRELOAD_TRIGGER_ENVS:
        monkeypatch.delenv(env, raising=False)
    monkeypatch.delenv(tnd_serve._EP_NCCL_PRELOAD_SENTINEL, raising=False)
    monkeypatch.delenv("LD_PRELOAD", raising=False)
    monkeypatch.setattr(tnd_serve, "_find_ep_nccl_lib", lambda: _FAKE_LIB)
    execs: list = []
    monkeypatch.setattr(os, "execvpe", lambda *a: execs.append(a))
    return execs


class TestNcclPreloadGuardTpTrigger:
    def test_no_env_no_exec(self, guard_env):
        tnd_serve._ep_nccl_preload_guard()
        assert guard_env == []

    def test_tp_only_env_triggers_reexec(self, guard_env, monkeypatch):
        monkeypatch.setenv("TND_TP_WORLD_SIZE", "2")
        tnd_serve._ep_nccl_preload_guard()
        assert len(guard_env) == 1
        exe, argv, env = guard_env[0]
        assert exe == sys.executable
        assert argv == [sys.executable, *sys.argv]
        assert env["LD_PRELOAD"] == _FAKE_LIB
        assert env[tnd_serve._EP_NCCL_PRELOAD_SENTINEL] == "1"
        assert env["TND_TP_WORLD_SIZE"] == "2"

    def test_tp_world_1_does_not_trigger(self, guard_env, monkeypatch):
        # Value, not presence: a world of 1 opens no communicator at all
        # (csrc/distributed/tp_group.h constructs without touching NCCL), so
        # forcing the pip NCCL closure would abort the degenerate parity leg
        # on any box that lacks it.
        monkeypatch.setenv("TND_TP_WORLD_SIZE", "1")
        tnd_serve._ep_nccl_preload_guard()
        assert guard_env == []

    def test_ep_world_1_does_not_trigger(self, guard_env, monkeypatch):
        # Same rule on the shared trigger: EP at world 1 is EP-off.
        monkeypatch.setenv("TND_EP_WORLD_SIZE", "1")
        tnd_serve._ep_nccl_preload_guard()
        assert guard_env == []

    def test_ep_env_still_triggers(self, guard_env, monkeypatch):
        monkeypatch.setenv("TND_EP_WORLD_SIZE", "2")
        tnd_serve._ep_nccl_preload_guard()
        assert len(guard_env) == 1

    def test_both_envs_exec_once(self, guard_env, monkeypatch):
        monkeypatch.setenv("TND_EP_WORLD_SIZE", "2")
        monkeypatch.setenv("TND_TP_WORLD_SIZE", "2")
        tnd_serve._ep_nccl_preload_guard()
        assert len(guard_env) == 1

    def test_sentinel_blocks_reexec_loop(self, guard_env, monkeypatch):
        monkeypatch.setenv("TND_TP_WORLD_SIZE", "2")
        monkeypatch.setenv(tnd_serve._EP_NCCL_PRELOAD_SENTINEL, "1")
        tnd_serve._ep_nccl_preload_guard()
        assert guard_env == []

    def test_operator_ld_preload_wins(self, guard_env, monkeypatch):
        monkeypatch.setenv("TND_TP_WORLD_SIZE", "2")
        monkeypatch.setenv("LD_PRELOAD", "/usr/lib/libnccl.so.2")
        tnd_serve._ep_nccl_preload_guard()
        assert guard_env == []

    def test_existing_ld_preload_kept_after_the_lib(self, guard_env, monkeypatch):
        monkeypatch.setenv("TND_TP_WORLD_SIZE", "2")
        monkeypatch.setenv("LD_PRELOAD", "/lib/libfoo.so")
        tnd_serve._ep_nccl_preload_guard()
        assert guard_env[0][2]["LD_PRELOAD"] == f"{_FAKE_LIB}:/lib/libfoo.so"

    def test_missing_lib_aborts_naming_the_tp_env(self, guard_env, monkeypatch):
        monkeypatch.setenv("TND_TP_WORLD_SIZE", "2")
        monkeypatch.setattr(tnd_serve, "_find_ep_nccl_lib", lambda: None)
        with pytest.raises(RuntimeError, match="TND_TP_WORLD_SIZE=2"):
            tnd_serve._ep_nccl_preload_guard()
        assert guard_env == []


if __name__ == "__main__":  # pragma: no cover — CLI convenience
    sys.exit(pytest.main([__file__, "-v"]))



class TestSequenceParallelCollectives:
    """T1 of the V4 TP sequence-parallel work: reduce_scatter_sum and
    all_gather_rows beside the Phase 0 pair. World 1 is the identity and only
    counts; the torch twins define the two-rank semantics the rig uses."""

    def test_world1_is_identity_and_counts_apart(self, no_tp_lib):
        group = _tp_ops.make_tp_group(1, 0, 64)
        x = torch.randn(4, 64)
        assert _tp_ops.reduce_scatter_sum(group, x) is x
        assert _tp_ops.all_gather_rows(group, x) is x
        assert _tp_ops.sp_collective_counts(group) == (1, 1)
        assert _tp_ops.collective_counts(group) == (0, 0), "the Phase 0 counts do not move"

    def test_reduce_scatter_rows_ref_is_the_sum_then_this_ranks_rows(self):
        a = torch.arange(8.0).reshape(4, 2)
        b = torch.ones(4, 2) * 10
        assert torch.equal(_tp_ops.reduce_scatter_rows_ref([a, b], 0), (a + b)[:2])
        assert torch.equal(_tp_ops.reduce_scatter_rows_ref([a, b], 1), (a + b)[2:])
        with pytest.raises(AssertionError, match="do not divide"):
            _tp_ops.reduce_scatter_rows_ref([torch.zeros(3, 2), torch.zeros(3, 2)], 0)

    def test_all_gather_rows_ref_concatenates_in_rank_order(self):
        parts = [torch.full((2, 3), float(r)) for r in range(3)]
        out = _tp_ops.all_gather_rows_ref(parts)
        assert out.shape == (6, 3) and out[0, 0] == 0 and out[2, 0] == 1 and out[5, 0] == 2

    def test_the_pair_inverts(self):
        """reduce_scatter then all_gather_rows across the ranks equals the all-reduce."""
        parts = [torch.randn(6, 5) for _ in range(3)]
        total = sum(parts)
        pieces = [_tp_ops.reduce_scatter_rows_ref(parts, r) for r in range(3)]
        torch.testing.assert_close(_tp_ops.all_gather_rows_ref(pieces), total)

    def test_free_ops_dispatch_to_the_two_new_ops(self, monkeypatch):
        calls = []

        class _Ops:
            def reduce_scatter_sum(self, g, x):
                calls.append(("rs", g, x)); return x[:1]

            def all_gather_rows(self, g, x):
                calls.append(("ag", g, x)); return x

        monkeypatch.setattr(_tp_ops, "_free_ops", lambda: True)
        monkeypatch.setattr(_tp_ops.torch.ops, "tnd_tp", _Ops(), raising=False)
        x = torch.zeros(2, 4)
        _tp_ops.reduce_scatter_sum("G", x)
        _tp_ops.all_gather_rows("G", x)
        assert [c[0] for c in calls] == ["rs", "ag"] and calls[0][1] == "G"

    def test_the_cpp_surface_names_both_ops(self):
        """No CUDA here: pin the binding and the NCCL leg by text, so a rename
        on one side fails this before the CI's verify-tp-compile job."""
        root = os.path.join(_HERE, "..", "csrc", "distributed")
        bind = open(os.path.join(root, "tp_torch_bindings.cpp")).read()
        grp = open(os.path.join(root, "tp_group.h")).read()
        leg = open(os.path.join(root, "tp_nccl.cpp")).read()
        for op in ("reduce_scatter_sum", "all_gather_rows"):
            assert f'm.def("{op}(__torch__.torch.classes.tnd_tp.TpGroup group, "' in bind, op
            assert f'm.impl("{op}", &{op}_op);' in bind, op
            assert f"torch::Tensor {op}(torch::Tensor x)" in grp, op
        assert "ncclReduceScatter(" in leg and "tnd_tp_reduce_scatter_sum" in grp
        assert "return {all_reduce_calls_, all_gather_calls_, reduce_scatter_calls_," in grp
