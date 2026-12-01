"""A3 — ``--expert-parallel-size`` on ``tnd.serve`` (CPU-only, no model load).

Step A3 of the multi-GPU H200 V4-Flash design.

Before this flag, expert parallelism was reachable from the CLI in exactly one
way: the TP+EP hybrid (``serve.py``'s ``--tensor-parallel-size`` branch), which
derives the EP world from the TP world. DeepSeek-V4 refuses tensor parallelism,
so it could never reach the hybrid, and therefore could never reach EP at all —
the only launcher that set ``TND_EP_WORLD_SIZE`` was a shell script
(``bench_scripts/ep_dp_serve.sh``).

The behaviour under test is entirely environment translation, so it runs here
without a GPU, NCCL, or a checkpoint. What it cannot check is that a rank then
comes up; that is A4.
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

from tnd import serve as tnd_serve  # noqa: E402

_EP_ENVS = ("TND_EP_WORLD_SIZE", "TND_EP_RANK", "TND_MOE_EP_HYBRID",
            "TND_TP_WORLD_SIZE", "TND_TP_RANK", "MASTER_ADDR", "MASTER_PORT")
# NOT one of the above -- `apply_expert_parallel_env` reads it, never writes it,
# and `test_world_one_touches_nothing` asserts that none of _EP_ENVS is set.
# It is PINNED rather than cleared: the function refuses a world of N in a
# process that can SEE N GPUs (such a process becomes rank 0 and hangs waiting
# for peers nobody started). Every case in this file is a legitimate one-GPU
# rank, so it must look like one on a GPU-bearing runner as much as on a laptop
# with no CUDA at all.
_GPU_VIEW = "CUDA_VISIBLE_DEVICES"


@pytest.fixture(autouse=True)
def clean_env():
    """Snapshot and restore, rather than ``monkeypatch.delenv``.

    ``apply_expert_parallel_env`` writes ``os.environ`` directly, and
    ``monkeypatch.delenv(k, raising=False)`` on an ABSENT key records nothing to
    undo — so a value the test then writes survives teardown and leaks into the
    next module. It leaked exactly once while this file was being written:
    ``TND_EP_WORLD_SIZE=4`` escaped into ``tests/test_v4_stack.py``, where every
    ``V4MoE`` construction correctly refused the shard and 18 unrelated tests
    turned red.

    The product was right and the test was wrong, which is the failure shape
    worth remembering: a global env that says "this process is an EP rank" is
    supposed to be load-bearing.
    """
    saved = {k: os.environ.get(k) for k in _EP_ENVS + (_GPU_VIEW,)}
    for k in _EP_ENVS:
        os.environ.pop(k, None)
    os.environ[_GPU_VIEW] = "0"                   # one GPU: a rank's own view
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@pytest.fixture
def no_config(monkeypatch):
    """`_read_n_routed_experts` reads config.json; there is no model here."""
    monkeypatch.setattr(tnd_serve, "_read_n_routed_experts", lambda *a, **k: None)


def _args(argv):
    return tnd_serve.build_arg_parser().parse_args(["--model", "m"] + argv)


def _apply(argv):
    tnd_serve.apply_expert_parallel_env(_args(argv))


class TestTheEnvItSets:
    def test_world_and_rank(self, no_config):
        _apply(["--expert-parallel-size", "4", "--ep-rank", "2"])
        assert os.environ["TND_EP_WORLD_SIZE"] == "4"
        assert os.environ["TND_EP_RANK"] == "2"

    def test_tensor_parallelism_stays_off(self, no_config):
        """The whole point: V4 refuses TP, so the EP path must not set it."""
        _apply(["--expert-parallel-size", "8"])
        assert "TND_TP_WORLD_SIZE" not in os.environ
        assert "TND_TP_RANK" not in os.environ

    def test_it_is_not_the_hybrid(self, no_config):
        """Attention is replicated, not TP-sharded, so the MoE layer owes no
        all-reduce. `DeepseekMoE` reads this flag to decide that."""
        _apply(["--expert-parallel-size", "4"])
        assert os.environ["TND_MOE_EP_HYBRID"] == "0"

    def test_the_short_alias(self, no_config):
        _apply(["--ep", "2"])
        assert os.environ["TND_EP_WORLD_SIZE"] == "2"

    def test_bootstrap_endpoint(self, no_config):
        """`csrc/distributed/ep_nccl.cpp` reads MASTER_ADDR / MASTER_PORT (+1),
        not TND-specific names — so these flags must set those."""
        _apply(["--ep", "2", "--ep-master-addr", "10.0.0.5",
                "--ep-master-port", "29400"])
        assert os.environ["MASTER_ADDR"] == "10.0.0.5"
        assert os.environ["MASTER_PORT"] == "29400"

    def test_world_one_touches_nothing(self, no_config):
        """The default. Every byte of the pre-A3 launch path must be unchanged."""
        _apply([])
        assert not any(k in os.environ for k in _EP_ENVS)


class TestMisconfigurationIsNamedEarly:
    def test_both_axes_at_once_is_refused(self, no_config):
        """Pure EP and the hybrid both write TND_EP_WORLD_SIZE, from different
        places. Two answers to one question is not a default to pick."""
        with pytest.raises(SystemExit) as e:
            _apply(["--expert-parallel-size", "4",
                    "--tensor-parallel-size", "2"])
        assert e.value.code == 2
        assert "TND_EP_WORLD_SIZE" not in os.environ

    @pytest.mark.parametrize("rank", ["4", "-1", "9"])
    def test_rank_out_of_range(self, no_config, rank):
        with pytest.raises(SystemExit) as e:
            _apply(["--expert-parallel-size", "4", "--ep-rank", rank])
        assert e.value.code == 2
        assert "TND_EP_WORLD_SIZE" not in os.environ

    def test_a_shard_the_model_cannot_take(self, monkeypatch):
        """Refused from config.json, BEFORE the checkpoint is staged.

        `ep_expert_shard` refuses the same geometry at construction, but by then
        every rank has pulled a multi-hundred-GiB checkpoint.
        """
        monkeypatch.setattr(tnd_serve, "_read_n_routed_experts",
                            lambda *a, **k: 100)
        with pytest.raises(SystemExit) as e:
            _apply(["--expert-parallel-size", "8"])
        assert e.value.code == 2
        assert "TND_EP_WORLD_SIZE" not in os.environ

    def test_a_shard_the_model_can_take(self, monkeypatch):
        monkeypatch.setattr(tnd_serve, "_read_n_routed_experts",
                            lambda *a, **k: 256)
        _apply(["--expert-parallel-size", "8"])
        assert os.environ["TND_EP_WORLD_SIZE"] == "8"

    def test_an_unreadable_expert_count_does_not_block(self, no_config):
        """A local path or an offline cache miss must not turn into a refusal;
        `ep_expert_shard` still fails closed at construction."""
        _apply(["--expert-parallel-size", "4"])
        assert os.environ["TND_EP_WORLD_SIZE"] == "4"


class TestAuto:
    """`--expert-parallel-size auto`: the world comes from the node.

    Before it, the number was written out by hand in three places -- a literal
    4 in benchmarks/swebench/start_tnd_dep.sh:38, a literal 8 in
    bench_scripts/ep_dp_serve.sh:18, and `{gpus}` substituted by the benchmark
    harness -- and the flag itself defaulted to 1.
    """

    def test_auto_takes_the_gpus_the_launch_can_see(self, monkeypatch):
        monkeypatch.setattr(tnd_serve, "_read_n_routed_experts", lambda *a, **k: 256)
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
        # Rank 3 of 4: a real rank, pinned to its own GPU by the launcher.
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
        args = _args(["--expert-parallel-size", "4", "--ep-rank", "3"])
        tnd_serve.apply_expert_parallel_env(args)
        assert os.environ["TND_EP_WORLD_SIZE"] == "4"
        assert os.environ["TND_EP_RANK"] == "3"

    def test_a_count_that_does_not_divide_steps_down_for_auto(self, monkeypatch, caplog):
        """256 % 6 = 4. An operator who TYPED 6 is refused (the test below);
        `auto` asked for "as wide as this node goes" and gets the widest world
        that runs, with the idle GPUs named."""
        monkeypatch.setattr(tnd_serve, "_read_n_routed_experts", lambda *a, **k: 256)
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5")
        args = _args(["--expert-parallel-size", "6", "--ep-rank", "5"])
        args.expert_parallel_size = tnd_serve._AutoInt(6)
        args.ep_rank = 3                      # in range for the world it lands on
        with caplog.at_level("WARNING"):
            tnd_serve.apply_expert_parallel_env(args)
        assert os.environ["TND_EP_WORLD_SIZE"] == "4"
        # The stale 6 must not survive: _serve_tnd re-reads it and takes
        # max(it, ep_world_size()), which would put the convoy back on 6.
        assert int(args.expert_parallel_size) == 4
        said = caplog.text
        assert "256" in said and "2 GPU(s) will not be used" in said

    def test_a_typed_count_that_does_not_divide_is_still_refused(self, monkeypatch):
        monkeypatch.setattr(tnd_serve, "_read_n_routed_experts", lambda *a, **k: 256)
        with pytest.raises(SystemExit) as e:
            _apply(["--expert-parallel-size", "6"])
        assert e.value.code == 2
        assert "TND_EP_WORLD_SIZE" not in os.environ

    def test_auto_on_a_node_whose_count_divides_nothing_turns_ep_off(self, monkeypatch):
        monkeypatch.setattr(tnd_serve, "_read_n_routed_experts", lambda *a, **k: 7)
        args = _args(["--expert-parallel-size", "4"])
        args.expert_parallel_size = tnd_serve._AutoInt(4)
        tnd_serve.apply_expert_parallel_env(args)
        # Nothing claimed: one GPU serves the model whole.
        assert "TND_EP_WORLD_SIZE" not in os.environ
        assert int(args.expert_parallel_size) == 1


class TestTheMisLaunchThatHangs:
    """A world of N asked for by a process that can SEE N GPUs.

    An EP rank is a whole one-GPU process started with
    `CUDA_VISIBLE_DEVICES=<rank>` (serve.py says so where it declines to remap
    the device; every launcher does it -- start_tnd_dep.sh:51,
    ep_dp_serve.sh:169, and the benchmark harness). A process that sees the
    whole node and claims the whole world becomes rank 0 of N and blocks on a
    NCCL rendezvous for peers no one started. The run does not fail, it HANGS,
    and the node bills until someone notices.
    """

    def test_it_is_refused_rather_than_left_to_hang(self, monkeypatch, caplog):
        monkeypatch.setattr(tnd_serve, "_read_n_routed_experts", lambda *a, **k: 256)
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
        with caplog.at_level("ERROR"):
            with pytest.raises(SystemExit) as e:
                _apply(["--expert-parallel-size", "4"])
        assert e.value.code == 2
        assert "TND_EP_WORLD_SIZE" not in os.environ
        said = caplog.text
        assert "wait forever" in said and "--ep-rank" in said

    def test_the_message_says_where_the_number_came_from(self, monkeypatch, caplog):
        monkeypatch.setattr(tnd_serve, "_read_n_routed_experts", lambda *a, **k: 256)
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
        args = _args(["--expert-parallel-size", "4"])
        args.expert_parallel_size = tnd_serve._AutoInt(4)
        with caplog.at_level("ERROR"):
            with pytest.raises(SystemExit):
                tnd_serve.apply_expert_parallel_env(args)
        assert "`auto` resolved this" in caplog.text

    def test_a_pinned_rank_is_let_through(self, monkeypatch):
        """The same world, launched the way every launcher launches it."""
        monkeypatch.setattr(tnd_serve, "_read_n_routed_experts", lambda *a, **k: 256)
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
        _apply(["--expert-parallel-size", "4", "--ep-rank", "2"])
        assert os.environ["TND_EP_WORLD_SIZE"] == "4"

    def test_a_rank_above_zero_is_not_second_guessed(self, monkeypatch):
        """Only rank 0 can be the accidental whole-world process; a launcher
        that pins nothing but numbers its ranks is wrong in a way this check
        cannot diagnose, and the rendezvous will say so."""
        monkeypatch.setattr(tnd_serve, "_read_n_routed_experts", lambda *a, **k: 256)
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
        _apply(["--expert-parallel-size", "4", "--ep-rank", "1"])
        assert os.environ["TND_EP_WORLD_SIZE"] == "4"


class TestTheV4Story:
    """V4 refuses TP and now has somewhere to be sent instead."""

    def test_the_tp_refusal_is_unchanged(self):
        with pytest.raises(SystemExit) as e:
            tnd_serve._refuse_v4_tensor_parallel(8, why="--tensor-parallel-size")
        assert e.value.code == 2

    def test_the_tp_refusal_names_the_way_around_it(self, caplog):
        """An operator who hits the TP wall must read the alternative, not just
        the prohibition."""
        with caplog.at_level("ERROR"):
            with pytest.raises(SystemExit):
                tnd_serve._refuse_v4_tensor_parallel(
                    4, why="--tensor-parallel-size")
        msg = caplog.text
        assert "--expert-parallel-size 4" in msg
        assert "dp_router" in msg

    def test_ep_on_a_v4_config_is_not_refused(self, monkeypatch):
        """The A3 deliverable. V4's marker is `compress_ratios`; the EP path
        must not consult it, because EP is exactly what V4 can do."""
        monkeypatch.setattr(tnd_serve, "_read_n_routed_experts",
                            lambda *a, **k: 256)
        monkeypatch.setattr(tnd_serve, "_read_config_json",
                            lambda *a, **k: {"compress_ratios": [1, 2, 4]})
        _apply(["--expert-parallel-size", "4", "--ep-rank", "1"])
        assert os.environ["TND_EP_WORLD_SIZE"] == "4"
        assert os.environ["TND_EP_RANK"] == "1"
        assert "TND_TP_WORLD_SIZE" not in os.environ


class TestOrdering:
    def test_the_env_is_set_before_the_preload_guard_reexecs(self):
        """`_ep_nccl_preload_guard()` re-execs the process when an EP/TP world
        is set. Anything written to os.environ AFTER it is lost to the re-exec,
        so the dispatcher would never be created — and the failure would look
        like "EP silently did nothing", not like a crash.

        Pinned structurally because the two calls are plain statements in
        `main`; there is no value to assert on.
        """
        import inspect
        src = inspect.getsource(tnd_serve.main)
        apply_at = src.index("apply_expert_parallel_env(args)")
        guard_at = src.index("_ep_nccl_preload_guard()")
        assert apply_at < guard_at, (
            "apply_expert_parallel_env must run before the NCCL preload guard "
            "re-execs, or TND_EP_WORLD_SIZE is not inherited"
        )
