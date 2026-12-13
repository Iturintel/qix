"""CPU tests of `tnd.cpu_quota`: each TND server sizes its CPU thread pools from
the container's CPU quota and the number of TND server processes sharing it.

The numbers are the 2026-11-18 probe's (4x B300 Vast container, 256 visible CPUs,
cpu.max = "12288000 100000" = 122.88 CPUs;
a CPU-quota probe on a rented container, 2026-11-18). Four processes with
30 threads each were throttled in 99.2 % of periods once 8 CPUs of other work
ran; four with 7 threads each were not throttled.
"""
import logging
import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from tnd import cpu_quota as cq  # noqa: E402

B300_CPU_MAX = "12288000 100000"   # 122.88 CPUs
VISIBLE = 256


def _v2(tmp_path, cpu_max=B300_CPU_MAX, cg="/"):
    """A cgroup v2 tree with cpu.max at the root (a Docker container's view)."""
    root = tmp_path / "cg"
    root.mkdir()
    if cpu_max is not None:
        (root / "cpu.max").write_text(cpu_max + "\n")
    proc = tmp_path / "proc_cgroup"
    proc.write_text(f"0::{cg}\n")
    return str(root), str(proc)


def _apply(tmp_path, env, cpu_max=B300_CPU_MAX, visible=VISIBLE, affinity=None):
    root, proc = _v2(tmp_path, cpu_max)
    return cq.apply_cpu_threads(visible=visible, affinity_cpus=affinity, env=env,
                                root=root, proc_cgroup=proc)


# ---- the rule ------------------------------------------------------------------

def test_the_b300_quota_is_divided_among_the_server_processes(tmp_path):
    root, proc = _v2(tmp_path)
    assert cq.cpu_quota(root, proc) == 122.88
    for procs, threads in ((4, 7), (2, 15), (1, 30)):
        env = {cq.NODE_SERVER_PROCS_ENV: str(procs)}
        plan = cq.apply_cpu_threads(visible=VISIBLE, env=env, root=root, proc_cgroup=proc)
        assert (plan.threads, plan.reason) == (threads, "quota rule"), procs
        for var in cq.THREAD_VARS:
            assert env[var] == str(threads), (procs, var)


def test_without_tnd_serve_a_process_counts_itself_alone(tmp_path):
    env = {}
    assert _apply(tmp_path, env).threads == 30
    assert cq.node_server_procs({cq.NODE_SERVER_PROCS_ENV: "x"}) == 1


def test_no_quota_or_a_quota_at_or_above_the_visible_cpus_sets_nothing(tmp_path):
    for i, cpu_max in enumerate(("max 100000", None, "25600000 100000", "30000000 100000")):
        sub = tmp_path / str(i)
        sub.mkdir()
        env = {cq.NODE_SERVER_PROCS_ENV: "4"}
        plan = _apply(sub, env, cpu_max=cpu_max)
        assert plan.threads is None and plan.reason == "no quota", cpu_max
        assert env == {cq.NODE_SERVER_PROCS_ENV: "4"}, "a whole node is left as it was"


def test_cgroup_v1_quota_is_the_fallback(tmp_path):
    root = tmp_path / "cg"
    cpu = root / "cpu,cpuacct" / "docker" / "abc"
    cpu.mkdir(parents=True)
    (cpu / "cpu.cfs_quota_us").write_text("12288000\n")
    (cpu / "cpu.cfs_period_us").write_text("100000\n")
    # The parent has no limit (-1), so the child's binds.
    (root / "cpu,cpuacct" / "cpu.cfs_quota_us").write_text("-1\n")
    (root / "cpu,cpuacct" / "cpu.cfs_period_us").write_text("100000\n")
    proc = tmp_path / "proc_cgroup"
    proc.write_text("4:cpu,cpuacct:/docker/abc\n3:memory:/docker/abc\n")
    assert cq.cpu_quota(str(root), str(proc)) == 122.88


def test_a_v2_limit_on_a_parent_cgroup_binds(tmp_path):
    root, proc = _v2(tmp_path, cpu_max="max 100000", cg="/a/b")
    (tmp_path / "cg" / "a" / "b").mkdir(parents=True)
    (tmp_path / "cg" / "a" / "cpu.max").write_text("3072000 100000\n")
    assert cq.cpu_quota(root, proc) == 30.72


# ---- boundaries ----------------------------------------------------------------

def test_a_tiny_quota_or_many_processes_still_get_one_thread():
    assert cq.quota_threads(0.5, 1) == 1
    assert cq.quota_threads(30.72, 8) == 1, "floor(30.72 x 0.25 / 8) = 0, raised to 1"
    plan = cq.plan_cpu_threads(quota_cpus=0.5, visible=4, procs=1, inherited={})
    assert plan.threads == 1


# ---- an inherited value --------------------------------------------------------

def test_an_inherited_thread_count_is_kept_and_warns_once_when_it_can_fill_the_quota(tmp_path, caplog):
    """The harness exports OMP_NUM_THREADS=30 (its cap for one process) and every
    child inherits it: 4 x 30 = 120 of 122.88 CPUs."""
    env = {"OMP_NUM_THREADS": "30", cq.NODE_SERVER_PROCS_ENV: "4"}
    with caplog.at_level(logging.INFO, logger="tnd.cpu_quota"):
        plan = _apply(tmp_path, env)
    assert env["OMP_NUM_THREADS"] == "30", "the operator's value is kept"
    assert env["MKL_NUM_THREADS"] == "7", "an unset variable still gets the quota share"
    assert plan.reason == "kept from the environment"
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    msg = warnings[0].getMessage()
    for number in ("OMP_NUM_THREADS=30", "4 TND server", "= 120", "122.88"):
        assert number in msg, number


def test_an_inherited_thread_count_for_one_process_does_not_warn(tmp_path, caplog):
    env = {"OMP_NUM_THREADS": "30"}
    with caplog.at_level(logging.INFO, logger="tnd.cpu_quota"):
        _apply(tmp_path, env)
    assert not [r for r in caplog.records if r.levelno == logging.WARNING]
    assert env["OMP_NUM_THREADS"] == "30"


# ---- --cpu-affinity numa and the EP re-exec ------------------------------------

def test_with_affinity_the_smaller_share_wins(tmp_path):
    # 24 pinned CPUs against a quota share of 7: the quota share.
    env = {cq.NODE_SERVER_PROCS_ENV: "4"}
    assert (_apply(tmp_path, env, affinity=24).threads, env["OMP_NUM_THREADS"]) == (7, "7")
    # 1 process: the quota share is 30, the 24 pinned CPUs are fewer.
    sub = tmp_path / "one"
    sub.mkdir()
    plan = _apply(sub, {}, affinity=24)
    assert (plan.threads, plan.reason) == (24, "affinity share")
    # No quota: the affinity share, as `_pin_cpus` set it before this module.
    sub = tmp_path / "none"
    sub.mkdir()
    assert _apply(sub, {}, cpu_max=None, affinity=24).threads == 24


def test_the_re_exec_gives_the_same_answer_and_does_not_divide_twice(tmp_path, caplog):
    """After the pin the re-exec'd process sees only its 24 CPUs, so 122.88 no
    longer looks like a quota. The exported choice is kept instead."""
    root, proc = _v2(tmp_path)
    env = {cq.NODE_SERVER_PROCS_ENV: "4"}
    first = cq.apply_cpu_threads(inherited=cq.inherited_thread_env(env), visible=VISIBLE,
                                 affinity_cpus=24, env=env, root=root, proc_cgroup=proc)
    after_first = dict(env)
    # The re-exec: the same environment, the affinity narrowed to the pin.
    second = cq.apply_cpu_threads(inherited=cq.inherited_thread_env(env), visible=24,
                                  affinity_cpus=24, env=env, root=root, proc_cgroup=proc)
    assert first.threads == second.threads == 7
    assert second.reason == "kept from before the re-exec"
    assert env == after_first
    # And with an inherited value: kept both times, warned only before the exec.
    env = {"OMP_NUM_THREADS": "30", cq.NODE_SERVER_PROCS_ENV: "4"}
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="tnd.cpu_quota"):
        cq.apply_cpu_threads(inherited=cq.inherited_thread_env(env), visible=VISIBLE,
                             env=env, root=root, proc_cgroup=proc)
        after_first = dict(env)
        again = cq.apply_cpu_threads(inherited=cq.inherited_thread_env(env), visible=VISIBLE,
                                     env=env, root=root, proc_cgroup=proc)
    assert env == after_first and env["OMP_NUM_THREADS"] == "30" and again.threads == 7
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 1


def test_one_log_line_names_the_quota_the_count_and_the_reason(tmp_path, caplog):
    with caplog.at_level(logging.INFO, logger="tnd.cpu_quota"):
        _apply(tmp_path, {cq.NODE_SERVER_PROCS_ENV: "4"})
    lines = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert lines == ["cpu threads: 7 per process (quota rule): CPU quota 122.88 of 256 visible "
                     "CPUs, 4 TND server process(es) on this node (TND_NODE_SERVER_PROCS)"]


# ---- the host-RAM KV tier's share ----------------------------------------------

def test_the_host_tier_divides_the_node_ram_by_the_server_processes(monkeypatch):
    """Replicas have no exchange to count each other; TND_NODE_SERVER_PROCS does."""
    import tnd.serve as serve
    from tnd import _ep_load_agree as la

    class Runner:
        shares = []

        def enable_kv_host_tier(self, gib, min_pools=0.0, share=1, **kw):
            Runner.shares.append(share)
            return None  # tier off: nothing to publish

    args = types.SimpleNamespace(kv_host_tier_gib="4", prefix_caching=None,
                                 tensor_parallel_size=1, expert_parallel_size=1)
    serve.attach_kv_host_tier(Runner(), args, {cq.NODE_SERVER_PROCS_ENV: "4"})
    serve.attach_kv_host_tier(Runner(), args, {})
    # EP: the larger of the ranks the exchange counts and the process count.
    monkeypatch.setattr(la, "ranks_on_this_node", lambda ex, dev: 2)
    serve.attach_kv_host_tier(Runner(), args, {cq.NODE_SERVER_PROCS_ENV: "4"}, exchange=object())
    serve.attach_kv_host_tier(Runner(), args, {}, exchange=object())
    assert Runner.shares == [4, 1, 4, 2]


# ---- the C++ tokenizer pool ----------------------------------------------------

def test_a_4_core_quota_on_a_64_cpu_host_sizes_the_tokenizer_pool(tmp_path, caplog):
    env = {}
    root, proc = _v2(tmp_path, cpu_max="400000 100000")
    with caplog.at_level(logging.INFO, logger="tnd.cpu_quota"):
        plan = cq.apply_tokenizer_pool(visible=64, env=env, root=root, proc_cgroup=proc)
    # floor(4 x 0.25 / 1) = 1, raised to the floor of 2.
    assert plan.size == 2 and env[cq.TOKENIZER_POOL_ENV] == "2"
    assert "UNMEASURED" in plan.reason
    assert "tokenizer pool: 2 instances" in caplog.text
    # The B300 quota over 4 processes: floor(122.88 x 0.25 / 4) = 7.
    assert cq.plan_tokenizer_pool(quota_cpus=122.88, visible=VISIBLE, procs=4).size == 7


def test_no_quota_or_an_operator_value_leaves_the_tokenizer_pool_alone(tmp_path):
    env = {}
    root, proc = _v2(tmp_path, cpu_max="max 100000")
    plan = cq.apply_tokenizer_pool(visible=64, env=env, root=root, proc_cgroup=proc)
    # No variable written: the C++ default (4) stays, as before this rule.
    assert plan.size is None and cq.TOKENIZER_POOL_ENV not in env
    plan = cq.plan_tokenizer_pool(quota_cpus=4.0, visible=64, procs=1, operator_value="8")
    assert plan.size is None and "operator" in plan.reason
