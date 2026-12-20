#!/usr/bin/env python3
"""CPU placement and HTTP pool sizing for one copy of the server per GPU.

A node serving 8 GPUs runs 8 independent copies of `tnd.serve`. Before this,
nothing placed them on CPU cores and every copy's thread pools were sized to
the whole machine. `--cpu-affinity numa` gives each copy an equal, disjoint
share of its GPU's NUMA node.

The HTTP pool must hold every concurrent stream: each SSE stream keeps one
worker for its whole decode, the C++ default was 256, and auto-config admits
up to 1,024 sequences.

Host-only: the placement arithmetic is pure, and the sysfs/nvidia-smi probes
are not called.
"""

import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))

from tnd.serve import (  # noqa: E402
    apply_cpu_affinity,
    build_arg_parser,
    copy_cpu_set,
    http_pool_threads,
    parse_cpulist,
)


def test_parse_cpulist_ranges_and_singles():
    assert parse_cpulist("0-3,8,10-11\n") == [0, 1, 2, 3, 8, 10, 11]
    assert parse_cpulist("") == []


# A 2-socket 8-GPU box: GPUs 0-3 on node 0, 4-7 on node 1, 48 CPUs per node
# (the hyperthread siblings are listed after the cores, as Linux does).
NODES = {g: (0 if g < 4 else 1) for g in range(8)}
NODE_CPUS = {
    0: list(range(0, 24)) + list(range(48, 72)),
    1: list(range(24, 48)) + list(range(72, 96)),
}


def test_each_copy_gets_an_equal_disjoint_share_of_its_node():
    sets = {g: copy_cpu_set(g, NODES, NODE_CPUS) for g in range(8)}
    assert all(len(c) == 12 for c in sets.values())
    for node in (0, 1):
        on_node = [c for g, c in sets.items() if NODES[g] == node]
        union = set().union(*map(set, on_node))
        assert union == set(NODE_CPUS[node])
        assert sum(len(c) for c in on_node) == len(union), "slices overlap"


def test_a_remainder_goes_to_the_first_copies():
    nodes = {0: 0, 1: 0, 2: 0}
    cpus = {0: list(range(10))}
    sizes = [len(copy_cpu_set(g, nodes, cpus)) for g in range(3)]
    assert sizes == [4, 3, 3]


def test_the_process_affinity_narrows_the_node_first():
    allowed = set(range(0, 12))
    got = copy_cpu_set(0, {0: 0, 1: 0}, {0: list(range(24))}, allowed=allowed)
    assert set(got) <= allowed and len(got) == 6


def test_an_unknown_numa_node_leaves_the_copy_unpinned():
    assert copy_cpu_set(0, {0: -1}, {}) is None
    assert copy_cpu_set(3, NODES, {}) is None


def test_more_gpus_than_cores_share_the_whole_node():
    assert copy_cpu_set(1, {0: 0, 1: 0, 2: 0}, {0: [0, 1]}) == [0, 1]


def test_none_is_the_default_and_does_nothing():
    args = build_arg_parser().parse_args(["--model", "m"])
    assert args.cpu_affinity == "none"
    assert apply_cpu_affinity("none") is None


def test_the_unit_environment_selects_the_mode(monkeypatch):
    monkeypatch.setenv("TND_CPU_AFFINITY", "numa")
    assert build_arg_parser().parse_args(["--model", "m"]).cpu_affinity == "numa"


def test_numa_without_one_gpu_stops_instead_of_serving_unpinned(monkeypatch):
    # Off Linux it stops for the missing syscall; on Linux for the GPU list.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    with pytest.raises(SystemExit):
        apply_cpu_affinity("numa")


# The EP re-exec. `_ep_nccl_preload_guard` re-execs `tnd.serve` with NCCL
# preloaded; Linux keeps the CPU affinity across exec, and `main()` pins again.
# Before the fix the second call read the first pin as the allowed set and
# split it once more: on a 4xB200 Vast node (node 1 = CPUs 48-95,144-191, all
# four GPUs) every EP rank went from 24 CPUs to 6 (2026-11-01 logs:
# "GPU 0 -> NUMA node 1, 24 CPUs (48-71)" then "6 CPUs (48-53)").
B200X4_NODES = {0: 1, 1: 1, 2: 1, 3: 1}
B200X4_NODE_CPUS = {1: list(range(48, 96)) + list(range(144, 192))}
# sysfs thread_siblings_list on that node: CPU c and c + 96 are one physical core.
B200X4_SIBLINGS = {c: (c, c + 96) for c in range(48, 96)}
B200X4_SIBLINGS.update({c + 96: (c, c + 96) for c in range(48, 96)})


def _fake_host(monkeypatch, affinity):
    """A Linux host with the 4xB200 layout; the affinity syscalls act on `state`."""
    import tnd.serve as serve
    state = {"affinity": set(affinity)}
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(state["affinity"]), raising=False)
    monkeypatch.setattr(os, "sched_setaffinity",
                        lambda pid, cpus: state.update(affinity=set(cpus)), raising=False)
    monkeypatch.setattr(serve, "_probe_gpu_numa_nodes", lambda: dict(B200X4_NODES))
    monkeypatch.setattr(serve, "_node_cpus", lambda nodes: {k: list(v) for k, v in B200X4_NODE_CPUS.items()})
    monkeypatch.setattr(serve, "_cpu_siblings", lambda cpus: dict(B200X4_SIBLINGS))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    for var in ("TND_CPU_AFFINITY_CPUS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.delenv(var, raising=False)
    return state


def test_the_ep_re_exec_keeps_the_first_share_instead_of_splitting_it_again(monkeypatch):
    state = _fake_host(monkeypatch, range(192))
    first = apply_cpu_affinity("numa")
    assert first == list(range(48, 60)) + list(range(144, 156)), "a quarter of node 1's 48 cores, with their siblings"
    assert state["affinity"] == set(first)
    # The re-exec: same env, same affinity (exec keeps both); main() pins again.
    second = apply_cpu_affinity("numa")
    assert second == first, "the re-exec'd process keeps its 24 CPUs, not 6"
    assert state["affinity"] == set(first)
    assert os.environ["OMP_NUM_THREADS"] == "24"
    assert os.environ["MKL_NUM_THREADS"] == "24"


def test_a_marker_that_does_not_match_the_affinity_is_not_trusted(monkeypatch):
    """An inherited marker with another affinity (an outside limit set since)
    is recomputed, so an outside cgroup or taskset limit still narrows the split."""
    _fake_host(monkeypatch, range(48, 60))
    monkeypatch.setenv("TND_CPU_AFFINITY_CPUS", ",".join(str(c) for c in range(48, 72)))
    got = apply_cpu_affinity("numa")
    assert set(got) <= set(range(48, 60)), "the outside limit wins"
    assert got == [48, 49, 50], "12 allowed CPUs on node 1, split 4 ways"


# The job's GPUs. A job on part of a node (EP2 on GPUs 0-1 of the 4xB200,
# 2026-11-01) held half of node 1's cores back for GPUs 2-3, which ran
# nothing. TND_CPU_AFFINITY_GPUS names the job's GPUs; only they split the node.

def test_only_the_jobs_gpus_split_the_node():
    got = {g: copy_cpu_set(g, B200X4_NODES, B200X4_NODE_CPUS, job_gpus={0, 1},
                           siblings=B200X4_SIBLINGS) for g in (0, 1)}
    assert got[0] == list(range(48, 72)) + list(range(144, 168)), "half of node 1's cores, not a quarter"
    assert got[1] == list(range(72, 96)) + list(range(168, 192))


def test_without_a_job_list_every_gpu_on_the_node_splits_it():
    assert copy_cpu_set(0, B200X4_NODES, B200X4_NODE_CPUS, siblings=B200X4_SIBLINGS) ==         list(range(48, 60)) + list(range(144, 156))


def test_no_two_copies_share_a_physical_core():
    """Linux lists a node's cores, then their hyperthread siblings. Slicing that
    list without the sibling map put GPU 2's copy on the siblings of GPU 0's
    cores (144-155 are the second threads of 48-59)."""
    for job in (None, {0, 1}):
        gpus = sorted(job) if job else sorted(B200X4_NODES)
        cores = {g: {B200X4_SIBLINGS[c][0] for c in copy_cpu_set(g, B200X4_NODES, B200X4_NODE_CPUS,
                                                                  job_gpus=job, siblings=B200X4_SIBLINGS)}
                 for g in gpus}
        for a in gpus:
            for b in gpus:
                if a < b:
                    assert not cores[a] & cores[b], (job, a, b)


def test_the_job_list_is_read_from_the_environment(monkeypatch):
    state = _fake_host(monkeypatch, range(192))
    monkeypatch.setenv("TND_CPU_AFFINITY_GPUS", "0,1")
    half = list(range(48, 72)) + list(range(144, 168))
    assert apply_cpu_affinity("numa") == half
    assert state["affinity"] == set(half)
    assert os.environ["OMP_NUM_THREADS"] == "48"


def test_a_job_list_without_this_gpu_falls_back_to_every_gpu(monkeypatch):
    """A launcher error (the list misses this copy's own GPU) is named in the log
    and ignored, rather than leaving the copy unpinned."""
    _fake_host(monkeypatch, range(192))
    monkeypatch.setenv("TND_CPU_AFFINITY_GPUS", "2,3")
    assert apply_cpu_affinity("numa") == list(range(48, 60)) + list(range(144, 156))


def test_http_pool_holds_twice_max_num_seqs_with_a_floor():
    from tnd.serve import _HTTP_CONTROL_HEADROOM
    # The control headroom is added to whichever term wins.
    assert http_pool_threads(64, env={}) == 256 + _HTTP_CONTROL_HEADROOM
    assert http_pool_threads(1024, env={}) == 2048 + _HTTP_CONTROL_HEADROOM


def test_http_pool_counts_held_sessions_up_to_the_interim_cap():
    """V4-Flash on one B300 replica: 8,400,896 pool tokens
    128 rows, so 65,632 tokens per session; a host tier of 8 pools adds 8 x 128
    sessions. Each running row and each held session that waits needs a worker; the held
    sessions are capped at `_HTTP_HELD_CAP`. With no host tier that is 2 x max_num_seqs."""
    from tnd.serve import _HTTP_CONTROL_HEADROOM, _HTTP_HELD_CAP, http_sessions_held
    pool, seq = 8_400_896, 8_400_896 // 128
    held = http_sessions_held(pool, 8 * pool, seq)
    assert held == 9 * 128
    assert held + _HTTP_CONTROL_HEADROOM > _HTTP_HELD_CAP
    assert http_pool_threads(128, env={}, sessions=held) == 128 + _HTTP_HELD_CAP + _HTTP_CONTROL_HEADROOM
    # the headroom survives a floor above the capped held term: 256 streams on a
    # 256-worker pool left /health no worker
    assert http_pool_threads(8, env={}, sessions=100) == 256 + _HTTP_CONTROL_HEADROOM
    assert http_pool_threads(128, env={}, sessions=http_sessions_held(pool, 0, seq)) == 256 + _HTTP_CONTROL_HEADROOM
    # the cap never lowers the 2 x max_num_seqs term, and the headroom still adds
    assert http_pool_threads(1024, env={}, sessions=held) == 2048 + _HTTP_CONTROL_HEADROOM
    assert http_sessions_held(pool, 0, 0) == 0
    assert http_pool_threads(128, env={"TND_SERVER_HTTP_THREADS": "300"}, sessions=held) is None


def test_a_small_model_on_a_large_gpu_does_not_ask_for_more_threads_than_a_container_has():
    """1x B200, 2026-11-22: a 29 MiB dummy V4 left 192,113,408 GPU pool tokens and a
    534,427,136-token host tier, 88,689 sessions; the uncapped rule asked for
    88,697 workers in a container with `pids.max` 5,888."""
    from tnd.serve import http_sessions_held
    from tnd.serve import _HTTP_CONTROL_HEADROOM
    held = http_sessions_held(192_113_408, 534_427_136, 8_192)
    assert held == 88_689
    assert http_pool_threads(8, env={}, sessions=held) == 8 + 256 + _HTTP_CONTROL_HEADROOM


def test_the_pool_holds_the_running_rows_and_every_session_the_queue_admits():
    """2x B300, 175,336 GPU blocks and 552,105 host slots a rank, 128 rows
    256 sessions a rank. Counted at the 1,048,576-token context cap the node held 88 sessions
    and the pool had 264 workers; at the pool's share per row it holds 531."""
    from tnd.serve import _HTTP_CONTROL_HEADROOM, http_sessions_held
    pool, host = 175_336 * 128, 552_105 * 128
    assert http_sessions_held(pool, host, 1_048_576) == 88
    held = http_sessions_held(pool, host, pool // 128)
    assert held == 531
    assert (http_pool_threads(128, env={}, sessions=held, task_room=13_439, procs=2)
            == 128 + 531 + _HTTP_CONTROL_HEADROOM == 667)


def test_an_operator_pool_size_is_never_overridden():
    assert http_pool_threads(1024, env={"TND_SERVER_HTTP_THREADS": "300"}) is None


def test_http_pool_fits_the_threads_the_container_can_start(tmp_path):
    """1x B200 (Vast): pids.max 5,888. The demand-armed host tier's 109,013 slots asked for
    10,495 workers; thread creation stopped at 5,855 and the server never served. The pool
    now takes at most half the room. A host with no readable limit has nothing to bound
    the held term, so the interim cap does (`_HTTP_HELD_CAP`)."""
    from tnd.serve import container_task_room, _HTTP_CONTROL_HEADROOM
    held = 10_487
    # the task bound is applied AFTER the headroom, so the room is what decides
    assert http_pool_threads(128, env={}, sessions=held, task_room=5_888 - 600) == 2_644
    assert http_pool_threads(128, env={}, sessions=held, task_room=None) == 128 + 256 + _HTTP_CONTROL_HEADROOM
    assert http_pool_threads(128, env={}, sessions=0, task_room=10) == 16      # the minimum
    # cgroup v1 layout, then v2, then no limit
    (tmp_path / "pids").mkdir()
    (tmp_path / "pids" / "pids.max").write_text("5888\n")
    (tmp_path / "pids" / "pids.current").write_text("600\n")
    assert container_task_room(str(tmp_path)) == 5_288
    (tmp_path / "pids.max").write_text("max\n")
    (tmp_path / "pids.current").write_text("12\n")
    assert container_task_room(str(tmp_path)) is None
    assert container_task_room(str(tmp_path / "nothing")) is None



def test_http_pools_of_the_node_share_the_room_the_container_has():
    """4 replicas (or an EP4 group) in one container, each started by tnd-serve with
    TND_NODE_SERVER_PROCS=4, read the room at about the same moment, before any pool is
    built. Each took half of it: 4 x 2,644 =
    10,576 workers against 5,288 threads the container can start. Each now takes 1/8."""
    held, room = 10_487, 5_888 - 600
    one = http_pool_threads(128, env={"TND_NODE_SERVER_PROCS": "4"}, sessions=held,
                            task_room=room)
    assert one == room // 8 == 661
    assert 4 * one <= room // 2
    # the explicit argument wins over the environment; the old one-process rule
    assert http_pool_threads(128, env={"TND_NODE_SERVER_PROCS": "4"}, sessions=held,
                             task_room=room, procs=1) == room // 2


def test_http_pool_share_boundaries():
    """An unreadable process count is one process; a tiny share keeps the minimum pool;
    no container limit ignores the count. With no limit the held term still meets the
    interim cap (`_HTTP_HELD_CAP`), so 8 processes and 1 get the same pool."""
    from tnd.serve import _HTTP_HELD_CAP
    held = 10_487
    assert http_pool_threads(128, env={"TND_NODE_SERVER_PROCS": "x"}, sessions=held,
                             task_room=5_288) == 2_644
    assert http_pool_threads(128, env={}, sessions=0, task_room=100, procs=64) == 16
    from tnd.serve import _HTTP_CONTROL_HEADROOM
    assert http_pool_threads(128, env={"TND_NODE_SERVER_PROCS": "8"}, sessions=held,
                             task_room=None) == 128 + _HTTP_HELD_CAP + _HTTP_CONTROL_HEADROOM
    assert (http_pool_threads(128, env={"TND_NODE_SERVER_PROCS": "8"}, sessions=held)
            == http_pool_threads(128, env={"TND_NODE_SERVER_PROCS": "1"}, sessions=held))
