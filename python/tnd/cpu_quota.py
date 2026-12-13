"""Size each TND server's CPU thread pools from the container's CPU quota.

A Vast node is a Docker container whose CFS CPU quota is far below the CPUs it
shows: a 4x B300 container showed 256 CPUs and allowed 122.88 per 100 ms period
(``/sys/fs/cgroup/cpu.max`` = ``12288000 100000``, 2026-11-18). torch sizes its
OpenMP pool from the visible CPUs, and an idle OpenMP worker spins before it
sleeps. When the pools of all the server processes in the container spin on
more CPUs than the quota allows, the kernel stops every thread in the container
until the next period. Four processes with 30 threads each, plus 8 CPUs of other
work, were throttled in 99.2 % of periods; four with 7 threads each were not
throttled at all (a CPU-quota probe on a rented container, 2026-11-18).

So each server process takes ``floor(quota x CPU_QUOTA_SHARE / procs)`` threads,
where ``procs`` is ``TND_NODE_SERVER_PROCS``: the number of TND server processes
on this node, which ``tnd-serve`` sets for every process it starts
(``csrc/serve_auto/launch.cpp:rank_commands``). A box without a quota, or with a
quota at or above its visible CPUs, is left as it was.

The module imports neither torch nor anything from tnd, so it runs before torch
builds its thread pools and its tests run on any CPU.
"""
from __future__ import annotations

import logging
import math
import os
import sys
from dataclasses import dataclass, field
from typing import Mapping, MutableMapping, Optional

logger = logging.getLogger("tnd.cpu_quota")

# The share of the CPU quota all server processes on the node may fill with
# thread-pool workers. 0.25 is the benchmark harness's value, copied as it is.
# Nobody has tuned it for TND.
CPU_QUOTA_SHARE = 0.25

# The number of TND server processes on this node. tnd-serve sets it for every
# rank or replica it starts; a process started any other way reads 1 unless its
# launcher sets it.
NODE_SERVER_PROCS_ENV = "TND_NODE_SERVER_PROCS"

# The thread count this module chose, exported so a re-exec of the same process
# (`tnd.serve._ep_nccl_preload_guard`, os.execvpe) can tell its own earlier
# choice from an operator's. After `--cpu-affinity numa` the re-exec'd process
# sees only its pinned CPUs, so recomputing would compare the quota with the
# pin, not with the node, and give another answer.
CPU_THREADS_ENV = "TND_CPU_THREADS_AUTO"

# The variables that size a CPU thread pool: OpenMP (torch's intra-op pool),
# MKL, OpenBLAS, numexpr and Rayon (the HF tokenizers' pool).
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS")


def node_server_procs(env: Optional[Mapping[str, str]] = None) -> int:
    """``TND_NODE_SERVER_PROCS`` as a count of at least 1. Unset or unreadable: 1."""
    env = os.environ if env is None else env
    raw = (env.get(NODE_SERVER_PROCS_ENV) or "").strip()
    if not raw:
        return 1
    try:
        return max(1, int(raw))
    except ValueError:
        logger.warning("%s=%r is not a process count; counting this process alone",
                       NODE_SERVER_PROCS_ENV, raw)
        return 1


def _read(path: str) -> Optional[str]:
    try:
        with open(path) as fh:
            return fh.read().strip()
    except OSError:
        return None


def _ancestors(root: str, cg_path: str) -> list:
    """``root`` joined with ``cg_path`` and each of its parents, the root last.
    Inside a container the path in /proc/self/cgroup may name a host directory
    that is not mounted here; those directories are simply missing and skipped."""
    parts = [p for p in cg_path.split("/") if p]
    return [os.path.join(root, *parts[:n]) for n in range(len(parts), -1, -1)]


def _cgroup_paths(proc_cgroup: str) -> dict:
    """Controller -> cgroup path, from /proc/self/cgroup. cgroup v2 is key ''."""
    out = {}
    for line in (_read(proc_cgroup) or "").splitlines():
        bits = line.split(":", 2)
        if len(bits) != 3:
            continue
        _, controllers, path = bits
        if controllers == "":
            out[""] = path
        for c in controllers.split(","):
            if c:
                out[c] = path
    return out


def cpu_quota(root: str = "/sys/fs/cgroup", proc_cgroup: str = "/proc/self/cgroup") -> Optional[float]:
    """The CPU quota on this process, in CPUs, or None when there is none.

    cgroup v2 first: ``cpu.max`` ("<quota> <period>", "max" = no limit) in this
    process's cgroup and each parent. Then cgroup v1: ``cpu.cfs_quota_us`` /
    ``cpu.cfs_period_us`` (-1 = no limit) under the ``cpu`` controller's mount.
    The smallest limit on the path is the one that binds.
    """
    paths = _cgroup_paths(proc_cgroup)
    limits = []
    for d in _ancestors(root, paths.get("", "/")):
        raw = _read(os.path.join(d, "cpu.max"))
        if not raw:
            continue
        bits = raw.split()
        if len(bits) == 2 and bits[0] != "max":
            try:
                quota, period = int(bits[0]), int(bits[1])
            except ValueError:
                continue
            if quota > 0 and period > 0:
                limits.append(quota / period)
    if limits:
        return min(limits)
    for mount in ("cpu,cpuacct", "cpu", "cpuacct,cpu"):
        base = os.path.join(root, mount)
        if not os.path.isdir(base):
            continue
        for d in _ancestors(base, paths.get("cpu", "/")):
            q, p = _read(os.path.join(d, "cpu.cfs_quota_us")), _read(os.path.join(d, "cpu.cfs_period_us"))
            try:
                quota, period = int(q), int(p)
            except (TypeError, ValueError):
                continue
            if quota > 0 and period > 0:
                limits.append(quota / period)
        break
    return min(limits) if limits else None


def cpu_throttled_count(root: str = "/sys/fs/cgroup",
                        proc_cgroup: str = "/proc/self/cgroup") -> Optional[int]:
    """How many CFS periods this process's cgroups have been throttled in so far: the sum of
    ``nr_throttled`` in ``cpu.stat`` over this cgroup and each parent (cgroup v2), else under
    the ``cpu`` controller's mount (cgroup v1). None when no ``cpu.stat`` reports it. A rise
    between two reads means a quota held the process's threads back in between
    (`tnd.gpu_timing`: a load-time timing taken then is not kept)."""
    paths = _cgroup_paths(proc_cgroup)
    dirs = _ancestors(root, paths.get("", "/"))
    for mount in ("cpu,cpuacct", "cpu", "cpuacct,cpu"):
        base = os.path.join(root, mount)
        if os.path.isdir(base):
            dirs += _ancestors(base, paths.get("cpu", "/"))
            break
    total, seen = 0, False
    for d in dirs:
        for line in (_read(os.path.join(d, "cpu.stat")) or "").splitlines():
            bits = line.split()
            if len(bits) == 2 and bits[0] == "nr_throttled":
                try:
                    total += int(bits[1])
                    seen = True
                except ValueError:
                    pass
    return total if seen else None


def visible_cpus() -> int:
    """The CPUs this process may run on (its affinity), else every online CPU."""
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def quota_threads(quota_cpus: float, procs: int, share: float = CPU_QUOTA_SHARE) -> int:
    """``max(1, floor(quota_cpus x share / procs))``: never 0 threads."""
    return max(1, math.floor(quota_cpus * share / max(1, procs)))


@dataclass
class ThreadPlan:
    """What `plan_cpu_threads` decided for this process."""
    threads: Optional[int]         # the count written to unset variables; None = touch nothing
    reason: str                    # quota rule | affinity share | kept from the environment | no quota | kept from before the re-exec
    quota_cpus: Optional[float]    # the quota, only when it binds (below the visible CPUs)
    visible: int
    procs: int
    inherited: dict = field(default_factory=dict)  # operator-set thread variables, kept
    set_vars: dict = field(default_factory=dict)   # the variables this plan writes
    warning: Optional[str] = None


def inherited_thread_env(env: Optional[Mapping[str, str]] = None) -> dict:
    """The thread variables already set, minus this module's own earlier choice.

    Call it before ``--cpu-affinity`` runs: `tnd.serve._pin_cpus` writes
    OMP_NUM_THREADS too, and that value is TND's, not the operator's. A value
    equal to ``TND_CPU_THREADS_AUTO`` is this module's own, written before an
    exec of the same process, and is not counted as the operator's.
    """
    env = os.environ if env is None else env
    ours = (env.get(CPU_THREADS_ENV) or "").strip()
    return {v: env[v].strip() for v in THREAD_VARS
            if (env.get(v) or "").strip() and env[v].strip() != ours}


def plan_cpu_threads(*, quota_cpus: Optional[float], visible: int, procs: int,
                     inherited: Mapping[str, str], affinity_cpus: Optional[int] = None,
                     reexec_threads: Optional[int] = None) -> ThreadPlan:
    """Decide this process's thread count. Pure: no file, no environment.

    ``quota_cpus`` counts only when it is below ``visible``. ``affinity_cpus``
    is the size of the ``--cpu-affinity numa`` pin, when there is one; the
    smaller of it and the quota share wins. ``reexec_threads`` is this module's
    own choice from before an exec of the same process; it is taken as it is.
    """
    binding = quota_cpus if quota_cpus is not None and quota_cpus < visible else None
    plan = ThreadPlan(threads=None, reason="no quota", quota_cpus=binding,
                      visible=visible, procs=procs, inherited=dict(inherited))
    if reexec_threads is not None:
        plan.threads, plan.reason = reexec_threads, "kept from before the re-exec"
    elif binding is not None:
        plan.threads, plan.reason = quota_threads(binding, procs), "quota rule"
        if affinity_cpus is not None and affinity_cpus < plan.threads:
            plan.threads, plan.reason = affinity_cpus, "affinity share"
    elif affinity_cpus is not None:
        plan.threads, plan.reason = affinity_cpus, "affinity share"
    if plan.threads is not None:
        plan.set_vars = {v: str(plan.threads) for v in THREAD_VARS if v not in inherited}
    if "OMP_NUM_THREADS" in inherited and reexec_threads is None:
        # The operator's OMP_NUM_THREADS sizes torch's pool, whatever this plan says.
        plan.reason = "kept from the environment"
    values = []
    for v in inherited.values():
        try:
            values.append(int(v))
        except ValueError:
            pass
    # Before a re-exec the first pass already logged this warning.
    if binding is not None and values and reexec_threads is None and procs * max(values) > binding / 2:
        top = max(values)
        names = ", ".join(f"{k}={v}" for k, v in inherited.items())
        plan.warning = (
            f"cpu threads: {names} is set in the environment and kept, but {procs} TND server "
            f"process(es) x {top} threads = {procs * top} is more than half the container's CPU "
            f"quota of {binding:g} CPUs. The thread pools of all the server processes can use up "
            f"the quota, and the kernel then stops every thread in the container until the next "
            f"period. Unset it to let TND size the pools ({quota_threads(binding, procs)} threads "
            f"each).")
    return plan


def describe(plan: ThreadPlan) -> str:
    """The one startup log line."""
    quota = (f"CPU quota {plan.quota_cpus:g} of {plan.visible} visible CPUs"
             if plan.quota_cpus is not None else f"no CPU quota below the {plan.visible} visible CPUs")
    if plan.reason == "kept from the environment":
        chosen = f"OMP_NUM_THREADS={plan.inherited['OMP_NUM_THREADS']} per process"
    elif plan.threads is None:
        chosen = "pools left at their defaults"
    else:
        chosen = f"{plan.threads} per process"
    extra = ""
    if plan.inherited and plan.reason != "kept from the environment":
        extra = "; kept from the environment: " + ", ".join(f"{k}={v}" for k, v in plan.inherited.items())
    return (f"cpu threads: {chosen} ({plan.reason}): {quota}, {plan.procs} TND server "
            f"process(es) on this node ({NODE_SERVER_PROCS_ENV}){extra}")


def apply_cpu_threads(*, inherited: Optional[Mapping[str, str]] = None,
                      visible: Optional[int] = None, affinity_cpus: Optional[int] = None,
                      env: Optional[MutableMapping[str, str]] = None,
                      root: str = "/sys/fs/cgroup",
                      proc_cgroup: str = "/proc/self/cgroup") -> ThreadPlan:
    """Plan, write the unset thread variables, set torch's pool if torch is loaded,
    and log one line (plus the warning, when there is one). Runs once at startup.

    ``inherited`` and ``visible`` should be read before ``--cpu-affinity`` pins
    the process (`inherited_thread_env`, `visible_cpus`); they default to now.
    """
    env = os.environ if env is None else env
    inherited = inherited_thread_env(env) if inherited is None else dict(inherited)
    visible = visible_cpus() if visible is None else visible
    reexec = None
    ours = (env.get(CPU_THREADS_ENV) or "").strip()
    if ours.isdigit() and int(ours) > 0:
        reexec = int(ours)
    plan = plan_cpu_threads(quota_cpus=cpu_quota(root, proc_cgroup), visible=visible,
                            procs=node_server_procs(env), inherited=inherited,
                            affinity_cpus=affinity_cpus, reexec_threads=reexec)
    for var, value in plan.set_vars.items():
        env[var] = value
    if plan.threads is not None:
        env[CPU_THREADS_ENV] = str(plan.threads)
        if "torch" in sys.modules and "OMP_NUM_THREADS" not in inherited:
            sys.modules["torch"].set_num_threads(plan.threads)
    logger.info("%s", describe(plan))
    if plan.warning:
        logger.warning("%s", plan.warning)
    return plan


# ---- the C++ tokenizer pool -------------------------------------------------------
#
# `tnd::tokenize::Tokenizer::from_pretrained` (csrc/tokenize/tokenizer.cpp) builds
# TND_TOKENIZER_POOL independent tokenizer instances: slot 0 decodes, the rest encode.
# Unset, the C++ side builds 4. A quota below the visible CPUs sizes it here instead.

TOKENIZER_POOL_ENV = "TND_TOKENIZER_POOL"
# The pool size this module chose, so a re-exec of the same process tells its own
# earlier choice from an operator's (as CPU_THREADS_ENV does for the OpenMP pools).
TOKENIZER_POOL_AUTO_ENV = "TND_TOKENIZER_POOL_AUTO"
# The C++ default when TND_TOKENIZER_POOL is unset (tokenizer.cpp, `int pool = 4`).
TOKENIZER_POOL_CPP_DEFAULT = 4
# The C++ side clamps the variable to [1, 64]; the rule stays inside it so the log is true.
TOKENIZER_POOL_MAX = 64
# Two slots: one decodes, one encodes. With one, every encode waits on the driver's decode.
TOKENIZER_POOL_MIN = 2
# The share of this process's quota (quota / procs) the tokenizer pool may take.
# UNMEASURED: 0.25 copies CPU_QUOTA_SHARE. Plan 2026-12-10 cell M5 (gpt-oss, 1x H100,
# CPU quota of 4, 8 and 16 cores) measures it.
TOKENIZER_QUOTA_SHARE = 0.25


@dataclass
class TokenizerPoolPlan:
    """What `plan_tokenizer_pool` decided for this process."""
    size: Optional[int]        # the value to export; None = leave TND_TOKENIZER_POOL as it is
    reason: str
    quota_cpus: Optional[float]
    visible: int
    procs: int


def plan_tokenizer_pool(*, quota_cpus: Optional[float], visible: int, procs: int,
                        operator_value: Optional[str] = None,
                        reexec_value: Optional[int] = None) -> TokenizerPoolPlan:
    """The tokenizer pool size. Pure: no file, no environment.

    ``clamp(floor(quota x TOKENIZER_QUOTA_SHARE / procs), 2, min(visible, 64))`` when the
    quota is below the visible CPUs. With no binding quota, or an operator value, it
    returns None and the C++ default (4) or the operator's value stays in force.
    """
    binding = quota_cpus if quota_cpus is not None and quota_cpus < visible else None
    plan = TokenizerPoolPlan(size=None, reason="", quota_cpus=binding, visible=visible,
                             procs=max(1, int(procs)))
    if reexec_value is not None:
        plan.size, plan.reason = reexec_value, "kept from before the re-exec"
    elif operator_value:
        plan.reason = f"operator {TOKENIZER_POOL_ENV}={operator_value}"
    elif binding is None:
        plan.reason = (f"no CPU quota below the {visible} visible CPUs: C++ default "
                       f"{TOKENIZER_POOL_CPP_DEFAULT}")
    else:
        raw = math.floor(binding * TOKENIZER_QUOTA_SHARE / plan.procs)
        cap = max(TOKENIZER_POOL_MIN, min(visible, TOKENIZER_POOL_MAX))
        plan.size = min(cap, max(TOKENIZER_POOL_MIN, raw))
        plan.reason = (f"quota rule: clamp(floor({binding:g} quota x {TOKENIZER_QUOTA_SHARE:g} "
                       f"share / {plan.procs} procs) = {raw}, floor {TOKENIZER_POOL_MIN}, cap "
                       f"min({visible} visible, {TOKENIZER_POOL_MAX})); the share is UNMEASURED "
                       f"until plan 2026-12-10 cell M5")
    return plan


def apply_tokenizer_pool(*, visible: Optional[int] = None,
                         env: Optional[MutableMapping[str, str]] = None,
                         root: str = "/sys/fs/cgroup",
                         proc_cgroup: str = "/proc/self/cgroup") -> TokenizerPoolPlan:
    """Plan, export TND_TOKENIZER_POOL for the C++ tokenizer, and log one line.
    Runs once at startup, before the C++ server builds its tokenizer.

    ``visible`` should be read before ``--cpu-affinity`` pins the process
    (`visible_cpus`); it defaults to now.
    """
    env = os.environ if env is None else env
    visible = visible_cpus() if visible is None else visible
    current = (env.get(TOKENIZER_POOL_ENV) or "").strip()
    ours = (env.get(TOKENIZER_POOL_AUTO_ENV) or "").strip()
    reexec = int(ours) if ours.isdigit() and int(ours) > 0 and current == ours else None
    plan = plan_tokenizer_pool(quota_cpus=cpu_quota(root, proc_cgroup), visible=visible,
                               procs=node_server_procs(env),
                               operator_value=current or None, reexec_value=reexec)
    if plan.size is not None:
        env[TOKENIZER_POOL_ENV] = str(plan.size)
        env[TOKENIZER_POOL_AUTO_ENV] = str(plan.size)
    quota = (f"CPU quota {plan.quota_cpus:g}" if plan.quota_cpus is not None else "no binding CPU quota")
    size = str(plan.size) if plan.size is not None else (current or str(TOKENIZER_POOL_CPP_DEFAULT))
    logger.info("tokenizer pool: %s instances (%s): %s, %d visible CPUs, %d TND server "
                "process(es) on this node (%s)", size, plan.reason, quota, plan.visible,
                plan.procs, NODE_SERVER_PROCS_ENV)
    return plan
