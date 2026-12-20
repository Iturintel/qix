"""Python launcher for the TND C++ OpenAI-compatible generation server.

The hot path lives in C++ (``_tnd_server.Server`` — tokenizer, chat template,
HTTP server, and the scheduler/driver ``ServeLoop``). Python contributes only:

  1. the per-step ``forward_cb`` bridge that runs the PyTorch model forward +
     sampler on the assembled batch the C++ engine hands up, and
  2. ``main()`` — argument parsing + runner/server construction.

``_tnd_server.Server.serve()`` releases the GIL and blocks in the httplib accept
loop; the C++ driver thread re-acquires the GIL to invoke ``forward_cb`` once per
engine step. ``forward_cb`` mirrors
``GenerationModelRunner.forward(batch, sampling_params, output_token_ids)``
exactly — the only adaptation is mapping the flat ``ServerSamplingParams`` dict
the C++ cohort hands up into a :class:`~tnd.sampler.SamplingParams`.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import sys
import time
import types
from typing import Any, Callable, NamedTuple, Optional

_T_START: float = 0.0
#: The launch environment and argv `main()` saw, for the start-up report (`tnd.autoconfig_report`).
#: None when `_serve_tnd` runs without `main()` (tests).
_ACR_SNAPSHOT: Optional[dict] = None
_ACR_ARGV: Optional[list] = None

logger = logging.getLogger(__name__)

# Engine batch cap used when neither the operator nor auto-config chooses one.
# `--max-num-seqs` defaults to None (not to this value) so that "operator set
# it explicitly" is distinguishable from "left unset" — auto-config must not
# overwrite an explicit flag, and before 2026-08-04 it did.
_DEFAULT_MAX_NUM_SEQS = 64


# ---------------------------------------------------------------------------
# EP/TP Phase 0 — NCCL 2.28.9 preload guard
#
# Every process that opens an NCCL communicator MUST run with the pip-closure
# libnccl 2.28.9 (``nvidia/nccl/lib/libnccl.so.2`` from
# ``nvidia-nccl-cu13==2.28.9``, MEMORY.md D-027) PRELOADED ahead of torch's
# bundled NCCL 2.27.3 — the bundled one hangs in comm init (proven on the
# 2×A100 bring-up). LD_PRELOAD is the proven mechanism; LD_LIBRARY_PATH is NOT
# a substitute (unproven). Both parallelism modes carry their own communicator
# (EP's a2a, TP's all-reduce/all-gather on ports +3/+4), so the trigger is
# EITHER world-size env — a TP-only process would otherwise map the bundled
# 2.27.3 and hang exactly where EP T0 hung
# (TP Phase 0, dense tensor parallelism, item T1).
# When one is requested and no libnccl is already preloaded, re-exec this
# process with the lib prepended, ONCE (sentinel env
# ``TND_EP_NCCL_PRELOADED=1`` guards re-exec loops — one NCCL, one sentinel,
# name kept for the operator runbooks). The guard runs at the top of main() —
# before argparse and before ANY torch import (serve.py imports torch lazily
# inside _serve_tnd) — so the re-exec lands before the dynamic loader ever
# maps an NCCL.

_EP_NCCL_PRELOAD_SENTINEL = "TND_EP_NCCL_PRELOADED"
_EP_NCCL_REL_PATH = os.path.join("nvidia", "nccl", "lib", "libnccl.so.2")
_NCCL_PRELOAD_TRIGGER_ENVS = ("TND_EP_WORLD_SIZE", "TND_TP_WORLD_SIZE")

# libstdc++ ABI guard. libtnd_server.so (the C++ server pybind module) is built
# with the SYSTEM gcc-12 toolchain and needs GLIBCXX_3.4.30. When `python` is an
# Anaconda/Miniconda interpreter (its ELF RPATH is $ORIGIN/../lib), conda's OWN
# older libstdc++.so.6 loads first and lacks 3.4.30, so `from tnd import
# _tnd_server` dies with "version `GLIBCXX_3.4.30' not found (required by
# .../libtnd_server.so)". The remedy is the same re-exec-with-LD_PRELOAD pattern
# used for NCCL: preload a system libstdc++ that DOES export the symbol (a newer
# libstdc++ is backward-compatible, so conda's own torch keeps working). Bump
# this if a future server build raises its minimum GLIBCXX.
_LIBSTDCXX_PRELOAD_SENTINEL = "TND_LIBSTDCXX_PRELOADED"
_LIBTND_MIN_GLIBCXX = "GLIBCXX_3.4.30"


def _ep_nccl_lib_candidates() -> list[str]:
    """Candidate ``libnccl.so.2`` paths from the Python site dirs, USER SITE
    FIRST (a user-installed ``nvidia-nccl-cu13==2.28.9`` wins over any system
    site copy), then the venv/system purelib."""
    import site
    import sysconfig

    dirs: list[str] = []
    try:
        user = site.getusersitepackages()
        dirs.extend(user if isinstance(user, (list, tuple)) else [user])
    except Exception:  # noqa: BLE001 — probe must never crash the guard
        pass
    try:
        dirs.extend(site.getsitepackages())
    except Exception:  # noqa: BLE001 — absent under some venvs
        pass
    try:
        purelib = sysconfig.get_paths().get("purelib")
        if purelib:
            dirs.append(purelib)
    except Exception:  # noqa: BLE001
        pass
    seen: set[str] = set()
    out: list[str] = []
    for d in dirs:
        if d and d not in seen:
            seen.add(d)
            out.append(os.path.join(d, _EP_NCCL_REL_PATH))
    return out


def _find_ep_nccl_lib() -> Optional[str]:
    """First existing ``nvidia/nccl/lib/libnccl.so.2`` across the site dirs
    (user site preferred), else None."""
    for candidate in _ep_nccl_lib_candidates():
        if os.path.isfile(candidate):
            return candidate
    return None


def _world_size_needs_nccl(value: str) -> bool:
    """True when a world-size env value means a real communicator is opened."""
    try:
        return int(value) > 1
    except ValueError:
        return True  # unparseable — fail loud downstream, never skip silently


def _ep_nccl_preload_guard() -> None:
    """Re-exec with ``LD_PRELOAD=<libnccl 2.28.9>`` when EP **or** TP asks for
    more than one rank (``TND_EP_WORLD_SIZE`` / ``TND_TP_WORLD_SIZE`` > 1).

    The trigger is the world size, not env presence, because a world of 1 opens
    no communicator on either path: ``TpGroup``'s world==1 leg constructs
    without touching NCCL (``csrc/distributed/tp_group.h``) and EP at world 1 is
    EP-off. Firing on presence would abort the degenerate ``TND_TP_WORLD_SIZE=1``
    parity leg — which the plan requires to run anywhere — on any box without
    the pip NCCL closure. An unparseable value counts as a trigger: a typo must
    fail on the loud remedy below, never silently skip the preload and hang in
    comm init.

    No-ops (returns without exec) when: no world size exceeds 1 (byte-identical
    single-process path), the sentinel says we already re-exec'd, or the
    operator's LD_PRELOAD already carries a libnccl. Aborts loudly with the
    remedy when the lib is nowhere on the site paths. Never returns after a
    successful exec — the new process image replaces this one.
    """
    requested = [
        e for e in _NCCL_PRELOAD_TRIGGER_ENVS
        if e in os.environ and _world_size_needs_nccl(os.environ[e])
    ]
    if not requested:
        return
    if os.environ.get(_EP_NCCL_PRELOAD_SENTINEL) == "1":
        return
    ld_preload = os.environ.get("LD_PRELOAD", "")
    if "libnccl" in ld_preload:
        return
    trigger = " ".join(f"{e}={os.environ[e]}" for e in requested)
    lib = _find_ep_nccl_lib()
    if lib is None:
        raise RuntimeError(
            f"{trigger} is set (distributed serving) but no pre-loadable NCCL "
            "was found under the Python site paths "
            "(nvidia/nccl/lib/libnccl.so.2). EP/TP require libnccl 2.28.9 "
            "PRELOADED ahead of torch's bundled NCCL 2.27.3 (the bundled one "
            "hangs in comm init). Remedy: pip install "
            "nvidia-nccl-cu13==2.28.9 (or set LD_PRELOAD to a libnccl.so.2 "
            "yourself)."
        )
    env = dict(os.environ)
    env["LD_PRELOAD"] = lib + (":" + ld_preload if ld_preload else "")
    env[_EP_NCCL_PRELOAD_SENTINEL] = "1"
    print(
        f"[tnd.serve] distributed run requested ({trigger}): re-exec with "
        f"LD_PRELOAD prepended: {lib} (NCCL 2.28.9 preload; sentinel "
        f"{_EP_NCCL_PRELOAD_SENTINEL}=1)",
        file=sys.stderr, flush=True,
    )
    os.execvpe(sys.executable, [sys.executable, *sys.argv], env)


def _lib_exports_symbol(path: str, symbol: str) -> bool:
    """True if the ELF at ``path`` contains the version string ``symbol``.

    A byte-substring scan of the .so — no ``nm``/``objdump`` dependency (the
    same reason bench-node.sh's symbol probe greps the binary directly). The
    GLIBCXX_* version tags live in the .gnu.version_d string table as literal
    ASCII, so this is a reliable presence test.
    """
    try:
        with open(path, "rb") as fh:
            return symbol.encode("ascii") in fh.read()
    except OSError:
        return False


def _find_glibcxx_lib(symbol: str) -> str | None:
    """A system ``libstdc++.so.6`` (or ``libstdc++.so``) exporting ``symbol``."""
    import glob

    candidates = [
        "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
        "/lib/x86_64-linux-gnu/libstdc++.so.6",
        "/usr/lib64/libstdc++.so.6",
        "/usr/lib/libstdc++.so.6",
    ]
    candidates += sorted(glob.glob("/usr/lib/gcc/x86_64-linux-gnu/*/libstdc++.so"))
    for cand in candidates:
        if os.path.isfile(cand) and _lib_exports_symbol(cand, symbol):
            return cand
    return None


def _libstdcxx_preload_guard() -> None:
    """Re-exec with a system ``libstdc++`` preloaded when the interpreter's own
    (e.g. conda's) ``libstdc++.so.6`` lacks the GLIBCXX version libtnd_server.so
    needs.

    No-ops (returns) when: we already re-exec'd (sentinel), LD_PRELOAD already
    carries a libstdc++, the interpreter-local libstdc++ already exports the
    symbol (the common system-python case — byte-identical path), or no system
    libstdc++ with the symbol exists (let the import fail with its own clear
    error). Never returns after a successful exec.
    """
    if os.environ.get(_LIBSTDCXX_PRELOAD_SENTINEL) == "1":
        return
    ld_preload = os.environ.get("LD_PRELOAD", "")
    if "libstdc++" in ld_preload:
        return
    # The at-risk libstdc++ is the one the interpreter pulls via its RPATH
    # ($ORIGIN/../lib for conda). If that one already has the symbol — or does
    # not exist (system python resolves libstdc++ from the default paths, which
    # on Ubuntu 22.04 has 3.4.30) — there is nothing to fix.
    local_lib = os.path.join(sys.prefix, "lib", "libstdc++.so.6")
    if not os.path.isfile(local_lib) or _lib_exports_symbol(local_lib, _LIBTND_MIN_GLIBCXX):
        return
    system_lib = _find_glibcxx_lib(_LIBTND_MIN_GLIBCXX)
    if system_lib is None:
        # Nothing better available; fall through and let the import raise the
        # precise "GLIBCXX_... not found" error instead of masking it.
        return
    env = dict(os.environ)
    env["LD_PRELOAD"] = system_lib + (":" + ld_preload if ld_preload else "")
    env[_LIBSTDCXX_PRELOAD_SENTINEL] = "1"
    print(
        f"[tnd.serve] interpreter libstdc++ ({local_lib}) lacks "
        f"{_LIBTND_MIN_GLIBCXX} (required by libtnd_server.so): re-exec with "
        f"LD_PRELOAD prepended: {system_lib} (sentinel "
        f"{_LIBSTDCXX_PRELOAD_SENTINEL}=1)",
        file=sys.stderr, flush=True,
    )
    os.execvpe(sys.executable, [sys.executable, *sys.argv], env)


# ---------------------------------------------------------------------------
# Engine selection
#
# tnd.serve dispatches across serving backends for the tnd/trt/trt_accel
# versus benchmark (specs/DESIGN_TRT_LLM_VERSUS_SERVING.md):
#   • "tnd"       — the native TND PyTorch/C++ paged engine (_serve_tnd), served
#                   over the C++ _tnd_server HTTP layer. WIRED today.
#   • "trt"       — TensorRT inference-engine baseline. NOT yet wired here.
#   • "trt_accel" — TensorRT with TND's custom plugin/kernel injected through
#                   the plugin hook we already built (plugins/: _tnd_trt_plugins
#                   + initTndTrtPlugins + TrtPluginRunner). NOT yet wired here.
# A "vllm" engine is a planned future addition; keep this seam engine-agnostic.
#
# _SERVEABLE_ENGINES is the set with a real dispatch path TODAY. select_engine()
# validates the label the CLI already constrained and rejects anything not yet
# wired, so a half-implemented engine loud-fails instead of silently serving a
# different backend under the wrong label. trt/trt_accel move into this tuple
# only when their dispatch is real (see the TRT-hook plan).
_ENGINE_CHOICES = ("tnd", "trt", "trt_accel")
_SERVEABLE_ENGINES = ("tnd",)


def select_engine(engine_name: str) -> str:
    """Validate ``engine_name`` and return it, or raise if not yet wired.

    Returns the label unchanged when it has a real serving path
    (``engine_name in _SERVEABLE_ENGINES``). Raises ``NotImplementedError``
    (with the offending name in the message) for a recognised-but-unwired
    engine, and ``ValueError`` for an entirely unknown label — the latter
    should already be blocked by argparse ``choices``, so it is a defensive
    guard for programmatic callers.
    """
    if engine_name in _SERVEABLE_ENGINES:
        return engine_name
    if engine_name in _ENGINE_CHOICES:
        raise NotImplementedError(
            f"engine {engine_name!r} is recognised but not yet implemented"
        )
    raise ValueError(
        f"unknown engine {engine_name!r}; expected one of {_ENGINE_CHOICES}"
    )


# ---------------------------------------------------------------------------
# Sampling-params adaptation
#
# The C++ ServerSamplingParams struct carries a flat set of scalar fields. The
# forward bridge hands those up as ``sp_dict``; we translate the field names to
# the :class:`SamplingParams` constructor kwargs (see python/tnd/sampler.py).
# Field-name parity is 1:1 except for ``seed``: the C++ side uses ``-1`` as the
# "no seed" sentinel, while SamplingParams expects ``None``.

# Keys the C++ ServerSamplingParams dict carries that have a direct
# SamplingParams kwarg of the same name.
_PASS_THROUGH_KEYS = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repetition_penalty",
    "frequency_penalty",
    "presence_penalty",
    "max_new_tokens",
    "min_tokens",
    "logprobs",
)


# ---------------------------------------------------------------------------
# CPU placement for one copy of the server on a multi-GPU node.
#
# A node serving 8 GPUs runs 8 independent copies of this process (one per GPU,
# CUDA_VISIBLE_DEVICES=<index>). Nothing placed them: every copy could run on
# any core, and every copy's CPU thread pools (OpenMP, torch intra-op) were
# sized to the whole machine, 8 times over. `--cpu-affinity numa` pins a copy
# to an equal share of the cores on its GPU's NUMA node and sizes its thread
# pools to that share.
# ---------------------------------------------------------------------------

def parse_cpulist(text: str) -> list:
    """Parse a Linux cpulist ("0-3,8,10-11") into a sorted list of CPU ids."""
    cpus: set = set()
    for part in text.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.update(range(int(lo), int(hi) + 1))
        else:
            cpus.add(int(part))
    return sorted(cpus)


def copy_cpu_set(gpu: int, gpu_nodes: dict, node_cpus: dict, allowed=None, job_gpus=None,
                 siblings=None):
    """The CPUs one copy gets: its equal share of its GPU's NUMA node.

    ``gpu_nodes`` maps every GPU on the node to its NUMA node (-1 = unknown);
    ``node_cpus`` maps a NUMA node to its CPU ids. The GPUs on one NUMA node
    split that node's PHYSICAL cores into contiguous, disjoint slices in
    GPU-index order; the first ``len % n`` slices get one extra core, and a
    copy gets every hardware thread of its cores. ``siblings`` maps a CPU to
    the CPUs of its physical core (sysfs ``thread_siblings_list``); without
    it every CPU is its own core. Linux lists a node's cores first and their
    hyperthread siblings after (node 1 of a 4xB200 Vast node: 48-95, then
    144-191), so slicing the plain list put a copy on the siblings of
    another's cores -- two copies sharing physical cores.
    ``allowed`` (this process's current affinity) narrows the node's CPUs
    first, so a cgroup limit is respected. ``job_gpus``
    (``TND_CPU_AFFINITY_GPUS``) names the GPUs this job runs copies on: only
    they split the node, so a job on part of a node (EP2 on GPUs 0-1 of a
    4-GPU node) does not hold cores back for idle GPUs. None = every GPU on
    the node, as on a node with one copy per GPU. Returns None when the GPU's
    node is unknown or has no usable CPU: the copy then stays unpinned.
    """
    node = gpu_nodes.get(gpu, -1)
    if node is None or node < 0:
        return None
    cpus = [c for c in node_cpus.get(node, []) if allowed is None or c in allowed]
    peers = sorted(g for g, n in gpu_nodes.items()
                   if n == node and (job_gpus is None or g in job_gpus))
    if not cpus or gpu not in peers:
        return None
    # Physical cores in node order, each with its usable threads.
    usable, seen, cores = set(cpus), set(), []
    for c in cpus:
        if c in seen:
            continue
        core = sorted(t for t in ((siblings or {}).get(c) or (c,)) if t in usable) or [c]
        seen.update(core)
        cores.append(core)
    share, extra = divmod(len(cores), len(peers))
    if share == 0:
        # More GPUs than cores on this node: share the whole node.
        return cpus
    idx = peers.index(gpu)
    start = idx * share + min(idx, extra)
    return sorted(t for core in cores[start:start + share + (1 if idx < extra else 0)] for t in core)


def _cpu_siblings(cpus) -> dict:
    """Each CPU's physical-core threads, from sysfs. {} where unreadable: every
    CPU then counts as its own core, as before."""
    out = {}
    for c in cpus:
        try:
            with open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list") as fh:
                out[c] = tuple(parse_cpulist(fh.read()))
        except OSError:
            return {}
    return out


def _probe_gpu_numa_nodes() -> dict:
    """Every GPU's NUMA node, from nvidia-smi's PCI bus ids and sysfs."""
    import subprocess

    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"],
        check=True, capture_output=True, text=True, timeout=30,
    ).stdout
    nodes = {}
    for line in out.strip().splitlines():
        idx, bus = (x.strip() for x in line.split(",", 1))
        # nvidia-smi prints an 8-digit domain ("00000000:1B:00.0"); sysfs uses 4.
        dom, rest = bus.split(":", 1)
        path = f"/sys/bus/pci/devices/{dom[-4:]}:{rest}".lower() + "/numa_node"
        try:
            with open(path) as fh:
                nodes[int(idx)] = int(fh.read().strip())
        except OSError:
            nodes[int(idx)] = -1
    return nodes


def _node_cpus(nodes) -> dict:
    out = {}
    for n in set(nodes):
        if n is None or n < 0:
            continue
        with open(f"/sys/devices/system/node/node{n}/cpulist") as fh:
            out[n] = parse_cpulist(fh.read())
    return out


# The CPUs `apply_cpu_affinity` pinned this process to, as a cpulist. It is
# exported so the EP re-exec (`_ep_nccl_preload_guard`, os.execvpe) can tell
# its own pin from an outside limit: Linux keeps a process's affinity across
# exec, so without this marker the re-exec'd `main()` read the first pin as
# the allowed set and split it again -- 24 CPUs became 6 on a 4xB200 node
# (every rank of every EP run, 2026-11-01).
_CPU_AFFINITY_ENV = "TND_CPU_AFFINITY_CPUS"


def apply_cpu_affinity(mode: str) -> Optional[list]:
    """Pin this process for ``--cpu-affinity``; return the CPUs, or None.

    Runs before torch builds its thread pools. ``numa`` needs exactly one GPU
    in CUDA_VISIBLE_DEVICES (one copy per GPU) and Linux; asked for anywhere
    else it stops the server with the reason instead of serving unpinned.
    A GPU whose NUMA node the kernel does not report (-1, common on
    single-socket VMs) is served unpinned, with a warning.

    Idempotent across the EP re-exec: when ``TND_CPU_AFFINITY_CPUS`` names
    exactly the CPUs this process is pinned to, that is this function's own
    earlier pin, and it is kept as it is instead of being split again.
    """
    if mode == "none":
        return None
    if not hasattr(os, "sched_setaffinity"):
        raise SystemExit("--cpu-affinity numa: this OS has no sched_setaffinity (Linux only)")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not visible.isdigit():
        raise SystemExit(
            "--cpu-affinity numa: needs CUDA_VISIBLE_DEVICES set to ONE GPU index "
            f"(one copy per GPU); got {visible!r}")
    gpu = int(visible)
    kept = parse_cpulist(os.environ.get(_CPU_AFFINITY_ENV, ""))
    if kept and set(kept) == set(os.sched_getaffinity(0)):
        _pin_cpus(kept)
        logger.info("--cpu-affinity numa: GPU %d keeps its %d CPUs (%d-%d) from before the re-exec",
                    gpu, len(kept), kept[0], kept[-1])
        return kept
    gpu_nodes = _probe_gpu_numa_nodes()
    job_gpus = _job_gpus(gpu)
    node_cpus = _node_cpus(gpu_nodes.values())
    cpus = copy_cpu_set(gpu, gpu_nodes, node_cpus,
                        allowed=os.sched_getaffinity(0), job_gpus=job_gpus,
                        siblings=_cpu_siblings(c for cs in node_cpus.values() for c in cs))
    if cpus is None:
        logger.warning(
            "--cpu-affinity numa: GPU %d has no known NUMA node (%s); serving unpinned",
            gpu, gpu_nodes.get(gpu))
        return None
    _pin_cpus(cpus)
    os.environ[_CPU_AFFINITY_ENV] = ",".join(str(c) for c in cpus)
    logger.info("--cpu-affinity numa: GPU %d -> NUMA node %d, %d CPUs (%d-%d), split among %s",
                gpu, gpu_nodes[gpu], len(cpus), cpus[0], cpus[-1],
                f"this job's GPUs {sorted(job_gpus)}" if job_gpus else "every GPU on the node")
    return cpus


def _job_gpus(gpu: int) -> Optional[set]:
    """``TND_CPU_AFFINITY_GPUS``: the GPUs this job runs copies on (e.g. an EP
    launcher's rank GPUs, "0,1"). Unset or empty = every GPU on the node. A
    list that does not hold this copy's own GPU is a launcher error; it is
    named and ignored rather than leaving the copy unpinned."""
    raw = os.environ.get("TND_CPU_AFFINITY_GPUS", "").strip()
    if not raw:
        return None
    try:
        gpus = {int(g) for g in raw.split(",") if g.strip()}
    except ValueError:
        logger.warning("--cpu-affinity numa: TND_CPU_AFFINITY_GPUS=%r is not a GPU list; "
                       "splitting among every GPU on the node", raw)
        return None
    if gpu not in gpus:
        logger.warning("--cpu-affinity numa: TND_CPU_AFFINITY_GPUS=%r does not hold this "
                       "copy's GPU %d; splitting among every GPU on the node", raw, gpu)
        return None
    return gpus


def _pin_cpus(cpus: list) -> None:
    """Pin this process to ``cpus`` and cap its CPU thread pools to their count.
    An operator's own OMP_NUM_THREADS / MKL_NUM_THREADS is left as set."""
    os.sched_setaffinity(0, cpus)
    n = str(len(cpus))
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, n)
    if "torch" in sys.modules:
        sys.modules["torch"].set_num_threads(len(cpus))


# The HTTP pool must hold every concurrent stream: each SSE connection keeps
# one worker for its whole decode (csrc/server/http_server.cpp). The C++
# default is 256, but auto-config can admit up to 1,024 sequences, so streams
# 257..1024 waited for a free worker before the engine ever saw them.
_HTTP_THREADS_FLOOR = 256

# Workers kept for requests that are not generation streams, added on top of
# every other term (never folded into the held-sessions term: a floor above it
# would swallow the headroom, which is what hit). http_server.cpp serves 4 such endpoints (/health
# /metrics, /tnd/window_stats, /tnd/reset_prefix_cache). Each of their clients (a
# Prometheus scrape, a health probe, the node router, an operator) can hold one
# idle keep-alive connection, which keeps a worker for up to
# TND_SERVER_KEEPALIVE_S, plus one request in flight: 2 per endpoint = 8.
# UNMEASURED: no run has counted control connections under a full pool.
_HTTP_CONTROL_ENDPOINTS = 4
_HTTP_CONTROL_HEADROOM = 2 * _HTTP_CONTROL_ENDPOINTS

# INTERIM: the most the held-sessions term may ask for. That term has
# no bound of its own: it grows with the KV pool, and a small model leaves the
# whole GPU to the KV pool. 2026-11-22, 1x B200 (183 GiB), a 29 MiB dummy V4,
# `pids.max` 5,888: the pool held 210 M tokens = 88,689 sessions, auto-config
# asked for 88,697 workers, the server stopped at 5,846 threads and no other
# process on the node could fork. The cap applies only where no task
# limit is readable (`task_room` None in `http_pool_threads`: `pids.max` = max,
# bare metal). Where the container states its limit, `container_task_room`
# bounds the pool by it and the cap is not used. With the cap on, the pool has
# workers for max_num_seqs running and at most 256 waiting requests.
_HTTP_HELD_CAP = 256


def http_sessions_held(pool_tokens: int, host_tokens: int, seq_len: int) -> int:
    """Sessions the GPU KV pool plus the host tier hold at ``seq_len`` tokens
    each. Every one of them can have a stream open (queued or decoding), so
    each needs an HTTP worker. 0 when ``seq_len`` is not positive."""
    if int(seq_len) <= 0:
        return 0
    return (max(0, int(pool_tokens)) + max(0, int(host_tokens))) // int(seq_len)


def http_pool_threads(max_num_seqs: int, env=None, sessions: int = 0,
                      task_room: Optional[int] = None,
                      procs: Optional[int] = None) -> Optional[int]:
    """The pool size to set, or None when the operator already set one:
    max(the 256 floor, 2 x ``max_num_seqs``, ``max_num_seqs`` + ``sessions``) + the
    control headroom, then bounded: by ``task_room`` when the container states one,
    else ``sessions`` is capped at `_HTTP_HELD_CAP`. ``sessions`` is
    `http_sessions_held`; 0 drops that term. The running rows and the waiting requests
    each hold a worker, and the C++ queue cap (`queue_cap_within_http`,
    csrc/server/serve_loop.cpp) lets ``sessions`` wait only where the pool has a worker
    for each beside the rows. An idle worker costs its thread stack's virtual reservation, not
    resident memory, so a pool sized for every held session is cheap where a
    full one queues /metrics and /health behind the streams (2x c512 put 256
    streams on each replica's 256 workers). But every worker is a thread, and
    a container limits those.

    ``task_room``: the threads the container can still start (`container_task_room`),
    None when no limit is readable. The pool takes at most half of it
    (`_HTTP_TASK_ROOM_SHARE`), at least `_HTTP_THREADS_MIN`: a pool larger than the
    room cannot be built. On 1x B200 (Vast, `pids.max` 5,888) a demand-armed host tier
    of 109,013 slots made the rule ask for 10,495 workers; thread creation stopped at
    5,855 tasks, the pool never served, and the server answered nothing for 15
    minutes (2026-11-23).

    With no readable limit (``task_room`` None) nothing bounds the held term, so
    `_HTTP_HELD_CAP` does: a 29 MiB model on one B200 asked for 88,697 workers.

    ``procs``: the TND server processes that share this container (EP ranks or
    replicas; None reads ``TND_NODE_SERVER_PROCS``, `tnd.cpu_quota.node_server_procs`).
    Each takes at most ``1 / (2 x procs)`` of the room it sees. The processes of one
    launch reach this line at about the same time, before any of them has built its
    pool, so each sees nearly the whole room: four replicas that each took half of it
    would ask for twice what the container can start. A process that starts later sees the room the earlier pools left, so the
    sum stays within half the room either way."""
    env = os.environ if env is None else env
    if env.get("TND_SERVER_HTTP_THREADS"):
        return None
    held = int(sessions) if int(sessions) > 0 else 0
    if task_room is None:
        held = min(held, _HTTP_HELD_CAP)
    # The control headroom rides ON TOP of every term, never inside it: with it
    # folded into `held`, a floor or a 2 x max_num_seqs term above the held term
    # swallowed it entirely. (2 replicas, cell c512) used
    # exactly 256 streams on a 256-worker pool, so /health had no worker for
    # 1.5 s, the router marked both copies DOWN 437 times, and 601 sessions
    # re-routed to the other copy where their KV was not cached.
    rows = int(max_num_seqs)
    want = max(_HTTP_THREADS_FLOOR, 2 * rows, rows + held) + _HTTP_CONTROL_HEADROOM
    if task_room is not None:
        if procs is None:
            from tnd.cpu_quota import node_server_procs
            procs = node_server_procs(env)
        share = _HTTP_TASK_ROOM_SHARE * max(1, int(procs))
        want = min(want, max(_HTTP_THREADS_MIN, int(task_room) // share))
    return want


#: The HTTP pools take at most 1/2 of the threads the container can still start, shared
#: by the TND server processes on the node (`http_pool_threads`): the rest stays for the
#: engine's own threads (torch and OpenMP pools, CUDA, the driver thread, the tokenizer)
#: and for every other process in the container.
_HTTP_TASK_ROOM_SHARE = 2
#: The smallest pool the task bound may leave.
_HTTP_THREADS_MIN = 16


def _ep_world_on() -> bool:
    from tnd.config import ep_world_size
    return int(ep_world_size()) > 1


# --reasoning-parser values. "qwen3" and "deepseek_r1" are vLLM's names for the
# same `<think>...</think>` split as "think".
REASONING_PARSER_CHOICES = ("auto", "think", "qwen3", "deepseek_r1", "none")


def apply_reasoning_parser(server, name: str, log=None) -> Optional[str]:
    """`--reasoning-parser`: how the C++ chat route splits a reply's `<think>` block into
    `reasoning_content` and `content`. "auto" (the default) leaves the server's own choice:
    split when the chat template holds `</think>`. Returns the server's sentence, or None
    when nothing was set. An older `_tnd_server` with no setter keeps its split, and only
    an explicit choice is reported as not applied."""
    log = log or logger
    if not hasattr(server, "set_reasoning_parser"):
        if name != "auto":
            log.warning("--reasoning-parser %s: this _tnd_server build has no reasoning "
                        "split setter; the flag is not applied", name)
        return None
    if name == "auto":
        return None
    why = server.set_reasoning_parser(name)
    log.info("chat reasoning split: %s", why)
    return why


def attach_sleep_handler(server, runner, *, tp_size: int, ep: bool, remote: bool = False,
                         log=None) -> Optional[str]:
    """POST /sleep and /wake_up (`tnd.sleep_mode`): register the runner's GPU
    memory work with the C++ server, or the reason this server cannot sleep (the route
    then answers 501 with it). Returns that reason, or None. An older `_tnd_server` with
    no setter is left alone. `remote` is `--sleep-remote`: without it the three routes
    answer loopback peers only (403 otherwise), whether or not the rank can sleep."""
    log = log or logger
    if not hasattr(server, "set_sleep_handler"):
        return "this _tnd_server build has no sleep routes"
    if hasattr(server, "set_sleep_remote"):
        server.set_sleep_remote(bool(remote))
    if remote:
        log.info("sleep: --sleep-remote is on: any peer that reaches the port can sleep "
                 "and wake this rank")
    from tnd.sleep_mode import SleepHandler, sleep_unavailable_reason
    why = sleep_unavailable_reason(runner, tp_size=tp_size, ep=ep)
    if why is not None:
        server.set_sleep_unavailable(why)
        log.info("sleep: off -- %s", why)
        return why
    handler = SleepHandler(runner, reload=getattr(runner, "reload_model", None))
    server.set_sleep_handler(handler.release, handler.restore)
    log.info("sleep: POST /sleep?level=1|2 and POST /wake_up are on (level 1 keeps the "
             "weights in host memory, level 2 reloads them from the model source)")
    return None


def drain_then_stop(server, sig, log=None) -> Optional[tuple]:
    """Stop the server; on SIGTERM, let it finish its in-flight requests first.

    `server.drain()` (csrc/server/py_module.cpp) answers /health with 503, refuses new
    requests and returns when every open response is written or the grace cap passed.
    The cap is computed in C++ from the supervisor's and the node router's stop deadlines
    (csrc/serve_auto/stop_deadlines.h); this function holds no number. `server.stop()`
    then aborts what is left, as before.

    Only SIGTERM drains. SIGINT (Ctrl-C) and a serve loop that ended by itself (`sig` is
    None) stop at once, as before. A server object with no `drain` (an older extension
    module) also stops at once. A drain() that raises, or returns something other than
    the 4 values, is logged and the server still stops. Returns drain()'s
    (began, drained, waited_s, left), or None when no drain ran or it failed.
    """
    import signal

    log = log or logger
    result = None
    drain = getattr(server, "drain", None)
    try:
        if sig == signal.SIGTERM and drain is not None:
            result = tuple(drain())
            began, drained, waited_s, left = result
            if not began:
                log.info("shutdown drain: not available (EP convoy, or the server was not serving)")
            elif drained:
                log.info("shutdown drain: every in-flight request finished in %.2f s", waited_s)
            else:
                log.warning(
                    "shutdown drain: %d request(s) still in flight after %.2f s (the grace cap); "
                    "aborting them", left, waited_s)
    except Exception as e:  # a failed drain must not skip the stop
        # Without stop() the non-daemon serve thread stays in listen() and the process
        # lives until the supervisor's SIGKILL. So log, then stop as if no drain ran.
        log.warning("shutdown drain: failed (%s: %s); stopping at once", type(e).__name__, e)
        result = None
    finally:
        server.stop()  # http stop -> driver drain/join; idempotent
    return result


def container_task_room(root: str = "/sys/fs/cgroup") -> Optional[int]:
    """Threads (tasks) this container can still start: the cgroup's ``pids.max`` less
    ``pids.current`` (cgroup v2 ``<root>/pids.max``, v1 ``<root>/pids/pids.max``).
    None when neither is readable or the limit is ``max``."""
    for d in (root, os.path.join(root, "pids")):
        try:
            with open(os.path.join(d, "pids.max")) as f:
                lim = f.read().strip()
            with open(os.path.join(d, "pids.current")) as f:
                cur = int(f.read().strip())
        except (OSError, ValueError):
            continue
        if lim == "max":
            return None
        try:
            return max(0, int(lim) - cur)
        except ValueError:
            return None
    return None


def raise_open_file_limit(ceiling: int = 1 << 20, resource_mod=None) -> tuple[int, int, int]:
    """``(before, after, hard)``: raise the soft RLIMIT_NOFILE to the hard limit (at most
    ``ceiling``, Linux's fs.nr_open default), never lower it. A refused setrlimit keeps
    the old limit. Each HTTP stream holds a socket and its worker; a Vast container
    gave 1,024, and tnd-node-router ran out at 506 streams on 4x B300
    (csrc/distributed/fd_limit.h does the same in C++). None of the three is known on a platform without ``resource``: (0, 0, 0)."""
    if resource_mod is None:
        try:
            import resource as resource_mod
        except ImportError:
            return 0, 0, 0
    soft, hard = resource_mod.getrlimit(resource_mod.RLIMIT_NOFILE)
    inf = resource_mod.RLIM_INFINITY
    hard_n = ceiling if hard == inf else int(hard)
    soft_n = ceiling if soft == inf else int(soft)
    target = min(hard_n, int(ceiling))
    if target <= soft_n:
        return soft_n, soft_n, hard_n
    try:
        resource_mod.setrlimit(resource_mod.RLIMIT_NOFILE, (target, hard))
    except (ValueError, OSError):
        return soft_n, soft_n, hard_n
    return soft_n, target, hard_n


def structured_output_logits_width(runner) -> int:
    """The model's logits width for the C++ server's structured-output check, or 0.

    0 makes the server answer 400 to a request that carries ``response_format``. It is
    returned when the runner has no ``config.vocab_size``, and when the token-mask kernel
    (``apply_grammar_penalty``) is not loaded: the eager path would then skip the mask and
    sample outside the grammar without a signal.
    """
    width = int(getattr(getattr(runner, "config", None), "vocab_size", 0) or 0)
    try:
        from tnd import _cuda_ops as _cops
        mask_kernel = bool(_cops.available("apply_grammar_penalty"))
    except Exception:  # no CUDA ops module at all
        mask_kernel = False
    if not mask_kernel:
        logger.info("structured output: the token-mask kernel (apply_grammar_penalty) is not "
                    "loaded; the server will answer 400 to response_format")
        return 0
    return width


def make_sampling_params(**sp_dict: Any):
    """Build a :class:`SamplingParams` from the C++ ServerSamplingParams dict.

    Maps the flat scalar fields the cohort batcher hands up to the
    ``SamplingParams`` constructor. ``seed == -1`` (the C++ no-seed sentinel) is
    translated to ``None``; ``logprobs == 0`` is left as-is (SamplingParams
    treats 0/None as "no top-k logprobs"). Unknown keys are ignored so the
    bridge keeps working if the C++ struct grows fields Python does not yet
    consume.
    """
    # Imported lazily so ``import tnd.serve`` does not drag torch in for callers
    # that only want make_sampling_params / the argparse surface.
    from tnd.sampler import SamplingParams

    kwargs: dict[str, Any] = {}
    for key in _PASS_THROUGH_KEYS:
        if key in sp_dict and sp_dict[key] is not None:
            kwargs[key] = sp_dict[key]

    # ``logprobs == 0`` is the C++ ServerSamplingParams "off" sentinel, but
    # ``SamplingParams.logprobs`` uses ``None`` for "off" and treats any
    # non-None value (including 0) as "logprobs requested". Leaving 0 here is
    # a real per-step regression: GenerationModelRunner._forward_impl gates
    # ``want_logprobs = logprobs is not None``, and want_logprobs DISABLES the
    # CUDA-graph + fused-greedy fast path AND runs a full-vocab log_softmax +
    # top-k + D2H every decode step. Translate the 0 sentinel to None so the
    # server decode hits the same graphed path LLM.generate uses (~4.5x faster
    # per step). Only forward a positive logprobs count.
    if int(sp_dict.get("logprobs", 0) or 0) <= 0:
        kwargs.pop("logprobs", None)

    seed = sp_dict.get("seed", -1)
    if seed is not None and int(seed) >= 0:
        kwargs["seed"] = int(seed)

    # ignore_eos (bench-only, default off): when the C++ cohort carries it,
    # forward it so the runner does not mark requests finished on EOS — the
    # bench can then sustain a full-length out=N decode in a single cohort.
    if bool(sp_dict.get("ignore_eos", False)):
        kwargs["ignore_eos"] = True

    return SamplingParams(**kwargs)


class SamplingParamsCache:
    """One :class:`SamplingParams` per distinct ``sp_dict``, reused across steps.

    The C++ bridge keeps one ``sp_dict`` and rebuilds it only when a step-wide
    setting changes (forward_bridge.cpp ``sp_unchanged``); per-row settings
    travel in the batch dict. So the step's ``SamplingParams`` is the same
    value on almost every step, and building it each step is wasted host work.

    ``get(sp_dict)`` compares the dict against a copy of the last one it saw
    (a C-level compare of 11 scalars) and returns the cached object on a
    match. On a miss it calls ``make_sampling_params`` and replaces the single
    entry, so the old object is dropped. Nothing in the runner writes to a
    ``SamplingParams`` (it reads fields only), so sharing one object across
    steps is safe.
    """

    __slots__ = ("_key", "_params", "builds")

    def __init__(self) -> None:
        self._key: dict | None = None
        self._params: Any = None
        self.builds = 0

    def get(self, sp_dict: dict):
        if self._key is not None and sp_dict == self._key:
            return self._params
        # Module-level lookup, so a test that patches make_sampling_params
        # patches what the cache builds with.
        params = make_sampling_params(**sp_dict)
        self._key = dict(sp_dict)
        self._params = params
        self.builds += 1
        return params


LOGPROBS_PROBE_FILE_ENV = "TND_PROBE_LOGPROBS_FILE"
LOGPROBS_PROBE_K_ENV = "TND_PROBE_LOGPROBS_K"


def probe_logprob_rows(out: dict) -> list:
    """The sampled rows of one step's output as ``{req_id, token, top}`` dicts.

    ``top`` is the runner's ``logprob_token_ids`` / ``logprobs`` pair for the row as
    ``[token_id, logprob]`` lists: column 0 is the sampled token, then the top-k
    (`Sampler.compute_logprobs`). Empty when the step carries no logprobs. The served API
    answers ``logprobs: null``, so this is how a run compares a prefix-cache hit against a
    cold run on the model's own distribution and not on greedy text."""
    import numpy as np
    ids, lps = out.get("logprob_token_ids"), out.get("logprobs")
    if ids is None or lps is None:
        return []
    req_ids = np.asarray(out["req_ids"]).tolist()
    tokens = np.asarray(out["tokens"]).tolist()
    ids, lps = np.asarray(ids), np.asarray(lps)
    return [{"req_id": int(req_ids[i]), "token": int(tokens[i]),
             "top": [[int(t), float(v)] for t, v in zip(ids[i].tolist(), lps[i].tolist())]}
            for i in range(len(req_ids))]


def row_ignore_eos_rows(batch: dict):
    """This step's rows and which of them must never finish on EOS.

    Returns ``(req_ids, mask)``: two arrays copied out of the batch dict (the
    C++ bridge reuses the dict and its buffers next step), ``req_ids`` as
    uint64 and ``mask`` as bool, one entry per row. Returns None when no row
    ignores EOS or the batch has no ``ignore_eos`` key (an in-process batch).
    """
    import numpy as np

    flags = batch.get("ignore_eos")
    if flags is None:
        return None
    n = int(batch.get("num_reqs", len(flags)))
    mask = np.asarray(flags)[:n].astype(bool)
    if not mask.any():
        return None
    rids = np.asarray(batch["req_ids"])[:n].astype(np.uint64)
    return rids, mask


def clear_ignore_eos_finished(out: dict, rows) -> dict:
    """Clear ``finished`` for every output row whose request ignores EOS.

    ``rows`` is what `row_ignore_eos_rows` returned for the step. Output rows
    are matched by request id, as before. When the output lists the same
    request ids in the same order as the batch (the runner's normal case),
    the batch mask applies by position with no id lookup; otherwise each
    output id is looked up in the ignored ids (``np.isin``). Both are numpy
    operations: no Python loop over rows.
    """
    if rows is None:
        return out
    import numpy as np

    rids, mask = rows
    out_rids = np.asarray(out["req_ids"]).astype(np.uint64, copy=False)
    fin = np.asarray(out["finished"], dtype=bool).copy()
    if out_rids.shape == rids.shape and (out_rids == rids).all():
        fin[mask] = False
    else:
        fin[np.isin(out_rids, rids[mask])] = False
    out["finished"] = fin
    return out


def row_ignore_eos_ids(batch: dict) -> set:
    """The request ids of this step's rows that must never finish on EOS.

    ``ignore_eos`` is per row: the C++ server publishes it in the batch dict
    (forward_bridge.cpp) and always sends ``ignore_eos=False`` in ``sp_dict``,
    so rows with different flags can share a step. An in-process batch has no
    such key and gets the empty set.
    """
    import numpy as np

    flags = batch.get("ignore_eos")
    if flags is None:
        return set()
    n = int(batch.get("num_reqs", len(flags)))
    flags = np.asarray(flags)[:n].astype(bool)
    if not flags.any():
        return set()
    rids = np.asarray(batch["req_ids"])[:n]
    return {int(r) for r in rids[flags]}


def apply_row_ignore_eos(batch: dict, out: dict) -> dict:
    """Clear ``finished`` for every output row whose request ignores EOS.

    On the non-speculative path the runner's ``finished`` is the EOS check
    alone: the engine retires a row at ``max_new_tokens`` itself. So clearing
    it is exactly "do not finish on EOS". Rows are matched by request id, so
    the output's row order does not matter.
    """
    return clear_ignore_eos_finished(out, row_ignore_eos_rows(batch))


def row_ignore_eos_mask(batch: dict, n: int):
    """``ignore_eos`` per batch row as a bool array ``[n]`` (all False when the
    batch carries no such key: an in-process batch). Row order is the batch's,
    which is the runner's output order."""
    import numpy as np

    flags = batch.get("ignore_eos")
    if flags is None:
        return np.zeros(n, dtype=bool)
    return np.asarray(flags)[:n].astype(bool)


def _eos_list(eos_token_ids) -> list:
    """The EOS ids as a list of ints (None: no EOS)."""
    import numpy as np

    if eos_token_ids is None:
        return []
    if isinstance(eos_token_ids, (list, tuple, set, np.ndarray)):
        return [int(e) for e in eos_token_ids]
    return [int(eos_token_ids)]


def _report_cut(batch: dict, out: dict, committed, on_cut) -> None:
    """``on_cut(batch, rows, drafts)`` for the rows whose ``committed`` count is
    below the device's (``out["accepted_counts"]``, not yet overwritten), when
    there are any. ``drafts``: for each such row the token the model emitted
    right after the last committed one, which is the row's next draft."""
    if on_cut is None:
        return
    import numpy as np

    committed = np.asarray(committed)
    rows = np.flatnonzero(committed < np.asarray(out["accepted_counts"]))
    if rows.size:
        on_cut(batch, rows, np.asarray(out["spec_emitted"])[rows, committed[rows]])


def finish_verify_rows(batch: dict, out: dict, eos_ids, on_cut=None) -> dict:
    """The verify rows' EOS rule on a step whose model made the accept decision
    on the device (DeepSeek-V4 MTP; plan-2026-11-09 M1a). A no-op for any other
    result (no ``spec_emitted`` key).

    The runner returns every row's raw count (``accepted_counts``) and tokens
    (``spec_emitted``). Here, for each verify row whose request does not ignore
    EOS, the yield is cut at its first EOS token and the row finishes:
    `verify_greedy`'s rule, as the speculative callback applied it per row. The
    other rows keep the runner's ``finished`` (the sampler's EOS check, already
    cleared by `apply_row_ignore_eos` for rows that ignore EOS). The result gets
    the ragged keys the bridge reads: ``accepted_counts``,
    ``new_token_offsets``, ``emitted_token_ids`` (flat int32).

    The ``max_new_tokens`` cut is NOT here: the C++ serve loop applies it before
    it streams the tokens, from each request's own limit and count
    (`spec_tokens_within_limit`, serve_loop.cpp), and the scheduler's fold never
    appends past the limit (`tokens_within_output_limit`).

    ``on_cut(batch, rows, drafts)``: called with the verify rows whose count the
    EOS cut lowered below the device's (an accepted draft not committed) and
    each row's next draft, when there are any. What it does is the caller's:

    - the synchronous loop (`_step_finisher`) marks them at once
      (`GenerationModelRunner.mark_spec_rollback`): the model restores those
      rows' compressors from the shadow next step, and a row that keeps running
      re-feeds the token the device already absorbed as a draft (the C++
      min_tokens floor clears its finish, serve_loop.cpp). A row that finishes
      leaves the flag set, and the slot's next owner clears it on its first row
      (`V4ForCausalLM._clear_admitted_reject`): no frame is in flight there, so
      that seed always comes after the mark.
    - the async loop (`_async_step_finisher`) only records them. The C++ loop
      marks, after the fold, the rows whose request is still running on the
      same spec slot (`ServeLoop::mark_surviving_cuts_`): a finished request's
      slot may already have a new owner that has seeded it (early collect)."""
    emitted = out.get("spec_emitted")
    if emitted is None:
        return out
    import numpy as np

    from tnd.speculative import cut_verify_rows_at_eos, ragged_rows

    verify = np.asarray(out["spec_verify"], dtype=bool)
    accepted, eos_hit = cut_verify_rows_at_eos(
        out["accepted_counts"], emitted,
        verify & ~row_ignore_eos_mask(batch, verify.shape[0]), eos_ids)
    _report_cut(batch, out, accepted, on_cut)
    fin = np.asarray(out["finished"], dtype=bool).copy()
    fin[verify] = eos_hit[verify]
    out["accepted_counts"] = accepted
    out["new_token_offsets"], out["emitted_token_ids"] = ragged_rows(accepted, emitted)
    out["finished"] = fin
    return out


#: The log tag of each part of the MTP path, one tag per part, so one `grep` follows one part
#: through a run's log (`grep '\[TND-MTP-' server_tnd.log` shows all six in order):
#:   CONFIG  whether MTP runs, who decided it and why (the flag, the profile, the layout);
#:   LOAD    the MTP block and the proposer are built;
#:   GRAPH   the verify-row CUDA graphs captured at load, or why one was not;
#:   LOOP    which serve loop runs the verify rows (async or sync) and why;
#:   ADMIT   a request admitted with K = 0 and why (printed by the C++ serve loop: only a
#:           greedy request with no penalty and no logprobs drafts);
#:   STATS   what MTP did: verify rows run and drafts accepted.
#: Each line keeps the text it had before the tag (a `[tnd]` line keeps its `[tnd]` too), so a
#: parser that matches that text (`benchmarks/v4_dummy_flow.py:SPEC_STATS`) still matches.
#: The serve loop's and the scheduler's tags are in `csrc/server/log_tags.h`.
MTP_TAG_CONFIG = "[TND-MTP-CONFIG]"
MTP_TAG_LOAD = "[TND-MTP-LOAD]"
MTP_TAG_GRAPH = "[TND-MTP-GRAPH]"
MTP_TAG_LOOP = "[TND-MTP-LOOP]"
MTP_TAG_ADMIT = "[TND-MTP-ADMIT]"
MTP_TAG_STATS = "[TND-MTP-STATS]"
MTP_TAGS = (MTP_TAG_CONFIG, MTP_TAG_LOAD, MTP_TAG_GRAPH, MTP_TAG_LOOP, MTP_TAG_ADMIT,
            MTP_TAG_STATS)


class SpecStats:
    """The speculative stats line of a self-drafting model's server: verify
    rows, mean tokens per verify row and accepted drafts, every ``every``
    steps. Counted after the EOS cut, before the C++ length cut (at most one
    token per request that reaches its limit inside a pair)."""

    def __init__(self, label: str, every: int = 50):
        self.label, self.every = label, every
        self.steps = self.verify_rows = self.emitted = self.accepted = 0
        self.verify_steps = 0
        # A self-drafting model's lines carry the MTP tag; another label keeps its own text.
        self.tag = f"{MTP_TAG_STATS} " if label == "MTP" else ""

    def observe(self, out: dict) -> None:
        self.steps += 1
        verify = out.get("spec_verify")
        if verify is not None and verify.any():
            acc = out["accepted_counts"][verify]
            rows, got = int(verify.sum()), int(acc.sum())
            if self.verify_rows == 0:
                # The first proof in a log that drafts are checked: one line, once.
                logger.info(
                    "%s%s first verify step (step %d): %d verify rows ran, %d of %d drafts "
                    "accepted; a stats line follows every %d steps",
                    self.tag, self.label, self.steps, rows, got - rows, rows, self.every)
            self.verify_rows += rows
            self.verify_steps += 1
            self.emitted += got
            self.accepted += got - rows
        if self.steps % self.every == 0 and self.verify_rows > 0:
            # The text up to total_accepted_drafts is parsed by run kits: fields are added
            # after it, never inside it.
            logger.info(
                "%s%s speculative stats (step %d): verify_rows=%d, "
                "mean_accepted_len=%.2f, total_accepted_drafts=%d, accept_share=%.1f%%, "
                "emitted_tokens=%d, verify_steps=%d of %d steps",
                self.tag, self.label, self.steps, self.verify_rows,
                self.emitted / float(self.verify_rows), self.accepted,
                100.0 * self.accepted / float(self.verify_rows), self.emitted,
                self.verify_steps, self.steps)


def _step_finisher(proposer, num_spec_tokens: int, eos_token_ids, runner=None):
    """What the plain callback does to the runner's result: per-row
    ``ignore_eos``; for a self-drafting model also the verify rows' EOS rule and
    the stats line (`finish_verify_rows`, `SpecStats`). ``runner``: told about
    the rows the EOS rule cut below the device's count
    (`GenerationModelRunner.mark_spec_rollback`). None (a unit test of the EOS
    rule alone) reports nothing; a runner without the hook is an error here,
    at build, not a silent return to the defect."""
    if proposer is None or num_spec_tokens <= 0:
        return apply_row_ignore_eos
    eos = _eos_list(eos_token_ids)
    stats = SpecStats("MTP")
    on_cut = None if runner is None else runner.mark_spec_rollback

    def finish(batch: dict, out: dict) -> dict:
        out = finish_verify_rows(batch, apply_row_ignore_eos(batch, out), eos, on_cut)
        stats.observe(out)
        return out

    return finish


def _async_step_finisher(proposer, num_spec_tokens: int, eos_token_ids, runner=None):
    """`_step_finisher`'s speculative half for the async loop's ``launch`` /
    ``collect`` pair (plan-2026-11-15 §5, phase A5), or None without speculation
    (plain async takes nothing from it).

    Returns ``(keep, finish, mark)``. The bridge reuses the batch dict, and the
    loop schedules step k before it collects step k-1, so ``keep(batch, slot)``
    copies at launch what the EOS rule reads at collect: the row count, each
    row's ``ignore_eos`` and its spec slot. ``finish(out, slot)`` runs
    `finish_verify_rows` on that copy, then `SpecStats`. ``out`` is
    `GenerationModelRunner.forward_collect`'s, already in batch order, with the
    rows that ignore EOS cleared by the caller. `apply_row_ignore_eos` is not
    called: it reads ``req_ids`` from the batch (review recheck2 F-D).

    THE EOS CUT DOES NOT MARK AT COLLECT. A cut row (an accepted draft the EOS
    cut did not commit) is recorded on the step's copy, and ``out`` gets
    ``spec_cut_rows`` (the rows) and ``spec_cut_slots`` (the spec slot each ran
    on), only on a step that has one. The C++ loop folds the step, keeps the
    rows whose request is still RUNNING on that slot, and calls
    ``mark(slot, rows)`` once (`ServeLoop::mark_surviving_cuts_`), which hands
    them and their next drafts to ``runner.mark_spec_rollback``. A request that
    finished has no use for the mark, and its slot may already belong to a
    request admitted in the step being launched, which under early collect has
    seeded it before this collect runs."""
    if proposer is None or num_spec_tokens <= 0:
        return None
    import numpy as np

    eos = _eos_list(eos_token_ids)
    stats = SpecStats("MTP")
    on_cut = None if runner is None else runner.mark_spec_rollback
    kept: list = [None, None]

    def keep(batch: dict, slot: int) -> None:
        n = int(batch.get("num_reqs", 0) or 0)
        slots = batch.get("spec_slots")
        kept[slot] = {"num_reqs": n, "ignore_eos": row_ignore_eos_mask(batch, n),
                      "spec_slots": None if slots is None else np.array(slots[:n]),
                      "cut": None}

    def record_cut(kp: dict, rows, drafts) -> None:
        """`finish_verify_rows`'s ``on_cut`` on the async loop: keep the cut rows for
        `mark`. A step copy without spec slots cannot name the rows by slot; it is
        handed to the runner at once, which refuses it loudly as before."""
        if kp["spec_slots"] is None:
            if on_cut is not None:
                on_cut(kp, rows, drafts)
            return
        kp["cut"] = (np.asarray(rows, dtype=np.int64), np.asarray(drafts))

    def finish(out: dict, slot: int) -> dict:
        kp = kept[slot]
        out = finish_verify_rows(kp, out, eos, record_cut)
        cut = kp["cut"]
        if cut is not None:
            out["spec_cut_rows"] = cut[0].astype(np.int32)
            out["spec_cut_slots"] = kp["spec_slots"][cut[0]].astype(np.int32)
        stats.observe(out)
        return out

    def mark(slot: int, rows) -> None:
        """The rows of collected step ``slot`` that the C++ loop kept (a subset of
        its ``spec_cut_rows``): mark them for rollback with their next drafts."""
        kp = kept[slot] if slot in (0, 1) else None
        cut = None if kp is None else kp["cut"]
        rows = np.asarray(rows, dtype=np.int64)
        if cut is None:
            raise RuntimeError(f"spec rollback mark for slot {slot}: no step was kept there, "
                               "or its collect cut no row")
        at = np.searchsorted(cut[0], rows)
        if (at >= cut[0].size).any() or (cut[0][np.minimum(at, cut[0].size - 1)] != rows).any():
            raise RuntimeError(f"spec rollback mark for slot {slot}: rows {rows.tolist()} "
                               f"are not among the cut rows {cut[0].tolist()}")
        if on_cut is not None:
            on_cut(kp, rows, cut[1][at])

    return keep, finish, mark


#: The served switch was refused "until A6" while the resume defect was open
#: (a resumed request gained a wrong token, docs/scheduler/STATUS.md). The
#: scheduler fix is in (`RequestState::resume_target`, commits b7a137bd and
#: e6bccb0a), so that refusal and its test-only override are gone. What is
#: still owed is in `async_spec_choice`'s docstring and the granted line.
#: Why the async loop under MTP has nothing to do with the async loop off.
ASYNC_SPEC_SCHED_OFF_REFUSAL = (
    "TND_ASYNC_SCHED=0 keeps the synchronous serve loop, so there is no async "
    "loop to admit")
#: The log line of a refusal, with the reason in the braces.
ASYNC_SPEC_REFUSED_LINE = (
    "[TND-MTP-LOOP] [tnd] async serve loop under MTP REFUSED: {}; staying synchronous")
#: The start-up error of a ``TND_ASYNC_SPEC`` value that is neither 0 nor 1.
ASYNC_SPEC_BAD_VALUE_ERROR = (
    "TND_ASYNC_SPEC={!r}: the values are '0' (synchronous loop under MTP, an A/B "
    "override) and '1' (the default)")
#: The log line of ``TND_ASYNC_SPEC=0``.
ASYNC_SPEC_OVERRIDE_LINE = (
    "[TND-MTP-LOOP] [tnd] TND_ASYNC_SPEC=0: operator override, MTP runs on the synchronous loop "
    "(the default is the async loop)")
#: The log line of the default, granted. The numbers are plan-2026-11-26 §2.5 (the run of
#: 2026-11-26); its known open item is D1.
ASYNC_SPEC_GRANTED_LINE = (
    "[TND-MTP-LOOP] [tnd] async serve loop runs MTP (default; a V4-architecture checkpoint on 1x RTX PRO 6000: "
    "5,159.6 gen tok/s against 4,551.8 sync, replies equal; "
    "preemption under it: one served pass; V4-Flash UNMEASURED; "
    "TND_ASYNC_SPEC=0 for the sync loop)")


def async_spec_value(env) -> str:
    """``TND_ASYNC_SPEC`` as ``"0"`` or ``"1"``; unset or empty is ``"1"`` (the
    default). Any other value raises ValueError. `main` calls it right after the
    arguments are parsed, before torch or the model load, so a typo costs
    seconds; `async_spec_choice` calls it again."""
    value = env.get("TND_ASYNC_SPEC") or "1"
    if value not in ("0", "1"):
        raise ValueError(ASYNC_SPEC_BAD_VALUE_ERROR.format(value))
    return value


def _async_spec_refusals(env, model, spec_k: int, ep_convoy: bool, trash_block):
    """`async_spec_choice`'s conditions in the order they are reported: each
    ``(refused, reason)``. A host-accepting proposer is not among them: it
    never gets here (`async_spec_choice`)."""
    return (
        (env.get("TND_ASYNC_SCHED", "1") == "0", ASYNC_SPEC_SCHED_OFF_REFUSAL),
        (spec_k != 1, f"K={spec_k}; only K=1 has the device fix-up"),
        (bool(ep_convoy) and not _runs_mtp_convoy_step(model), ASYNC_SPEC_CONVOY_REFUSAL),
        (trash_block is None or int(trash_block) < 0,
         "the model has no trash block id for the async verify rows"),
    )


#: Why the async loop under speculation stays off under the EP convoy for a model that
#: cannot run it there (`_runs_mtp_convoy_step`).
ASYNC_SPEC_CONVOY_REFUSAL = (
    "the EP convoy (TND_EP_WORLD_SIZE is set) runs async speculation only for a model "
    "with the MTP convoy step and pad mode (DeepSeek-V4 MTP with an EP world above 1); "
    "this one has neither, so the loop stays synchronous")


#: The start-up error of an MTP convoy model on a server without pad mode.
MTP_PAD_MODE_MISSING_ERROR = (
    "DeepSeek-V4 MTP under the EP convoy needs the assembler's pad mode (every decode row a "
    "pair), and this server cannot turn it on (no set_pad_decode_rows in this _tnd_server "
    "build, or --mtp-speculative did not reach it); without it the MTP convoy step meets "
    "1-token decode rows its peers do not have. Every rank stops here, before serving.")


def mtp_pad_mode_refusal(ep_convoy: bool, runs_mtp_convoy_step: bool, pad_mode: bool) -> None:
    """Raise SystemExit when a model that runs the MTP convoy step serves under the EP
    convoy without pad mode. Pure. Its inputs are the same on every rank (the MTP block and
    --mtp-speculative agreed at load, one server build per group, one model), so every rank
    stops together."""
    if ep_convoy and runs_mtp_convoy_step and not pad_mode:
        raise SystemExit(MTP_PAD_MODE_MISSING_ERROR)


def _runs_mtp_convoy_step(model) -> bool:
    """Can this model run async speculation under the EP convoy? Only DeepSeek-V4 with MTP
    loaded and pad mode on under expert parallelism with peers (`V4ForCausalLM.
    _mtp_convoy_on`): every rank's step is then one forward with one MTP exchange, its
    verify rows carry the shift carry, and the C++ loop's convoy pieces are built
    . Pad mode is set from the same predicate
    (--mtp-speculative and the MTP block agreed at load, `GenerationModelRunner._agree_ep_start`; then ``set_pad_decode_rows``). An EP world of 1 (the predicate
    is False there) keeps the synchronous loop, as before."""
    fn = getattr(model, "_mtp_convoy_on", None)
    return bool(callable(fn) and fn())


def async_spec_choice(env, *, model, spec_k: int, ep_convoy: bool,
                      trash_block) -> tuple[bool, Optional[str]]:
    """Whether the C++ serve loop runs the async loop under speculation.

    The async loop is the default under MTP whenever none of these refusals
    applies (`_async_spec_refusals`; engineer's decision of 2026-11-26; the loop
    itself is steps A3 to A6 of the async MTP loop). It needs all of:

    - the async serve loop is on (``TND_ASYNC_SCHED`` is not ``0``);
    - K = 1 (``spec_k``);
    - no EP convoy (``ep_convoy``: ``TND_EP_WORLD_SIZE`` set), or one under which the
      model runs the MTP convoy step with pad mode (`_runs_mtp_convoy_step`; since the
      last E3b piece of; run on 2x B300 and exact on a 16-expert test model
      on 2x RTX PRO 6000, 2026-12-04);
    - the model's trash block id is known (``trash_block``).

    Each refusal logs its own line and the server runs the synchronous loop.
    Speculation that accepts on the host (n-gram, a draft model; not
    `_accepts_on_device`) is not MTP: it returns ``(False, None)`` with no line,
    as before 2026-11-26. Its callback has no ``launch``/``collect``, so the C++
    loop stays synchronous without being asked.

    ``TND_ASYNC_SPEC=0`` is an operator override back to the synchronous loop,
    for A/B and behaviour comparison; it logs `ASYNC_SPEC_OVERRIDE_LINE`.
    ``TND_ASYNC_SPEC=1`` means the default, so older scripts keep working; empty
    is unset. Any other value raises ValueError (`async_spec_value`, checked in
    `main` before the model load, as ``TND_V4_MTP_CHUNK_ROWS`` does): a typo must
    not pick a loop silently.

    Measured (plan-2026-11-26 §2.5, served, a V4-architecture checkpoint on 1x RTX PRO 6000,
    engine ``2392c8a8``, 2026-11-26, one run per arm, passes V / VB): MTP async
    5,159.6 / 5,219.4 gen tok/s, MTP sync 4,551.8 / 4,616.6, plain async
    4,996.7 / 5,070.7; 896 of 896 replies equal in every pass. UNMEASURED:
    preemption and resume under async MTP beyond one served pass (896 of 896
    replies equal, 206 preemptions; plan-2026-11-26 D1, whose gate is not met);
    the plan-2026-11-15 T13/T14 tests are not built; no V4-Flash matrix with
    async MTP (plan-2026-11-26 D6). Known open correctness failures, neither
    ruled out for the async loop: with the graph planner off, async MTP replies
    equalled the base in 771 of 12,800 turns against 12,797 for sync (2026-11-22,
    suspect the shift carry, not re-run);
    and plan-2026-11-26 D1 (6 of 896 replies wrong in one pass of MTP sync on a
    4,000-block pool, cause unknown, suspect a step mixing verify and prompt rows
    on reused blocks, which the async loop also runs).

    Returns ``(on, line)``. ``on`` is what the serve path passes to the C++
    ``Server`` as ``async_spec``. ``line`` is the log line to print: the
    refusal, the override, or the grant; None without speculation or for a
    host-accepting proposer.
    """
    from tnd.model_runner import _accepts_on_device
    value = async_spec_value(env)
    if spec_k <= 0 or not _accepts_on_device(model):
        return False, None
    if value == "0":
        return False, ASYNC_SPEC_OVERRIDE_LINE
    for refused, reason in _async_spec_refusals(env, model, spec_k, ep_convoy, trash_block):
        if refused:
            return False, ASYNC_SPEC_REFUSED_LINE.format(reason)
    return True, ASYNC_SPEC_GRANTED_LINE


def _spec_trash_block(runner):
    """The model's trash block id: ``V4ForCausalLM._trash_block`` once its
    window is bound, else the KV cache's first spare block. None when neither
    has one. It sits past the growable range, so pool growth does not move it."""
    tb = getattr(getattr(runner, "model", None), "_trash_block", None)
    if tb is None:
        tb = getattr(getattr(runner, "kv_cache", None), "trash_block", None)
    return tb


class ForwardOutOfMemory(MemoryError):
    """A model forward ran out of GPU memory and what it held is freed.

    `make_forward_cb` raises it in place of ``torch.OutOfMemoryError``. The C++
    forward bridge turns a ``MemoryError`` into ``ForwardOutOfMemory``, and the
    serve loop requeues or fails only that step's rows and keeps serving. It carries a
    message only: no traceback, so no frame of the failed forward keeps its
    tensors alive.

    ``fit_fraction``: the share of the failed step's prompt rows that would
    have fit (`oom_fit_fraction`), 0.0 when unmeasured. The C++ bridge reads it
    and the serve loop caps prompt rows at that depth with it (the prefill depth cap).

    ``lockstep_kept``: under the EP convoy, True when this rank issued every
    exchange the failed step owed its peers (`drain_after_forward_oom`), so the
    serve loop may undo this rank's rows alone and the group keeps serving.
    False otherwise: the group stops, as before. ``drained_exchanges`` and
    ``drain_ms``: the dummy exchanges issued and how long that took, for the
    serve loop's ``[TND-OOM]`` line."""

    def __init__(self, msg: str = "", fit_fraction: float = 0.0, lockstep_kept: bool = False,
                 drained_exchanges: int = 0, drain_ms: float = 0.0):
        super().__init__(msg)
        self.fit_fraction = float(fit_fraction)
        self.lockstep_kept = bool(lockstep_kept)
        self.drained_exchanges = int(drained_exchanges)
        self.drain_ms = float(drain_ms)


_SIZE_UNITS = {"B": 1, "KiB": 1 << 10, "MiB": 1 << 20, "GiB": 1 << 30, "TiB": 1 << 40,
               "KB": 10 ** 3, "MB": 10 ** 6, "GB": 10 ** 9, "TB": 10 ** 12}


def _size_bytes(text: str | None) -> int | None:
    """``"512.00 MiB"`` -> 536870912; None when the text is not a size."""
    if not text:
        return None
    m = re.fullmatch(r"\s*([0-9.]+)\s*([KMGT]?i?B)\s*", text)
    if not m or m.group(2) not in _SIZE_UNITS:
        return None
    try:
        return int(float(m.group(1)) * _SIZE_UNITS[m.group(2)])
    except ValueError:
        return None


def forward_oom_bytes(exc: BaseException) -> tuple[int | None, int | None]:
    """``(asked, free)``: the bytes the failing allocation asked for and the
    bytes free when it failed, read from the allocator's message; None where the
    message does not say."""
    msg = str(exc)
    asked = re.search(r"Tried to allocate ([0-9.]+ [KMGT]?i?B)", msg)
    free = re.search(r"of which ([0-9.]+ [KMGT]?i?B) is free", msg)
    return (_size_bytes(asked.group(1)) if asked else None,
            _size_bytes(free.group(1)) if free else None)


def oom_fit_fraction(asked: int | None, free_at_failure: int | None,
                     free_after: int | None) -> float:
    """The share of a failed step's prompt rows to keep, measured:
    ``0.9 * free_after / (free_after - free_at_failure + asked)`` clamped to
    [0.5, 0.9]. The denominator is what the step held when it failed plus the
    allocation that failed; ``free_after`` is what a step finds once the failed
    one is freed. 0.0 (the serve loop then uses 0.5) when a number is missing
    or the arithmetic has no meaning. 2x B300, 2026-11-17: asked 1.00 GiB, free
    0.72 GiB, after freeing 11.42 GiB -> 0.88."""
    if asked is None or free_at_failure is None or free_after is None:
        return 0.0
    if asked < 0 or free_at_failure < 0 or free_after <= 0:
        return 0.0
    need = free_after - free_at_failure + asked
    if need <= 0:
        return 0.0
    return min(0.9, max(0.5, 0.9 * free_after / need))


def is_forward_oom(exc: BaseException) -> bool:
    """Whether ``exc`` is a CUDA out-of-memory (``torch.OutOfMemoryError``,
    also reachable as ``torch.cuda.OutOfMemoryError``). Matched by name, so
    this module does not import torch to ask."""
    return type(exc).__name__ == "OutOfMemoryError"


def forward_oom_summary(batch: dict, exc: BaseException) -> str:
    """One line for the [TND-OOM] report: the step's shape and what the
    allocator said (bytes asked, bytes free)."""
    msg = str(exc)
    asked = re.search(r"Tried to allocate ([0-9.]+ [KMGT]?i?B)", msg)
    free = re.search(r"of which ([0-9.]+ [KMGT]?i?B) is free", msg)
    alloc = re.search(r"([0-9.]+ [KMGT]?i?B) is allocated by PyTorch", msg)
    return (f"{type(exc).__name__}: rows={int(batch.get('num_reqs', 0) or 0)} "
            f"tokens={int(batch.get('num_tokens', 0) or 0)} "
            f"prefills={int(batch.get('num_prefills', 0) or 0)} "
            f"decodes={int(batch.get('num_decodes', 0) or 0)} "
            f"max_seq_len={int(batch.get('max_seq_len', 0) or 0)} "
            f"asked={asked.group(1) if asked else '?'} free={free.group(1) if free else '?'} "
            f"allocated={alloc.group(1) if alloc else '?'}"
            + (" (injected by TND_TEST_FORWARD_OOM)" if "TND_TEST_FORWARD_OOM" in msg else ""))


def free_after_forward_oom(runner) -> str:
    """Release what a failed forward held: wait for the kernels it queued (a
    block the engine hands to another request must not still be written),
    let the runner drop its per-step state (``recover_after_oom``), collect
    garbage, and return the allocator's cached blocks to the driver. Runs only
    on the failure path. Returns the memory state after it, for the report."""
    return _free_after_forward_oom(runner)[0]


def _recover_runner_after_oom(runner) -> None:
    """Let the runner drop the per-step state the failed forward left behind."""
    fn = getattr(runner, "recover_after_oom", None)
    if fn is not None:
        try:
            fn()
        except Exception as e:  # noqa: BLE001 -- the report says it; serving goes on
            logger.warning("recover_after_oom raised %s: %s", type(e).__name__, e)


def drain_after_forward_oom():
    """Under the EP convoy, after a forward ran out of memory: issue every
    exchange the failed step still owed the peers as a dummy exchange
    (`tnd._ep_ledger.drain`), so they leave their wait and finish the step. Runs
    before the slow part of freeing (synchronize, the live-memory report,
    ``empty_cache``), so the peers wait as little as possible. A dummy that runs
    out of memory before its dispatch is retried once after ``gc.collect`` and
    ``empty_cache``. Off the convoy it does nothing. Failure path only.
    Returns a `tnd._ep_ledger.DrainResult`."""
    from tnd._ep_ledger import drain

    def free_memory():
        import gc
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001 -- the retry runs either way
            pass

    res = drain(free_memory=free_memory, is_oom=is_forward_oom)
    from tnd._ep_ledger import IDLE, LEDGER
    if res.kept:
        logger.error("[TND-OOM] EP convoy: issued the %d exchange(s) the failed step still "
                     "owed the peers in %.1f ms; this rank undoes its own rows and the group "
                     "keeps serving", res.drained, res.ms)
    elif LEDGER.state != IDLE:   # a convoy step
        logger.error("[TND-OOM] EP convoy: no drain (%s); the group stops", res.why)
    return res


def _free_after_forward_oom(runner, recovered: bool = False) -> tuple[str, int | None]:
    """`free_after_forward_oom`, plus the free device bytes after freeing
    (None without CUDA). ``recovered``: the runner's `recover_after_oom` already
    ran (the EP drain comes between it and the rest)."""
    import gc
    if not recovered:
        _recover_runner_after_oom(runner)
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.synchronize()
            _report_live_memory(torch)
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info()
            return (f"after freeing: free {free / 2**30:.2f} GiB, allocated "
                    f"{torch.cuda.memory_allocated() / 2**30:.2f} GiB, reserved "
                    f"{torch.cuda.memory_reserved() / 2**30:.2f} GiB of {total / 2**30:.2f} GiB",
                    int(free))
    except Exception as e:  # noqa: BLE001
        return f"after freeing: memory state unavailable ({type(e).__name__})", None
    return "after freeing: no CUDA", None


def _report_live_memory(torch) -> None:
    """After a forward out-of-memory, with the failed forward's tensors gone:
    what is still allocated, split into CUDA-graph private pools and the
    general pool, with the largest live blocks. That is the memory every step
    lives beside, so it names what grew since startup (the 2026-11-17 B200
    failure held 9.67 GiB more than after load, cause not found from the log).
    With TND_SERVE_LOG_DIR set, the allocator snapshot is saved there too.
    Failure path only."""
    try:
        snap = torch.cuda.memory._snapshot()
    except Exception as e:  # noqa: BLE001
        logger.warning("[TND-OOM] no allocator snapshot: %s", e)
        return
    priv, gen, sizes = 0, 0, []
    for seg in snap.get("segments", []):
        private = tuple(seg.get("segment_pool_id") or (0, 0)) != (0, 0)
        for blk in seg.get("blocks", []):
            if blk.get("state") != "active_allocated":
                continue
            n = int(blk.get("size", 0))
            if private:
                priv += n
            else:
                gen += n
                sizes.append(n)
    sizes.sort(reverse=True)
    top = ", ".join(f"{n / 2**20:.0f}" for n in sizes[:12])
    logger.error("[TND-OOM] live after the failed forward: general pool %.2f GiB in %d blocks "
                 "(largest MiB: %s), graph private pools %.2f GiB", gen / 2**30, len(sizes), top,
                 priv / 2**30)
    out_dir = os.environ.get("TND_SERVE_LOG_DIR")
    if out_dir:
        import pickle
        path = os.path.join(out_dir, f"oom_snapshot_{int(time.time())}.pickle")
        try:
            with open(path, "wb") as f:
                pickle.dump(snap, f)
            logger.error("[TND-OOM] allocator snapshot: %s", path)
        except OSError as e:
            logger.warning("[TND-OOM] snapshot not saved: %s", e)


def install_forward_oom_injector(runner, env=None):
    """TEST ONLY. ``TND_TEST_FORWARD_OOM=N[,M...]``: the Nth (Mth, ...) forward
    that carries prompt rows raises ``torch.OutOfMemoryError`` from inside the
    model, at its ``TND_TEST_FORWARD_OOM_AT_OP``-th torch call (default 200), so
    the node gate can reach the recovery path on the real model without waiting
    for a real out-of-memory (plan "Node gate", arm ``fitcap_lpm_age_inject``).
    A forward that makes fewer torch calls (a graph replay) passes the shot to
    the next prompt forward. The calls are counted by a ``TorchFunctionMode``
    entered for the armed forward only. Returns an object with ``before(batch)``
    / ``after()`` to call around each forward, or None when the variable is
    unset (the default: nothing installed, no per-step work)."""
    env = os.environ if env is None else env
    spec = (env.get("TND_TEST_FORWARD_OOM") or "").strip()
    if not spec:
        return None
    import torch
    from torch.overrides import TorchFunctionMode
    targets = {int(x) for x in spec.split(",") if x.strip()}
    at_op = max(1, int(env.get("TND_TEST_FORWARD_OOM_AT_OP", "200") or 200))
    st = {"n": 0, "pending": 0, "ops": 0, "mode": None, "fired": False}

    class _Shot(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            st["ops"] += 1
            if st["ops"] == at_op and not st["fired"]:
                st["fired"] = True
                raise torch.OutOfMemoryError(
                    "CUDA out of memory. Tried to allocate 0 B (injected by "
                    f"TND_TEST_FORWARD_OOM at torch call {at_op})")
            return func(*args, **(kwargs or {}))

    logger.warning("TND_TEST_FORWARD_OOM=%s: prompt forwards %s raise an injected "
                   "out-of-memory at torch call %d. Test only.", spec, sorted(targets), at_op)

    class _Injector:
        def before(self, batch: dict) -> None:
            if int(batch.get("num_prefills", 0) or 0) <= 0:
                return
            st["n"] += 1
            if st["n"] in targets:
                st["pending"] += 1
            if st["pending"] > 0:
                st["ops"], st["fired"] = 0, False
                st["mode"] = _Shot()
                st["mode"].__enter__()

        def after(self) -> None:
            mode = st["mode"]
            if mode is None:
                return
            st["mode"] = None
            mode.__exit__(None, None, None)
            if st["fired"]:
                st["pending"] -= 1

    return _Injector()


def make_forward_cb(
    runner,
    proposer=None,
    num_spec_tokens: int = 0,
    eos_token_ids=None,
    tp_size: int = 1,
) -> Callable[[dict, dict, Any], dict]:
    """Build the per-step forward bridge the C++ ``ServeLoop`` invokes.

    The returned callable matches the ``forward_cb(batch_dict, sp_dict,
    output_token_ids) -> dict`` contract of ``make_python_forward_bridge``
    (csrc forward_bridge.cpp): it adapts the flat ``sp_dict`` to a
    :class:`SamplingParams` and forwards straight to
    ``GenerationModelRunner.forward`` (model forward + sampler). The runner
    returns the ``{"req_ids", "tokens", "finished"}`` numpy arrays the C++
    bridge casts and copies into the caller-owned output buffers.

    When ``proposer`` is a host-side proposer (n-gram, a draft model) and
    ``num_spec_tokens > 0``, spec-decoding ragged outputs ("accepted_counts",
    "emitted_token_ids", "new_token_offsets") are computed via draft proposal
    and verify_greedy acceptance, threading accepted draft tokens to the
    scheduler's ragged retirement path.

    A model that drafts for itself (``ModelDraftProposer``, DeepSeek-V4 MTP;
    plan-2026-11-09 M1a) decides acceptance on the device. It takes the plain
    callback: the runner's result passes through with per-row ``ignore_eos``
    and the verify rows' EOS rule (`finish_verify_rows`); no per-request
    Python loop. The plain callback carries ``launch``/``collect``, so the C++
    loop is asked for the async loop; it runs it under speculation when
    `async_spec_choice` grants it (the default since 2026-11-26) and refuses it
    with a logged "REFUSED" line otherwise.

    ``output_token_ids`` is ``None`` in M1 (penalty history is threaded in M2);
    it is passed straight through to ``forward``.

    ``tp_size`` > 1: every rank of the tensor-parallel group runs this callback on the same
    step index, and a collection on one rank inside another rank's collective stalls the
    group. No step counts as idle then, so each rank collects only at the forced index
    (`_gc_after_step`), which depends on the step index alone.
    """

    import os as _os
    import time as _time
    import numpy as np

    _probe = _os.environ.get("TND_SERVE_PROBE", "0") == "1"
    # TND_SERVE_PROBE_SLOW_MS=<ms>: also log EVERY forward slower than this, so a
    # latency tail can be tied to the batch that caused it (default: off).
    _probe_slow_ms = float(_os.environ.get("TND_SERVE_PROBE_SLOW_MS", "0") or 0)
    _state = {"n": 0, "sum": 0.0}

    # Bookkeeping for the forward_cb crash handler. `first_exc` is the
    # exception TYPE name of the first firing -- enough to triage from a log
    # without carrying a traceback. The exception propagates, so this is
    # recorded once and read back at shutdown; a non-zero count is the positive
    # statement that this process's numbers are invalid.
    _degraded = {"batches": 0, "rows": 0, "first_exc": None, "logged": 0}

    def _record_forward_crash(batch: dict, exc: BaseException) -> None:
        """Count the crash, log it here, and leave the raise to the caller.

        Both callbacks must record: the shutdown line reads one counter set, and
        a speculative crash that skipped it would print degraded_batches=0 --
        the positive statement of health -- after the engine had already died.
        Logging happens here because the C++ bridge converts the exception and
        the Python traceback is gone by then. No rate limiting: the exception
        propagates, so this fires once per process rather than once per step.
        """
        n = int(batch.get("num_reqs", 0))
        if _degraded["first_exc"] is None:
            _degraded["first_exc"] = type(exc).__name__
        _degraded["batches"] += 1
        _degraded["rows"] += n
        _degraded["logged"] += 1
        logger.exception(
            "forward_cb: model forward raised for a batch of %d request(s)", n,
        )

    # Attached to whichever callback is returned so the server can report the
    # counters without holding a reference to this closure's locals. Structured
    # and bounded, unlike a traceback -- greppable by scripts/bench-node.sh.
    def degraded_stats():
        # The EP exchange ledger's distrust (`tnd._ep_ledger`): set once a step's
        # exchange count was wrong; from then on no out-of-memory is drained.
        from tnd._ep_ledger import LEDGER
        return dict(_degraded, ep_ledger_distrust=LEDGER.distrust or None)

    _oom_inj = install_forward_oom_injector(runner)
    # The step's SamplingParams, built once per distinct sp_dict.
    _sp_cache = SamplingParamsCache()
    forward_sp = _sp_cache.get

    from tnd._ep_ledger import IDLE as _EP_IDLE, LEDGER as _ep_ledger

    # H2: with automatic collection off after the warm-up freeze
    # (`served_gc.freeze_after_warm`), the step loop collects between steps.
    # The step count advances once per step on every rank. A step is idle when
    # it finished every row it ran, which the replicated batch decides; an EP
    # convoy step is never idle, because each rank schedules its own batch, so
    # the convoy collects only at the forced index, the same on every rank. A tensor-parallel
    # group is the same: `tp_size` > 1 never idles, because each rank (the followers too,
    # `_serve_tnd`) judges idleness from its own copy of the batch.
    from tnd import served_gc as _served_gc
    _gc_idle = _served_gc.IdleCollector()
    _gc_step = [0]

    def _gc_after_step(out, ep_step: bool) -> None:
        _gc_step[0] += 1
        fin = out.get("finished") if isinstance(out, dict) else None
        idle = (not ep_step and int(tp_size) <= 1 and fin is not None and len(fin) > 0
                and bool(np.all(np.asarray(fin))))
        _gc_idle.after_step(_gc_step[0], idle)

    def _raise_oom(batch: dict, summary: str, asked_free=(None, None)):
        """After the except block that caught a CUDA out-of-memory has ended
        (so its traceback, and the failed forward's frames, are gone): drop the
        runner's per-step state, finish the step's exchanges for the EP peers
        (`drain_after_forward_oom`, a no-op off the convoy), free memory and
        raise the message-only ForwardOutOfMemory, carrying the measured fit
        fraction (`oom_fit_fraction`) and whether the lockstep was kept."""
        _recover_runner_after_oom(runner)
        d = drain_after_forward_oom()
        after, free_after = _free_after_forward_oom(runner, recovered=True)
        fit = oom_fit_fraction(asked_free[0], asked_free[1], free_after)
        fit_txt = f"fit fraction {fit:.2f}" if fit else "fit fraction unmeasured"
        ep_txt = ""
        if _ep_ledger.state != _EP_IDLE:   # a convoy step
            ep_txt = (f"; EP lockstep kept: drained {d.drained} exchange(s) in {d.ms:.1f} ms"
                      if d.kept else f"; EP drain refused: {d.why}")
        logger.error("forward_cb: the forward ran out of GPU memory; the serve loop "
                     "retries or fails this step's rows and keeps serving. %s; %s; %s%s",
                     summary, after, fit_txt, ep_txt)
        raise ForwardOutOfMemory(f"{summary}; {after}; {fit_txt}{ep_txt}", fit_fraction=fit,
                                 lockstep_kept=d.kept, drained_exchanges=d.drained,
                                 drain_ms=d.ms)

    # TND_PROBE_LOGPROBS_FILE=<path>: a diagnostic. Every step asks the runner for top-k
    # logprobs (TND_PROBE_LOGPROBS_K, default 5) and appends one JSON line per sampled row to
    # <path>. It forces the synchronous loop and the eager sampler path, so the numbers match
    # a run with it off only to the eager path's numerics. Off by default.
    _lp_file = _os.environ.get(LOGPROBS_PROBE_FILE_ENV, "").strip()
    _lp_k = max(1, int(_os.environ.get(LOGPROBS_PROBE_K_ENV, "5") or 5))
    _lp_sp_cache = SamplingParamsCache()

    def _forward_logprobs(batch: dict, sp_dict: dict, output_token_ids):
        sp = _lp_sp_cache.get({**sp_dict, "logprobs": _lp_k})
        out = runner.forward(batch, sp, output_token_ids)
        rows = probe_logprob_rows(out)
        if rows:
            _state["n"] += 1
            with open(_lp_file, "a", encoding="utf-8") as fh:
                for row in rows:
                    fh.write(json.dumps({"step": _state["n"], **row}) + "\n")
        return out

    def _forward(batch: dict, sp_dict: dict, output_token_ids):
        """`runner.forward`; under TND_SERVE_PROBE=1 also timed and logged."""
        if _lp_file:
            return _forward_logprobs(batch, sp_dict, output_token_ids)
        if not _probe:
            return runner.forward(batch, forward_sp(sp_dict), output_token_ids)
        t0 = _time.perf_counter()
        out = runner.forward(batch, forward_sp(sp_dict), output_token_ids)
        dt = (_time.perf_counter() - t0) * 1000.0
        _state["n"] += 1
        _state["sum"] += dt
        if _state["n"] <= 30 or _state["n"] % 50 == 0 or (_probe_slow_ms and dt > _probe_slow_ms):
            logger.info(
                "FWD_PROBE step=%d num_reqs=%d num_decodes=%d num_prefills=%d "
                "max_seq_len=%d fwd_ms=%.2f avg_ms=%.2f",
                _state["n"], batch.get("num_reqs"), batch.get("num_decodes"),
                batch.get("num_prefills"), batch.get("max_seq_len"), dt,
                _state["sum"] / _state["n"],
            )
        return out

    from tnd.speculative import (
        proposer_needs_context, verify_greedy, verify_rows_from_spec_k,
    )

    _drafts_in_batch = bool(getattr(proposer, "drafts_in_batch", False))

    if proposer is None or num_spec_tokens <= 0 or (
        not proposer_needs_context(proposer) and not _drafts_in_batch
    ):
        # A self-drafting model (V4 MTP) takes this callback too (M1a).
        finish = _step_finisher(proposer, num_spec_tokens, eos_token_ids, runner)

        def forward_cb(batch: dict, sp_dict: dict, output_token_ids):
            oom = None
            _ep_ledger.step_begin(batch.get("ep_lockstep") is not None)
            try:
                if _oom_inj is not None:
                    _oom_inj.before(batch)
                out = finish(batch, _forward(batch, sp_dict, output_token_ids))
                _gc_after_step(out, batch.get("ep_lockstep") is not None)
                return out
            except Exception as exc:
                if is_forward_oom(exc):
                    oom = (forward_oom_summary(batch, exc), forward_oom_bytes(exc))
                else:
                    # Record, then let it propagate. The C++ forward bridge
                    # converts it under the GIL and the serve loop drains every
                    # in-flight request to failed{engine_unavailable}, closes
                    # acceptance and exits non-zero. Returning a synthetic
                    # finished batch instead would retire these rows through the
                    # ordinary end-of-generation path, so a configuration
                    # failure would answer HTTP 200 and be recorded as
                    # success{finished_reason="stop"}.
                    _record_forward_crash(batch, exc)
                    raise
            finally:
                if _oom_inj is not None:
                    _oom_inj.after()
            _raise_oom(batch, *oom)

        forward_cb.degraded_stats = degraded_stats
        forward_cb.gc_idle = _gc_idle
        # Under TP, rank 0's publishing wrapper counts a failed publish here
        # too, so the shutdown line cannot read degraded_batches=0 after it.
        forward_cb.record_crash = _record_forward_crash

        # Async serve loop: the C++ loop launches step k+1 before it collects
        # step k (csrc/server/serve_loop.cpp step_once_async). It looks for
        # these two attributes; a wrapper that drops them (TP publishing)
        # keeps the synchronous loop. On by default wherever the runner can
        # launch and collect separately (DeepSeek-V4-Flash, 1x B300: multi-turn
        # +1.4 to +4.3 % out tok/s, contract equal, ITL p50 -0.8 to -1.0 ms;
        # under the EP convoy it is the same loop with the step-edge
        # rendezvous). TND_ASYNC_SCHED=0 keeps the synchronous loop.
        _async_on = _os.environ.get("TND_ASYNC_SCHED", "1") != "0" and not _lp_file
        if _async_on and hasattr(runner, "forward_launch"):
            # Per slot: (req_ids, mask) of the launched step's ignore_eos rows,
            # or None (`row_ignore_eos_rows`).
            _no_eos: list = [None, None]
            # Per slot: whether the launched step was an EP convoy step (H2).
            _ep_slot: list = [False, False]
            # MTP on the async loop (async_spec_choice, phase A5): the verify rows'
            # EOS rule at collect; None on plain async.
            _spec = _async_step_finisher(proposer, num_spec_tokens, eos_token_ids, runner)

            def launch(batch: dict, sp_dict: dict, slot: int) -> None:
                oom = None
                _ep_ledger.step_begin(batch.get("ep_lockstep") is not None)
                try:
                    # The batch dict is reused next step: keep what collect needs.
                    _no_eos[slot] = row_ignore_eos_rows(batch)
                    _ep_slot[slot] = batch.get("ep_lockstep") is not None
                    if _spec is not None:
                        _spec[0](batch, slot)
                    if _oom_inj is not None:
                        _oom_inj.before(batch)
                    runner.forward_launch(
                        batch, forward_sp(sp_dict), None, slot)
                    return
                except Exception as exc:
                    if not is_forward_oom(exc):
                        _record_forward_crash(batch, exc)
                        raise
                    oom = (forward_oom_summary(batch, exc), forward_oom_bytes(exc))
                finally:
                    if _oom_inj is not None:
                        _oom_inj.after()
                _raise_oom(batch, *oom)

            def collect(slot: int) -> dict:
                out = clear_ignore_eos_finished(
                    runner.forward_collect(slot), _no_eos[slot])
                if _spec is not None:
                    out = _spec[1](out, slot)
                _gc_after_step(out, _ep_slot[slot])
                return out

            def set_early_collect(fn) -> bool:
                """`ServeLoop::collect_early` handed over once at start-up. True: the
                runner calls it in every launch (tnd/step_hooks.py), and the loop
                launches a prompt step without collecting the step in flight first
                (TND_EARLY_COLLECT=1).

                Also with MTP on the async loop (``_spec``). The early collect then
                runs the verify rows' EOS rule inside the next launch, after that
                launch may have seeded a slot a finished request gave back. That is
                safe because the collect marks no rollback itself: the C++ loop
                marks, after the fold, only the cut rows whose request still runs on
                its slot (``mark_cut``, `ServeLoop::mark_surviving_cuts_`), and such a
                request has no row in the launch (the EOS floor holds it back). The
                EP convoy never collects early (serve_loop.cpp; layout_config.py)."""
                from tnd.step_hooks import early_collect_on
                if not (early_collect_on() and hasattr(runner, "set_early_collect")):
                    return False
                runner.set_early_collect(fn)
                return True

            forward_cb.launch = launch
            forward_cb.collect = collect
            forward_cb.set_early_collect = set_early_collect
            if _spec is not None:
                # MTP on the async loop: the EOS cut's rollback mark, called by the
                # C++ loop after the fold for the rows that survive it.
                forward_cb.mark_cut = _spec[2]

        return forward_cb

    K = int(num_spec_tokens)
    # Verify rows come from the batch's `spec_k` (verify_rows_from_spec_k). The
    # model runner takes its verify mask from the same `spec_k`, so this
    # callback writes no `is_spec_verify` mask.
    #
    # `_ctx`: each request's tokens, for a proposer that drafts from them
    # (n-gram, a draft model). A model that drafts for itself (V4 MTP) needs
    # none, so no history is kept and no drafts are written into the batch.
    # `_out_len`: tokens emitted per request, for the max_new_tokens cut.
    _needs_ctx = proposer_needs_context(proposer)
    _ctx: dict[int, list[int]] = {}
    _out_len: dict[int, int] = {}
    _spec_stats = {"steps": 0, "verify_rows": 0, "emitted": 0, "accepted": 0}

    eos_list = _eos_list(eos_token_ids)

    def _record_prompt_rows(batch, num_reqs, qsl, req_ids, verify_set):
        """Append each non-verify row's tokens (prefill, re-prefill) to its
        request's history, cut back to the tokens computed before this step."""
        seq_lens = np.asarray(batch["seq_lens"][:num_reqs])
        token_ids = np.asarray(batch["token_ids"][: int(batch["num_tokens"])])
        for i in range(num_reqs):
            if i in verify_set:
                continue
            rid = int(req_ids[i])
            lo, hi = int(qsl[i]), int(qsl[i + 1])
            computed_before = int(seq_lens[i]) - (hi - lo)
            _ctx[rid] = _ctx.get(rid, [])[:computed_before] + [int(t) for t in token_ids[lo:hi]]

    def _propose_into_batch(batch, qsl, req_ids, verify_rows):
        """Draft K tokens per verify row from its history and write them into
        the row's draft slots, in a copy of the batch's token array."""
        ctxs = [_ctx.get(int(req_ids[i]), []) for i in verify_rows]
        verify_rids = np.asarray([int(req_ids[i]) for i in verify_rows], dtype=np.int64)
        drafts = proposer.propose(ctxs, verify_rids)
        token_ids_mut = np.array(batch["token_ids"][: int(batch["num_tokens"])], dtype=np.int64)
        for v, i in enumerate(verify_rows):
            token_ids_mut[int(qsl[i]) + 1 : int(qsl[i + 1])] = np.asarray(drafts[v], dtype=np.int64)
        batch["token_ids"] = token_ids_mut
        return drafts

    def _step_drafts(out, drafts, n_verify):
        """The drafts the accept loop checks. A self-drafting model (V4 MTP)
        reports the ones it verified. Otherwise the proposer's, or zeros: the
        placeholders a self-drafting proposer's `propose` returns."""
        model_drafts = out.get("spec_drafts")
        if model_drafts is not None and n_verify:
            return np.asarray(model_drafts, dtype=np.int32).reshape(n_verify, K)
        if drafts is None:
            return np.zeros((n_verify, K), dtype=np.int32)
        return drafts

    def _remember(rid: int, ids: list[int]) -> None:
        """Count a request's emitted tokens; keep them as history if needed."""
        _out_len[rid] = _out_len.get(rid, 0) + len(ids)
        if _needs_ctx:
            _ctx.setdefault(rid, []).extend(ids)

    def _forget(rids) -> None:
        for rid in rids:
            _ctx.pop(rid, None)
            _out_len.pop(rid, None)

    def _forward_cb_spec_impl(batch: dict, sp_dict: dict, output_token_ids):
        num_reqs = int(batch["num_reqs"])
        if num_reqs == 0:
            out = runner.forward(
                batch, forward_sp(sp_dict), output_token_ids
            )
            out["accepted_counts"] = np.array([], dtype=np.int32)
            out["emitted_token_ids"] = []
            out["new_token_offsets"] = np.array([0], dtype=np.int32)
            return out

        qsl = np.asarray(batch["query_start_loc"][: num_reqs + 1])
        req_ids = np.asarray(batch["req_ids"][:num_reqs])

        present_rids = {int(req_ids[i]) for i in range(num_reqs)}

        verify_rows = verify_rows_from_spec_k(batch, num_reqs, K)

        drafts = None
        if _needs_ctx:
            _record_prompt_rows(batch, num_reqs, qsl, req_ids, set(verify_rows))
            if verify_rows:
                drafts = _propose_into_batch(batch, qsl, req_ids, verify_rows)
        elif _drafts_in_batch and verify_rows:
            # C++ BatchAssembler::write_draft_slots already placed each verify
            # row's variable-length drafts directly in batch["token_ids"];
            # slice views directly without copying batch["token_ids"] or
            # duplicating prompt/output history into Python _ctx.
            token_ids_view = np.asarray(batch["token_ids"][: int(batch["num_tokens"])])
            drafts = [
                token_ids_view[int(qsl[i]) + 1 : int(qsl[i + 1])]
                for i in verify_rows
            ]

        out = _forward(batch, sp_dict, output_token_ids)

        tokens_arr = np.asarray(out["tokens"])
        finished_arr = np.asarray(out["finished"], dtype=bool).copy()
        # Per-row ignore_eos: the runner's finished is the EOS check alone, so
        # it is cleared for those rows; their verify below checks no EOS. The
        # max_new_tokens cap below still finishes them.
        no_eos_rids = row_ignore_eos_ids(batch)
        for i in range(num_reqs):
            if int(req_ids[i]) in no_eos_rids:
                finished_arr[i] = False
        ppa = out.get("per_position_argmax")
        drafts = _step_drafts(out, drafts, len(verify_rows))

        accepted_counts = np.zeros(num_reqs, dtype=np.int32)
        emitted_token_ids: list[list[int]] = []
        max_new = sp_dict.get("max_new_tokens")

        verify_map = {i: v for v, i in enumerate(verify_rows)}

        for i in range(num_reqs):
            rid = int(req_ids[i])
            if i in verify_map:
                v = verify_map[i]
                d_tokens = np.asarray(drafts[v], dtype=np.int32)
                k_i = int(d_tokens.shape[0])
                if ppa is not None and i < len(ppa) and ppa[i] is not None:
                    t_argmax = np.asarray(ppa[i], dtype=np.int32)
                else:
                    t_argmax = np.full(k_i + 1, int(tokens_arr[i]), dtype=np.int32)

                _acc, emitted_ids, vfin = verify_greedy(
                    [t_argmax], d_tokens.reshape(1, -1),
                    eos_ids=[] if rid in no_eos_rids else eos_list,
                )
                out_ids = [int(x) for x in emitted_ids[0]]
                fin_here = bool(vfin[0])

                already = _out_len.get(rid, 0)
                if max_new and max_new > 0:
                    room = max_new - already
                    if room <= 0:
                        out_ids = []
                    elif len(out_ids) > room:
                        out_ids = out_ids[:room]
                    if already + len(out_ids) >= max_new:
                        fin_here = True

                if not out_ids:
                    out_ids = [int(t_argmax[0])]
                    fin_here = True

                finished_arr[i] = fin_here
                emitted_token_ids.append(out_ids)
                accepted_counts[i] = len(out_ids)
                _remember(rid, out_ids)

                _spec_stats["verify_rows"] += 1
                _spec_stats["emitted"] += len(out_ids)
                _spec_stats["accepted"] += max(0, len(out_ids) - 1)
            else:
                tok_val = int(tokens_arr[i])
                emitted_token_ids.append([tok_val])
                accepted_counts[i] = 1
                _remember(rid, [tok_val])

        new_token_offsets = np.zeros(num_reqs + 1, dtype=np.int32)
        np.cumsum(accepted_counts, out=new_token_offsets[1:])

        _forget([int(req_ids[i]) for i in range(num_reqs) if finished_arr[i]])
        # A request missing from this step is dropped (plan §7, problem 3).
        _forget([rid for rid in _out_len if rid not in present_rids])

        _spec_stats["steps"] += 1
        if _spec_stats["steps"] % 50 == 0 and _spec_stats["verify_rows"] > 0:
            mean_accepted = _spec_stats["emitted"] / float(_spec_stats["verify_rows"])
            logger.info(
                "N-gram speculative stats (step %d): verify_rows=%d, "
                "mean_accepted_len=%.2f, total_accepted_drafts=%d",
                _spec_stats["steps"],
                _spec_stats["verify_rows"],
                mean_accepted,
                _spec_stats["accepted"],
            )

        out["accepted_counts"] = accepted_counts
        out["emitted_token_ids"] = emitted_token_ids
        out["new_token_offsets"] = new_token_offsets
        out["finished"] = finished_arr
        out["tokens"] = np.asarray([e[0] for e in emitted_token_ids], dtype=np.int32)

        return out

    # The speculative callback propagates a forward exception, a CUDA
    # out-of-memory included, with the crash accounting the ordinary callback
    # does, so the shutdown line cannot report a clean run after a speculative
    # crash. The server stops, on and off EP. It does not take the ordinary
    # callback's recovery: a retried prompt step comes back cut into chunks by
    # the prompt-row cap, and a chunked prompt under speculative decoding is
    # scheduled K positions past its end (SchedulerCore::schedule Phase 1 adds
    # num_spec_tokens to a running prefill row), so its text changes. A CPU
    # test showed it, with no out-of-memory at all, on 2026-11-18.
    def forward_cb_spec(batch: dict, sp_dict: dict, output_token_ids):
        try:
            return _forward_cb_spec_impl(batch, sp_dict, output_token_ids)
        except Exception as exc:
            _record_forward_crash(batch, exc)
            raise

    forward_cb_spec.degraded_stats = degraded_stats
    forward_cb_spec.record_crash = _record_forward_crash

    return forward_cb_spec


# ---------------------------------------------------------------------------
# Launcher


class _NoteGiven(argparse.Action):
    """Store the value and record that the operator passed the flag, as ``<dest>_given``.

    ``--max-num-batched-tokens`` has an int default (8,192), so ``args`` alone cannot tell
    the default from an operator's ``--max-num-batched-tokens 8192``."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        setattr(namespace, self.dest + "_given", True)


def _step_cap_is_explicit(args, env=None) -> bool:
    """The operator passed ``--max-num-batched-tokens``. A value tnd-serve's plan added
    (named in ``TND_AUTOCONFIG_ARGS``) is auto-config's, as in `kv_cap_check_inputs`."""
    env = os.environ if env is None else env
    planned = {s.strip().lstrip("-") for s in str(env.get("TND_AUTOCONFIG_ARGS", "")).split(",")}
    return (bool(getattr(args, "max_num_batched_tokens_given", False))
            and "max-num-batched-tokens" not in planned)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tnd-serve",
        description="Launch the TND C++ OpenAI-compatible generation server.",
    )
    p.add_argument(
        "--model", required=True,
        help="HF model id or local path. Used both for the C++ tokenizer/chat "
             "template (Server(model_dir=...)) and the PyTorch model weights.",
    )
    p.add_argument(
        "--engine", default="tnd", choices=list(_ENGINE_CHOICES),
        help="Serving backend. 'tnd' (default) = native TND paged engine over "
             "the C++ HTTP server; 'trt' = TensorRT inference-engine baseline; "
             "'trt_accel' = TensorRT with TND acceleration injected. "
             "'trt'/'trt_accel' require the TensorRT-LLM runtime and are not "
             "yet wired (see the TRT-hook plan).",
    )
    p.add_argument(
        "--trt-engine-dir", default=None,
        help="Pre-built TensorRT-LLM engine directory to serve (--engine "
             "trt/trt_accel). When omitted, TRT-LLM loads --model directly "
             "(HF checkpoint / JIT). Ignored for --engine tnd.",
    )
    p.add_argument("--host", default="127.0.0.1", help="Bind host.")
    p.add_argument("--port", type=int, default=8000, help="Bind port.")
    p.add_argument(
        "--reasoning-parser", dest="reasoning_parser", default="auto",
        choices=list(REASONING_PARSER_CHOICES),
        help="How /v1/chat/completions splits a reply's <think>...</think> block into "
             "reasoning_content and content. 'auto' (default): split when the chat "
             "template holds </think> (Qwen3, QwQ, DeepSeek-R1). 'think' (vLLM's 'qwen3' "
             "and 'deepseek_r1' are the same split): always. 'none': never. DeepSeek-V4 "
             "and gpt-oss keep their own splits.",
    )
    p.add_argument(
        "--sleep-remote", dest="sleep_remote", action="store_true", default=False,
        help="Let peers that are not loopback use POST /sleep, POST /wake_up and "
             "GET /is_sleeping. Default off: those routes answer 127.0.0.0/8, ::1 and "
             "::ffff:127.0.0.0/104 only, and any other peer gets 403. A peer-address "
             "check like --host, not authentication.",
    )
    p.add_argument(
        "--num-gpu-blocks", type=int, default=0,
        help="KV cache blocks on GPU. 0 (default) = AUTO: size the pool to "
             "--gpu-memory-utilization of total GPU memory after the model "
             "weights load (vLLM/SGLang style). A positive int forces a static "
             "pool.",
    )
    p.add_argument(
        "--gpu-memory-utilization", type=float, default=None,
        help="Fraction of total GPU memory the weights + KV pool + workspace + "
             "graph pool may occupy when auto-sizing --num-gpu-blocks. Default "
             "0.85. Ignored when --num-gpu-blocks is a positive int.",
    )
    p.add_argument(
        "--block-size", type=int, default=None,
        help="Tokens per KV block. Default: 16, or 128 when the loaded model is "
             "DeepSeek-V4 — its per-layer compressors pool entries per block and "
             "require block_size %% 128 == 0 (the generic 16 breaks V4 at arena "
             "build). An explicit value always wins, even if misaligned."
    )
    # Automatic prefix caching (shared-prefix KV block reuse). ON by default —
    # it is what lets identical-prefix requests share physical KV pages, which
    # (a) prefills the shared prefix ONCE instead of per-request and (b) is the
    # PRECONDITION for cascade decode to engage (the C++ BatchAssembler only
    # sets should_cascade when leading blocks have ref_cnt >= num_decodes, i.e.
    # the prefix is deduped across the cohort). Matches the EngineCore/LLM
    # default; historically the HTTP server left it OFF, making cascade
    # unreachable via `tnd.serve`. --no-prefix-caching restores the old behavior.
    pc = p.add_mutually_exclusive_group()
    # Tri-state (same shape as --overlap): None == "not asked either way", which
    # still resolves to ON. Asking for it explicitly is a stronger statement than
    # taking the default, and only the explicit form refuses to start when the
    # backend cannot honour it.
    pc.add_argument(
        "--prefix-caching", dest="prefix_caching", action="store_true", default=None,
        help="Enable automatic prefix caching / shared-prefix KV reuse (default). "
             "Required for cascade decode to engage on shared-prefix cohorts. "
             "Passing it explicitly makes it a requirement: startup fails if the "
             "backend cannot serve a prefix-cached prefill.",
    )
    pc.add_argument(
        "--no-prefix-caching", dest="prefix_caching", action="store_false", default=None,
        help="Disable prefix caching (each request gets its own KV blocks; "
             "cascade cannot engage).",
    )
    lpm = p.add_mutually_exclusive_group()
    lpm.add_argument(
        "--lpm-scheduling", dest="lpm_scheduling", action="store_true",
        default=None,
        help="Admit waiting requests longest-prefix-match first: a request "
             "whose prefix is already resident in the KV cache is scheduled "
             "ahead of one that would have to prefill from scratch. Worth more "
             "the higher the cache-hit rate, because the ordering is then what "
             "decides TTFT. Default: on when prefix caching is on and one "
             "engine owns its KV (one GPU or a replica); off under TP/EP.",
    )
    lpm.add_argument(
        "--no-lpm-scheduling", dest="lpm_scheduling", action="store_false",
        default=None,
        help="Admit strictly first-come-first-served.",
    )
    # KV prefix-cache eviction. The C++ ServeLoop reads the
    # env vars these publish (TND_KV_EVICTION, TND_KV_EVICTION_HALF_LIFE,
    # TND_KV_EVICTION_DEPTH). LRU stays the default until the PR bench's full
    # matrix has run.
    p.add_argument(
        "--kv-eviction", choices=("lru", "lrfu"), default=None,
        help="Which free cached KV block to reuse first. lru (default): the "
             "one freed longest ago. lrfu: the one with the lowest "
             "log2(crf) + log2(1 + 1/depth), where crf adds 2^(t/H) per "
             "prefix-cache hit and depth is the block's place in its prefix. "
             "lrfu keeps a prefix of every conversation when they do not all fit.",
    )
    # Admission. The C++ ServeLoop reads the env vars these publish
    # (TND_KV_FIT_CAP, TND_KV_FIT_CAP_LINGER, TND_LPM_AGE_STEPS, TND_LPM_HOLD).
    # Default (resolve_kv_admission_auto): fit cap + linger 1 when prefix caching
    # is on and one engine owns its KV; age and hold stay off.
    fit = p.add_mutually_exclusive_group()
    fit.add_argument(
        "--kv-fit-cap", dest="kv_fit_cap", action="store_true", default=None,
        help="Admit a request only while the KV blocks every running request "
             "needs at its last token (prompt + max_tokens) still fit the pool. "
             "Stops the admitted set from outgrowing the pool and preempting.",
    )
    fit.add_argument(
        "--no-kv-fit-cap", dest="kv_fit_cap", action="store_false", default=None,
        help="Admit while free blocks last (the default under TP/EP or "
             "without prefix caching).",
    )
    p.add_argument(
        "--kv-fit-cap-linger-steps", type=int, default=None,
        help="With --kv-fit-cap: a finished request's cached blocks stay "
             "counted in the cap for this many scheduler steps, so the next "
             "turn of the conversation finds its prefix. 0 = off. Default: 1 "
             "with the auto fit cap.",
    )
    p.add_argument(
        "--lpm-age-steps", type=int, default=None,
        help="With --lpm-scheduling: a request that has waited this many "
             "scheduler steps goes ahead of every cache hit. 0 = off (default).",
    )
    lh = p.add_mutually_exclusive_group()
    lh.add_argument(
        "--lpm-hold", dest="lpm_hold", action="store_true", default=None,
        help="With --lpm-scheduling: a waiting request holds the cached blocks "
             "it will reuse, so running requests do not evict them. A hold "
             "gives way when a running request or a request ranked ahead finds "
             "no free block.",
    )
    lh.add_argument(
        "--no-lpm-hold", dest="lpm_hold", action="store_false", default=None,
        help="No hold (default).",
    )
    p.add_argument(
        "--kv-host-tier-gib", default=None,
        help="Pinned host RAM for evicted prefix-cache blocks (tnd.kv_host_tier). A later prefix hit copies the block "
             "back instead of prefilling it. 'auto': free RAM (cut to the container's "
             "memory limit) minus max(16 GiB, 20%% of RAM), at most 8 GPU pools; a number: "
             "that many GiB; 0: off; unset: auto and gated (--kv-host-tier-arm gate) for a cache family in "
             "serve.HOST_TIER_DEFAULT_FAMILIES (DeepSeek-V4; UNMEASURED on B300); a dense cache "
             "whose model keeps state checkpoints (Qwen3.5/3.6) when serve.dense_host_tier_rule "
             "finds restore beats recompute (the host link and the per-row forward cost are "
             "measured at start; UNMEASURED end to end); a dense cache whose model keeps a "
             "sliding-window KV ring (gpt-oss) by the same rule (UNMEASURED end to end); any other dense cache only once "
             "serve.DENSE_HOST_TIER_DEFAULT is True, which waits for its A/B; off for every other family. Host memory is reserved at start and "
             "pinned on first use; GPU staging is about 1%% of the KV pool. A/B staging rows: "
             "TND_KV_HOST_TIER_STAGE_BLOCKS / TND_KV_HOST_TIER_STAGE_PLANES.",
    )
    p.add_argument(
        "--kv-host-tier-arm", choices=("start", "demand", "gate"), default=None,
        help="Which evicted blocks the host tier spills. 'gate' (default for "
             "--kv-host-tier-gib auto and for the no-flag rule): from the first eviction, "
             "an evicted block is spilled while P(its conversation returns) x (recompute - "
             "restore) > spill cost, every term measured at run time. 'start': every eviction (default with "
             "--kv-host-tier-gib <GiB>). 'demand': from the first KvDemand check that finds "
             "the returning conversations' tokens above the KV pool, nothing before (the "
             "default until 2026-11-23; A/B only).",
    )
    p.add_argument(
        "--kv-eviction-half-life", type=float, default=None,
        help="LRFU half-life H in scheduler steps (default 4096). Longer: "
             "closer to LFU, trims conversations more evenly; shorter: closer "
             "to LRU, forgets stopped conversations sooner.",
    )
    kvd = p.add_mutually_exclusive_group()
    kvd.add_argument(
        "--kv-eviction-depth", dest="kv_eviction_depth", action="store_true", default=None,
        help="Add log2(1 + 1/depth) to the LRFU key (default).",
    )
    kvd.add_argument(
        "--no-kv-eviction-depth", dest="kv_eviction_depth", action="store_false", default=None,
        help="LRFU key without the depth term (A/B only).",
    )
    p.add_argument(
        "--max-num-seqs", default=None,
        help="Max concurrent sequences (engine batch cap). Accepts an int, or "
             "'auto' to derive the cap from the auto-sized KV pool (requires "
             "--expected-seq-len). Unset means auto-config may choose it; "
             f"without auto-config the default is {_DEFAULT_MAX_NUM_SEQS}.",
    )
    p.add_argument(
        "--generation-config", choices=("auto", "off"), default="auto",
        help="DEFAULT auto. Serve the sampling values the checkpoint ships in "
             "its generation_config.json (temperature, top_p, top_k, min_p, "
             "repetition_penalty) whenever a request does not name the field. "
             "A value the request sends always wins, including when it equals "
             "the protocol default. Values equal to Hugging Face's own neutral "
             "defaults are ignored -- the file cannot say whether the author "
             "chose them. 'off' serves the OpenAI protocol constants. Named "
             "after vLLM's flag. What was applied is logged at startup.",
    )
    from tnd.sampling_profiles import PROFILE_NAMES

    p.add_argument(
        "--sampling-profile", choices=("",) + PROFILE_NAMES, default="",
        help="DEFAULT none. Serve the sampling values a registry entry approved "
             "for this exact checkpoint and this workload. Requires "
             "--model-revision, because an approval is measured against one "
             "commit. These beat the checkpoint's generation_config.json; a "
             "value the request sends still wins over both. A combination the "
             "registry does not carry is a startup error, never a "
             "substitution. Empty means no profile, and the registry file is "
             "not even opened.",
    )
    p.add_argument(
        "--plugin-config", default="",
        help="DEFAULT none. The plugin config file (JSON). tnd-serve reads it, prints which "
             "provider runs each of the 16 plugin kinds, and hands it to every rank and "
             "the router as TND_PLUGIN_CONFIG. Empty means no plugins: the engine runs "
             "its builtins and reads no file.",
    )
    p.add_argument(
        "--model-revision", default="",
        help="DEFAULT none (the repository's default branch). The exact commit "
             "every Hugging Face read uses -- config, tokenizer and weights "
             "alike -- so the served checkpoint is the one that was approved. "
             "Ignored for a local model directory, whose pin is already baked "
             "in. Required when --sampling-profile is given.",
    )
    p.add_argument(
        "--auto-config", dest="auto_config", action="store_true", default=True,
        help="DEFAULT ON. Derive max_num_seqs and the chunked-prefill budget "
             "from the target GPU (VRAM, HBM bandwidth, SM count, compute "
             "capability) plus the model's own KV and weight footprint. These "
             "are LOSSLESS knobs -- they rearrange work, they do not change what "
             "the model outputs. Weight quantization is NOT chosen here; see "
             "--auto-quantization. One lossy choice is: fp8 KV for Qwen3-MoE on "
             "one Hopper GPU when the KV pool binds (see --kv-cache-dtype). "
             "Explicit flags always win; every decision is "
             "logged with the measurement behind it.",
    )
    p.add_argument(
        "--no-auto-config", dest="auto_config", action="store_false",
        help="Disable auto-config and use raw defaults/flags as given.",
    )
    p.add_argument(
        "--expected-seq-len", type=int, default=0,
        help="Expected tokens per sequence (prompt + output). Auto-config and "
             "--max-num-seqs auto divide the KV pool by it, because the engine "
             "cannot know request lengths at boot. Unset: auto-config derives it "
             "from the pool, the row ceiling and the per-sequence cap, and logs the "
             "rule (`auto-config: ... expected_seq_len=N (rule)`); --max-num-seqs auto "
             "requires the flag. Measured guidance: a pool of T tokens sustains about "
             "T/expected_seq_len concurrent rows; exceeding that thrashes on "
             "preemption and LOSES throughput.",
    )
    p.add_argument(
        "--expected-sessions", type=int, default=0,
        help="Expected conversations alive at once, running or between turns (the client "
             "concurrency of the whole launch). The router spreads them over every EP rank or "
             "replica copy (TND_SERVE_LAYOUT / TND_SERVE_RANKS from tnd-serve). Auto-config "
             "bounds the row cap by the sessions each process can receive "
             "(`_session_rows_ceiling`: per process, x2 for the session router's re-pin "
             "watermark when there is more than one, or with TND_ROUTER_SEATS=1 the process's "
             "seat budget min(S, seats + host_seats); plus a convoy pad row under EP, on a "
             "decode-graph bucket for DeepSeek-V4) and logs "
             "`auto-config: ... row ceiling = N -- --expected-sessions ...`. DeepSeek-V4 "
             "window planes also read the process's share: one plane per idle conversation "
             "keeps its last window for an exact prefix hit (TND_V4_WINDOW_PLANES_CACHED, "
             "default 2 x max_num_seqs). Auto-config warns when the process's sessions x "
             "--expected-seq-len exceed its KV pool. 0 means unknown: the row cap stays the "
             "pool's.",
    )
    p.add_argument(
        "--max-num-batched-tokens", type=int, default=8192, action=_NoteGiven,
        help="Max tokens per engine step.",
    )
    p.add_argument(
        "--max-prefill-tokens", type=max_prefill_tokens_arg, default=None,
        help="Chunked prefill: cap tokens a single prompt-phase row may "
             "schedule per step so long prefills interleave with decode "
             "steps (sets TND_MAX_PREFILL_TOKENS). 0 = off (unchunked). "
             "Omit to let auto-config choose (or to keep an operator-set "
             "TND_MAX_PREFILL_TOKENS). 'auto' on DeepSeek-V4: the budget is "
             "the largest chunk size TND captured a chunk graph for "
             "(on unless TND_V4_CHUNK_GRAPHS=0), 2048 when it captured none. V4 (not "
             "V4.1) with neither the flag nor the env set takes 16384, the "
             "budget measured on B300. On any other model 'auto' is the "
             "same as omitting the flag.",
    )
    p.add_argument(
        "--max-prefill-seqs", type=int, default=None,
        help="Prefill-admission cap: at most N requests in their prompt "
             "phase at once; the rest wait in arrival order (sets "
             "TND_MAX_PREFILL_SEQS). 0 = off, the KV pool is the only limit. "
             "Omit to keep an operator-set TND_MAX_PREFILL_SEQS.",
    )
    p.add_argument(
        "--prefill-itl-target-ms", type=float, default=None,
        help="Per-step prefill ITL target in ms (sets TND_PREFILL_ITL_TARGET_MS). "
             "Each step's prefill budget becomes the largest captured chunk bucket "
             # No bare '%' in a help string: argparse interpolates it and a stray format
             # spec raises when --help renders (tests/test_serve_tp_alias.py).
             "whose predicted step time stays under the target. 0 = off. Omitted (and "
             "TND_PREFILL_ITL_TARGET_MS unset): the serve loop derives the depth-aware "
             "cap's target at run time as 21 x its fitted decode step and leaves the "
             "bucket budget alone (a fixed 120 ms under TP=4 cost 27 percent of the c8 "
             "cell, 2026-10-26). Omit to keep an operator-set TND_PREFILL_ITL_TARGET_MS.",
    )
    p.add_argument(
        "--dtype", default="auto",
        help="Model dtype: 'auto', 'float16', 'bfloat16', 'float32'.",
    )
    p.add_argument("--device", default="cuda", help="Torch device.")
    p.add_argument(
        "--trust-remote-code", action="store_true",
        help="Pass trust_remote_code=True to HF loaders.",
    )
    p.add_argument(
        "--cpu-affinity", choices=("none", "numa"),
        default=os.environ.get("TND_CPU_AFFINITY", "none") or "none",
        help="Pin this process to CPU cores near its GPU. 'numa' gives each "
             "copy an equal share of its GPU's NUMA node (one copy per GPU on "
             "a multi-GPU node) and caps the CPU thread pools to that share. "
             "TND_CPU_AFFINITY_GPUS (e.g. '0,1') names the GPUs this job runs "
             "copies on, so only they split the node; unset = every GPU on the "
             "node. Default 'none' (env TND_CPU_AFFINITY) until measured.",
    )
    p.add_argument(
        "--no-cuda-graph", action="store_true",
        help="Disable CUDA-graph decode capture.",
    )
    p.add_argument(
        "--max-blocks-per-seq", type=int, default=None,
        help="Per-seq block budget. Default: auto-derive from the model's "
             "max_position_embeddings.",
    )
    # L1-C dual-stream prefill/decode overlap. ON by default (the optimal
    # config — v59: ~5.8x TTFT collapse at saturation, ITL down ~16%,
    # throughput-neutral). --no-overlap opts out (A/B benching, fallback),
    # equivalent to TND_OVERLAP_MODE=0. An explicit TND_OVERLAP_MODE in the
    # environment still wins (we only set it here when neither flag forces it).
    ov = p.add_mutually_exclusive_group()
    ov.add_argument(
        "--overlap", dest="overlap", action="store_true", default=None,
        help="Force L1-C dual-stream overlap ON (default).",
    )
    ov.add_argument(
        "--no-overlap", dest="overlap", action="store_false",
        help="Disable L1-C dual-stream overlap (== TND_OVERLAP_MODE=0).",
    )
    # Cascade shared-prefix decode attention (TND-native). Reads the shared
    # prefix K/V once per CTA instead of once per query -> cuts DRAM traffic ->
    # higher tok/s AND lower energy/token on long-shared-prefix batches.
    # Default is auto (no flag = auto), --cascade forces it ON (TND_ENABLE_CASCADE=1),
    # --no-cascade forces it OFF (TND_ENABLE_CASCADE=0).
    casc = p.add_mutually_exclusive_group()
    casc.add_argument(
        "--cascade", dest="cascade", action="store_true", default=None,
        help="Force cascade shared-prefix decode attention ON (sets TND_ENABLE_CASCADE=1). "
             "Reads the shared prefix K/V once per CTA instead of once per query, cutting DRAM "
             "traffic -> higher tok/s and lower energy/token on long-shared-prefix batches. "
             "Default: auto (no flag == auto).",
    )
    casc.add_argument(
        "--no-cascade", dest="cascade", action="store_false",
        help="Disable cascade shared-prefix decode attention (sets TND_ENABLE_CASCADE=0). "
             "Default: auto (no flag == auto).",
    )
    p.add_argument(
        # None = not given: auto-config decides (`auto_kv_cache_dtype`), and without
        # auto-config it means 'auto'. Tri-state like --max-num-seqs, so an explicit
        # 'auto' can win over the rule.
        "--kv-cache-dtype", default=None, choices=["auto", "fp8_e4m3fn"],
        help="KV cache storage dtype. 'auto' follows --dtype (bit-identical to "
             "pre-FP8 behavior). 'fp8_e4m3fn' stores K and V in 1 byte (the KV "
             "pool holds 2x the tokens of bf16) and halves the decode KV read; "
             "compute stays fp16/bf16 (FlashInfer fa2). Lossy. Unset: auto-config "
             "picks fp8_e4m3fn for Qwen3-MoE on one Hopper GPU when the bf16 pool "
             "cannot hold the row cap at the expected length, and 'auto' "
             "everywhere else; the log line `auto-config: kv_cache_dtype=` names "
             "the rule. Either value given here wins ('auto' is the bf16 A/B arm). "
             "Prefix caching and chunked prefill stay ON through "
             "FlashInfer paged prefill, and turn OFF only when the startup probe "
             "fails (the log says why). Refused with gpt-oss and "
             "--ngram-speculative. Scales stay 1.0 unless --calibrate-kv is set.",
    )
    p.add_argument(
        "--quantization", default=None, choices=[None, "fp8_e4m3fn", "w4a16", "int8_w8a8"],
        help="Weight/activation quantization for the decoder Linear projections. "
             "'fp8_e4m3fn' = W8A8 FP8 GEMM (shared-core op). Compute win needs "
             "SM89+/SM90 FP8 tensor cores AND a build with -DTND_ENABLE_FP8=ON; "
             "on SM80/A100 it dequant-falls back (weight-storage win only). See "
             "specs/DESIGN_FP8_W8A8_WEIGHTS.md. "
             "'w4a16' = INT4 weight-only Marlin GEMM (4x weight-traffic cut; "
             "SM80+ fp16 only; M=1 decode fast path + M<=32 high-N mma). See "
             "specs/DESIGN_MARLIN_W4A16.md. "
             "'int8_w8a8' = INT8 W8A8 GEMM (CUTLASS s8×s8→s32 SM80+). See "
             "specs/DESIGN_INT8_DECODE_LAUNCH_OVERHEAD.md.",
    )
    p.add_argument(
        "--spec-tokens", type=int, default=0,
        help="Number of speculative draft tokens per step (K). 0 = off (default). "
             "Set to 4 with --ngram-speculative for zero-cost n-gram spec decoding "
             "(best for repetitive/agent/RAG workloads).",
    )
    p.add_argument(
        "--mtp-speculative", nargs="?", const="on", default="auto", choices=MTP_CHOICES,
        help="DeepSeek-V4 only: draft one token per step with the model's own "
             "MTP head and verify it in a two-row step (greedy). Builds the MTP "
             "block (TND_V4_MTP=1, +3.3 GiB) and forces --spec-tokens 1. "
             "'on' (or the bare flag) runs it and stops the start where it cannot run "
             "(tensor parallelism; expert parallelism with the ragged forward off); "
             "'off' never runs it; 'auto' (default) runs it for a model with an MTP "
             "block only where a run measured it ahead of plain decoding (B300 as "
             "replicas, or under expert parallelism; measured with 2 ranks per group, on "
             "at every rank count), and stays off everywhere else.",
    )
    p.add_argument(
        "--ngram-speculative", action="store_true", default=False,
        help="Enable n-gram/prompt-lookup speculative decoding (zero-cost draft, "
             "no draft model). Proposes K draft tokens by suffix-matching the "
             "request's own context. Use with --spec-tokens 4. Best for "
             "repetitive/agent/RAG workloads; verify cost is K+1 positions per "
             "step so high-concurrency compute-bound workloads may not benefit.",
    )
    p.add_argument(
        "--ngram-min", type=int, default=1,
        help="Minimum n-gram match length for prompt-lookup spec decoding.",
    )
    p.add_argument(
        "--ngram-max", type=int, default=4,
        help="Maximum n-gram match length for prompt-lookup spec decoding.",
    )
    p.add_argument(
        "--calibrate-kv", type=int, default=0,
        help="Run N synthetic-prompt calibration batches to set per-layer fp8 "
             "KV scales before the server starts accepting requests (0 = off, "
             "scales stay 1.0). Only takes effect with --kv-cache-dtype "
             "fp8_e4m3fn; ignored under 'auto'. Works with TND's default fused "
             "qkv_proj attention modules as well as separate k_proj/v_proj "
             "layouts (see python/tnd/calibrate_kv.py); falls back to "
             "uncalibrated scale=1.0 with a warning only for custom attention "
             "modules exposing neither hook point.",
    )
    p.add_argument(
        "--tensor-parallel-size", "--tp", type=tensor_parallel_size_arg, default=1,
        help="Shard the model across N GPUs (tensor parallelism), or `auto` to "
             "take every visible GPU. Sets TND_TP_WORLD_SIZE env. Default 1 "
             "(single-GPU): a multi-GPU node served without this flag runs on "
             "ONE of its GPUs, and says so at startup.",
    )
    p.add_argument(
        "--tp-rank", type=int, default=0,
        help="Rank of this process in the tensor-parallel group. "
             "Sets TND_TP_RANK env.",
    )
    p.add_argument(
        "--tp-master-addr", type=str, default="",
        help="Master address for the TP NCCL/bootstrap rendezvous. "
             "Sets TND_TP_MASTER_ADDR env.",
    )
    p.add_argument(
        "--tp-master-port", type=int, default=0,
        help="Master port for the TP NCCL/bootstrap rendezvous. "
             "Sets TND_TP_MASTER_PORT env.",
    )
    # Expert parallelism — the OTHER axis. TP splits attention heads and the
    # dense MLP; EP splits the routed experts and leaves attention replicated.
    # They are not alternatives for every model: DeepSeek-V4's latent KV has no
    # head dimension to split, so EP is the only multi-GPU axis it has.
    p.add_argument(
        "--expert-parallel-size", "--ep", type=expert_parallel_size_arg, default=1,
        help="Shard the routed MoE experts across N ranks (expert "
             "parallelism), one GPU per rank, attention replicated. Sets "
             "TND_EP_WORLD_SIZE. Requires n_routed_experts %% N == 0. This is "
             "the multi-GPU path for DeepSeek-V4, whose latent KV has no head "
             "dimension to split. Default 1 (single-GPU). 'auto' takes the "
             "GPUs this launch can see, reduced to the largest world that "
             "divides the expert count; it belongs to the launcher that starts "
             "the ranks, since a rank itself sees one GPU.",
    )
    p.add_argument(
        "--ep-rank", type=int, default=0,
        help="Rank of this process in the expert-parallel group. Sets "
             "TND_EP_RANK env. Each rank should see ONE GPU "
             "(CUDA_VISIBLE_DEVICES=<rank>); the device flag is not remapped.",
    )
    p.add_argument(
        "--ep-master-addr", type=str, default="",
        help="Master address for the EP NCCL bootstrap. Sets MASTER_ADDR, "
             "which is what csrc/distributed/ep_nccl.cpp reads.",
    )
    p.add_argument(
        "--ep-master-port", type=int, default=0,
        help="Master port for the EP NCCL bootstrap. Sets MASTER_PORT; the "
             "bootstrap endpoint is MASTER_PORT+1 unless "
             "TND_EP_BOOTSTRAP_PORT overrides it.",
    )
    return p


# Small, fixed set of generic calibration prompts for --calibrate-kv. Not
# meant to be representative of any one deployment's traffic — just enough
# lexical/structural variety (prose, code, numbers) to exercise the K/V
# projections' typical dynamic range. Cycled if --calibrate-kv asks for more
# batches than there are prompts.
_CALIBRATION_PROMPTS = (
    "The quick brown fox jumps over the lazy dog.",
    "In machine learning, attention mechanisms weigh input tokens by relevance.",
    "Paris is the capital of France, known for its art and architecture.",
    "def fibonacci(n):\n    return n if n < 2 else fibonacci(n - 1) + fibonacci(n - 2)",
    "The stock market fluctuated sharply after the interest rate announcement.",
    "Photosynthesis converts sunlight, water, and carbon dioxide into glucose.",
    "She walked along the beach at sunset, watching the waves roll in.",
    "The committee will review the proposal and vote on it next Tuesday.",
)


def _calibrate_kv_cache(
    runner,
    tokenizer,
    block_size: int,
    max_blocks_per_seq: int,
    engine_vocab_size: int,
    num_batches: int,
) -> bool:
    """Run ``num_batches`` synthetic prefill forwards to set per-layer fp8 KV
    scales (``python/tnd/calibrate_kv.py:calibrate_kv_scales``) before the
    server starts accepting requests.

    ``calibrate_kv_scales`` wants an ``LLM``-shaped object (``.generate(prompts,
    sampling_params)`` + ``.runner``/``.model_runner``); serve.py only builds a
    bare ``GenerationModelRunner`` here (the C++ ``_tnd_server.Server`` owns
    its own scheduler/BlockManager), so this adapts with a throwaway
    ``PagedAttentionEngine`` per prompt — cheap CPU-side scheduling bookkeeping
    only (no GPU allocation), discarded before ``_tnd_server.Server`` builds
    the real BlockManager over the same KV pool.

    Returns True if calibration ran and wrote new scales, False if it was
    skipped. ``calibrate_kv_scales`` hooks either a fused ``qkv_proj`` (TND's
    default attention module) or separate ``k_proj``/``v_proj`` modules —
    skipping only happens for an exotic custom-attention model exposing
    neither hook point, a safety-net degrade rather than the common case.
    """
    from tnd.calibrate_kv import calibrate_kv_scales
    from tnd.config import CacheConfig, EngineConfig
    from tnd.engine import PagedAttentionEngine

    class _CalibrationDriver:
        def __init__(self):
            self.model_runner = runner

        def generate(self, prompts, sampling_params):
            for i, prompt in enumerate(prompts):
                token_ids = tokenizer.encode(prompt)
                calib_engine = PagedAttentionEngine(EngineConfig(
                    cache=CacheConfig(
                        num_gpu_blocks=runner.num_gpu_blocks, block_size=block_size,
                    ),
                    max_blocks_per_seq=max_blocks_per_seq,
                    vocab_size=engine_vocab_size,
                ))
                calib_engine.add_request(i, token_ids, max_new_tokens=1)
                batch = calib_engine.step()
                runner.forward(batch, sampling_params, None)

    prompts = [
        _CALIBRATION_PROMPTS[i % len(_CALIBRATION_PROMPTS)]
        for i in range(num_batches)
    ]
    try:
        calibrate_kv_scales(_CalibrationDriver(), prompts, num_batches=num_batches)
    except RuntimeError as e:
        # calibrate_kv_scales hooks either a fused qkv_proj (TND's default) or
        # separate k_proj/v_proj modules (python/tnd/calibrate_kv.py). This
        # only fires for an exotic custom-attention model exposing neither
        # hook point — degrade to the uncalibrated scale=1.0 default rather
        # than refusing to serve.
        logger.warning(
            "KV calibration skipped (%s); serving with uncalibrated scale=1.0.", e,
        )
        return False
    logger.info("KV calibration complete (%d batches)", num_batches)
    return True


def _max_graph_bucket() -> int:
    """Largest captured decode batch. Above it, decode runs EAGER.

    Measured on A100-40 2026-08-02: raising max_num_seqs 128 -> 256 (past the
    top bucket) collapsed graph-executed decode work 12,283 ms -> 423 ms in a
    30 s window — the decode moved to the eager path silently. Any batch cap
    above this number is a deoptimization unless the buckets move with it.
    """
    try:
        from tnd.cuda_graph import _DEFAULT_BUCKETS
        return int(_DEFAULT_BUCKETS[-1])
    except Exception:
        return 128


# Hard ceiling on the auto-derived row count. NOT a tuning constant: it is the
# `block_table_to_csr_fast` single-block kernel limit (its docstring: "falls
# back ... for num_seqs > 1024"), above which the CSR build silently drops to
# the slower pure-PyTorch builder. The real bound is the KV pool.
_MAX_SUPPORTED_ROWS = 1024

# Ceiling on the auto-derived cap. Was `_max_graph_bucket()` = 128, which was a
# workaround for a silent capture failure (a FlashInfer workspace sized by one
# of its two terms), fixed 2026-08-11. The KV pool is the real bound: admitting
# more rows than it holds costs throughput through preemption thrash, because a
# preempt-resume resets `num_computed` to 0 (`scheduler_core.cpp`) and the
# victim re-prefills its whole prompt.
#
# Past 128 the best concurrency is model-dependent, so this is a ceiling and not
# a target. Measured 2026-08-12 on H100 (`docs/model_runner/evidence/
# 2026-08-12-h100-versus-scaling/measurements.csv`), conc 128 -> 256 gen tok/s:
# Qwen2.5-7B rises (3652 -> 3783 at 512 requests, 4132 -> 4721 at 2048) but
# Qwen2.5-14B falls (2042 -> 1987 and 2233 -> 2206).
_AUTO_MAX_NUM_SEQS_PROVISIONAL = _MAX_SUPPORTED_ROWS

# DeepSeek-V4.1's ceiling on the auto-derived row cap. 128 is the per-rank row
# count of V4.1's first-run recipe (`benchmarks/swebench/start_tnd_dep.sh`,
# MAX_SEQS), of V4's contract runs and of every measured V4.1 serving run
# (4xB200 DEP4, 2026-10-21, -25 and -26), so a server started without
# --max-num-seqs runs the measured configuration. Here V4.1 decodes eager
# (`V41ServeModel.supports_cuda_graph = False`); on perf/v41-next its decode
# graphs top out at the 128-row bucket, the same number. No other row count
# has been measured on V4.1.
_V41_MAX_NUM_SEQS_CEILING = 128


# --- auto config: derive the serving knobs from the target device ------------
# Anchors are the 2026-08-02 A100-40 / H100-80 measurements. The knobs
# INTERACT (n=512+cp512 measured -27.8%, worse than defaults), so the chunk
# budget is chosen jointly with the derived row count, never independently.
_BW_GBS_BY_NAME = (
    ("B300", 8000.0),   # HBM3e, 8 TB/s per NVIDIA's spec (the same as B200)
    ("B200", 8000.0), ("H200", 4800.0), ("H100", 3350.0),
    ("A100", 1555.0), ("L40", 864.0), ("L4", 300.0), ("A10", 600.0),
)
# Above this, decode is not weight-bandwidth starved and W8A8 does not pay.
# Measured: A100 1,555 GB/s -> INT8 +21.7%; H100 3,350 GB/s -> INT8 -2.1%.
_BW_QUANT_THRESHOLD_GBS = 2000.0


def _device_profile() -> dict:
    """(name, VRAM, HBM bandwidth, SMs) for the current CUDA device."""
    import torch
    if not torch.cuda.is_available():
        return {}
    p = torch.cuda.get_device_properties(0)
    bw = 0.0
    clock = getattr(p, "memory_clock_rate", 0) or 0      # kHz
    bus = getattr(p, "memory_bus_width", 0) or 0          # bits
    if clock and bus:
        bw = clock * 1e3 * (bus / 8.0) * 2 / 1e9          # GB/s, DDR
    if not bw:
        for tag, v in _BW_GBS_BY_NAME:
            if tag in p.name:
                bw = v
                break
    return {"name": p.name, "vram_gb": p.total_memory / 1e9,
            "bandwidth_gbs": bw, "sms": p.multi_processor_count,
            "cc": "%d.%d" % (p.major, p.minor)}


def _serving_ranks(args) -> int:
    """GPUs one served model spans: the larger of the TP and EP sizes, from the
    flags or the launcher's env (`tnd.config.tp_world_size` / `ep_world_size`)."""
    from tnd.config import ep_world_size, tp_world_size
    return max(int(getattr(args, "expert_parallel_size", 1) or 1), ep_world_size(),
               int(getattr(args, "tensor_parallel_size", 1) or 1), tp_world_size(), 1)


def _auto_chunk_budget(rows: int, bandwidth_gbs: float, *, ranks: int = 1,
                       step_tokens: int = 0) -> int:
    """Chunk budget chosen JOINTLY with the row count.

    Measured optima, all ONE GPU (Qwen2.5-7B/14B): A100 n=128 -> 1024 (+17.2%);
    H100 n=128 -> 512 (+5.9%); H100 n=512 -> 1024 (best, -8.4% vs vLLM). The
    pair matters: H100 n=512 with budget 512 measured -27.8%, worse than
    shipping defaults.

    A model split over several GPUs (``ranks`` > 1) gets the whole step token
    budget (``step_tokens``, ``--max-num-batched-tokens``) instead. The
    one-GPU table does not carry over: 8xH200 GLM-5.2-FP8 TP=8 (2026-09-28;
    ) ran 512-token chunks at a flat ~135 ms a step, which held prompt
    intake to ~3.8k tokens/s and output to 61 tok/s at c128 on ~12.8k-token
    prompts. UNMEASURED: no multi-GPU run has used the
    step budget yet; the next GLM-5.2 run on 8 GPUs measures it.
    """
    if ranks > 1 and step_tokens > 0:
        return int(step_tokens)
    if rows >= 256:
        return 1024
    return 512 if bandwidth_gbs > _BW_QUANT_THRESHOLD_GBS else 1024


#: The prompt chunk of a hybrid linear-attention MoE (Qwen3.5/3.6-MoE), in tokens: the whole
#: default step token budget (`--max-num-batched-tokens`, 8,192), the chunk vLLM 0.30.0 serves
#: this model with (`server_vllm.log` line 8).
_HYBRID_MOE_CHUNK_TOKENS = 8192


def _hybrid_moe_chunk_budget(hf) -> tuple[int, str] | None:
    """The prompt chunk for a hybrid linear-attention MoE, or None for any other model.

    `_auto_chunk_budget` was measured on dense Qwen2.5 models, where a step's cost grows with
    its tokens. On Qwen3.6-35B-A3B a mixed step has a fixed floor instead.
    (1x H200, build cf22512, `server_tnd.log` lines 312-314) priced a step at 49-62 ms with 256
    prompt tokens, and each further prompt token added 6.4-10.9 us. A prompt part as long as the
    floor needs 4.5k-9.4k tokens, so the 1,024-token chunk paid the floor for 1,024 tokens:
    8.3-8.6k prompt tok/s against vLLM's 49.8k. The chunk is the whole
    default step budget. UNMEASURED on TND: the W4 sweep (1,024-8,192) replaces it with the
    measured best (PLAN.md step 5)."""
    from tnd.models.qwen3_x_moe import is_hybrid_config
    if not is_hybrid_config(hf):
        return None
    if int(getattr(hf, "num_experts", 0) or 0) <= 0:
        return None
    return _HYBRID_MOE_CHUNK_TOKENS, (
        "hybrid linear-attention MoE: a mixed step costs a 49-62 ms floor and 6.4-10.9 us a "
        "prompt token (measured 2026-12-15 on 1x H200), so the chunk is the whole default step budget, "
        "vLLM 0.30.0's chunk for this model. UNMEASURED on TND until the W4 sweep")


#: The prompt chunk of gpt-oss on one GPU, in tokens: the default step token budget
#: (`--max-num-batched-tokens`, 8,192), which is also vLLM's `GPT-OSS_Hopper.yaml` value. Measured
#: on 1x H100 (gpt-oss-120b, build 1d89b2d, 128 sessions, 2 runs per arm, 2026-12-10): with the
#: opt-in C1 service order on (`TND_KV_STAY_SERVICE_NO_HOST=1`), 8,192 gave 49.3 req/min against
#: 42.0 (+17 %). C1 is off by default, and no run measured 8,192 with C1 off: UNMEASURED there
#: (Jira, Hillel; a My GPU slot, so no autobench run id).
_GPT_OSS_CHUNK_TOKENS = 8192


def _gpt_oss_chunk_budget(hf, cc: str) -> tuple[int, str] | None:
    """The prompt chunk for gpt-oss on one GPU, or None for any other model.

    `_auto_chunk_budget` was measured on dense Qwen2.5-7B and 14B. gpt-oss-120b is a MoE with
    128 experts and 4 per token, so a 1,024-token chunk gives each expert about 32 tokens and
    the expert GEMMs run on mostly empty tiles (a reading of the geometry, not profiled). The
    chunk is the whole default step budget instead. The reason names the one GPU measured
    (cc 9.0, the H100); on another card the value is UNMEASURED. The step token cap is left as
    it is, so the chunk still shares each step with the decode rows."""
    from tnd.kv_spec import _is_gpt_oss
    if not _is_gpt_oss(hf):
        return None
    on = ("measured on 1x H100 (cc 9.0)" if str(cc) == "9.0"
          else f"measured on 1x H100 (cc 9.0), UNMEASURED on cc {cc}")
    return _GPT_OSS_CHUNK_TOKENS, (
        f"gpt-oss on one GPU: the chunk is the whole default step budget, not the dense table's "
        f"512/1,024 measured on Qwen2.5-7B. 8,192 gave +17% requests at 128 sessions (42.0 -> 49.3 "
        f"req/min, 2 runs each) with the opt-in C1 service order on, {on}; UNMEASURED with C1 "
        f"off, which is the default; measured 2026-12-10")


#: The decode step of a hybrid linear-attention MoE costs ``a + c * rows`` milliseconds, by GPU
#: family: ``(a, c)``. Only the H200 is measured. It is the least-squares fit over the decode-only
#: steps of the Qwen3.6-35B-A3B run on 1x H200 (build d9cf641, 2026-12-15)
#: a = 15.20 ms, c = 0.4633 ms per row.
_HYBRID_DECODE_STEP_MS = {"h200": (15.20, 0.4633)}

#: The decode-graph replay price with every row a dummy, ``F + p * rows`` ms, by GPU family: the
#: least-squares fit over every captured bucket (`CUDAGraphRunner.measure_replay_costs`, logged as
#: ``graph planner family 0 (decode graphs): ... F .. ms, p .. ms/row``), Qwen3.6-35B-A3B-FP8,
#: build 15a2977, 2026-12-16. h200: (1x H200), F 11.840 ms, p 0.0763 ms/row.
#: h100: (1x H100 SXM), F 13.339 ms, p 0.1363 ms/row. A family with a real
#: price (`_HYBRID_DECODE_STEP_MS`) uses it; a family with only a dummy fit takes the H200 real
#: price scaled by its dummy fit against the H200's (`hybrid_decode_price`). On the H100 that
#: gives 17.12 + 0.8276 ms x rows and 186 rows, where the bare H200 price gave 295 rows and
#: 17.89 GiB of linear state ( served 32 rows). Bandwidth alone cannot
#: replace this: it scales ``a`` and ``c`` by one factor and leaves the row count, 9 a / c, as is.
_HYBRID_DECODE_DUMMY_FIT_MS = {"h200": (11.840, 0.0763), "h100": (13.339, 0.1363)}

#: The share of the decode throughput limit (``1 / c`` rows per ms) the row count may reach:
#: rows / (a + c * rows) = knee / c at rows = knee * a / ((1 - knee) * c), so 0.9 gives
#: 9 * a / c = 295 rows at the H200 price. UNMEASURED: no run chose the knee. A GPU sweep of the
#: row count on this model settles it.
_HYBRID_DECODE_KNEE = 0.9


def _dummy_replay_fit(prices) -> Optional[tuple[float, float]]:
    """``(F, p)``: the least-squares line ``F + p * rows`` ms through decode-graph replay prices
    with dummy rows (``{rows: ms}``, `CUDAGraphRunner._replay_cost`), the fit the graph planner
    logs. None with fewer than two buckets or a price that does not rise with the rows."""
    pts = [(int(r), float(ms)) for r, ms in dict(prices or {}).items() if float(ms) > 0]
    if len(pts) < 2:
        return None
    n = len(pts)
    mx = sum(x for x, _ in pts) / n
    my = sum(y for _, y in pts) / n
    sxx = sum((x - mx) ** 2 for x, _ in pts)
    if sxx <= 0:
        return None
    p = sum((x - mx) * (y - my) for x, y in pts) / sxx
    f = my - p * mx
    if p <= 0 or f <= 0:
        return None
    return f, p


def hybrid_decode_price(gpu_family: str, dummy_fit: Optional[tuple[float, float]] = None
                        ) -> tuple[float, float, str]:
    """``(a, c, source)``: the decode step of a hybrid linear-attention MoE, ``a + c * rows`` ms,
    on ``gpu_family``, and the sentence that says where it came from.

    In order: ``dummy_fit``, this node's own dummy-row replay fit ``(F, p)`` (after the
    captures); the family's real price (`_HYBRID_DECODE_STEP_MS`); the family's measured
    dummy-row fit (`_HYBRID_DECODE_DUMMY_FIT_MS`); the H200 price as is. A dummy fit gives
    ``a = a_H200 * F / F_H200`` and ``c = c_H200 * p / p_H200``: a dummy row skips the KV reads
    and the expert choice of a real row, so the H200's real-over-dummy ratio (1.28 on ``a``,
    6.07 on ``c``) carries over to the other card. That carry-over is UNMEASURED off the H200."""
    family = str(gpu_family or "other")
    ref_a, ref_c = _HYBRID_DECODE_STEP_MS["h200"]
    ref_f, ref_p = _HYBRID_DECODE_DUMMY_FIT_MS["h200"]
    if dummy_fit is None and family in _HYBRID_DECODE_STEP_MS:
        a, c = _HYBRID_DECODE_STEP_MS[family]
        return a, c, (f"decode step {a:.2f} + {c:.4f} ms x rows, measured on 1x "
                      f"{family.upper()} (2026-12-15)")
    fit, where = dummy_fit, "this node's dummy-row replay prices"
    if fit is None:
        fit, where = (_HYBRID_DECODE_DUMMY_FIT_MS.get(family),
                      f"the dummy-row replay prices measured on 1x {family.upper()} (2026-12-16)")
    if fit is None:
        return ref_a, ref_c, (f"decode step {ref_a:.2f} + {ref_c:.4f} ms x rows; UNMEASURED on "
                              f"{family}: the 1x H200 decode price")
    f, p = float(fit[0]), float(fit[1])
    a, c = ref_a * f / ref_f, ref_c * p / ref_p
    return a, c, (f"decode step {a:.2f} + {c:.4f} ms x rows; UNMEASURED on {family}: the 1x H200 "
                  f"decode price scaled by {where} against the H200's (fixed {f:.2f} / "
                  f"{ref_f:.2f} ms, per row {p:.4f} / {ref_p:.4f} ms)")


def hybrid_decode_saturation_rows(a_ms: float, c_ms: float,
                                  knee: float = _HYBRID_DECODE_KNEE) -> int:
    """Rows where the decode step ``a + c * rows`` reaches ``knee`` of its ``1 / c`` limit."""
    return max(1, int(knee * float(a_ms) / ((1.0 - knee) * float(c_ms))))


def hybrid_decode_node_check(prices, gpu_family: str, rows: int,
                             state_per_row: int = 0) -> Optional[str]:
    """After the captures: the row count this node's own dummy-row replay prices imply
    (`hybrid_decode_price` with its fit), against the ``rows`` the start chose before any price
    existed. The rows are not changed here: their linear state was allocated before the
    captures. None when the node priced fewer than two buckets."""
    fit = _dummy_replay_fit(prices)
    if fit is None:
        return None
    a, c, src = hybrid_decode_price(gpu_family, dummy_fit=fit)
    node_rows = hybrid_decode_saturation_rows(a, c)
    _a0, _c0, used = hybrid_decode_price(gpu_family)
    line = (f"hybrid decode price on this node: dummy-row fit {fit[0]:.3f} + {fit[1]:.4f} ms x "
            f"rows -> {src}; decode saturation {node_rows} rows; the start chose {int(rows)} rows "
            f"before any price was measured, from: {used}")
    if int(rows) > node_rows and state_per_row > 0:
        extra = (int(rows) - node_rows) * int(state_per_row)
        line += (f"; {int(rows) - node_rows} rows above this node's saturation hold "
                 f"{extra / 2**30:.2f} GiB of linear state the KV pool does not get")
    return line


class HybridRowPlan(NamedTuple):
    """What `_hybrid_rows_planes_pool` chose: the request rows, the state checkpoint planes, the
    KV pool the rest of the card holds, the bytes of linear state held back for those rows, the
    limit that bound the rows (``operator``, ``row ceiling``, ``decode saturation`` or ``memory
    fit``) and the sentence that says so."""
    rows: int
    planes: int
    pool_tokens: int
    state_bytes: int
    binding: str
    reason: str


def _hybrid_rows_planes_pool(*, pool_tokens_for: Callable[[int], int], free_after_weights: int,
                             state_per_row: int, plane_bytes: int, kv_per_token: int,
                             exp_len: int, row_ceiling: int, gpu_family: str,
                             explicit_rows: Optional[int] = None,
                             checkpoints_on: bool = True) -> HybridRowPlan:
    """The request rows, the state checkpoint planes and the KV pool of a hybrid linear-attention
    MoE (Qwen3.5/3.6-MoE), priced together on one card.

    Three things share the card's budget after the weights: the linear state (one store row per
    request slot, `linear_state_store_rows`), the checkpoint planes the runner allocates from
    the memory still free after the state (`derive_state_checkpoint_planes`: the sessions of
    `CHECKPOINT_SESSION_TOKENS` tokens that fit beside their planes), and the KV pool. A row
    costs its state, its planes and ``exp_len`` tokens of KV. A row above the decode saturation
    adds that cost and no throughput.
    So the rows are the smallest of three limits:

    * ``row_ceiling``: the declared client concurrency, or the CSR row limit;
    * decode saturation: ``floor(knee * a / ((1 - knee) * c))``, the row count where the decode
      step ``a + c * rows`` (`hybrid_decode_price`) reaches ``knee`` of its ``1 / c`` throughput
      limit. 295 rows at the H200 price and a 0.9 knee. Only the H200 price is measured with
      real rows; the H100 scales it by its measured dummy-row replay prices (186 rows); every
      other family uses the H200 price as is, and the reason says which;
    * memory fit: the largest row count whose state, planes and ``rows * exp_len`` tokens of KV
      fit the budget. The cost rises with every row: a row adds its state (61.9 MiB) and takes
      back from the planes only the plane's share of a session's bytes, 12.7 % on Qwen3.6
      (61.4 MiB of 484.3 MiB), so a bisection finds it.

    ``pool_tokens_for(held)`` is the KV pool in tokens when ``held`` bytes beyond the weights are
    kept out of it (`_estimate_pool_tokens` with the budget share, weights and headroom bound).
    ``kv_per_token`` is the KV bytes one token holds on the full-attention layers (20,480 B on
    Qwen3.6): the plane rule sizes a session's KV with it. ``free_after_weights`` is the card's
    bytes minus the weights. The runner reads the free memory after its CUDA context and the
    state; this ignores the context, so it prices at most a few planes more than the runner
    allocates, and the estimate errs small. ``explicit_rows`` is the operator's
    ``--max-num-seqs``: the rows are that count, priced as given. ``checkpoints_on`` False
    prices no planes. The pool is priced at the rows chosen and is never below zero."""
    from tnd.models.qwen3_x_moe import (CHECKPOINT_SESSION_TOKENS, derive_state_checkpoint_planes,
                                        linear_state_store_rows)

    def held_at(rows: int) -> tuple[int, int]:
        """``(state bytes, planes)`` held back for ``rows`` request slots."""
        state = linear_state_store_rows(rows) * int(state_per_row)
        if not checkpoints_on or int(plane_bytes) <= 0:
            return state, 0
        # `allocate_request_state` allocates the planes for `max(slots, 2)` slots.
        planes, _why = derive_state_checkpoint_planes(
            max(int(rows), 2), int(plane_bytes), int(free_after_weights) - state,
            int(kv_per_token))
        return state, planes

    def pool_at(rows: int) -> int:
        state, planes = held_at(rows)
        return max(0, int(pool_tokens_for(state + planes * int(plane_bytes))))

    planes_note = ("checkpoints off (TND_QWEN36_STATE_CHECKPOINTS=0): no planes held back"
                   if not checkpoints_on else
                   f"checkpoint planes {int(plane_bytes) / 2**20:.1f} MiB each, as many as "
                   f"the sessions of {CHECKPOINT_SESSION_TOKENS} tokens (the agent-session p50 "
                   f"prompt measured on 1x H200, 2026-12-16) that fit beside their planes in the "
                   f"memory free after the state, plus one; other workloads UNMEASURED")
    if explicit_rows is not None:
        rows = max(1, int(explicit_rows))
        state, planes = held_at(rows)
        return HybridRowPlan(
            rows, planes, pool_at(rows), state, "operator",
            f"operator-supplied --max-num-seqs {rows}: the state and the {planes} checkpoint "
            f"planes are priced at that count ({planes_note})")

    a_ms, c_ms, price = hybrid_decode_price(gpu_family)
    knee = _HYBRID_DECODE_KNEE
    sat_rows = hybrid_decode_saturation_rows(a_ms, c_ms, knee)
    ceiling = max(1, int(row_ceiling))
    need = max(1, int(exp_len))

    def fits(rows: int) -> bool:
        return pool_at(rows) >= rows * need

    lo, hi = 1, ceiling
    fit_note = ""
    if not fits(1):
        fit_rows = 1                # not even one row fits: the floor, the runner reports it
        fit_note = ", the floor: not even one row fits"
    else:
        while lo < hi:              # the largest row count that fits
            mid = (lo + hi + 1) // 2
            if fits(mid):
                lo = mid
            else:
                hi = mid - 1
        fit_rows = lo
    limits = (("row ceiling", ceiling), ("decode saturation", sat_rows), ("memory fit", fit_rows))
    binding, rows = min(limits, key=lambda kv: kv[1])
    state, planes = held_at(rows)
    reason = (
        f"{rows} rows, bound by the {binding}: row ceiling {ceiling}; decode saturation "
        f"{sat_rows} (the step reaches {knee:.0%} of its {1000.0 / c_ms:.0f} rows/s limit; "
        f"{price}; the {knee:.0%} knee is UNMEASURED); memory fit {fit_rows}{fit_note} (state "
        f"{int(state_per_row) / 2**20:.1f} MiB + {need} tokens of KV a row, and the planes: "
        f"{planes_note})")
    return HybridRowPlan(rows, planes, pool_at(rows), state, binding, reason)


def _sustainable_max_num_seqs(pool_tokens: int, expected_seq_len: int) -> int:
    """Rows the KV pool can hold at ``expected_seq_len`` tokens each.

    Measured on A100-40 / Qwen2.5-7B (2026-08-02): a 295,408-token pool at
    ~1,225 tokens/seq gives ~241 rows; 256 was the throughput optimum and 320
    REGRESSED (-2.4% vs 256) by thrashing on preemption (decode-step data-movement
    profile, 2026-08-02).
    """
    if pool_tokens <= 0 or expected_seq_len <= 0:
        return 0
    return max(1, pool_tokens // expected_seq_len)


def _export_autotune_inputs(env, *, captured_max: int, explicit_max_num_seqs: bool) -> None:
    """Hand AutoTune rule 4 (csrc/server/autotune.cpp) the two facts only Python knows.

    Rule 4 runs in the C++ ServeLoop and proposes a ``max_num_seqs`` from the context lengths it
    has actually observed, because the boot-time divisor ``expected_seq_len`` is a prior
    (``_boot_expected_seq_len``: at least 1,225, measured on short Qwen2.5-7B prompts, see
    ``_sustainable_max_num_seqs``) and 160x too small for 190-200k-token coding sessions. It
    needs two values the C++ side cannot see:

    - ``TND_DECODE_GRAPH_MAX_BUCKET``: the largest decode bucket that actually captured, so it never
      proposes a cap that would decode eagerly. ``0`` means unknown; the rule then bounds by the CSR
      row limit alone. When the warmup recorded no decode graph on purpose it is the runner's row
      count (`_decode_row_ceiling`), never ``0``.
    - ``TND_MAX_NUM_SEQS_PINNED=1``: the operator passed ``--max-num-seqs``. Set ONLY then. When
      serve.py derived the cap itself the loop must not treat it as the operator's, and it cannot
      tell the two apart without being told -- the reason ``max_prefill_seqs`` is never marked pinned.

    serve.py owns both variables. A ``TND_MAX_NUM_SEQS_PINNED`` inherited from the parent
    environment is removed, so the flag always describes THIS launch's command line.

    Call after graph warmup (so ``captured_max`` is observed, not requested) and before the C++
    server is built (so the loop reads them). ``env`` is ``os.environ`` in production and a plain
    dict in tests.
    """
    env["TND_DECODE_GRAPH_MAX_BUCKET"] = str(max(0, int(captured_max or 0)))
    if explicit_max_num_seqs:
        env["TND_MAX_NUM_SEQS_PINNED"] = "1"
    else:
        env.pop("TND_MAX_NUM_SEQS_PINNED", None)


def _decode_row_ceiling(runner) -> tuple[int, bool]:
    """``(rows, skipped)``: the decode-row ceiling read from the runner after its warmup.

    Normally the largest decode graph bucket that captured (0 when none did or there is
    no graph runner: no bound), and ``skipped`` False. When the warmup recorded none of
    the runner's decode graphs on purpose (``runner._decode_graphs_skipped``:
    DeepSeek-V4, which records its own):

    - the largest bucket of the model's own non-selecting decode lane that captured
      (`plain_decode_buckets`), and False: the same meaning as the runner's bucket;
    - with none captured, the runner's ``max_batch_size`` and True. The model's graph
      buckets (verify and decode) and its per-row state (the MTP slot space) were sized
      for that many rows, so the cap must not rise past it; 0 would lift the ceiling to
      the CSR limit. With MTP on and no collective in the forward
      (`mtp_skips_load_decode_graphs`) nothing is captured at load by design; otherwise
      every plain decode graph failed or was refused, and one WARNING says so.

    No local holds the graph runner: under TP, teardown_tp_group must free its graphs
    before the group's NCCL destroy, which hangs on a live graph."""
    gr = getattr(runner, "_graph_runner", None)
    if gr is not None and getattr(runner, "_decode_graphs_skipped", False):
        model = getattr(runner, "model", None)
        own = getattr(model, "plain_decode_buckets", None)
        got = list(own() or []) if callable(own) else []
        if got:
            return int(max(got)), False
        rows = int(getattr(gr, "max_batch_size", 0) or 0)
        mtp = getattr(model, "mtp_skips_load_decode_graphs", None)
        if not (callable(mtp) and mtp()):
            logger.warning(
                "no plain decode graph captured: the runner records none for this model "
                "(%s) and the model's own non-selecting decode lane captured no bucket "
                "(see the capture warnings above); decode steps under the context limit run "
                "eagerly, and the row cap stays at the runner's %d rows",
                type(model).__name__, rows)
        return rows, True
    captured = getattr(gr, "captured_buckets", ())
    return (int(captured[-1]) if captured else 0), False


def _resolve_max_num_seqs(
    args, pool_tokens: int, *, auto: bool, captured_max: int = 0,
    explicit: bool = True, graphs_skipped: bool = False,
) -> int:
    """Derive (auto) or sanity-check (explicit) the engine batch cap.

    Three bounds, all observed rather than assumed:

    - ``sustainable`` — what the REAL KV pool feeds. This is the model-and-
      hardware term: ``pool_tokens`` is measured VRAM minus measured weights,
      and the tokens-per-row divisor is the model's own KV geometry. It is why
      Qwen2.5-14B derives 139 rows on an H100 and Qwen2.5-7B derives 721 on the
      same card.
    - ``captured_max`` — the largest CUDA-graph decode bucket that ACTUALLY
      captured, read from the runner after warmup. A cap above it makes every
      decode batch past that bucket run eager. Pass 0 when there is no runner
      to ask (graphs off, warmup skipped, capture deferred); the bound is then
      simply not applied.
    - ``_MAX_SUPPORTED_ROWS`` — the CSR kernel limit. A backstop, not a target.

    ``explicit`` says the operator passed ``--max-num-seqs N``. When it is
    False and ``auto`` is False, the cap came from auto-config's pre-load
    estimate, which sized the graph buckets before any capture ran. If the
    top bucket then failed to capture, the cap is lowered to the largest
    bucket that did capture: auto-config chose the number, so the observation
    replaces it. An operator's number is kept and only warned about.

    ``graphs_skipped``: the runner recorded no decode graph on purpose
    (`_decode_row_ceiling`), and ``captured_max`` is then the runner's row count
    (its ``max_batch_size``), the rows its other decode graphs and per-row state
    were sized for. It bounds the cap the same way; only the log text differs.
    """
    sustainable = _sustainable_max_num_seqs(pool_tokens, args.expected_seq_len)
    ceiling = _MAX_SUPPORTED_ROWS
    ceiling_reason = "CSR kernel limit"
    if captured_max and captured_max < ceiling:
        ceiling = captured_max
        ceiling_reason = ("the runner's row count (its decode graphs were not recorded on "
                          "purpose; the model's own graph buckets and per-row state stop "
                          "there)"
                          if graphs_skipped else "largest CUDA-graph bucket that captured")
    if auto:
        derived = min(sustainable, ceiling)
        logger.info(
            "max_num_seqs auto-derived: %d — KV pool %d tokens / %d expected "
            "tokens-per-seq = %d sustainable rows, ceiling %d (%s). Client "
            "concurrency is NOT limited by this: requests above it wait in the "
            "scheduler queue, which is cheap; admitting them into the batch is "
            "not, because the pool cannot feed them.",
            derived, pool_tokens, args.expected_seq_len, sustainable,
            ceiling, ceiling_reason,
        )
        return derived
    if sustainable and args.max_num_seqs > sustainable:
        logger.warning(
            "max_num_seqs=%d exceeds what the KV pool sustains (%d tokens / "
            "%d expected tokens-per-seq = %d rows). Admitting more rows than "
            "the pool holds costs throughput via preemption thrash (measured "
            "-2.4%% at 320 vs 256 on A100-40). Consider --max-num-seqs auto.",
            args.max_num_seqs, pool_tokens, args.expected_seq_len, sustainable,
        )
    # Prefer the observation over the declaration: `_max_graph_bucket()` reads
    # the DEFAULT bucket tuple, so it fires when a bigger bucket captured fine
    # and stays silent when the requested one failed.
    top_bucket = captured_max or _max_graph_bucket()
    if not explicit and captured_max and args.max_num_seqs > captured_max:
        # Seen 2026-11-23, Qwen3-30B-A3B on 1x H200 (autobench runs
        #): auto-config chose 1,024 rows, the
        # 1,024-row FlashInfer decode graph overflowed its workspace, and every
        # decode batch above 128 would have run eager.
        logger.warning(
            "the %d-row decode CUDA graph did not capture (largest captured "
            "bucket %d). Look above for the capture failure.",
            args.max_num_seqs, captured_max,
        )
        logger.info(
            "auto-config: max_num_seqs=%d (lowered from %d: the %d-row decode "
            "graph did not capture; %d is the largest bucket that did, and a "
            "cap above it runs every larger decode batch EAGER — measured "
            "2026-08-11 on H100/14B, 1.80 ms -> 28.86 ms of host time per "
            "mixed step)",
            captured_max, args.max_num_seqs, args.max_num_seqs, captured_max,
        )
        # The prompt chunk was chosen jointly with the old cap (`_auto_chunk_budget`); the pair
        # matters (H100 n=512 with budget 512 measured -27.8 %). Recompute it for the new cap when
        # auto-config chose it; an operator's --max-prefill-tokens and the V4 budgets are kept.
        # The new chunk is never larger than the old one (fewer rows never raise the rule's value),
        # so the memory probe that ran with the old chunk still covers it. The C++ ServeLoop reads
        # TND_MAX_PREFILL_TOKENS when it is built, after this point.
        bw = getattr(args, "_auto_chunk_bandwidth_gbs", None)
        if bw is not None and getattr(args, "max_prefill_tokens", None):
            new_chunk = _auto_chunk_budget(
                captured_max, bw, ranks=_serving_ranks(args),
                step_tokens=int(getattr(args, "max_num_batched_tokens", 0) or 0))
            if new_chunk != args.max_prefill_tokens:
                logger.info(
                    "auto-config: max_prefill_tokens=%d (recomputed for max_num_seqs=%d, lowered "
                    "from %d; %d had been chosen jointly with %d rows)",
                    new_chunk, captured_max, args.max_num_seqs, args.max_prefill_tokens,
                    args.max_num_seqs,
                )
                args.max_prefill_tokens = new_chunk
                os.environ["TND_MAX_PREFILL_TOKENS"] = str(new_chunk)
        return captured_max
    if args.max_num_seqs > top_bucket and graphs_skipped:
        logger.warning(
            "max_num_seqs=%d exceeds the runner's %d rows (its decode graphs were not "
            "recorded on purpose; the model's own graph buckets and per-row state stop "
            "at %d).",
            args.max_num_seqs, top_bucket, top_bucket,
        )
    elif args.max_num_seqs > top_bucket:
        logger.warning(
            "max_num_seqs=%d exceeds the largest %s CUDA-graph decode "
            "bucket (%d). Decode batches above %d run EAGER — measured on "
            "A100-40 2026-08-02: graph-executed decode collapsed 12,283 ms -> "
            "423 ms per 30 s window when the cap went 128 -> 256. Extend the "
            "capture buckets if you need a larger batch.",
            args.max_num_seqs,
            "captured" if captured_max else "declared",
            top_bucket, top_bucket,
        )
    return args.max_num_seqs


def _chunk_budget_is_explicit(args) -> bool:
    """Did an operator ask for a chunk budget, as opposed to auto-config?

    Both inputs count: the flag and a pre-set ``TND_MAX_PREFILL_TOKENS``, which
    is the documented way to set the budget without the flag. The distinction
    decides whether an unsupported budget refuses to start or is downgraded, so
    reading only the flag would silently disable an env-set budget.

    ``auto`` (`AUTO_PREFILL_BUDGET`) asks TND to choose, so it is not explicit.

    MUST be called before ``_apply_auto_config``, which fills in both.
    """
    flag = getattr(args, "max_prefill_tokens", None)
    return ((flag is not None and flag != AUTO_PREFILL_BUDGET)
            or bool(os.environ.get("TND_MAX_PREFILL_TOKENS")))


# The per-step prefill budget for a model that attends its own chunked rows
# (`handles_context_prefill`) when neither the operator nor auto-config chose
# one. From ladder v93 (DeepSeek-V4-Flash, B300): a prefill costs ~200 ms per
# call + 0.22-0.34 ms per token, and unbounded admission put 20-45 prompts in
# one step (1.2-3.1 s, every decode stalled). 2,048 tokens is ~0.65 s of
# prefill per step; a later sweep sets it.
_CONTEXT_PREFILL_DEFAULT_BUDGET = 2048
# DeepSeek-V4's own default (not V4.1's, unmeasured there): 8,192 tokens per step.
# Same node, same time, 4 one-GPU replicas, contract prompts (2026-10-14): against
# 2,048 it gave +8.2 / +16.7 / +15.2 / +31.2 / +28.7 % output tok/s at 4 / 8 / 16 /
# 32 / 64 requests per replica, lower TTFT and ITL p50, but ~3x the ITL p99
# (316-374 vs 122-137 ms): an 8,192-token chunk stalls the decoders for ~350 ms.
# 16,384 since 2026-11-05: same node, same time, 1 B300, contract prompts, the
# rest of the tree unchanged: 8,192 -> 16,384 gave 445.2 -> 449.4, 537.4 -> 550.4,
# 610.0 -> 616.0, 657.5 -> 665.1, 635.2 -> 664.2 output tok/s at 16 / 32 / 64 / 128
# / 256 requests, ITL p50 at 128 and 256 requests 208.8 -> 33.2 ms (most prompts
# finish in one step, so most steps are decode-only), about the same TTFT, and
# ITL p99 ~230 -> ~428 ms (one 16,384-token chunk stalls its decoders for longer).
# --max-prefill-tokens / TND_MAX_PREFILL_TOKENS override it.
_V4_PREFILL_DEFAULT_BUDGET = 16384

# The per-step prefill budget decides how much of a one-GPU DeepSeek-V4 server's memory the KV pool
# never gets: the startup reserve (`tnd.memory_probe`, "memory measured at startup": the prefill
# reserve, which the KV growth keeps free as one prompt step's margin, plus the graphs and buffers).
# The model priced before load:
#   reserve(b) = _V4_RESERVE_FIXED_GIB + _V4_RESERVE_MIB_PER_ROW * b + _V4_GRAPH_MIB_PER_ROW * min(b, g)
# where g = the rows the graph families capture up to (`deepseek_v4_env.graph_rows_for`: the budget
# capped at 2,048 rows on one GPU). Every budget row pays the prompt-step transient; only captured
# rows pay graph pools.
#
# HISTORY. 2026-11-10 (V4 multi-turn on 1x B200, graphs up to the budget, a [T, vocab]
# logits buffer per step): 4.95 GiB + 1.477 MiB per budget row, of which 0.631 MiB transient and
# 0.846 MiB graph pools and the mega-FFN prefill buffer. With the 16,384 default a B200 got
# -11.8 GiB for KV and the first 16,385-row mixed step ran out of memory in two of two starts.
# 2026-11-22: graphs stop at 2,048 rows (`graph_max_rows`), the forward returns only the sampled
# rows (`V4ForCausalLM.sampled_rows_only`), and the selection builds no [rows, entries] mask. Fit
# to the KV pool the final tree reached after its captures and growth on one B200 (V4-Flash, window
# planes, 128 rows, auto-config's utilisation):
#   budget 16,384: 764,928 tokens   (prefill reserve 7.97 GiB, graphs and buffers 8.43 GiB)
#   budget  8,192: 1,333,632 tokens (prefill reserve 3.99 GiB, graphs and buffers 8.17 GiB)
# priced at the auto-config's 9,400 B/token: 18.94 and 13.96 GiB off the 25.64 GiB the weights, the
# plane store and the model reserves leave. The slope, 0.622 MiB per budget row, carries the
# transient (0.371 MiB/row at position 0), its growth with depth, the margin's extra 128 rows and the
# mega-FFN prefill buffer (sized to the budget above 8,192). The fixed part keeps the decode and
# select graphs and the allocator cache the graph pools hold. A third start (4,096 rows, graphs up to
# 4,096) reached 1,523,200 tokens; the model says 1,424,710 (-6.5 %, on the safe side).
# 2026-11-23: the HCA entry lists are a prefix (no
# [rows, entries] list; the deepest chunk's live peak equals its position-0 line), the margin is the
# step's allocator footprint (max_memory_reserved from an empty cache: 3.98 GiB at 8,192 rows, 7.06
# at 16,384, against live peaks of 2.99 and 5.97), and #993 caps a sequence at the priced pool
# (916,224 tokens on one B200). Refit to the pools tree `m4` reached on the same node:
#   budget 16,384: 972,032 tokens   (reserve 7.06 GiB)  -> 17.13 GiB off the 25.64
#   budget  8,192: 1,413,248 tokens (reserve 3.98 GiB)  -> 13.27 GiB
# so 0.483 MiB per budget row and 7.72 GiB fixed (7.711 rounded up: the model prices a slightly
# smaller pool than measured). Auto-config now picks 16,384 on one B200: 970,9xx tokens priced
# against the 916,224-token floor.
# The startup measurement still guards the largest mixed step: the KV growth keeps free the
# measured footprint scaled to budget + max_num_seqs rows (`memory_probe.step_margin`), and the
# first ragged step logs its own peak against it ("V4 first ragged step ... reserve holds").
_V4_RESERVE_FIXED_GIB = 7.72
_V4_RESERVE_MIB_PER_ROW = 0.483
_V4_GRAPH_MIB_PER_ROW = 0.846
_V4_MODEL_RESERVES_GIB = 2.0
_V4_FIT_BUDGETS = (16384, 8192, 4096, 2048)
# The device memory DeepSeek-V4's decode graph family took at a 128-row top bucket: 6,358 MiB,
# measured on B300 (V4-Flash). `decode_graph_top_bucket` scales
# it by rows to price a bucket above 128 against the KV it displaces. The scaling is
# UNMEASURED above 128 rows, and on other GPUs the 128-row number itself is unmeasured.
_V4_DECODE_GRAPH_BYTES_AT_128 = 6358 * 1024 ** 2
# The shortest expected tokens per sequence auto-config assumes when --expected-seq-len is not
# given. 1,225 is the one length a run measured a row cap against: Qwen2.5-7B, A100-40, prompts of
# about 1,000 in + 256 out (2026-08-02, `_sustainable_max_num_seqs`). No run chose it for any other
# model. `_boot_expected_seq_len` never goes below it except where a sequence cannot be that long.
_DEFAULT_EXPECTED_SEQ_LEN = 1225


def _auto_seq_cap_tokens(args, hf, block_size: int) -> int:
    """Tokens one sequence may reach: ``max_blocks_per_seq * block_size``, from the operator's
    ``--max-blocks-per-seq`` or, unset, the cap `_serve_tnd` derives from the checkpoint's
    declared window (`_default_max_blocks_per_seq`)."""
    from tnd.config import _default_max_blocks_per_seq
    blocks = (_explicit_cap_blocks(args, hf, block_size)
              or _default_max_blocks_per_seq(hf, block_size))
    return int(blocks) * int(block_size)


def _explicit_cap_blocks(args, hf_config, block_size: int) -> int | None:
    """The operator's ``--max-blocks-per-seq``, held to the model's position table
    (`clamp_explicit_max_blocks_per_seq`), or None when the flag is unset.

    Auto-config reads the cap before `_serve_tnd` clamps it. Before 2026-12-16 it read the raw
    flag, so a cap past the position table also raised the per-row length auto-config divides the
    KV pool by, and fewer rows were chosen than the pool holds."""
    explicit = getattr(args, "max_blocks_per_seq", None)
    if not explicit:
        return None
    return clamp_explicit_max_blocks_per_seq(int(explicit), hf_config, int(block_size))[0]


def _boot_expected_seq_len(args, pool_tokens: int, rows_ceiling: int,
                           seq_cap_tokens: int) -> tuple[int, str]:
    """``(tokens, rule)``: the tokens per row auto-config divides the KV pool by, and the rule
    that chose them. The rule is logged, with the label UNMEASURED where no run backs it.

    Order: the operator's ``--expected-seq-len``; else the larger of `_DEFAULT_EXPECTED_SEQ_LEN`
    and the pool's share per row at the row ceiling (``pool_tokens // rows_ceiling``); never
    more than ``seq_cap_tokens``.

    Why this and not a workload guess. At boot the engine cannot see request lengths, and the
    two errors cost differently. A cap above what the pool feeds costs preemption thrash:
    -2.4 % at 320 rows against 256 (A100-40, 2026-08-02, `_sustainable_max_num_seqs`). A cap
    below it costs rows: a decode step costs 7.41 ms at one row and 11.75 ms at 128 on V4-Flash
    (B300, lane 16,384, the engine price table at `server_tnd.log:381` recorded in PLAN.md), and
    29.3-30.4 ms at any row count on gpt-oss (plan 0.2.2). So the boot value
    assumes the longest rows at which the cap still sits at the ceiling the measured runs used
    (128 on V4 and V4.1, the CSR limit elsewhere), and never fewer tokens than the one measured
    length. Where the pool feeds fewer rows than the ceiling even at that length, the cap is
    the pool's rows, as before.

    What this does not know: a workload longer than the share, such as 38,000-token sessions on
    gpt-oss (5.6 fit in its 213,504-token pool) or 167,000-token coding sessions on V4-Flash.
    Only an observed length (AutoTune rule 4, off by default) or ``--expected-seq-len``
    lowers the cap for those. No run has measured the effect on any model."""
    flag = int(getattr(args, "expected_seq_len", 0) or 0)
    if flag > 0:
        return flag, "operator --expected-seq-len"
    cap = max(1, int(seq_cap_tokens))
    short = min(_DEFAULT_EXPECTED_SEQ_LEN, cap)
    share = int(pool_tokens) // max(1, int(rows_ceiling)) if pool_tokens > 0 else 0
    if share > short:
        limited = ", limited to the per-sequence cap" if share > cap else ""
        return min(share, cap), (
            f"pool share per row at the {int(rows_ceiling)}-row ceiling{limited}, so the cap "
            f"stays at the ceiling (UNMEASURED: no run chose this length)")
    if short < _DEFAULT_EXPECTED_SEQ_LEN:
        return short, (f"the per-sequence cap, which is below {_DEFAULT_EXPECTED_SEQ_LEN} "
                       f"(UNMEASURED)")
    return short, (f"{_DEFAULT_EXPECTED_SEQ_LEN}-token short-prompt length, measured on "
                   f"Qwen2.5-7B (2026-08-02); the pool does not feed {int(rows_ceiling)} rows at "
                   f"a longer length; UNMEASURED for this model")


# The session router moves a session off its rank only when that rank holds more than this
# many times the median rank's requests in flight (`NodeRouterPolicy`, watermark 2.0,
# csrc/distributed/node_router.h:174). Below it the skew stays, so one rank of an EP group or
# one replica can carry up to twice its even share of the sessions. One number, kept in
# `tnd.layout_config` (which also splits the sessions for the window planes). With seats on
# (`TND_ROUTER_SEATS=1`) the router places by free seats and this watermark stops bounding the
# row ceiling: `_session_rows_ceiling` takes the seat budget instead (`_seats_routing_on`).
from tnd.layout_config import ROUTER_REPIN_WATERMARK as _ROUTER_REPIN_WATERMARK  # noqa: E402


def _serve_layout_of(args, env=None):
    """This process's layout (`tnd.layout_config.serve_layout`): single, replicas (a copy behind
    the router), ep or tp, with the count of processes the clients' sessions split over."""
    from tnd.layout_config import serve_layout
    return serve_layout(args, os.environ if env is None else env)


def _serve_gpu_family(env, device_name: Optional[str] = None) -> str:
    """This process's GPU family (`tnd.layout_config.gpu_family`): ``TND_SERVE_GPU_FAMILY`` when
    `tnd-serve` probed it, else from ``device_name``, else from torch's device 0; empty with no
    CUDA build or no GPU."""
    from tnd.layout_config import GPU_FAMILY_ENV, gpu_family
    gpu = str(env.get(GPU_FAMILY_ENV, "") or "").strip().lower()
    if gpu:
        return gpu
    if device_name is None:
        try:
            import torch
            device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
        except Exception:   # no CUDA build: the rows that name no GPU family apply
            device_name = ""
    return gpu_family(device_name)


def _ep_group_size(args, env) -> int:
    """The ranks of one EP group: the larger of ``--expert-parallel-size`` and
    ``TND_EP_WORLD_SIZE`` (the rule `tnd.layout_config.serve_layout` reads)."""
    def _int(v):
        try:
            return int(v)
        except (TypeError, ValueError):
            return 1
    return max(_int(getattr(args, "expert_parallel_size", 1) or 1),
               _int(env.get("TND_EP_WORLD_SIZE") or 1))


def apply_layout_settings(args, env=None, *, device_name: Optional[str] = None,
                          raw_config: Optional[dict] = None) -> list:
    """Log this process's layout and apply the per-layout switches
    (`tnd.layout_config.apply_layout_env`). The GPU family comes from ``TND_SERVE_GPU_FAMILY``
    (`tnd-serve` probed it), else from the device name; the model family from config.json
    (``deepseek_v4`` for V4-Flash, else empty); whether MTP runs from ``--mtp-speculative``,
    which is parsed before this runs. Returns the decisions."""
    env = os.environ if env is None else env
    from tnd.layout_config import apply_layout_env
    layout = _serve_layout_of(args, env)
    gpu = _serve_gpu_family(env, device_name)
    raw = raw_config
    if raw is None:
        raw = _read_config_json(getattr(args, "model", ""), getattr(args, "model_revision", None))
    from tnd.models.deepseek_v41 import is_v41_raw_config
    model = ("deepseek_v4" if raw is not None and _declares_compress_ratios(raw)
             and not is_v41_raw_config(raw) else "")
    logger.info("auto-config: layout = %s -- %s", layout.describe(), layout.reason)
    return apply_layout_env(layout, env, gpu=gpu, model=model,
                            mtp=_mtp_on(args))


def _rank_sessions_of(args, env=None) -> tuple[int, str]:
    """``(sessions, why)``: the conversations this process can hold at once out of
    ``--expected-sessions`` (`tnd.layout_config.rank_sessions`): all of them on one GPU, the
    router's share with its re-pin watermark on an EP rank or a replica copy."""
    from tnd.layout_config import rank_sessions
    return rank_sessions(int(getattr(args, "expected_sessions", 0) or 0),
                         _serve_layout_of(args, env))


# The router's seat placement (`TND_ROUTER_SEATS`, csrc/distributed/node_router.cpp
# `env_flag_on`: the value must be exactly "1"). With seats on the router places a new
# conversation by the rank's free seats, so a rank's decode rows follow its seat budget, not
# the re-pin watermark that bounded them before.
def _seats_routing_on(env=None) -> bool:
    """``TND_ROUTER_SEATS=1``: the router places sessions by seats (F2.2), so this process's
    row ceiling comes from `_session_rows_ceiling`'s ``seats``/``host_seats`` branch."""
    env = os.environ if env is None else env
    return str(env.get("TND_ROUTER_SEATS", "") or "").strip() == "1"


def v4_operator_graph_top(rows: int, top: int, graph_bytes_at_top: int) -> tuple[int, int, str]:
    """``(graph_top, extra_bytes, why)`` for an operator's ``--max-num-seqs rows`` on DeepSeek-V4.

    The runner captures ``max_batch_size`` as its own decode rung (`CUDAGraphRunner`:
    ``bset.add(max_batch_size)``), so rows above the ``top`` ladder rung get a graph family of
    their own. Its memory is priced as `tnd.cuda_graph.decode_graph_top_bucket` prices a derived
    top: ``graph_bytes_at_top`` (measured at ``top`` rows) scaled by rows, UNMEASURED above
    ``top``. At or below ``top``: no extra. Pure arithmetic."""
    rows, top = int(rows), int(top)
    if rows <= top:
        return top, 0, (f"operator --max-num-seqs {rows}: inside the {top}-row ladder, so no "
                        f"graph above it is priced")
    extra = int(graph_bytes_at_top) * (rows - top) // top
    mib = 1024 ** 2
    return rows, extra, (f"operator --max-num-seqs {rows}: the runner captures {rows} rows as its "
                         f"own rung; its graphs are priced at {extra // mib} MiB above the {top}-row "
                         f"family ({int(graph_bytes_at_top) // mib} MiB measured at {top} rows, "
                         f"scaled by rows: UNMEASURED above {top})")


def _session_rows_ceiling(args, ceiling: int, ranks: int, *, seq_cap_tokens: int,
                          on_bucket: bool, convoy: Optional[bool] = None,
                          seats: int = 0, host_seats: int = 0) -> tuple[int, str]:
    """``(rows, why)``: the row ceiling once the declared client concurrency is known.

    ``--expected-sessions S`` says how many conversations are alive at once. A rank never has
    more decoding rows than the sessions routed to it, so rows above that are never filled. They
    are not free: under the EP convoy the 1-token forward of every prompt-bearing step pads to
    ``max_num_seqs`` (`V4ForCausalLM._decode_pad`), and the indexer alone costs 2.38 ms at 16
    rows, 7.05 at 64 and 13.30 at 128 at 200k context on 1x B300 (2026-11-05). A pure decode step is
    fixed-cost-bound (V4-Flash, 2x B300, 9.71 ms at 64 rows, 11.75 at 128)
    so the ceiling is never cut below the rows the clients can fill.

    Seats on (``seats`` above 0, `TND_ROUTER_SEATS=1`): the router places a new conversation by
    the rank's free KV seats, not by in-flight load, so this process can be sent
    ``min(S, seats + host_seats)`` of them (`tnd.layout_config.seat_budget`) and needs rows for
    that budget. Seats off: ``ceil(S / ranks)`` on one rank; with more than one rank (EP ranks
    or replica copies behind the router), the router's watermark (`_ROUTER_REPIN_WATERMARK`)
    times that. Either way, under the EP convoy only (``convoy``), the pad rows for a peer's
    prompt round are added (``ceil(max_num_batched_tokens / per-sequence cap)``,
    `BatchAssembler::max_prefill_pad_rows`); a replica copy pads nothing for a peer. ``convoy``
    None: ``ranks > 1`` (the rule before replicas passed their copy count). ``on_bucket``
    rounds up to the smallest default decode-graph bucket (the convoy replays the 1-token
    forward only on a bucket); a row count that no bucket holds is a failure unless it is the
    ceiling itself, which is the ladder top. Never above ``ceiling``. ``(ceiling, "")`` when S
    is not given.

    UNMEASURED: no run has served with a ceiling cut by this rule."""
    from tnd.layout_config import seat_budget
    sessions = int(getattr(args, "expected_sessions", 0) or 0)
    ceiling = int(ceiling)
    if sessions <= 0 or ceiling <= 0:
        return ceiling, ""
    ranks = max(1, int(ranks))
    convoy = ranks > 1 if convoy is None else bool(convoy)
    seats, host_seats = max(0, int(seats or 0)), max(0, int(host_seats or 0))
    if seats > 0:
        need = seat_budget(sessions, seats, host_seats)
        parts = (f"{sessions} sessions, the router's seat budget: {seats} seats"
                 f"{f' + {host_seats} host seats' if host_seats else ''} hold {need}")
    else:
        per_rank = -(-sessions // ranks)
        need, parts = per_rank, f"{sessions} sessions over {ranks} rank{'s' if ranks > 1 else ''}"
        if ranks > 1:
            need = int(-(-(_ROUTER_REPIN_WATERMARK * per_rank) // 1))
            parts += (f" = {per_rank} per rank, x{_ROUTER_REPIN_WATERMARK:g} for the router's "
                      f"re-pin watermark (node_router.h:174)")
    if convoy and ranks > 1:
        batched = int(getattr(args, "max_num_batched_tokens", 0) or 0)
        pad = max(1, -(-batched // max(1, int(seq_cap_tokens))))
        need += pad
        parts += f" + {pad} convoy pad row{'s' if pad > 1 else ''}"
    if on_bucket:
        from tnd.cuda_graph import _DEFAULT_BUCKETS
        up = [b for b in _DEFAULT_BUCKETS if b >= need]
        if up:
            need = int(up[0])
        elif ceiling in _DEFAULT_BUCKETS:
            need = ceiling          # the ladder top: nothing above it holds a graph
        else:
            raise ValueError(
                f"--expected-sessions {sessions}: {need} rows fit no decode-graph bucket "
                f"{tuple(_DEFAULT_BUCKETS)} and the {ceiling}-row ceiling is not one")
    if need >= ceiling:
        return ceiling, (f"--expected-sessions {sessions}: {parts} needs {need} rows, not below "
                         f"the {ceiling}-row ceiling")
    if seats > 0:
        empty = ("rows above the seat budget are pad in every prompt-bearing convoy step"
                 if convoy else "rows above the seat budget can never be filled")
    else:
        empty = ("rows no session can fill are pad in every prompt-bearing convoy step"
                 if convoy else "rows no session can fill only hold KV and graph memory")
    return need, (f"--expected-sessions {sessions}: {parts} -> {need} rows"
                  f"{' (the smallest decode-graph bucket that holds them)' if on_bucket else ''}"
                  f", below the {ceiling}-row ceiling: {empty} (UNMEASURED)")


def v4_step_token_cap(budget: int, max_num_seqs: int, batched: int) -> int:
    """The step token cap (``max_num_batched_tokens``) a DeepSeek-V4 prefill budget needs:
    the whole chunk plus one token per decode row. ``batched`` comes back unchanged when it
    already holds them, or when ``budget`` is 0 (unchunked: no budget to hold).

    Below this cap the chunk shrinks by the decode count every step. Measured on 2x B200 EP2
    (2026-11-10): `--max-prefill-tokens 8192` alone left
    the cap at the parser default 8,192 and served 674.3 / 799.2 out tok/s at c32 / c64; the
    same budget with the cap at 16,384 served 887.6 / 1,034.3."""
    budget = int(budget or 0)
    if budget <= 0:
        return int(batched)
    return max(int(batched), budget + int(max_num_seqs))


def kv_cap_check_inputs(args, env, num_gpu_blocks: int, runner, tp: bool) -> tuple[bool, int]:
    """``(explicit, kv_capacity_blocks)`` for the C1 check (`ServeLoop::check_seq_capacity`).

    ``explicit``: the operator passed ``--max-blocks-per-seq``. A value tnd-serve's plan added
    (named in ``TND_AUTOCONFIG_ARGS``) is auto-config's, so it is not checked; neither is the
    derived cap, which `per_seq_cap_blocks` bounds where it is derived.

    ``kv_capacity_blocks``: the most blocks the KV pool can hold. With KV growth the engine
    starts with ``num_gpu_blocks`` mapped and grows up to the reserved capacity
    (`kv_growth.KvSpace.capacity`), so the check reads the capacity, not the first map.
    Under tensor parallelism the ranks agree on ``num_gpu_blocks`` and there is no agreed
    capacity, so the check reads ``num_gpu_blocks``.
    """
    planned = {s.strip().lstrip("-") for s in str(env.get("TND_AUTOCONFIG_ARGS", "")).split(",")}
    explicit = (getattr(args, "max_blocks_per_seq", None) is not None
                and "max-blocks-per-seq" not in planned)
    capacity = int(num_gpu_blocks)
    grower = getattr(runner, "_kv_grower", None)
    space = getattr(grower, "space", None)
    if not tp and space is not None:
        capacity = max(capacity, int(getattr(space, "capacity", 0) or 0))
    return explicit, capacity


def per_seq_cap_blocks(args, hf_config, block_size: int) -> int:
    """The per-sequence block cap the server builds: ``--max-blocks-per-seq`` when given, else
    the checkpoint's declared window bounded by the KV pool auto-config priced
    (``args._auto_pool_tokens``; the KV-pool bound in `tnd.config._default_max_blocks_per_seq`).

    One function for both readers: `_serve_tnd` sizes every per-sequence shape from it, and
    the one-GPU V4 budget fit keeps a pool that holds one sequence of it. Before 2026-11-23
    the fit read the declared window alone (1,048,576 tokens on V4-Flash) while the server
    built 916,224 on 1x B200, so the floor asked for 132,352 tokens no request could use."""
    from tnd.config import _default_max_blocks_per_seq
    explicit = _explicit_cap_blocks(args, hf_config, block_size)
    if explicit:
        return explicit
    return int(_default_max_blocks_per_seq(
        hf_config, int(block_size), pool_tokens=getattr(args, "_auto_pool_tokens", None)))


def model_position_cap_blocks(hf_config, block_size: int) -> int | None:
    """Whole blocks the checkpoint's rotary table covers, or None when the config declares no
    window, so the caller keeps its value.

    The table length follows `tnd.rotary_embedding.get_rope`, not the config's largest number:
    ``yarn`` builds ``original_max_position_embeddings x factor`` positions (the original
    defaults to ``max_position_embeddings``), ``dynamic``/``ntk`` the larger of that and
    ``max_position_embeddings``, and every other type (none, ``default``, ``llama3``,
    ``linear``, ``mrope``, unknown) ``max_position_embeddings``. Llama-3.1 (131,072 positions,
    ``llama3`` factor 8) therefore caps at 131,072 tokens, not 1,048,576. A multimodal wrapper
    is read through its ``text_config`` (Qwen3.6), as `tnd.config._declared_context_window`
    does. The count is rounded down, so the last block never reaches past the table."""
    cfg = None
    for c in (hf_config, getattr(hf_config, "text_config", None)):
        v = getattr(c, "max_position_embeddings", None) if c is not None else None
        if isinstance(v, int) and not isinstance(v, bool) and v > 0:
            cfg, max_pos = c, v
            break
    if cfg is None:
        return None
    tokens = max_pos
    rs = getattr(cfg, "rope_scaling", None)
    if isinstance(rs, dict):
        kind = rs.get("rope_type", rs.get("type", "default"))
        try:
            factor = float(rs.get("factor") or 1.0)
            orig = int(rs.get("original_max_position_embeddings") or max_pos)
        except (TypeError, ValueError):
            factor, orig = 1.0, max_pos
        if kind == "yarn":
            tokens = int(orig * factor)
        elif kind in ("dynamic", "ntk"):
            tokens = max(max_pos, int(orig * factor))
    return max(1, tokens // int(block_size))


def clamp_explicit_max_blocks_per_seq(blocks: int, hf_config, block_size: int) -> tuple[int, str | None]:
    """An operator's ``--max-blocks-per-seq`` held to the model's position table.

    Positions past the table index the rotary cache out of bounds, and the server
    dies on a device assert (``vectorized gather kernel index out of bounds`` in
    ``rotary_embedding.py``). Before 2026-12-16 the flag was taken as given:
    TinyLlama (2048 positions) with ``--max-blocks-per-seq 256`` (4096 tokens)
    crashed at start on 2x RTX PRO 6000, because the 2-GPU prompt chunk (8192)
    made the start-up memory probe run a 4096-token prompt. One GPU
    crashed the same way on the first prompt past 2048 tokens.

    Returns ``(blocks, reason)``: the cap to use, and a log line when it was lowered."""
    cap = model_position_cap_blocks(hf_config, block_size)
    if cap is None or blocks <= cap:
        return int(blocks), None
    return cap, (
        f"--max-blocks-per-seq {blocks} ({blocks * block_size} tokens) is past the model's "
        f"position table ({cap} blocks, {cap * block_size} tokens); a longer sequence would "
        f"crash on the rotary cache. Lowered to {cap} blocks.")


def _explicit_prefill_budget(args, env) -> int:
    """The prefill budget an operator gave (`--max-prefill-tokens N`, else
    ``TND_MAX_PREFILL_TOKENS``), or 0 when none is a positive integer."""
    flag = getattr(args, "max_prefill_tokens", None)
    if isinstance(flag, int):
        return max(0, flag)
    try:
        return max(0, int(str(env.get("TND_MAX_PREFILL_TOKENS", "") or "0").strip()))
    except ValueError:
        return 0


def hold_explicit_v4_budget(args, env=None) -> int:
    """An operator's DeepSeek-V4 prefill budget gets the step cap it needs, as auto-config's
    own budget does (`v4_step_token_cap`). Returns the cap now in ``args``.

    Before 2026-11-10 the raise lived only in the branch that runs when nobody set a budget,
    so an explicit budget kept the parser's 8,192 cap: -25.5 % / -28.9 % at c32 / c64 on
    2x B200 (review-2026-11-10-autoconfig-optimality, D2)."""
    env = os.environ if env is None else env
    budget = _explicit_prefill_budget(args, env)
    old = int(getattr(args, "max_num_batched_tokens", 0) or 0)
    new = v4_step_token_cap(budget, int(getattr(args, "max_num_seqs", 0) or 0), old)
    if new != old:
        logger.info("auto-config: max_num_batched_tokens %d -> %d (holds the operator's %d-token "
                    "chunk plus %d decode rows; below it the chunk shrinks every step)",
                    old, new, budget, args.max_num_seqs)
        args.max_num_batched_tokens = new
    return int(getattr(args, "max_num_batched_tokens", new))


def v4_startup_reserve_gib(budget: int, graph_rows: int | None = None) -> float:
    """GiB a one-GPU DeepSeek-V4 server holds back from its KV pool at prefill budget
    ``budget``: the prompt-step transient for every budget row plus graph pools for the
    rows the graph families capture (``graph_rows``; default the one-GPU rule,
    `deepseek_v4_env.graph_rows_for`). Pure arithmetic."""
    from tnd.models.deepseek_v4_env import graph_rows_for
    b = int(budget)
    g = graph_rows_for(b) if graph_rows is None else min(b, int(graph_rows))
    return (_V4_RESERVE_FIXED_GIB + _V4_RESERVE_MIB_PER_ROW * b / 1024.0
            + _V4_GRAPH_MIB_PER_ROW * g / 1024.0)


def v4_prefill_budget_for_memory(total_bytes: int, util: float, used_bytes: int,
                                 kv_bytes_per_token: int, need_tokens: int,
                                 budgets=_V4_FIT_BUDGETS,
                                 fallback_tokens: int | None = None,
                                 floor_tokens: int = 0,
                                 graph_rows: int | None = None) -> tuple[int, int, str]:
    """``(budget, pool_tokens, reason)``: the largest per-step prefill budget whose startup
    reserve (`v4_startup_reserve_gib`) leaves the KV pool enough token slots on ONE GPU.

    ``used_bytes`` is what the GPU holds before any reserve (weights + plane store); the
    measured model reserves and the startup reserve come off ``total_bytes * util`` on top.
    ``util`` is 1.0 when the KV growth keeps no share outside the budget
    (`kv_growth.kv_growth_keeps_util_share`), as on one GPU with auto-config's utilisation.

    What "enough" means, tried in order, each with the largest budget that meets it:

    1. ``max(need_tokens, floor_tokens)``. ``floor_tokens`` is one sequence at the longest
       context the server accepts (the per-sequence token cap): a pool below it cannot
       hold one request the server admits. On 1x B200, V4-Flash, that is 1,048,576 tokens.
    2. ``need_tokens`` (the rows at the expected sequence length).
    3. ``fallback_tokens`` (the need without the operator's ``--expected-seq-len``). Measured
       on one B200 (2026-11-10, V4 multi-turn): 128 and 256
       sessions of ~13,000 tokens fit no budget, the old rule fell to 2,048 and lost 24 % /
       26 % out tok/s against the default 4,096.
    4. Otherwise the budget that leaves the most (the smallest). Pure arithmetic, so a host
       without a GPU can test it."""
    gib = 1024 ** 3
    usable = total_bytes * float(util) - used_bytes - _V4_MODEL_RESERVES_GIB * gib
    fits = []                                       # (budget, tokens, reserve GiB), largest first
    for b in sorted(budgets, reverse=True):
        r = v4_startup_reserve_gib(b, graph_rows)
        tokens = max(0, int((usable - r * gib) // max(1, kv_bytes_per_token)))
        fits.append((b, tokens, r))
    tiers = []
    full = max(int(need_tokens), int(floor_tokens or 0))
    if floor_tokens and full > int(need_tokens):
        tiers.append((full, "one sequence at the longest context and the rows' need"))
    tiers.append((int(need_tokens), "the rows' need"))
    if fallback_tokens is not None and fallback_tokens < need_tokens:
        tiers.append((int(fallback_tokens), "the rows' need at the default expected length"))
    for want, what in tiers:
        for b, tokens, r in fits:
            if tokens >= want:
                return b, tokens, (f"the largest budget whose startup reserve ({r:.2f} GiB at "
                                   f"{b} rows) leaves the KV pool {tokens} tokens >= {want} "
                                   f"({what})")
    b, tokens, r = max(fits, key=lambda f: (f[1], -f[0]))
    return b, tokens, (f"no budget leaves {need_tokens} KV tokens; {b} leaves the most "
                       f"({tokens})")


# `--max-prefill-tokens auto`: TND picks the per-step prefill budget itself
# (the auto prefill budget, L1). On
# DeepSeek-V4 the budget is the largest chunk size the runner captured a chunk
# graph for, so a full-budget chunk replays a graph instead of running eagerly.
# Why: on 4xB300 (SWE contract, 2026-10-13) a hand-set 4,096 budget with chunk
# graphs for 2,048 rows only cost 13 % at c16 (5,178 -> 4,507 total tok/s per
# GPU); no 4,096-row chunk had a graph to replay.
AUTO_PREFILL_BUDGET = "auto"
# The chunk-graph sizes the runner tries in auto mode when chunk graphs are on
# (`deepseek_v4_env.chunk_graphs_on`: TND_V4_CHUNK_GRAPHS unset or "1") and
# TND_V4_CHUNK_GRAPH_ROWS is unset. Whether 8,192 fits next to the decode and
# prefill graph pools on a B300 at 0.90 memory utilisation is unmeasured; a
# size whose capture runs out of memory is dropped
# (`deepseek_v4_runner.capture_chunk_graph_set`).
_AUTO_CHUNK_GRAPH_ROWS = "8192,4096,2048"


AUTO_TP = "auto"
AUTO_EP = "auto"


def visible_gpu_count() -> int:
    """How many GPUs this process can see, without building a CUDA context.

    `CUDA_VISIBLE_DEVICES` wins when it is set, because that is what the process
    will actually get; otherwise ask torch. 0 when there is no GPU at all.
    """
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis is not None:
        return len([x for x in vis.split(",") if x.strip() != ""])
    try:
        import torch
        return int(torch.cuda.device_count())
    except Exception:  # noqa: BLE001 -- no torch, no CUDA build, no driver
        return 0


def tensor_parallel_size_arg(value: str):
    """argparse type of ``--tensor-parallel-size``: an int, or ``auto``.

    ``auto`` becomes the visible GPU count here, as an `_AutoInt`, so
    `args.tensor_parallel_size` is an int everywhere downstream, as it always was.
    `_resolve_tp_auto` then narrows it to the widest world that splits the model
    (`tnd.config.largest_tensor_parallel_size`; audit RT-5): every visible GPU refused
    every supported dense model on a 3-GPU node. Launched through ``tnd-serve``, the
    launcher resolves ``auto`` the same way and starts the ranks.
    """
    text = str(value).strip()
    if text.lower() == AUTO_TP:
        n = visible_gpu_count()
        if n <= 0:
            raise argparse.ArgumentTypeError(
                "--tensor-parallel-size auto: no GPU is visible to this process")
        return _AutoInt(n)
    try:
        return int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected an integer or 'auto', got {value!r}") from None


class _AutoInt(int):
    """An int that remembers it was derived from ``auto``.

    `args.expert_parallel_size` stays an int for every reader (`int(...)`,
    arithmetic and `isinstance` all behave), and `_apply_expert_parallel` can
    still tell an operator's explicit 6 -- which must fail loudly -- from a
    6-GPU node that `auto` should quietly serve at EP=4.
    """
    auto = True


def expert_parallel_size_arg(value: str):
    """argparse type of ``--expert-parallel-size``: an int, or ``auto`` for the
    GPUs this LAUNCH can see.

    Resolved here, like ``tensor_parallel_size_arg``, so
    ``args.expert_parallel_size`` is an int everywhere downstream.

    ``auto`` is read by the process that decides how many ranks to start, and
    that is the only place it means anything: an EP rank is a whole one-GPU
    process started with ``CUDA_VISIBLE_DEVICES=<rank>``, so inside a rank
    ``visible_gpu_count()`` is 1 by construction. `_apply_expert_parallel`
    refuses a world of N asked for by a process that can see N GPUs, which is
    the mis-launch this resolution would otherwise walk into.

    Three callers each wrote this number out by hand before: a literal 4 in
    `benchmarks/swebench/start_tnd_dep.sh`, a literal 8 in
    `bench_scripts/ep_dp_serve.sh`, and `{gpus}` substituted by the benchmark
    harness. The engine itself had no way to say it.
    """
    text = str(value).strip()
    if text.lower() == AUTO_EP:
        n = visible_gpu_count()
        if n <= 0:
            raise argparse.ArgumentTypeError(
                "--expert-parallel-size auto: no GPU is visible to this process")
        return _AutoInt(n)
    try:
        return int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected an integer or 'auto', got {value!r}") from None


def largest_expert_parallel_size(gpus: int, n_routed_experts: int) -> int:
    """The biggest EP world <= `gpus` that divides `n_routed_experts`.

    A shard that leaves a remainder never runs (`ep_expert_shard` raises), so
    `auto` on a node whose GPU count does not divide the expert count has to
    say what WOULD work. DeepSeek-V4-Flash routes over 256 experts: 1, 2, 4 and
    8 all divide it and 6 does not (256 % 6 = 4), and no provider sells a
    6-GPU B200 or B300 offer either. Returns 1 when nothing larger fits, which
    is the single-GPU path.
    """
    gpus = int(gpus or 0)
    n = int(n_routed_experts or 0)
    if gpus <= 1:
        return 1
    if n <= 0:                      # expert count unknown: trust the GPUs
        return gpus
    for size in range(min(gpus, n), 0, -1):
        if n % size == 0:
            return size
    return 1


def _resolve_tp_auto(args, read_config=None) -> int:
    """Narrow ``--tensor-parallel-size auto`` to the widest world that splits the model.

    ``auto`` arrives as the visible GPU count (`tensor_parallel_size_arg`). The model's heads,
    KV heads and MLP intermediate decide which worlds run (`tnd.config.tp_width_blocker`): 3
    GPUs split no Llama-3 or Qwen3 (32 heads), so ``auto`` on 3 GPUs is 2, with one GPU idle
    and the log saying so. An explicit number is left alone: the shard refuses it at load if it
    does not divide. A config without the fields keeps every GPU (the loader decides). Returns
    the world, also written back to ``args.tensor_parallel_size``.
    """
    tp = getattr(args, "tensor_parallel_size", 1)
    if not getattr(tp, "auto", False):
        return int(tp or 1)
    gpus = int(tp)
    cfg = (read_config or _read_config_json)(args.model, getattr(args, "model_revision", None))
    text = _text_config(cfg) if isinstance(cfg, dict) else {}
    heads = int(text.get("num_attention_heads") or 0)
    kv = int(text.get("num_key_value_heads") or heads)
    inter = int(text.get("intermediate_size") or 4 * int(text.get("hidden_size") or 0))
    if heads <= 0 or inter <= 0:
        logger.info("--tensor-parallel-size auto = %d (every visible GPU): %s's config.json "
                    "lacks the head counts, so the shard decides", gpus, args.model)
        return gpus
    from tnd.config import largest_tensor_parallel_size
    world = largest_tensor_parallel_size(gpus, heads, kv, inter)
    if world < gpus:
        logger.warning(
            "--tensor-parallel-size auto = %d of %d visible GPU(s): %d query heads, %d KV heads "
            "and intermediate_size %d split over no wider world; %d GPU(s) idle. Pass an "
            "explicit --tensor-parallel-size to override.",
            world, gpus, heads, kv, inter, gpus - world)
    args.tensor_parallel_size = _AutoInt(world)
    return world


def warn_if_single_gpu_on_a_multi_gpu_node(tp_size: int, log=None, ep_size: int = 1) -> str:
    """One line at startup when the node has GPUs the server is not using.

    A multi-GPU node served without `--tensor-parallel-size` runs the whole model
    on ONE of its GPUs and reports nothing unusual: every request succeeds, the
    throughput is simply a fraction of the node's. That is the shape of defect
    CLAUDE.md names -- a setting that silently slows the engine -- so it is said
    out loud. Returns the message, or "" when there is nothing to say.

    `ep_size` is here because expert parallelism is the OTHER way to use the
    node, and for DeepSeek-V4 it is the only one the model's latent KV allows
    (`serve.py` --expert-parallel-size, "no head dimension to split"). A server
    already running an EP world is using the node; telling it to pass
    `--tensor-parallel-size` would be wrong advice.
    """
    n = visible_gpu_count()
    if tp_size > 1 or ep_size > 1 or n <= 1:
        return ""
    msg = (f"{n} GPUs are visible but --tensor-parallel-size is 1: this server "
           f"uses ONE of them. Pass --tensor-parallel-size {n} (or `auto`) to "
           f"shard the model across the node, or start one EP rank per GPU "
           f"(--expert-parallel-size {n}, or `auto` from a launcher) for a "
           f"model whose KV cannot be split.")
    if log is not None:
        log.warning(msg)
    return msg


def max_prefill_tokens_arg(value: str):
    """argparse type of ``--max-prefill-tokens``: an int with the meaning it
    always had (0 = off, N = budget), or ``auto`` in any case, returned as
    `AUTO_PREFILL_BUDGET`."""
    text = str(value).strip()
    if text.lower() == AUTO_PREFILL_BUDGET:
        return AUTO_PREFILL_BUDGET
    try:
        return int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected an integer or 'auto', got {value!r}") from None


def begin_auto_prefill_budget(args, env=None) -> bool:
    """Decide, before the runner is built, whether TND picks the prefill budget
    itself (auto mode). Records the answer as ``args.auto_prefill_budget`` and
    returns it.

    Auto mode is ``--max-prefill-tokens auto``, or neither the flag nor
    ``TND_MAX_PREFILL_TOKENS`` set. Only a DeepSeek-V4 runner acts on it after
    the build (`publish_auto_prefill_budget`). On any other model the budget
    comes from auto-config, exactly as when the flag is absent. On DeepSeek-V4
    (not V4.1) with nothing given, auto-config sets `_V4_PREFILL_DEFAULT_BUDGET`
    and turns auto mode off (``args.auto_prefill_requested`` tells it apart).

    What this step changes:
      * ``auto`` becomes "flag absent" (``args.max_prefill_tokens = None``), and
        an operator-set ``TND_MAX_PREFILL_TOKENS`` is dropped: the flag outranks
        the env, as an int flag does. `_chunk_budget_is_explicit` then reads
        False, so a budget the model cannot run is downgraded, not refused.
        Auto-config publishes 2,048 for V4 before the runner is built; the EP
        dispatcher sizes its slabs from that value.
      * With chunk graphs on and ``TND_V4_CHUNK_GRAPH_ROWS`` unset, it asks
        the runner for chunk graphs at `_AUTO_CHUNK_GRAPH_ROWS` and records
        that as ``args.auto_chunk_graph_rows``. "On" is the runner's own rule,
        `deepseek_v4_env.chunk_graphs_on`: ``TND_V4_CHUNK_GRAPHS`` unset or
        ``"1"``. Before 2026-11 this step read unset as off, so a plain
        ``--max-prefill-tokens auto`` never asked for these sizes.
        The model is not known yet. Auto-config removes the variable again when
        the model is not DeepSeek-V4 (V4.1 included), or when V4's own default
        turns auto mode off.
    """
    from tnd.models.deepseek_v4_env import chunk_graphs_on as v4_chunk_graphs_on
    env = os.environ if env is None else env
    flag = getattr(args, "max_prefill_tokens", None)
    auto = flag == AUTO_PREFILL_BUDGET or (
        flag is None and not env.get("TND_MAX_PREFILL_TOKENS"))
    if flag == AUTO_PREFILL_BUDGET:
        args.max_prefill_tokens = None
        dropped = env.pop("TND_MAX_PREFILL_TOKENS", None)
        if dropped:
            logger.info("--max-prefill-tokens auto replaces TND_MAX_PREFILL_TOKENS=%s", dropped)
    # set only here, so `_apply_auto_config` can take it back when the model is
    # not DeepSeek-V4, or when V4's fixed default replaces auto mode
    args.auto_chunk_graph_rows = (auto and v4_chunk_graphs_on(env)
                                  and not env.get("TND_V4_CHUNK_GRAPH_ROWS"))
    if args.auto_chunk_graph_rows:
        env["TND_V4_CHUNK_GRAPH_ROWS"] = _AUTO_CHUNK_GRAPH_ROWS
        logger.info("auto prefill budget: DeepSeek-V4 chunk graphs requested at %s rows "
                    "(TND_V4_CHUNK_GRAPH_ROWS; dropped again if the model is not V4); "
                    "the budget becomes the largest that captures",
                    _AUTO_CHUNK_GRAPH_ROWS)
    args.auto_prefill_budget = auto
    # `auto` asked for, as against nothing given: on DeepSeek-V4 (not V4.1)
    # nothing given is the measured 8,192 instead (`_apply_auto_config`)
    args.auto_prefill_requested = flag == AUTO_PREFILL_BUDGET
    return auto


def resolve_auto_prefill_budget(sizes, default: int = _CONTEXT_PREFILL_DEFAULT_BUDGET
                                ) -> tuple[int, str]:
    """``(budget, buckets)`` in auto mode, from the chunk sizes the runner
    captured graphs for. ``budget`` is the largest size; ``buckets`` lists the
    sizes ascending as the comma string ``TND_PREFILL_CHUNK_BUCKETS`` carries.
    With no size: ``(default, "")``. Sizes <= 0 and duplicates drop out."""
    s = sorted({int(v) for v in sizes if int(v) > 0})
    if not s:
        return int(default), ""
    return s[-1], ",".join(map(str, s))


def captured_chunk_graph_rows(model) -> tuple[int, ...]:
    """The chunk sizes ``model`` captured chunk graphs for, ascending; ``()``
    when it captured none or is not a DeepSeek-V4 model. Reads
    ``model._chunk_graphs``: a `_ChunkGraphSet` (``rows`` is a tuple) or a
    single `_ChunkGraphs` (``rows`` is an int)."""
    rows = getattr(getattr(model, "_chunk_graphs", None), "rows", None)
    if rows is None:
        return ()
    if isinstance(rows, int):
        return (rows,)
    return tuple(sorted(int(r) for r in rows))


def publish_auto_prefill_budget(args, sizes, env=None, *, ep_convoy: bool = False):
    """Set the auto-mode prefill budget once a DeepSeek-V4 runner is built.

    Runs after the runner has captured its chunk graphs and before the C++
    ``Server`` is built, whose ``ServeLoop`` constructor reads the env. In auto
    mode (``args.auto_prefill_budget``, from `begin_auto_prefill_budget`) it
    sets ``args.max_prefill_tokens`` and ``TND_MAX_PREFILL_TOKENS`` to
    `resolve_auto_prefill_budget` of ``sizes``. When sizes captured, it also
    sets ``TND_PREFILL_CHUNK_BUCKETS``, so the scheduler cuts every chunk but a
    prompt's last to a size that replays. When none did, it removes that var:
    in auto mode the buckets are the captured sizes and nothing else. Returns
    the budget.

    Outside auto mode it changes nothing and returns None: an explicit budget
    publishes no buckets.

    ``ep_convoy``: under expert parallelism every step runs through
    `_forward_paged_lockstep`, which never replays a chunk graph. The
    dispatcher also sized its slabs from the budget published before the
    runner was built, and a larger budget could put more tokens in one step
    than they hold. So the budget stays at the default and no buckets go out.
    """
    env = os.environ if env is None else env
    if not getattr(args, "auto_prefill_budget", False):
        return None
    sizes = tuple(sizes)
    if ep_convoy and sizes:
        logger.info("auto prefill budget: under the EP convoy no chunk graph replays and the "
                    "dispatcher was sized before capture, so the %s-row chunk graphs do not "
                    "raise the budget", ",".join(map(str, sorted(sizes))))
        sizes = ()
    budget, buckets = resolve_auto_prefill_budget(sizes)
    args.max_prefill_tokens = budget
    env["TND_MAX_PREFILL_TOKENS"] = str(budget)
    if buckets:
        env["TND_PREFILL_CHUNK_BUCKETS"] = buckets
        logger.info("auto prefill budget: %d (chunk graphs captured for %s rows; "
                    "TND_PREFILL_CHUNK_BUCKETS=%s)", budget, buckets, buckets)
    else:
        dropped = env.pop("TND_PREFILL_CHUNK_BUCKETS", None)
        logger.info("auto prefill budget: %d (no chunk graph captured: the DeepSeek-V4 "
                    "default%s)", budget,
                    f"; TND_PREFILL_CHUNK_BUCKETS={dropped} removed" if dropped else "")
    return budget


# S3's target is OFF by default, on every layout. It was measured on 2026-10-26 (4×B200, TP=4,
# `v4-flash-b300` swebench): the c8 cell took 238.5 s against 188.1 s without it, +27 %, and the
# plan's own gate is "total tok/s per GPU within -1 %". Smaller chunks under decode load cost more
# steps than the smoother ITL is worth on that contract, so a default that turns it on would be a
# setting that silently slows the engine. A fixed target stays an operator knob
# (`--prefill-itl-target-ms`, `TND_PREFILL_ITL_TARGET_MS`) until a run measures a layout it wins on.
# Run: S3 on 4x B200, 2026-10-26.
#
# With neither set, Python publishes nothing and the C++ serve loop derives a target for the
# depth-aware per-chunk cap only (`SchedulerCore::set_prefill_itl_auto`): k x the fitted
# decode step, k = 21 (`PrefillBudgetModel::kAutoItlStepMultiple`, UNMEASURED), engaged once
# the depth fit is ready and decode rows ride in a prompt step; never under the EP convoy.
# `TND_PREFILL_ITL_TARGET_MS=0` turns that off too.


def convoy_itl_buckets(budget, block: int = 128) -> str:
    """The step sizes the prefill ITL target chooses from under the EP convoy:
    ``budget``, its half and its quarter, each rounded down to a multiple of
    ``block`` (a chunk must end on a KV block boundary to be cut there),
    ascending, as ``TND_PREFILL_CHUNK_BUCKETS`` text. Empty when ``budget`` is
    not a positive whole number of at least one block (no explicit budget)."""
    try:
        budget = int(budget)
    except (TypeError, ValueError):
        return ""
    sizes = sorted({(budget // d) // block * block for d in (4, 2, 1)})
    return ",".join(str(v) for v in sizes if v >= block)


def publish_prefill_itl_target(
    args,
    sizes,
    env=None,
    *,
    is_v4_runner: bool = False,
    tp_world_size: int = 1,
    ep_convoy: bool = False,
):
    """Publish ``TND_PREFILL_ITL_TARGET_MS`` (and ``TND_PREFILL_CHUNK_BUCKETS``
    when the target is positive and no bucket list is set yet) before the C++
    ``ServeLoop`` constructor reads the environment (S3 of the V4 TP
    prefill/decode schedule).

    Precedence:
      1. ``--prefill-itl-target-ms`` (``args.prefill_itl_target_ms`` not None).
      2. ``TND_PREFILL_ITL_TARGET_MS`` already set in ``env``.
      3. Neither: nothing is published. L2's bucket budget stays off on every layout (the
         measurement above the constant); the serve loop derives the depth cap's target.
    When the resulting target is ``> 0`` and ``not ep_convoy``, any captured chunk
    graph sizes in ``sizes`` are published to ``TND_PREFILL_CHUNK_BUCKETS`` if
    that variable is not already set, so ``ServeLoop`` has the bucket ladder
    ``PrefillBudgetModel::choose`` selects from. Under the EP convoy the ladder
    is `convoy_itl_buckets` of ``args.max_prefill_tokens``.
    """
    env = os.environ if env is None else env
    flag = getattr(args, "prefill_itl_target_ms", None)
    if flag is not None:
        target = float(flag)
        env["TND_PREFILL_ITL_TARGET_MS"] = f"{target:g}"
    else:
        raw = env.get("TND_PREFILL_ITL_TARGET_MS", "").strip()
        if raw:
            try:
                target = float(raw)
            except ValueError:
                target = None
        else:
            target = None

    if target is not None and target > 0.0 and ep_convoy:
        # Under the EP convoy no chunk graph replays, so no captured size is
        # published (`publish_auto_prefill_budget`). The model still needs sizes
        # to choose from: the step budget and its half and quarter.
        if not env.get("TND_PREFILL_CHUNK_BUCKETS", "").strip():
            buckets = convoy_itl_buckets(getattr(args, "max_prefill_tokens", None))
            if buckets:
                env["TND_PREFILL_CHUNK_BUCKETS"] = buckets
                logger.info(
                    "prefill ITL target %g ms under the EP convoy: "
                    "TND_PREFILL_CHUNK_BUCKETS=%s (the step budget, its half and "
                    "its quarter)", target, buckets)
    elif target is not None and target > 0.0:
        if not env.get("TND_PREFILL_CHUNK_BUCKETS", "").strip():
            _, buckets = resolve_auto_prefill_budget(sizes)
            if buckets:
                env["TND_PREFILL_CHUNK_BUCKETS"] = buckets
                logger.info(
                    "prefill ITL target %g ms: TND_PREFILL_CHUNK_BUCKETS=%s "
                    "(captured chunk graphs)",
                    target,
                    buckets,
                )
    return target


_V4_PREFIX_CACHE_ENV = "TND_V4_PREFIX_CACHE"

# DeepSeek-V4 context-prefill flags: the value each takes when the served model is V4 and the
# operator did not set it. Both OFF until the B300 matrix decides -- CLAUDE.md:
# the default may not flip on partial evidence. Flipping one is a change of the
# value here, with its ladder row in docs/PERFORMANCE.md.
#   TND_V4_CONTEXT_POOLED  one-pass compressor feed + fused kernels (steps 1-2)
#   TND_V4_CONTEXT_BATCH   context rows in one forward per band; the C++ serve
#                          loop reads it too, for the EP convoy count (step 3)
_V4_CONTEXT_DEFAULTS = {
    "TND_V4_CONTEXT_POOLED": "0",
    "TND_V4_CONTEXT_BATCH": "0",
}


def _apply_v4_context_defaults(is_v4: bool, env=None) -> dict:
    """Publish the V4 context-prefill flags once the model type is known.

    MUST run after the model is detected and BEFORE the C++ server is built:
    the serve loop reads ``TND_V4_CONTEXT_BATCH`` once in its constructor, the
    Python runner reads both flags on every step, and the two must see one
    value or the EP convoy and the model disagree on the forward count.

    * V4: each flag the operator left unset takes `_V4_CONTEXT_DEFAULTS`; a
      value the operator set wins. Only ``0`` and ``1`` are accepted, because
      both sides compare against exactly ``"1"`` and anything else would read
      as off without saying so.
    * Any other model: the flags mean nothing to it. One the operator set is
      removed with a warning, so the C++ convoy cannot count context rows for a
      model that never batches them.

    Returns the effective ``{name: value}`` -- empty for a non-V4 model.
    """
    env = os.environ if env is None else env
    if not is_v4:
        for name in _V4_CONTEXT_DEFAULTS:
            if name in env:
                logger.warning("%s=%s ignored: the served model is not DeepSeek-V4",
                               name, env[name])
                del env[name]
        return {}
    out = {}
    for name, default in _V4_CONTEXT_DEFAULTS.items():
        value = env.get(name)
        if value is None:
            value = default
            env[name] = value
        elif value not in ("0", "1"):
            raise SystemExit(f"{name}={value!r}: expected 0 or 1")
        out[name] = value
    return out


def _spec_slot_keying_supported() -> bool:
    """Does this build key V4's speculative state per REQUEST?

    A build property, not a runtime one: `BaseModelRunner` declares the slot
    space for any model exposing `set_spec_slot_space`, so if the class has it
    the state will be slot-keyed. Checked here because the prefix-caching
    decision is made while parsing arguments, before a model exists.
    """
    try:
        from tnd.models.deepseek_v4_runner import V4ForCausalLM
    except Exception:
        return False
    return hasattr(V4ForCausalLM, "set_spec_slot_space")


def _apply_window_ring_limits(runner, args) -> None:
    """What the runner's window ring pool (`tnd.kv_cache.WindowRingKV`) bounds, once the
    runner is built and before the engine is: one ring per request, so ``max_num_seqs``
    is at most the rings the pool was sized for at load. Prefix caching stays as decided:
    the engine backs each hit off and re-runs its last blocks to refill the ring
    (`BlockManager::window_ring_resume`); the log line says how many tokens. No ring:
    nothing changes."""
    ring = getattr(getattr(runner, "kv_cache", None), "window_ring", None)
    if ring is None:
        return
    if args.prefix_caching:
        logger.info("auto-config: prefix caching = on -- %s",
                    ring.layout.prefix_caching_note(ring.block_size))
    if int(args.max_num_seqs) > ring.max_seqs:
        logger.info("auto-config: max_num_seqs %d -> %d -- the window ring pool holds %d rings "
                    "(one per request), sized at load", args.max_num_seqs, ring.max_seqs,
                    ring.max_seqs)
        args.max_num_seqs = ring.max_seqs


#: The values of ``--mtp-speculative``.
MTP_CHOICES = ("auto", "on", "off")
#: Why MTP cannot run in a layout, by `tnd.layout_config.ServeLayout.kind`.
MTP_LAYOUT_REFUSALS = {
    "tp": "speculative decoding does not run under tensor parallelism: rank 0's speculative "
          "callback keeps per-request draft state that the other ranks do not have",
}
#: Where ``auto`` turns MTP on: ``(GPU family, layout, EP ranks per group)``, the ranks None for
#: any count. Each case is a run that measured MTP against plain decoding and found MTP ahead.
#: Both come from 2x B300, coding sessions (200k-token first prompt, 10 turns, replies of 256
#: to 1,024 tokens), build f1fcebe4a, 2026-12-04, each arm run once (record:
#:)
#:   - replicas, 90 sessions: 1,321.5 -> 1,510.3 gen tok/s (1.14x);
#:   - ep with 2 ranks, 100 sessions: 1,367.1 -> 1,559.4 gen tok/s (1.14x).
#: The ep case holds for any rank count (engineer's decision, 2026-12-10): the EP run had 2
#: ranks per group (`MTP_EP_MEASURED_RANKS`), and a group of another size takes the same
#: default. Every rank runs the same MTP step whatever the group size (one MTP exchange per
#: step, `V4ForCausalLM._lockstep_mtp_step`), so the rank count is not a condition of the
#: default. More than 2 ranks per group is UNMEASURED (EP4 on 4x B300: no run), and the
#: start-up line says so (`MTP_AUTO_ON_EP_OTHER_RANKS`).
#: Every other case is UNMEASURED and ``auto`` leaves MTP off there: B200, H100, H200, RTX and
#: other cards; one B300 alone (``single``). Open against the measured cases: TTFT p99 of
#: turns 2-10 at 118.5 s against 20.3 s
#: (EP2; the waiting queue), 0.561x at 60 sessions on an earlier build (2x B300
#: replicas, 2026-11-21, not re-measured), and sampled requests at 18.37 against 12.77 ms per
#: step. A case joins this table when its own plain-against-MTP run puts MTP ahead
#: (row E5). Owner's decision, 2026-12-06.
MTP_AUTO_MEASURED = (("b300", "replicas", None), ("b300", "ep", None))
#: The ranks per group of the run behind the ``ep`` case of `MTP_AUTO_MEASURED`.
MTP_EP_MEASURED_RANKS = 2
#: ``auto`` on a measured case (the case goes in the braces, `_mtp_case`). The string is
#: public (it is logged at every start): the run details above stay in this comment.
MTP_AUTO_ON_REASON = (
    "the model has an MTP block, and on {} MTP measured 1.14x plain gen tok/s (2x B300, "
    "coding sessions); the rest of the plain-against-MTP matrix has not run. "
    "--mtp-speculative off turns it off")
#: ``auto`` under ``ep`` with a group size the run did not have: on, and the line says which
#: size was measured (the case, then `MTP_EP_MEASURED_RANKS`, go in the braces).
MTP_AUTO_ON_EP_OTHER_RANKS = (
    "the model has an MTP block; on {} MTP is UNMEASURED and takes the default measured "
    "with {} ranks per group (1.14x plain gen tok/s, 2x B300, coding sessions): the MTP step "
    "is the same at every rank count. --mtp-speculative off turns it off")
#: ``auto`` on a case no run has measured (the case goes in the braces).
MTP_AUTO_OFF_UNMEASURED = (
    "MTP has not been measured against plain decoding on {} (UNMEASURED); "
    "--mtp-speculative on runs it")
#: Why ``auto`` stays off where ``on`` would stop the start or cost another default
#: (`_mtp_auto_blocker`). A default never stops a server: it falls back and says why.
MTP_AUTO_OFF_NGRAM = "--ngram-speculative names another proposer"
MTP_AUTO_OFF_NO_SLOTS = (
    "this build keys the MTP state by a sequence's first block, so MTP would turn prefix "
    "caching off")
MTP_AUTO_OFF_RAGGED = (
    "under expert parallelism MTP needs the ragged forward, and {} turns it off")
#: The log line of a resolved value, in the launcher's `auto-config:` form.
MTP_DECISION_LINE = "[TND-MTP-CONFIG] auto-config: mtp-speculative = {} -- {}"
#: ``on``: who can have said it, and the layout it runs in (in the braces).
MTP_ON_REASON = (
    "--mtp-speculative on, set by the operator or by the model's serving profile; the {} "
    "layout runs one engine per GPU, which MTP supports")
#: ``on`` under ``ep``: the operator forced it (no profile row may ask for it there,
#: `serving_profile.cpp`).
MTP_ON_EP_REASON = (
    "--mtp-speculative on, set by the operator; under the ep layout every rank runs the MTP "
    "convoy step (pad mode, one MTP exchange per step, verify graphs captured at load and "
    "replayed at T_group / 2 rows). Run on 2x B300 and exact, token for token, against a "
    "reference model on 2x RTX PRO 6000")
#: ``off`` said outright.
MTP_OFF_REASON = "--mtp-speculative off, set by the operator"
#: The start-up error of ``on`` in a layout MTP cannot run in.
MTP_ON_REFUSED_ERROR = (
    "--mtp-speculative on cannot run in the {} layout: {}. Drop --mtp-speculative (auto "
    "resolves to off here) or serve one process per GPU.")


def _mtp_case(gpu: str, layout_kind: str, ep_ranks: int = 1) -> str:
    """The case `MTP_AUTO_MEASURED` is read for, in words, for the log line."""
    card = gpu.upper() if gpu and gpu not in ("other", "none") else "this GPU"
    if layout_kind == "ep":
        return f"{card} under expert parallelism with {ep_ranks} ranks per group"
    return f"{card} in the {layout_kind} layout"


def mtp_auto_measured(gpu: str, layout_kind: str, ep_ranks: int = 1) -> bool:
    """A run measured MTP ahead of plain decoding on this case (`MTP_AUTO_MEASURED`). Pure.
    Under ``ep`` the table names no rank count: every group size takes the measured default."""
    return any(g == gpu and k == layout_kind and (r is None or r == ep_ranks)
               for g, k, r in MTP_AUTO_MEASURED)


def mtp_speculative_choice(value, layout_kind: str, *, model_drafts: bool = True,
                           auto_off: Optional[str] = None, gpu: str = "",
                           ep_ranks: int = 1) -> tuple[bool, Optional[str]]:
    """Whether this process runs DeepSeek-V4's MTP speculation: ``(on, log line)``. Pure.

    ``value`` is ``--mtp-speculative``: ``auto``, ``on`` or ``off``; a bool from a caller
    that builds its own arguments means ``on`` / ``off``. ``layout_kind`` is the process's
    layout (``single``, ``replicas``, ``ep``, ``tp``). ``model_drafts``: the model has an
    MTP block (V4-Flash); without one, ``auto`` and ``off`` are off with no line.
    ``auto_off``: why ``auto`` must stay off in this process though the layout runs MTP
    (`_mtp_auto_blocker`), or None. ``gpu``: the GPU family (`tnd.layout_config.gpu_family`,
    empty when unknown); ``ep_ranks``: the ranks of one EP group under ``ep``. Only ``auto``
    reads these two.

    - ``on``: runs, and the line names the layout. Under ``tp`` it raises SystemExit, before
      the model load. Under ``ep`` it runs the MTP convoy step since the last E3b piece of
      (run on 2x B300, 2026-12-04); until then it
      raised too, and until 2026-11-28 the server loaded the 3.3 GiB MTP block and failed on
      its first forward (`V4ForCausalLM._forward_paged_lockstep`). `_resolve_mtp_speculative`
      then refuses ``on`` under ``ep`` with the ragged forward off.
    - ``off``: never runs. The line says the operator asked for it, for a model that could
      draft; another model gets no line.
    - ``auto``: on for a model with an MTP block only on a case a run measured MTP ahead
      (`MTP_AUTO_MEASURED`: B300 as replicas, and B300 under expert parallelism; that run had
      2 ranks per group, and another group size is on too, with a line that calls it
      UNMEASURED). Off on every other case, and the line names the case as UNMEASURED; off
      under ``tp``, where MTP cannot run; off when ``auto_off`` names a reason: a default
      falls back where ``on`` would stop the start. A model with no MTP block gets no line.
      A serving-profile row can still pass ``--mtp-speculative off`` or ``on``
      (`csrc/serve_auto`, a rule's ``args``); no row does.
    """
    if isinstance(value, bool):
        value = "on" if value else "off"
    value = str(value or "auto").strip().lower()
    if value not in MTP_CHOICES:
        raise ValueError(f"--mtp-speculative {value!r}: the values are {', '.join(MTP_CHOICES)}")
    refusal = MTP_LAYOUT_REFUSALS.get(layout_kind)
    if value == "on":
        if refusal is not None:
            raise SystemExit(MTP_ON_REFUSED_ERROR.format(layout_kind, refusal))
        return True, MTP_DECISION_LINE.format(
            "on", MTP_ON_EP_REASON if layout_kind == "ep" else MTP_ON_REASON.format(layout_kind))
    if not model_drafts:
        return False, None
    if value == "off":
        return False, MTP_DECISION_LINE.format("off", MTP_OFF_REASON)
    why_off = refusal or auto_off
    if why_off:
        return False, MTP_DECISION_LINE.format("off", why_off)
    case = _mtp_case(gpu, layout_kind, ep_ranks)
    if not mtp_auto_measured(gpu, layout_kind, ep_ranks):
        return False, MTP_DECISION_LINE.format("off", MTP_AUTO_OFF_UNMEASURED.format(case))
    if layout_kind == "ep" and ep_ranks != MTP_EP_MEASURED_RANKS:
        return True, MTP_DECISION_LINE.format(
            "on", MTP_AUTO_ON_EP_OTHER_RANKS.format(case, MTP_EP_MEASURED_RANKS))
    return True, MTP_DECISION_LINE.format("on", MTP_AUTO_ON_REASON.format(case))


def _config_has_mtp_block(raw: Optional[dict]) -> bool:
    """config.json names a DeepSeek-V4 checkpoint with an MTP block that TND can run:
    compressed attention, not V4.1 (its speculative verify raises), and
    ``num_nextn_predict_layers`` above 0."""
    if not _declares_compress_ratios(raw):
        return False
    from tnd.models.deepseek_v41 import is_v41_raw_config
    if is_v41_raw_config(raw):
        return False
    n = raw.get("num_nextn_predict_layers") or _text_config(raw).get("num_nextn_predict_layers")
    try:
        return int(n or 0) > 0
    except (TypeError, ValueError):
        return False


def _mtp_auto_blocker(args, layout_kind: str) -> Optional[str]:
    """Why ``--mtp-speculative auto`` stays off in this process, or None. Each case is one
    where ``on`` would stop the start or switch another default off:

    - ``--ngram-speculative``: the operator chose another proposer;
    - a build that keys the MTP state by first block: MTP would force prefix caching off
      (`_mtp_prefix_caching`);
    - expert parallelism with the ragged forward off: the model runner refuses ``on`` there
      on every rank (`tnd.config.mtp_under_ep_refusal`). The reading is the environment's,
      the same on every rank of a group started with one environment."""
    if getattr(args, "ngram_speculative", False):
        return MTP_AUTO_OFF_NGRAM
    if not _spec_slot_keying_supported():
        return MTP_AUTO_OFF_NO_SLOTS
    if layout_kind == "ep":
        from tnd.models.deepseek_v4_runner import ragged_off_by
        off = ragged_off_by()
        if off is not None:
            return MTP_AUTO_OFF_RAGGED.format(off)
    return None


def _mtp_on(args) -> bool:
    """MTP runs: ``args.mtp_speculative`` is True, or still the string ``on``. For the
    readers a caller may reach before `_resolve_mtp_speculative` ran (a test that parses
    arguments and calls one helper): the strings ``auto`` and ``off`` are truthy."""
    value = getattr(args, "mtp_speculative", False)
    return value is True or (isinstance(value, str) and value.strip().lower() == "on")


def _resolve_mtp_speculative(args, env=None) -> bool:
    """Turn ``args.mtp_speculative`` into the bool every later reader expects, once, at the
    top of `_serve_tnd` (`mtp_speculative_choice`). The strings ``auto`` and ``off`` are
    truthy, so no reader may see them. Reads config.json for ``auto`` and ``off``: ``auto``
    turns MTP on only for a checkpoint with an MTP block (`_config_has_mtp_block`), and
    ``off`` logs its line only for a DeepSeek-V4 family model."""
    value = getattr(args, "mtp_speculative", False)
    if isinstance(value, bool):
        return value
    env = os.environ if env is None else env
    word = str(value).strip().lower()
    # `on` always logs (a model with no MTP block is refused later, by name). `auto` and
    # `off` log only for a model that has an MTP block: config.json is read for those two.
    drafts = word == "on"
    if word in ("auto", "off"):
        raw = _read_config_json(getattr(args, "model", ""), getattr(args, "model_revision", None))
        drafts = raw is not None and _declares_compress_ratios(raw)
    layout = _serve_layout_of(args, env)
    auto_off = None
    gpu, ep_ranks = "", 1
    if word == "auto":
        drafts = _config_has_mtp_block(raw)
        if drafts and layout.kind not in MTP_LAYOUT_REFUSALS:
            auto_off = _mtp_auto_blocker(args, layout.kind)
            if auto_off is None:
                # The case `MTP_AUTO_MEASURED` is read for. Under EP every rank of a group
                # reads the same family (one node type, `tnd-serve` sets it for every rank)
                # and the same group size, so the ranks resolve alike; the load still agrees
                # the MTP block across the ranks (`GenerationModelRunner._agree_ep_start`).
                gpu = _serve_gpu_family(env)
                ep_ranks = _ep_group_size(args, env) if layout.kind == "ep" else 1
    on, line = mtp_speculative_choice(value, layout.kind, model_drafts=drafts,
                                      auto_off=auto_off, gpu=gpu, ep_ranks=ep_ranks)
    if line:
        logger.info(line)
    # Under expert parallelism the refusals of MTP without a convoy road (a bare
    # TND_V4_MTP=1 without the flag, the ragged forward off) fire in the model runner, after
    # the EP ranks agreed what each holds, on every rank together
    # (`GenerationModelRunner._agree_ep_start`): a refusal here, before the load, would stop
    # one rank alone and leave its peers waiting in their first load collective.
    args.mtp_speculative = on
    return on


def _mtp_prefix_caching(mtp_speculative: bool, prefix_caching: bool,
                        explicit_prefix_caching: bool,
                        spec_slots_available: bool = False) -> bool:
    """The prefix-caching bit once ``--mtp-speculative`` has had its say.

    The MTP speculative state (`V4ForCausalLM._spec_draft`, `_spec_reject`) is
    indexed by a sequence's FIRST block id, which is unique only while no two
    live sequences share a block. Under prefix caching two requests with a
    common prompt prefix share exactly that block, so one sequence's draft and
    reject flag would overwrite the other's. Until that state is keyed per
    request, MTP forces prefix caching OFF (2026-09-16: prefix caching became
    the V4 default, so the `LLM` API's guard alone no longer covered the
    server). Asking for both explicitly is refused, not silently downgraded.
    """
    if not mtp_speculative or not prefix_caching:
        return prefix_caching
    if spec_slots_available:
        # The state is keyed by the engine's per-request index now, which two
        # sequences sharing a prefix block do NOT share. The reason for the
        # refusal is gone, so the pair is allowed.
        return prefix_caching
    if explicit_prefix_caching:
        raise SystemExit(
            "--mtp-speculative cannot run with --prefix-caching on this build: the "
            "speculative state is keyed by a sequence's first block id, which "
            "sequences sharing a cached prefix block would alias. Drop "
            "--prefix-caching.")
    logger.info(
        "[TND-MTP-CONFIG] Speculative decoding: prefix caching OFF -- the MTP state is keyed "
        "by the sequence's first block id, which a shared prefix block would alias")
    return False


def _v4_prefix_cache_opt_in() -> bool:
    """Is prefix caching for DeepSeek-V4 enabled (default ON since 2026-09-11)?

    The COW hazard that forced an opt-IN gate is closed: the straddle carry is
    non-destructive (the shared prefix block's ring is content-addressed by
    per-block seeding and never reset), a carry from a block with missing
    state refuses loudly, and the scheduler fast-forward stays block-aligned
    so no row starts interior to a shared block. Operators can still force
    caching OFF with ``TND_V4_PREFIX_CACHE=0``.
    """
    return os.environ.get(_V4_PREFIX_CACHE_ENV, "1") not in ("0", "false", "False")


def _model_prefix_caching(model, prefix_caching: bool, explicit_prefix_caching: bool) -> bool:
    """The prefix-caching bit once the model has had its say. A model that keeps state a
    prefix-cache hit cannot restore (Qwen3.5/3.6-MoE's linear-attention state:
    ``prefix_caching_refusal``) turns the default off with one log line, and refuses an
    explicit ``--prefix-caching``."""
    why = getattr(model, "prefix_caching_refusal", None)
    if not why or not prefix_caching:
        return prefix_caching
    if explicit_prefix_caching:
        raise SystemExit(f"--prefix-caching cannot serve {type(model).__name__}: {why}. "
                         "Drop --prefix-caching.")
    logger.info("auto-config: prefix caching = off -- %s", why)
    return False


#: The `EngineCore` checkpoint calls the model's step hooks make on the engine they are given.
#: In the served path that is `_tnd_server.Server`.
_STATE_CHECKPOINT_ENGINE_CALLS = ("set_state_checkpoints", "checkpoint_block",
                                  "restore_checkpoint", "release_checkpoint")


def state_checkpoints_off_where_unwired(args, server_cls, env=None) -> str | None:
    """Before the runner is built: turn Qwen3.5/3.6-MoE state checkpoints off
    (``TND_QWEN36_STATE_CHECKPOINTS=0``) when this server will not wire them. The model
    allocates its planes in `allocate_request_state`, before the KV pool is sized (the sessions
    that fit in free memory, `derive_state_checkpoint_planes`). A server that never calls
    `wire_state_checkpoints` would hand those bytes to nothing instead of the pool. The reasons
    are the ones `declare_state_checkpoint_entry` and `wire_state_checkpoints` refuse on: prefix
    caching off, a `_tnd_server` build without the checkpoint calls or batch fields. The KV
    host tier is not one of them: it copies a state checkpoint to host RAM and back with its
    plane (`KVHostTier` ``planes`` space, `TndQwen3XMoeForCausalLM.host_tier_tensors`).
    Returns the reason, or None (nothing set). An operator's value wins. Every other model
    ignores the variable."""
    from tnd.models.qwen3_x_moe import STATE_CHECKPOINTS_ENV
    env = os.environ if env is None else env
    if env.get(STATE_CHECKPOINTS_ENV, "") != "":
        return None
    why = None
    if not getattr(args, "prefix_caching", True):
        why = "prefix caching is off"
    else:
        missing = [n for n in _STATE_CHECKPOINT_ENGINE_CALLS if not hasattr(server_cls, n)]
        if missing or getattr(server_cls, "state_checkpoint_batch_fields", False) is not True:
            why = "this _tnd_server build cannot carry the checkpoint saves and restores"
    if why is None:
        return None
    env[STATE_CHECKPOINTS_ENV] = "0"
    logger.info("state checkpoints: off for this server (%s), so their planes go to the KV pool",
                why)
    return why


def declare_state_checkpoint_entry(model, server_cls) -> str | None:
    """Before `_model_prefix_caching`: tell a model that keeps state checkpoints
    (Qwen3.5/3.6-MoE, `state_checkpoint_planes` > 0) that this entry will wire them, so its
    prefix-caching refusal lifts. Returns why it did not (the refusal then stands), or None.

    Not declared when the server class lacks one of `_STATE_CHECKPOINT_ENGINE_CALLS` or does
    not set `state_checkpoint_batch_fields` (an older `_tnd_server` build: its batches do not
    name the saves and restores, and the model's step hook would refuse the first one).
    The KV host tier does not stop it: the tier copies a checkpoint's plane to host RAM and
    back (`TndQwen3XMoeForCausalLM.host_tier_tensors`), and it is built after this call, from
    the planes this call declares wired. Nothing happens for a model with no checkpoint
    planes: every other model is untouched."""
    if int(getattr(model, "state_checkpoint_planes", 0) or 0) <= 0:
        return None
    declare = getattr(model, "declare_state_checkpoint_entry", None)
    if declare is None:
        return None
    missing = [n for n in _STATE_CHECKPOINT_ENGINE_CALLS if not hasattr(server_cls, n)]
    if missing:
        why = (f"this _tnd_server build has no {', '.join(missing)}; the state checkpoints "
               "cannot reach the C++ engine")
    elif getattr(server_cls, "state_checkpoint_batch_fields", False) is not True:
        why = ("this _tnd_server build's batches do not name the checkpoint saves and "
               "restores (no state_checkpoint_batch_fields); rebuild the server")
    else:
        declare()
        return None
    logger.warning("state checkpoints: prefix caching stays refused -- %s", why)
    return why


def wire_state_checkpoints(server, model, block_size: int, prefix_caching: bool) -> bool:
    """After the Server is built and before it serves: give the C++ engine the model's plane
    count (`set_state_checkpoints`, the one value the model allocated for). From then on the
    scheduler names each step's saves and restores in the batch and the model's step hook
    copies them (H6). Only when prefix caching ended up on and the model's refusal lifted
    (`declare_state_checkpoint_entry`); else the planes stay idle. True: wired."""
    if int(getattr(model, "state_checkpoint_planes", 0) or 0) <= 0:
        return False
    if not prefix_caching or getattr(model, "prefix_caching_refusal", "") is not None:
        logger.info("state checkpoints: %d planes allocated but not wired (prefix caching is off)",
                    model.state_checkpoint_planes)
        return False
    model.attach_state_checkpoint_engine(server, block_size)
    logger.info("state checkpoints: %d planes wired to the server's engine; a prefix-cache hit "
                "restores the linear-attention state at its block", model.state_checkpoint_planes)
    return True


def _resolve_paged_prefill_dependents(
    *,
    has_paged_prefill: bool,
    chunk_budget: int,
    explicit_chunk_budget: bool,
    prefix_caching: bool,
    explicit_prefix_caching: bool,
    model_handles_context_prefill: bool = False,
    v4_prefix_cache: Optional[bool] = None,
) -> tuple[int, bool, list[str]]:
    """Reconcile the two settings that need the FlashInfer paged-prefill runner.

    ``model_handles_context_prefill``: the model attends a prefill row whose
    context is already in the cache by itself (`V4ForCausalLM` runs chunk 2+ of
    a prompt as `prefill_paged(start_pos=...)`). Such a model keeps its chunk
    budget without FlashInfer -- and gets `_CONTEXT_PREFILL_DEFAULT_BUDGET` when
    nobody chose one -- but prefix caching still needs the runner: a cache hit
    shares another request's blocks, and V4's per-block compressor state has
    not been shown to survive that.

    A prefill row carrying cached context (kv_len > q_len) is computed correctly
    only by that runner; every fallback arm is prefix-blind, so model_runner
    raises rather than emit wrong attention, and that raise crosses into the C++
    driver thread. Two settings produce such rows — a chunked prefill budget and
    a prefix-cache fast-forward — so both are decided here, before the socket
    binds.

    An explicitly requested setting that cannot be honoured raises ``SystemExit``:
    silently serving something the operator did not ask for is worse than not
    starting. A setting that only came from a default (or from auto-config) is
    downgraded with a warning instead, so a FlashInfer-less deployment still
    serves.

    ``v4_prefix_cache`` carries the DeepSeek-V4 gate: ``None`` when the served
    model is not a gated V4 runner; otherwise ``_v4_prefix_cache_opt_in()``
    (an opt-OUT helper despite its historical name: True by default, False
    only when the operator sets ``TND_V4_PREFIX_CACHE=0``). ``False`` disables
    prefix caching on request of the operator — the COW hazard that once
    forced it OFF by default is closed (non-destructive carry, content-
    addressed per-block seed, loud refusal on unseeded carry state). An
    explicit ``--prefix-caching`` while opted out is refused rather than
    silently downgraded.

    Returns the effective ``(chunk_budget, prefix_caching, warnings)``.
    """
    warnings: list[str] = []
    # The per-step prefill budget for a model that attends its own chunked rows
    # (DeepSeek-V4): default it when nobody chose one.
    if model_handles_context_prefill:
        if chunk_budget == 0 and not explicit_chunk_budget:
            chunk_budget = _CONTEXT_PREFILL_DEFAULT_BUDGET
            warnings.append(
                f"the model attends its own chunked prefill rows; per-step "
                f"prefill budget defaulted to {chunk_budget} tokens "
                f"(TND_MAX_PREFILL_TOKENS / --max-prefill-tokens to change, "
                f"0 for unchunked)."
            )

    # V4 gate: it alone decides prefix caching even when has_paged_prefill is
    # True through the V4 paged arenas. Ordered before the early return so a
    # default request is downgraded with a V4-specific warning and an explicit
    # one refuses to start.
    if v4_prefix_cache is False and prefix_caching:
        # Only reachable when the operator set TND_V4_PREFIX_CACHE=0 (the
        # default is ON since the COW fix landed 2026-09-11).
        if explicit_prefix_caching:
            raise SystemExit(
                "--prefix-caching was explicitly requested, but "
                "TND_V4_PREFIX_CACHE=0 disables DeepSeek-V4 prefix caching. "
                "Drop the env override to use it (the COW hazard is closed: "
                "the shared prefix ring is content-addressed and never "
                "reset), or drop --prefix-caching."
            )
        warnings.append(
            "DeepSeek-V4 prefix caching disabled by TND_V4_PREFIX_CACHE=0; "
            "prefix-cache hits are recomputed instead. The default is ON "
            "(the COW hazard is closed)."
        )
        prefix_caching = False

    # A model with paged prefill (incl. V4 via its arenas) attends its own
    # chunked/cached rows, so the FlashInfer-required refusals below do not
    # apply -- return with the budget/caching decided above.
    if has_paged_prefill:
        return chunk_budget, prefix_caching, warnings
    # A model that attends its own chunked prefill rows (`handles_context_prefill`)
    # keeps its budget without the FlashInfer runner; only a model that cannot is
    # refused or downgraded here. (The merge of 2026-09-16 had turned this
    # `elif` into a second `if`, so a context-prefill model's kept budget fell
    # into the refusal below -- tests/test_serve_prefill_gate.py caught it.)
    if not model_handles_context_prefill and chunk_budget > 0:
        if explicit_chunk_budget:
            raise SystemExit(
                f"max_prefill_tokens={chunk_budget} was explicitly requested "
                f"through --max-prefill-tokens or TND_MAX_PREFILL_TOKENS, but "
                f"requires the FlashInfer "
                f"paged-prefill backend, which is not available on this "
                f"build/model (unsupported head_dim/page_size, or flashinfer "
                f"not installed). A chunked prefill row would be computed with "
                f"prefix-blind attention. Re-run with --max-prefill-tokens 0, "
                f"or install FlashInfer."
            )
        warnings.append(
            f"auto-config chose max_prefill_tokens={chunk_budget} but the "
            f"FlashInfer paged-prefill runner is unavailable; falling back to "
            f"UNCHUNKED prefill. Pass --max-prefill-tokens explicitly to "
            f"override."
        )
        chunk_budget = 0

    if prefix_caching:
        if explicit_prefix_caching:
            raise SystemExit(
                "--prefix-caching requires the FlashInfer paged-prefill "
                "backend, which is not available on this build/model. A "
                "prefix-cache hit would fast-forward the prompt and leave a "
                "prefill row whose cached context no fallback arm can attend "
                "to. Re-run with --no-prefix-caching, or install FlashInfer."
            )
        warnings.append(
            "Prefix caching is on by default but the FlashInfer paged-prefill "
            "runner is unavailable; a prefix-cache fast-forward produces the "
            "same prefix-blind prefill row. Prefix caching DISABLED."
        )
        prefix_caching = False

    return chunk_budget, prefix_caching, warnings


def fp8_kv_route_line(
    *,
    kv_cache_fp8: bool,
    prefill_runner_attached: bool,
    note: str,
    chunk_budget: int,
    prefix_caching: bool,
) -> tuple[int, str] | None:
    """The startup line that says what ``--kv-cache-dtype fp8_e4m3fn`` did to prefill.

    Returns ``(logging level, message)``, or None when the cache is not fp8 (including a
    model that ignores the flag: DeepSeek-V4 and MLA keep their model dtype).

    Before 2026-11-22 an fp8 cache attached no paged-prefill runner, so prefix caching and
    chunked prefill went OFF and prefill went atomic without a word about the cause. A
    session workload loses every cache hit that way (0.877 hit rate on the Qwen3-30B-A3B
    c32 cell). The runner now attaches when its capability probe passes
    (`model_runner_base._probe_fp8_paged_prefill`); ``note`` is the probe's reason when it
    does not. Call this AFTER `_resolve_paged_prefill_dependents`, with its results.
    """
    if not kv_cache_fp8:
        return None
    if prefill_runner_attached:
        return (logging.INFO,
                "fp8 KV: FlashInfer paged prefill attached (bf16/fp16 query over e4m3 pages, "
                "fa2); prefix caching %s, chunked prefill budget %d (0 = unchunked), "
                "prefill CUDA graph off." % ("ON" if prefix_caching else "OFF", chunk_budget))
    return (logging.WARNING,
            "fp8 KV: FlashInfer paged prefill is NOT attached because %s. Prefix caching OFF, "
            "chunked prefill OFF, atomic prefill forced (unless TND_ATOMIC_PREFILL is set): "
            "every prompt is recomputed in full and a session's cached prefix is lost. Serve "
            "--kv-cache-dtype auto, or fix the probe." % (note or "no reason was recorded"))


def _fp8_kv_in_use(runner) -> bool:
    """True when the runner's KV cache is the generic paged cache stored in fp8.

    A model that owns its arenas (DeepSeek-V4.1: ``kv_spec.model_owned``) keeps a one-block
    handle that records the requested dtype but stores nothing in it, so it does not count."""
    import torch
    kvc = getattr(runner, "kv_cache", None)
    return (getattr(kvc, "dtype", None) is torch.float8_e4m3fn
            and not getattr(getattr(runner, "kv_spec", None), "model_owned", False))


def fp8_kv_pool_line(*, pool_tokens: int, pool_bytes: int, kv_itemsize: int,
                     model_itemsize: int, model_dtype: str) -> str:
    """The startup line with the fp8 pool the sizer resolved: tokens, bytes, and the
    tokens the same bytes would hold in the model dtype. The sizer prices the fp8 lanes at
    their own element size (`tnd.kv_spec.dense_cache_spec`), so the ratio is
    ``model_itemsize / kv_itemsize`` (2.0 for bf16)."""
    per_token = pool_bytes // max(1, pool_tokens)
    return ("fp8 KV pool: %d tokens, %d B/token, %.2f GiB; the same bytes hold %d tokens in %s"
            % (pool_tokens, per_token, pool_bytes / 2**30,
               pool_tokens * kv_itemsize // max(1, model_itemsize), model_dtype))


#: Architectures whose KV auto-config may store as fp8 e4m3 (`auto_kv_cache_dtype`). The evidence
#: is external and Hopper-only: vLLM issue 66590 (vLLM 0.32.0, Qwen3-8B, 1x H100, c256:
#: 6,595 -> 8,726 tok/s with fp8 KV, +32 %; TPOT p50 32.6 -> 25.8 ms) and vLLM's TurboQuant blog
#: (2026-05-11, Qwen3-30B-A3B, 2x H100: fp8 KV matches bf16 throughput at 2x the KV capacity).
#: UNMEASURED in TND. Gate: `qwen3moe-auto-h200` with and without `--kv-cache-dtype auto`;
#: requests/min must rise at c64-c256 and the turn-matched probes must not fall.
#: EMPTY since 2026-11-24 until that gate is measured: with Qwen3-MoE listed, auto-config switched
#: Qwen3-30B-A3B on 1x H200 to fp8, the pool doubled (814,646 -> 1,629,292 tokens), the row cap
#: rose 665 -> 1,024, and the 1,024-row decode graph failed to capture ( and
#:). The references in our contracts run bf16 KV (`--kv-cache-dtype auto`). Add an
#: architecture back only with the A/B's numbers in this comment.
FP8_KV_AUTO_ARCHITECTURES: tuple = ()

#: Compute-capability majors the fp8 KV choice applies to: Hopper (sm_90), where the evidence
#: above was measured. Ampere is out on a TND measurement: A100 / TinyLlama, 2026-07-02, fp8 KV
#: with the paged-prefill runner attached (as the code now does) against fp8 KV without it: steady
#: 993 -> 683 tok/s (-31 %), greedy agreement 81.25 -> 71.88 %, because cold prompt rows read the
#: e4m3 pages (`model_runner_base`, the paged-prefill comment). Blackwell is UNMEASURED.
FP8_KV_AUTO_CC_MAJORS = ("9",)


def _ngram_spec_tokens(args) -> int:
    """The n-gram draft length the verify step would read the cache with; 0 when n-gram
    speculation is off (or MTP owns the draft). `fp8_kv_refusal` takes it."""
    if getattr(args, "ngram_speculative", False) and not _mtp_on(args):
        return int(getattr(args, "spec_tokens", 0) or 0)
    return 0


def auto_kv_cache_dtype(hf, *, cc: str, pool_tokens: int, kv_bytes_per_token: int, rows: int,
                        seq_len: int, ngram_spec_tokens: int = 0, ranks: int = 1,
                        probe: Callable[[], Optional[str]] = lambda: None) -> tuple[str, str]:
    """``(kv_cache_dtype, reason)``: what auto-config stores the KV cache as, and why.

    ``fp8_e4m3fn`` only when every condition holds, checked in this order; else ``auto``
    (the model dtype) with the first condition that failed:

    1. `fp8_kv_refusal` has nothing against it (gpt-oss, ``--ngram-speculative``).
    2. The checkpoint's architecture is in `FP8_KV_AUTO_ARCHITECTURES`.
    3. The GPU's compute-capability major is in `FP8_KV_AUTO_CC_MAJORS`.
    4. One rank (``ranks`` = the widest of the EP and TP worlds): fp8 KV across ranks is
       UNMEASURED.
    5. The KV pool, not the row cap, limits resident sequences: the bf16 pool
       (``pool_tokens``) holds fewer tokens than ``rows`` x ``seq_len``. ``rows`` is the row
       cap auto-config would run without a KV limit (the operator's ``--max-num-seqs``, else
       the declared sessions, else the CSR limit of 1,024). ``seq_len`` is the operator's
       ``--expected-seq-len``, else the 1,225 tokens a run measured a row cap against. When
       the pool already holds that, fp8 adds no resident sequence and is not worth its loss.
    6. ``probe()`` returns None: FlashInfer's fp8 paged prefill runs on this GPU. Without it
       the serve gate would turn prefix caching off and a session workload would lose every
       cache hit. It runs last, so no other model pays for it.

    No constant here is a threshold: condition 5 compares two quantities auto-config already
    derives. An explicit ``--kv-cache-dtype`` never reaches this function."""
    from tnd.kv_spec import fp8_kv_refusal
    refusal = fp8_kv_refusal(hf, ngram_spec_tokens=ngram_spec_tokens)
    if refusal is not None:
        return "auto", refusal
    archs = tuple(getattr(hf, "architectures", None) or ())
    if not any(a in FP8_KV_AUTO_ARCHITECTURES for a in archs):
        return "auto", (f"{', '.join(archs) or 'this architecture'} is not in "
                        f"FP8_KV_AUTO_ARCHITECTURES {FP8_KV_AUTO_ARCHITECTURES}: no fp8 KV "
                        f"measurement backs it")
    if str(cc).split(".")[0] not in FP8_KV_AUTO_CC_MAJORS:
        return "auto", (f"cc {cc} is not Hopper: the fp8 KV evidence is sm_90 only (A100 "
                        f"measured a loss, Blackwell is UNMEASURED)")
    if int(ranks) > 1:
        return "auto", f"{int(ranks)} ranks (EP/TP): fp8 KV across ranks is UNMEASURED"
    if pool_tokens <= 0:
        return "auto", "no KV pool estimate to compare against"
    need = int(rows) * int(seq_len)
    if pool_tokens >= need:
        return "auto", (f"the bf16 pool (~{pool_tokens} tokens at {kv_bytes_per_token} B/token) "
                        f"already holds {rows} rows x {seq_len} tokens = {need}: fp8 would add "
                        f"no resident sequence")
    why = probe()
    if why is not None:
        return "auto", (f"FlashInfer's fp8 paged-prefill probe failed on this GPU ({why}); "
                        f"fp8 KV would turn prefix caching off")
    return "fp8_e4m3fn", (
        f"the bf16 pool (~{pool_tokens} tokens at {kv_bytes_per_token} B/token) holds "
        f"{pool_tokens // max(1, int(seq_len))} of {rows} rows at {seq_len} tokens, so the KV pool, "
        f"not the row cap, limits resident sequences; e4m3 stores {kv_bytes_per_token // 2} "
        f"B/token and the same bytes hold ~{2 * pool_tokens} tokens. Evidence: vLLM issue 66590 "
        f"(Qwen3-8B, 1x H100, c256, +32 % tok/s) and vLLM's TurboQuant blog (Qwen3-30B-A3B, "
        f"2x H100, bf16 speed at 2x capacity); UNMEASURED in TND. "  # plan-2026-11-15 section 9, F6
        f"Scales stay 1.0 unless --calibrate-kv")


def _fp8_paged_prefill_verdict(hf, args) -> Optional[str]:
    """Run the runner's own fp8 paged-prefill probe (`model_runner_base._probe_fp8_paged_prefill`)
    on this GPU before the weights load. None = it works; else why not.

    The runner runs the same probe after the load and, on a failure, leaves the paged-prefill
    runner off, which turns prefix caching off. Running it first lets auto-config keep bf16
    instead. Same inputs as the runner: the attention geometry from ``config.json``, the block
    size this server resolves for a non-V4 model (16 unless given), the model dtype the loader
    resolves. A (head_dim, block) pair FlashInfer is not routed for counts as a failure."""
    try:
        import torch
        from tnd.flashinfer_attention import FLASHINFER_SUPPORTED, flashinfer_available
        from tnd.model_loader import _resolve_dtype
        from tnd.model_runner_base import _probe_fp8_paged_prefill
    except Exception as e:  # noqa: BLE001 -- a verdict, never a reason to stop serving
        return f"{type(e).__name__}: {e}"
    nq = int(getattr(hf, "num_attention_heads", 0) or 0)
    nkv = int(getattr(hf, "num_key_value_heads", None) or nq)
    hd = int(getattr(hf, "head_dim", 0) or (getattr(hf, "hidden_size", 0) or 0) // max(1, nq))
    bs = int(getattr(args, "block_size", None) or 16)
    if not flashinfer_available():
        return "FlashInfer is not importable"
    if (hd, bs) not in FLASHINFER_SUPPORTED:
        return f"(head_dim {hd}, block {bs}) is not a FlashInfer pair this engine routes"
    # The probe runs FlashInfer's paged prefill. With no nvcc and no prebuilt kernel it
    # would try to compile one, and the failure would read as a bf16 decision: refuse
    # here instead (`KernelUnavailable`), outside the try below.
    from tnd import flashinfer_toolchain
    flashinfer_toolchain.require_kernels()
    try:
        dtype = _resolve_dtype(getattr(args, "dtype", "auto") or "auto", hf)
        return _probe_fp8_paged_prefill(num_qo_heads=nq, num_kv_heads=nkv, head_dim=hd,
                                        block_size=bs, model_dtype=dtype,
                                        device=getattr(args, "device", "cuda") or "cuda")
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"
    finally:
        torch.cuda.empty_cache()


def _available_kernels() -> set:
    """Which accelerated kernels this build actually exports.

    Presence is checked against the loaded ops library, never assumed from the
    architecture: a DEB built for the wrong arch still exposes the symbol but
    would fall back at runtime, and a build flag left OFF exposes nothing. This
    repo has voided a published benchmark to exactly that confusion.
    """
    have = set()
    try:
        import torch
        ops = getattr(torch.ops, "tnd_paged", None)
        for name in ("int8_w8a8_linear", "marlin_w4a16_linear",
                     "fp8_w8a8_linear_sm90", "fp8_w8a8_linear"):
            if ops is not None and hasattr(ops, name):
                have.add(name)
    except Exception:
        pass
    return have


def _auto_quantization(prof: dict, weight_bytes: int):
    """Pick the weight/activation format for this (device, model) pair.

    The decision is whether decode is weight-bandwidth bound, which depends on
    BOTH the device bandwidth and the model's weight footprint — not on the
    architecture name. Measured anchors: A100-40 @1,555 GB/s with 15.2 GB of
    fp16 weights -> INT8 +21.7%; H100-80 @3,350 GB/s, same model -> INT8 -2.1%.
    INT8 also costs a measured +3.06% perplexity, so it must never be enabled
    where it does not buy throughput.
    """
    bw = prof.get("bandwidth_gbs") or 0.0
    have = _available_kernels()
    cc = prof.get("cc", "0.0")

    # Time to stream the weights once, versus a nominal decode-step budget.
    # Bandwidth-bound decode is what quantization actually attacks.
    weight_ms = (weight_bytes / 1e9) / max(bw, 1.0) * 1e3 if bw else 0.0

    if bw and bw >= _BW_QUANT_THRESHOLD_GBS:
        logger.info("auto-config: quantization=off (%.0f GB/s >= %.0f; weight stream "
                    "%.1f ms/step is not the limiter. INT8 measured -2.1%% on H100 "
                    "and costs +3.06%% perplexity)", bw, _BW_QUANT_THRESHOLD_GBS, weight_ms)
        # Hopper-class: report whether this build has the sm_90 FP8 path. The name
        # tested here is the one _available_kernels() inserts. It used to test
        # "fp8_gemm_sm90", a name nothing inserts, so the first branch could never
        # run and every Hopper build logged "no Hopper FP8 in this build" even
        # when the op was present (plan defect D5).
        if cc.startswith("9") and "fp8_w8a8_linear_sm90" in have:
            logger.info("auto-config: kernels -> fp8_w8a8_linear_sm90 available on cc %s; "
                        "FP8 is the Hopper-native currency", cc)
        elif cc.startswith("9"):
            logger.info("auto-config: kernels -> no Hopper FP8 in this build "
                        "(fp8_w8a8_linear_sm90 absent); running Ampere-class kernels on cc %s", cc)
        return None

    if "int8_w8a8_linear" in have:
        logger.info("auto-config: quantization=int8_w8a8 (%.0f GB/s < %.0f, weight stream "
                    "%.1f ms/step dominates; measured +21.7%% on A100 for +3.06%% perplexity)",
                    bw, _BW_QUANT_THRESHOLD_GBS, weight_ms)
        return "int8_w8a8"

    logger.info("auto-config: quantization=off (device is bandwidth bound at %.0f GB/s "
                "but this build exports no int8_w8a8_linear)", bw)
    return None


def _pool_budget_share(args, vram_bytes: int, *, engine_share: bool = False) -> tuple[float, str]:
    """``(share, why)``: the fraction of the card `_estimate_pool_tokens` budgets for the
    KV pool's weights-plus-pool, and the rule that chose it.

    The measured pool is not sized by ``gpu_memory_utilization`` alone. `Grower.settle`
    maps free memory down to one prompt step's margin once the graphs are captured, and
    keeps the GPU share outside ``gpu_memory_utilization`` free only when the operator
    set it or EP/TP allocate after startup (`kv_growth_keeps_util_share`). Same rule here,
    called not copied. Where the growth keeps no share, the share is the whole card.

    gpt-oss-120b on one 80 GB H100: the share kept at
    0.891 estimated 73,779 tokens at start, and the same process then measured 213,504.

    Without ``engine_share`` (the V4 branches) it stays the flat 0.85 or the operator's
    value, bit for bit: their row caps are measured against it."""
    util = getattr(args, "gpu_memory_utilization", None)
    if not engine_share:
        return float(util or 0.85), "flat 0.85" if util is None else "operator's util"
    from tnd.config import default_gpu_memory_utilization
    from tnd.kv_growth import kv_growth_keeps_util_share
    keep, why = kv_growth_keeps_util_share(args)
    if not keep:
        return 1.0, f"KV growth keeps no share of the card free ({why})"
    if util is None:
        util = default_gpu_memory_utilization(vram_bytes)
    return float(util or 0.85), f"KV growth keeps the rest of the card free ({why})"


#: The share of the card the estimate leaves for what the runner measures later (the CUDA
#: context, the graph captures, the FlashInfer workspace, the allocator cache, one prompt step's
#: margin), on the engine-share branch. Two H100 80 GB starts that kept no share of the card:
#: gpt-oss-120b left 3.81 GiB = 4.8 % of the card; Qwen3.6-35B-A3B
#: (DEB) left 79.22 - 64.56 - 7.19 - 3.55 = 3.92 GiB = 4.95 %.
#: 0.051 is the larger one rounded up, so the estimate stays under both measured pools: Qwen3.6
#: 182,964 tokens against 183,136 (-0.1 %), gpt-oss 210,091 against 213,504 (-1.6 %). The earlier
#: 0.06 gave Qwen3.6 about 145,600 (-20.5 %). UNMEASURED on any other card: a B200 or an A100
#: start is a third point.
ENGINE_SHARE_HEADROOM_FRACTION = 0.051


def _estimate_pool_tokens(args, weight_bytes: int, kv_bytes_per_token: int,
                          vram_bytes: int, *, engine_share: bool = False) -> int:
    """KV pool size BEFORE the runner exists (the real probe is post-load).

    Mirrors the budget rule the runner's measurement ends on, closely enough to
    size the row cap; the engine still auto-sizes the real pool afterwards.

    ``engine_share``: take the share the engine will use (`_pool_budget_share`) instead
    of a flat 0.85. Only the generic (non-V4) branch asks for it: the V4 branches keep
    0.85 so their measured row caps do not move.

    Arithmetic, gpt-oss-120b on one 80 GB H100 (weights 60.77 GiB from the checkpoint
    headers, 73,728 B/token): (85.08e9 - 65.25e9 - 5.10e9) / 73,728 = 199,706 tokens,
    against 213,504 measured at start (-6.5 %). The headroom stays the stand-in for what
    startup measures later (the CUDA context, the weights' repack beyond their headers,
    the graph setup and one prompt step's margin); gpt-oss left 3.81 GiB of that kind
    against the 4.75 GiB assumed here, so the estimate stays on the low side.
    """
    share, _why = _pool_budget_share(args, vram_bytes, engine_share=engine_share)
    budget = vram_bytes * share
    # FI workspace + graph pool + activations. The engine-share branch uses the fraction two
    # measured starts give (`ENGINE_SHARE_HEADROOM_FRACTION`); the V4 branches keep 0.06 so
    # their measured row caps do not move.
    frac = ENGINE_SHARE_HEADROOM_FRACTION if engine_share else 0.06
    headroom = max(2.0e9, frac * vram_bytes)
    for_kv = budget - weight_bytes - headroom
    if for_kv <= 0 or kv_bytes_per_token <= 0:
        return 0
    return int(for_kv // kv_bytes_per_token)


#: ``--quantization`` values that convert the weights after the full 16-bit load
#: (`model_loader.load_model`: `_convert_linears_to_fp8` / `_w4a16` / `_int8` run once every
#: weight is resident), so the load peak is the bf16 size (audit AC-2).
_ONLINE_QUANTIZATION = ("fp8_e4m3fn", "w4a16", "int8_w8a8")


def _dense_pool_bound_tokens(args, pool_tokens: int, *, weight_src: str,
                             block_size: int) -> tuple[int | None, str]:
    """``(tokens, why)``: the KV pool the generic (dense) branch hands the per-sequence cap,
    or ``(None, why)`` when it hands none. ``why`` is empty when there is no pool.

    The V4 and V4.1 branches leave their priced pool on ``args._auto_pool_tokens``, and
    `per_seq_cap_blocks` bounds the cap by it (`config._default_max_blocks_per_seq`). The
    dense branch left nothing there, so the cap stayed at the declared window however small
    the pool. On a 12 GB RTX 5070 (2026-12-17, DEB run1514) Llama-3.2-3B kept 131,072 tokens
    against an estimate of 34,170, and Qwen3-4B kept 40,960 against 15,594 and started with
    11,648. The start-up probe pool (`_walk_context`) and every per-sequence shape follow the
    cap, so both starts died. `--max-blocks-per-seq 1576` let both serve.

    Two rules decide the value:

    * The pool is handed over only when the estimate is per GPU, by the rule
      `_refuse_unless_pool_fits` refuses by: weights from the checkpoint headers, and no
      tensor parallelism. Under TP this branch counts the dense weights and the KV per token
      whole on each rank, so its pool is too low for a cap. The dense formula over-counts a
      grouped-attention model the same way.
    * Never below the engine's floor pool (``config._AUTO_BLOCKS_FLOOR`` blocks). The engine
      raises a smaller pool to the floor and starts (`compute_auto_num_gpu_blocks`), so a
      sequence of that length fits the pool it really builds.

    An operator's ``--max-blocks-per-seq`` still wins: `per_seq_cap_blocks` returns it and
    reads no pool.
    """
    from tnd.config import _AUTO_BLOCKS_FLOOR, tp_world_size
    if pool_tokens <= 0:
        return None, ""
    tp = max(int(getattr(args, "tensor_parallel_size", 1) or 1), tp_world_size())
    if tp > 1 or weight_src != "checkpoint headers":
        return None, ("it does not bound the cap: " + (
            "TP shards the weights and the KV this count keeps whole" if tp > 1 else
            "the weights are the dense formula's, not the checkpoint's"))
    floor = _AUTO_BLOCKS_FLOOR * int(block_size)
    bound = max(int(pool_tokens), floor)
    return bound, (f"the cap is bounded by {bound} tokens"
                   + (f" (raised to the engine's floor pool, {_AUTO_BLOCKS_FLOOR} blocks)"
                      if bound > pool_tokens else "")
                   + "; --max-blocks-per-seq overrides it")


def _refuse_unless_pool_fits(args, *, pool_tokens: int, weight_bytes: int, weight_src: str,
                             kv_bytes_per_token: int, vram_bytes: int, gpu_name: str,
                             held_back_bytes: int = 0) -> None:
    """Stop before the load when the model cannot hold the smallest pool the engine starts
    with on the whole card (audit AC-1). Raises ``SystemExit`` with the numbers; returns
    otherwise.

    The floor is the engine's own: ``_AUTO_BLOCKS_FLOOR`` (512) blocks of ``--block-size``
    tokens (`tnd.config.compute_auto_num_gpu_blocks` raises the pool to it). Before this check
    the generic branch skipped the row cap when the pool came out at 0, the load began, and the
    run ended in a CUDA out-of-memory traceback: Qwen3-8B (16.38e9 B) on a 16 GB RTX 5080.

    ``pool_tokens`` is the estimate at the budget share (`_pool_budget_share`). Below the floor
    it only means the share is tight. The engine's contract for that case
    (``config._AUTO_BLOCKS_FLOOR``) is to raise the pool to the floor and boot, failing only
    under ``TND_REQUIRE_KV_POOL=1``. So the refusal reads the whole card instead, as
    ``tnd-serve`` does (``csrc/serve_auto/serving_profile.cpp:check_fit``): card - weights -
    ``held_back_bytes`` (a window ring or a linear-attention state the pool does not get) -
    headroom. When the whole card holds the floor pool, the shortfall comes from the share (an
    operator's ``--gpu-memory-utilization``, or EP/TP keeping the rest free), and it warns.

    It refuses only on numbers it can stand behind:

    * the weights come from the checkpoint's safetensors headers. The dense formula (the
      fallback when the checkpoint is not on disk yet) counts four square attention matrices
      and over-counts a grouped-attention model, so it only warns; ``tnd-serve`` has already
      checked the fit from config.json;
    * no tensor parallelism: `_generic_pool_weight_bytes` counts the dense half whole on every
      rank, which over-counts a TP shard.
    """
    from tnd.config import _AUTO_BLOCKS_FLOOR, tp_world_size
    block = int(getattr(args, "block_size", None) or 16)
    floor_tokens = _AUTO_BLOCKS_FLOOR * block
    if pool_tokens >= floor_tokens or kv_bytes_per_token <= 0:
        return
    tp = max(int(getattr(args, "tensor_parallel_size", 1) or 1), tp_world_size())
    headroom = max(2.0e9, ENGINE_SHARE_HEADROOM_FRACTION * vram_bytes)
    whole_for_kv = vram_bytes - weight_bytes - held_back_bytes - headroom
    whole_tokens = max(0, int(whole_for_kv // kv_bytes_per_token))
    need = floor_tokens * kv_bytes_per_token
    floor_text = (f"the engine starts with at least {_AUTO_BLOCKS_FLOOR} blocks x {block} tokens "
                  f"= {floor_tokens} tokens ({need / 1e9:.2f} GB at {kv_bytes_per_token} B/token)")
    if whole_tokens >= floor_tokens:
        share, share_why = _pool_budget_share(args, vram_bytes, engine_share=True)
        util = getattr(args, "gpu_memory_utilization", None)
        logger.warning(
            "auto-config: the KV pool estimate at the budget share %.3f of the card (%s) is "
            "about %d tokens, below the engine's floor: %s. Not refused: the whole %.2f GB card "
            "leaves about %d tokens after the weights and the headroom, so the engine raises "
            "the pool to the floor and starts (TND_REQUIRE_KV_POOL=1 makes it fail instead)%s",
            share, share_why, pool_tokens, floor_text, vram_bytes / 1e9, whole_tokens,
            f"; --gpu-memory-utilization {util} sets the share" if util is not None else "")
        return
    held = (f" - held outside the pool {held_back_bytes / 1e9:.2f} GB" if held_back_bytes > 0
            else "")
    numbers = (f"the whole card {vram_bytes / 1e9:.2f} GB - weights {weight_bytes / 1e9:.2f} GB "
               f"({weight_src}){held} - headroom {headroom / 1e9:.2f} GB (max(2 GB, "
               f"{ENGINE_SHARE_HEADROOM_FRACTION:.1%} of the card)) leaves about {whole_tokens} "
               f"tokens of KV; {floor_text}")
    if weight_src != "checkpoint headers" or tp > 1:
        logger.warning("auto-config: the KV pool estimate is below the engine's floor: %s. Not "
                       "refused here (%s); the engine checks the real pool after load",
                       numbers, "TP shards the weights this count keeps whole" if tp > 1
                       else "the weights are the dense formula's, not the checkpoint's")
        return
    msg = (f"auto-config: refused -- {args.model} does not fit one {gpu_name}: {numbers}. "
           "Layouts tried: this process on one GPU. tnd-serve chooses tensor parallelism on "
           "2 or more GPUs outside H100 / H200 / B200 / B300 when no single GPU holds the "
           "model; launched without it, pass --tensor-parallel-size N.")
    quant = getattr(args, "quantization", None)
    if quant in _ONLINE_QUANTIZATION:
        msg += (f" --quantization {quant} does not lower this: online quantization converts the "
                "weights after the full bf16 load, so the peak is the bf16 size.")
    msg += " Use a GPU with more memory or a smaller model."
    raise SystemExit(msg)


_EXPERT_TENSOR = re.compile(r"\.experts\.\d+\.")


def _weight_bytes_per_gpu(headers, ep_size: int = 1, include_mtp: bool = False,
                          drop_prefixes: tuple = ()) -> int:
    """Bytes of weights ONE GPU holds, from safetensors headers (one dict per file).

    Each tensor's size is its byte range in the file (``data_offsets``), so fp8,
    fp4 and their scales count at their real width. Routed-expert tensors
    (``...experts.<i>....``) are split over the expert-parallel ranks; everything
    else is replicated. ``mtp.*`` tensors load only under `TND_V4_MTP=1`.

    ``drop_prefixes``: tensor-name prefixes the loader drops with a count
    (`model_loader.dropped_tensor_prefixes`): Qwen3.6-35B-A3B's vision tower
    ``model.visual.`` and its MTP layer. They are never on the GPU, so they are not
    counted, whatever ``include_mtp`` says.

    An HF block-FP8 weight (an ``F8_E4M3`` tensor with a ``<name>_scale_inv``
    sibling) is counted at the width the loader gives it on the GPU, not its file
    width. The loader keeps it e4m3 only on the resident paths: routed experts
    unless ``TND_EXPERT_FP8_RESIDENT=0`` (`config.expert_fp8_resident_for`), dense
    linears only under ``TND_DENSE_FP8_RESIDENT=1``. Every other one is
    dequantized to bf16, 2 bytes per element. On Qwen3.6-35B-A3B-FP8 the dense
    FP8 weights are about 2.2 B elements (34.45 B e4m3 in the checkpoint minus
    32.2 B in the routed experts, from the Hugging Face metadata), so counting them
    at file width sized the KV pool about 2.2 GB larger than the card holds.
    DeepSeek-V4's ``.scale`` companions do not match this rule; its count is unchanged.
    """
    from tnd.config import dense_fp8_resident, expert_fp8_resident_env
    experts_dequantized = expert_fp8_resident_env() is False
    dense_dequantized = not dense_fp8_resident()
    # A weight and its scale can sit in different shard files.
    all_names = {n for header in headers for n in header}
    dense = experts = 0
    drop = tuple(drop_prefixes)
    for header in headers:
        for name, t in header.items():
            if name == "__metadata__" or (name.startswith("mtp") and not include_mtp):
                continue
            if drop and name.startswith(drop):
                continue
            b = int(t["data_offsets"][1]) - int(t["data_offsets"][0])
            is_expert = bool(_EXPERT_TENSOR.search(name))
            if (t.get("dtype") == "F8_E4M3" and f"{name}_scale_inv" in all_names
                    and (experts_dequantized if is_expert else dense_dequantized)):
                b *= 2      # e4m3 on disk, bf16 on the GPU after `_materialize_weight`
            if is_expert:
                experts += b
            else:
                dense += b
    return dense + experts // max(1, int(ep_size))


def _checkpoint_weight_bytes(model: str, revision, ep_size: int = 1,
                             drop_prefixes: tuple = ()) -> int | None:
    """Per-GPU weight bytes of a safetensors checkpoint already on disk (a local
    directory or the Hugging Face cache), read from the file headers alone --
    no tensor data is read. None when the checkpoint is not found locally.
    ``drop_prefixes``: the tensors the loader drops (`_weight_bytes_per_gpu`)."""
    import glob
    import struct
    try:
        path = model
        if not os.path.isdir(path):
            from huggingface_hub import snapshot_download
            path = snapshot_download(model, revision=revision, local_files_only=True,
                                     allow_patterns=["*.safetensors", "*.json"])
        files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
        headers = []
        for f in files:
            with open(f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                headers.append(json.loads(fh.read(n)))
    except Exception as e:  # noqa: BLE001 -- an estimate, never a reason to stop serving
        logger.info("auto-config: checkpoint headers unreadable (%s)", e)
        return None
    if not headers:
        return None
    return _weight_bytes_per_gpu(headers, ep_size,
                                 include_mtp=os.environ.get("TND_V4_MTP") == "1",
                                 drop_prefixes=drop_prefixes)


def _generic_pool_weight_bytes(args, dense_estimate: int, drop_prefixes: tuple = ()) -> tuple:
    """Per-GPU weight bytes for sizing a non-V4 model's KV pool, and where they came from.

    The checkpoint's safetensors headers when they are on disk (the rule the V4
    branch uses), else the dense formula ``dense_estimate``. The formula counts four
    square attention matrices and a gated MLP per layer. It knows nothing of grouped
    attention, expert tensors or 4-bit weights: for gpt-oss-120b it gives 6.5 GB where
    the checkpoint holds about 61 GB of 4-bit experts alone, so the cap came out near
    671 rows against a pool of well under 100 (plan defect D8, arithmetic from the
    code, not a run).

    Routed-expert tensors are split over the expert-parallel / tensor-parallel ranks as
    in the V4 branch; the dense half is counted whole, which only ever asks for fewer
    rows. Fused expert tensors with no per-expert index (gpt-oss) are counted whole
    too, for the same reason.

    ``drop_prefixes``: the tensors the loader drops for this architecture
    (`model_loader.dropped_tensor_prefixes`). Qwen3.6-35B-A3B on one H100 counted its vision
    tower and MTP layer (2.58 GB, from the plan's lane F4, not re-measured here) as
    resident weights, so the pool came out that much too small.
    """
    from tnd.config import ep_world_size, tp_world_size
    ep = max(int(getattr(args, "expert_parallel_size", 1) or 1), ep_world_size())
    tp = max(int(getattr(args, "tensor_parallel_size", 1) or 1), tp_world_size())
    measured = _checkpoint_weight_bytes(args.model, getattr(args, "model_revision", None),
                                        max(ep, tp), drop_prefixes)
    if measured:
        return measured, "checkpoint headers"
    return dense_estimate, "dense formula, checkpoint not on disk"


def _graph_bucket_at_most(rows: int) -> int:
    """The largest default CUDA-graph decode bucket <= ``rows`` (at least 1).

    A cap ON a bucket keeps every decode batch on a captured graph, and under
    the EP convoy it is required: the 1-token forward of a prefill-bearing step
    pads to ``max_num_seqs`` and replays only when that is an exact bucket
    (`V4ForCausalLM._decode_pad` / `_lockstep_single_graph`)."""
    from tnd.cuda_graph import _DEFAULT_BUCKETS
    fit = [b for b in _DEFAULT_BUCKETS if b <= rows]
    return int(fit[-1]) if fit else 1


#: DeepSeek-V4's tensor-parallel knobs: the env var, what the DEFAULT does, and the run that
#: chose it. Each default is the measured side of an A/B on 4xB200 at TP=4 against the
#: `v4-flash-b300` swebench payload. `_log_v4_tp_knobs` prints them so a run says what it
#: chose, and an operator who sets one sees that it overrode a measurement.
_V4_TP_KNOBS = (
    ("TND_V4_TP_INDEX_HEADS", "0",
     "the indexer scores this rank's rows with all 64 heads and gathers ids (P1: "
     "+13.9 % total tok/s per GPU at c64); =1 restores the head shard with an all-reduced score"),
    ("TND_V4_TP_DECODE_SP", "0",
     "decode steps take the all-reduce form, two collectives a layer (D1: ITL p50 -1.3 ms at "
     "every concurrency); =1 restores sequence parallelism's four"),
    ("TND_V4_TP_DPA", "0",
     "attention is sharded, not data-parallel (A1 measured +2.3 / +1.5 / -1.0 / +0.8 % at "
     "c8-c64, inside the run spread, so it is not a default); =1 turns data-parallel attention on"),
    ("TND_V4_TP_MOE_COMPACT", "0",
     "the fused MoE kernel takes every row (P3 closed: the routed region is already 0.33x its "
     "TP=1 time, so compaction could recover at most 5 ms of a 181 ms chunk); =1 compacts, eager only"),
    ("TND_PREFILL_ITL_TARGET_MS", "",
     "unset: the serve loop derives the depth cap's target as 21 x its decode step; a fixed "
     "target also drives the bucket budget (S3: at 120 ms the c8 cell cost +27 % wall); =0 "
     "turns both off"),
)


def _log_v4_tp_knobs(tp: int) -> None:
    """Say which tensor-parallel knobs this V4 run uses and which the operator changed.

    Auto-config sets none of them: every default here is already the measured side, so a
    silent change would be the defect this logging exists to catch."""
    kept, overridden = [], []
    for name, default, why in _V4_TP_KNOBS:
        raw = os.environ.get(name, "").strip()
        # An explicit value that does what the default does is not an override: "0" for a
        # flag whose default is "0". The ITL target's "0" is an override: unset, the serve
        # loop derives a target (`serve_loop.cpp`); "0" turns that off.
        same = not raw or raw == default
        if same:
            kept.append(f"{name}={raw or default or 'unset'}")
        else:
            overridden.append(f"{name}={raw} ({why})")
    logger.info("auto-config: DeepSeek-V4 at TP=%d keeps its measured defaults: %s",
                tp, ", ".join(kept) if kept else "none")
    if overridden:
        logger.warning("auto-config: DeepSeek-V4 at TP=%d runs with a knob the operator "
                       "changed from the measured default: %s", tp, "; ".join(overridden))


def _v4_plane_store_bytes(hf, args, block_size: int, rows: int) -> int:
    """Bytes of V4-Flash's window plane store at ``rows`` running rows, from the same counts
    `_v4_window_planes` will publish. The step's token cap is what `_apply_auto_config`
    leaves it at: the flag's value, or twice the prefill budget when that is too small to
    hold the chunk and the decode rows. A smaller cap given later only shrinks the store.

    ``plane_pool_bytes`` is the model's own size function. The store holds one window row per
    decoder layer (plus the MTP block's under ``TND_V4_MTP=1``): the row count
    `v4_kv_bytes_per_block_from_config` drops from the per-block cost when planes are on. With
    W6 (index state kept only at resume points) it also holds the CSA compressor state the
    per-block cost no longer prices."""
    from tnd.models.deepseek_v4_paged_window import plane_pool_bytes
    from tnd.models.deepseek_v4_runner import v4_cache_spec_from_config
    spec = v4_cache_spec_from_config(hf, block_size)
    if spec is None:
        return 0
    window = spec.lane("window")      # the plane store holds this lane's rows
    prefill = (getattr(args, "max_prefill_tokens", None)
               or int(os.environ.get("TND_MAX_PREFILL_TOKENS") or _V4_PREFILL_DEFAULT_BUDGET))
    batched = int(getattr(args, "max_num_batched_tokens", 0) or 0)
    if batched < prefill + rows:
        batched = 2 * prefill
    planes, stages, _ = _v4_plane_counts(
        rows, batched, block_size, expected_sessions=_rank_sessions_of(args)[0])
    # W6: the CSA compressor state rides on the planes when the spec says so
    # (`state_planes_engaged`): 322,560 B a plane on V4-Flash.
    state = [ln for ln in spec.lanes if ln.space == "planes" and ln.ratio == 0]
    return plane_pool_bytes(planes, stages, block_size, window.layers,
                            int(window.bytes_per_entry), lane=window, state_lanes=state)


def _apply_auto_config(args, *, explicit_max_num_seqs: bool = False) -> None:
    """Derive max_num_seqs / chunk budget / quantization / KV storage dtype from the target GPU.

    Logs every decision with the measurement that motivates it. Explicit
    operator flags always win — auto only fills what was left at its default.

    ``explicit_max_num_seqs`` says the operator passed ``--max-num-seqs N``.
    Before 2026-08-04 this function overwrote that value unconditionally while
    its own docstring promised the opposite, so ``--max-num-seqs`` was silently
    ignored whenever auto-config was on (i.e. by default). The chunk-budget and
    quantization branches were already guarded; only this one was not.
    """
    prof = _device_profile()
    if not prof:
        logger.warning("--auto-config: no CUDA device; leaving knobs untouched")
        return
    logger.info("auto-config target: %s (cc %s, %.1f GB, %.0f GB/s, %d SMs)",
                prof["name"], prof["cc"], prof["vram_gb"],
                prof["bandwidth_gbs"], prof["sms"])

    hf = _v41_hf_config(args.model, args.model_revision)
    if hf is None:
        from transformers import AutoConfig
        hf = AutoConfig.from_pretrained(
            args.model, trust_remote_code=args.trust_remote_code,
            revision=args.model_revision,
        )
    # The tensors the loader drops for a wrapper architecture (Qwen3.6: vision tower, MTP layer),
    # read from the top-level config before it is unwrapped: the weight count leaves them out.
    from tnd.model_loader import dropped_tensor_prefixes
    dropped_prefixes = dropped_tensor_prefixes(hf)
    # Qwen3.5/3.6-MoE's wrapper keeps every text field under `text_config` (the loader unwraps
    # it the same way, `tnd.models.qwen3_x_moe.unwrap_text_config`).
    from tnd.models.qwen3_x_moe import WRAPPER_ARCH as _Q35_WRAPPER
    if _Q35_WRAPPER in (getattr(hf, "architectures", None) or ()) and getattr(
            hf, "text_config", None) is not None:
        hf = hf.text_config
    # DeepSeek-V4.1 is not a dense model, and its HF adapter drops `compress_ratios` on
    # purpose (`deepseek_v41_serve.hf_config_for`), so the V4 check below cannot see it.
    from tnd.models.deepseek_v41 import is_deepseek_v41
    is_v41 = is_deepseek_v41(getattr(hf, "model_type", None),
                             getattr(hf, "architectures", None))
    nl = getattr(hf, "num_hidden_layers", 0) or 0
    nkv = getattr(hf, "num_key_value_heads", None) or getattr(hf, "num_attention_heads", 0) or 0
    hd = getattr(hf, "head_dim", 0) or (
        (getattr(hf, "hidden_size", 0) or 0) // max(1, getattr(hf, "num_attention_heads", 1)))
    kv_per_tok = 2 * nkv * hd * 2 * nl                       # K+V, fp16
    # gpt-oss's window ring (`tnd.kv_spec.window_ring_layout`): the block pool holds the
    # full-attention layers only; the window layers' ring pool is priced per row below.
    from tnd.kv_spec import window_ring_layout
    ring = window_ring_layout(hf)
    if ring is not None:
        kv_per_tok = 2 * nkv * hd * 2 * len(ring.full_layers)
    # Qwen3.5/3.6-MoE: the block pool holds the full-attention layers only; each request slot
    # also holds the linear layers' state, priced per row below (`hybrid_state_per_row`).
    hybrid_state_per_row = 0
    from tnd.models.qwen3_x_moe import (full_attention_layers, is_hybrid_config,
                                        linear_state_bytes_per_request)
    if is_hybrid_config(hf):
        kv_per_tok = 2 * nkv * hd * 2 * full_attention_layers(hf)
        hybrid_state_per_row = linear_state_bytes_per_request(hf)
    hs = getattr(hf, "hidden_size", 0) or 0
    inter = getattr(hf, "intermediate_size", 0) or 4 * hs
    approx_params = nl * (4 * hs * hs + 3 * hs * inter) + 2 * hs * (getattr(hf, "vocab_size", 0) or 0)
    weight_bytes = approx_params * 2                          # fp16

    from tnd.kv_cache import v4_ratios_sliced
    is_v4 = not is_v41 and bool(v4_ratios_sliced(hf))
    # Latent attention (MLA: DeepSeek-V3, GLM-5.2) stores one latent of kv_lora_rank +
    # qk_rope_head_dim values per token and layer, not a K/V pair per head. Price it with the
    # cache spec the runner allocates (`config._per_block_kv_bytes`). The K/V formula above
    # priced GLM-5.2 at 1,277,952 B/token against 89,856 allocated (14x), so the estimate was
    # 43,735 tokens against 311,568 at start (8x H200, TP=8, 2026-09-28;).
    # V4 and V4.1 price their own caches below.
    if not is_v4 and not is_v41 and (getattr(hf, "kv_lora_rank", 0) or 0) > 0:
        from tnd.config import _per_block_kv_bytes
        _bs_mla = getattr(args, "block_size", None) or 16
        kv_per_tok = _per_block_kv_bytes(hf, _bs_mla, 2) // _bs_mla
    # `begin_auto_prefill_budget` asked for V4 chunk-graph sizes before the model
    # was known. Only the DeepSeek-V4 runner reads them (V4.1 has its own
    # TND_V41_* graphs), so on any other model the request goes away.
    if getattr(args, "auto_chunk_graph_rows", False) and not is_v4:
        os.environ.pop("TND_V4_CHUNK_GRAPH_ROWS", None)
        args.auto_chunk_graph_rows = False
    v4_fit = None   # (budget, pool tokens, reason) of a one-GPU DeepSeek-V4, set below
    if is_v41:
        # The dense estimate below prices 81,920 B/token of KV against V4.1's 24,424,
        # and about 34 GB of weights against 140.9 GB per GPU at EP4. It would choose
        # up to 1,024 rows. The rows come from the per-GPU budget instead: the one
        # `_v41_check_fit` refuses a layout with before the load (weights from TND's
        # own V4.1 tree, EP buffers, the KV sizer's reserve, window planes). It is
        # taken at the ceiling, where the reserve and the planes are largest, so a
        # smaller cap only frees memory. `_v41_check_fit` recomputes it with the
        # final flags.
        from tnd.config import (_default_max_blocks_per_seq, default_gpu_memory_utilization,
                                ep_world_size)
        ep = max(int(getattr(args, "expert_parallel_size", 1) or 1), ep_world_size())
        # The expert-load counter (`_ep_runner.maybe_attach_expert_load`) is on for V4.1
        # under EP. On 4xB200 EP4 (2026-10-26) output stayed byte-identical and every
        # rank reported the same moe_lb; its cost was inside one-trial noise. Every rank
        # derives the same value here, and the counter's startup check refuses ranks
        # that differ. An operator's TND_EP_LOAD_STATS, 0 or 1, wins.
        if ep > 1 and "TND_EP_LOAD_STATS" not in os.environ:
            os.environ["TND_EP_LOAD_STATS"] = "1"
            logger.info("auto-config: TND_EP_LOAD_STATS=1 (EP world %d): moe_lb every %s "
                        "steps; TND_EP_LOAD_STATS=0 turns it off", ep,
                        os.environ.get("TND_EP_LOAD_WINDOW") or 128)
        from tnd.kv_spec import resolve_config_block_size
        bs = (int(args.block_size) if getattr(args, "block_size", None) is not None
              else resolve_config_block_size(hf, None)[0])
        # The fit check's and the KV sizer's default, by card size (0.91 on a B200).
        total = int(prof["vram_gb"] * 1e9)
        util = getattr(args, "gpu_memory_utilization", None)
        util = default_gpu_memory_utilization(total) if util is None else float(util)
        top = _V41_MAX_NUM_SEQS_CEILING
        planes = (_v41_plane_count(top)
                  if os.environ.get("TND_V41_WINDOW_PLANES", "0") == "1" else 0)
        rows = 0
        try:
            b = _v41_rank_budget(
                hf.v41, args, world=ep, usable_bytes=int(total * util),
                block_size=bs,
                max_blocks_per_seq=(_explicit_cap_blocks(args, hf, bs)
                                    or _default_max_blocks_per_seq(hf, bs)),
                rows=top, planes=planes)
        except ValueError as exc:
            logger.info("auto-config: %s; max_num_seqs stays at %d (the fit check refuses "
                        "this layout before the load)", exc, args.max_num_seqs)
        else:
            exp_len, exp_rule = _boot_expected_seq_len(
                args, b.kv_tokens, top, _auto_seq_cap_tokens(args, hf, bs))
            sustainable = _sustainable_max_num_seqs(b.kv_tokens, exp_len)
            rows = min(sustainable, top)
            # Same bound as the V4 branch below: the per-seq cap cannot usefully exceed the
            # pool that holds it. `_serve_tnd` reads this when the flag is unset.
            args._auto_pool_tokens = int(b.kv_tokens)
            logger.info("auto-config: DeepSeek-V4.1 per-GPU budget at EP world %d: %d KV "
                        "token slots, expected_seq_len=%d (%s) -> %d sustainable rows, ceiling "
                        "%d -> max_num_seqs %d", ep, b.kv_tokens, exp_len, exp_rule, sustainable,
                        top, rows)
    elif is_v4:
        # DeepSeek-V4 is not a dense model either. The dense formula below priced
        # V4-Flash at 34 GB of weights (it has no term for the 256 routed experts:
        # the checkpoint holds 148.65 GiB, 140.25 of them experts) and so guessed a
        # 2,627,477-token pool where a one-GPU replica got 945,920. Measure instead:
        # the checkpoint headers give each GPU's weight bytes exactly (experts / EP
        # size), and V4's own arena arithmetic gives the KV bytes per token.
        from tnd.config import ep_world_size, tp_world_size
        from tnd.models.deepseek_v4_runner import v4_kv_bytes_per_block_from_config
        ep = max(int(getattr(args, "expert_parallel_size", 1) or 1), ep_world_size())
        tp = max(int(getattr(args, "tensor_parallel_size", 1) or 1), tp_world_size())
        # V4 splits its routed experts over EITHER world, and `V4MoE` refuses to combine the
        # two: expert parallelism gives each rank its own experts, and under tensor parallelism
        # the same layer index-shards them the same way (`tnd.config.v4_tp_shard`). So one shard
        # count prices both. Before 2026-10-27 only `ep` was passed, so a TP run was priced as if
        # every GPU held all 256 routed experts -- 140.25 GiB of V4-Flash's 148.65 counted four
        # times over at TP=4, and `max_num_seqs` came out far below what the rank can hold.
        # The dense half (query heads, the o projection) shards under TP as well and is still
        # counted whole here, which over-estimates the weights and so only ever asks for fewer
        # rows than the rank could take.
        shard = max(ep, tp)
        from tnd.kv_spec import resolve_config_block_size
        bs = (int(args.block_size) if getattr(args, "block_size", None) is not None
              else resolve_config_block_size(hf, None)[0])
        # The prefill-budget fit below and the sessions warning keep the length they were
        # measured against: the operator's, else 1,225 (V4 multi-turn, 2026-11-10:
        # 8,192 on a B200, 16,384 on a B300). The rows use `_boot_expected_seq_len`.
        fit_len = (args.expected_seq_len if args.expected_seq_len > 0
                   else _DEFAULT_EXPECTED_SEQ_LEN)
        seq_cap = _auto_seq_cap_tokens(args, hf, bs)
        w_bytes = _checkpoint_weight_bytes(args.model, getattr(args, "model_revision", None), shard)
        # Take the window-planes decision HERE. `_serve_tnd` takes the same one ~100 lines
        # later, after this function, and until then the flag was unset: the estimate priced
        # a full 54,392 B/token window that the engine then replaced by planes (10,360 B/token
        # plus a store). The call is idempotent, and `bs` is the block size `_serve_tnd` will
        # resolve (explicit flag, else V4's 128), so both calls decide the same.
        v4_window_planes_auto(os.environ, types.SimpleNamespace(
            model=args.model, model_revision=getattr(args, "model_revision", None),
            block_size=bs))
        from tnd.models.deepseek_v4_paged_window import window_planes_requested
        planes_on = window_planes_requested()
        per_block = v4_kv_bytes_per_block_from_config(hf, bs)
        top = _max_graph_bucket()
        # The declared client concurrency bounds the rows: sessions per rank, on a
        # bucket. `top` stays the graph ladder's top; `row_top` is what the rows may reach. The
        # sessions split over every process behind the router: the EP ranks, or the replica
        # copies (`tnd.layout_config.serve_layout`). Before 2026-11-24 a replica copy divided by
        # its EP world of 1, so it bounded its rows by every session of the node.
        layout = _serve_layout_of(args)
        row_top, sess_why = (top, "") if explicit_max_num_seqs else _session_rows_ceiling(
            args, top, layout.ranks, seq_cap_tokens=seq_cap, on_bucket=True,
            convoy=layout.convoy)
        # An operator's --max-num-seqs is the row count the engine builds for, so the per-row
        # memory is priced at it: the request rings, the plane store, and decode graphs above the
        # ladder top. Before 2026-11-24 they were priced at the rows auto-config would have
        # chosen (rings at 128, the store at the auto rows, no graph above 128), so an operator's
        # 256 rows left the one-GPU prefill fit and the per-sequence cap a pool the rows then ate.
        op_rows = int(args.max_num_seqs) if explicit_max_num_seqs else 0
        if w_bytes and per_block:
            kv_per_tok = per_block // bs
            vram = int(prof["vram_gb"] * 1e9)
            # The HCA accumulators are per request, outside the blocks: memory the
            # pool does not get. Priced at the most rows a step can hold, so the
            # estimate stays on the safe side whatever row count comes out.
            from tnd.models.deepseek_v4_runner import v4_request_ring_bytes_from_config
            rings = v4_request_ring_bytes_from_config(hf, op_rows or top)
            w_bytes += rings
            pool_tokens = _estimate_pool_tokens(args, w_bytes, kv_per_tok, vram)
            if _seats_routing_on() and not explicit_max_num_seqs:
                # F5: with seats on the router places by free seats, so the ceiling is this
                # process's seat budget (min(S, seats + host_seats)), not the watermark share
                # priced above. The seat count is the rows the pool holds at the length the
                # decode-graph ladder top gives: the prior that does not itself read a router
                # rule, so the two numbers do not chase each other. Auto-config prices no host
                # tier, so host_seats is 0 here; `--max-num-seqs` stays the operator's escape.
                seat_len, _ = _boot_expected_seq_len(args, pool_tokens, top, seq_cap)
                row_top, sess_why = _session_rows_ceiling(
                    args, top, layout.ranks, seq_cap_tokens=seq_cap, on_bucket=True,
                    convoy=layout.convoy,
                    seats=_sustainable_max_num_seqs(pool_tokens, seat_len))
            exp_len, exp_rule = _boot_expected_seq_len(args, pool_tokens, row_top, seq_cap)
            sustainable = _sustainable_max_num_seqs(pool_tokens, exp_len)
            # Rows above the top decode graph run eager (and under EP the convoy's
            # 1-token forward needs the cap ON a bucket), so the cap is the largest
            # captured bucket the KV pool sustains.
            rows = _graph_bucket_at_most(min(sustainable, row_top))
            store = 0
            if planes_on:
                # The plane store is memory the blocks do not get. It grows with the rows
                # and the rows come from what is left, so take it once at the rows found
                # with no store and price the pool again. The second row count is no larger
                # than the first, so the store subtracted is never smaller than the store
                # the final rows need: the estimate stays on the safe side.
                store = _v4_plane_store_bytes(hf, args, bs, op_rows or rows)
                pool_tokens = _estimate_pool_tokens(args, w_bytes + store, kv_per_tok, vram)
                exp_len, exp_rule = _boot_expected_seq_len(args, pool_tokens, row_top, seq_cap)
                sustainable = _sustainable_max_num_seqs(pool_tokens, exp_len)
                rows = _graph_bucket_at_most(min(sustainable, row_top))
            # One GPU whose KV growth keeps no share of the card free (no operator
            # --gpu-memory-utilization, `kv_growth_keeps_util_share`) grows its pool into the
            # whole card less the startup reserve. The flat 0.85 above is the share the measured
            # row caps were priced at. On one B200 without the profile's 0.95 (a `--layout single`
            # or `--layout replicas` launch before 2026-11-24, or a rank started by hand) it
            # priced no pool at all, 156 GB of weights against 162.8 GB, and max_num_seqs came out
            # at 1. When the flat share cannot feed the row ceiling, such a process is priced with
            # the one-GPU startup model (`v4_prefill_budget_for_memory`, fit to measured 1x B200
            # pools) at the step budget it will run.
            pool_why = ""
            if shard == 1 and rows < row_top:
                from tnd.kv_growth import kv_growth_keeps_util_share
                keep_share, keep_why = kv_growth_keeps_util_share(args)
                if not keep_share:
                    budget_now = (_explicit_prefill_budget(args, os.environ)
                                  or _V4_PREFILL_DEFAULT_BUDGET)
                    store_g = (_v4_plane_store_bytes(hf, args, bs, op_rows or row_top)
                               if planes_on else 0)
                    grown = v4_prefill_budget_for_memory(
                        vram, 1.0, w_bytes + store_g, kv_per_tok, 0, budgets=(budget_now,))[1]
                    if grown > pool_tokens:
                        pool_why = (f"; priced with the one-GPU startup model at budget "
                                    f"{budget_now} ({keep_why}: the pool grows into the card), "
                                    f"the flat {_pool_budget_share(args, vram)[0]:g} share "
                                    f"held {pool_tokens} tokens")
                        store, pool_tokens = store_g, grown
                        exp_len, exp_rule = _boot_expected_seq_len(args, pool_tokens, row_top,
                                                                   seq_cap)
                        sustainable = _sustainable_max_num_seqs(pool_tokens, exp_len)
                        rows = _graph_bucket_at_most(min(sustainable, row_top))
            # The decode graph ladder's top (`decode_graph_top_bucket`). It stays 128 while the
            # pool holds <= 128 rows at exp_len, which is every case without an operator length:
            # `_boot_expected_seq_len` divides the pool by the 128-row ceiling. Above it, a
            # bigger bucket must pay for its graphs, request rings and plane store in KV and
            # still leave more than 128 rows; the cap is then the rows left, which the runner
            # captures as its own rung (`CUDAGraphRunner`: `bset.add(max_batch_size)`), so it
            # is a bucket under EP as well.
            graph_top, graph_extra = top, 0
            if explicit_max_num_seqs:
                graph_top, graph_extra, graph_why = v4_operator_graph_top(
                    op_rows, top, _V4_DECODE_GRAPH_BYTES_AT_128)
                if graph_extra:
                    # The graphs' bytes come off whichever pool was priced above.
                    pool_tokens = max(0, pool_tokens - graph_extra // max(1, kv_per_tok))
                    exp_len, exp_rule = _boot_expected_seq_len(args, pool_tokens, row_top, seq_cap)
                    sustainable = _sustainable_max_num_seqs(pool_tokens, exp_len)
                    rows = _graph_bucket_at_most(min(sustainable, row_top))
            elif row_top < top:
                graph_why = (f"the declared sessions bound the rows at {row_top}, below the "
                             f"ladder top; no bucket above {top} is priced")
            else:
                from tnd.cuda_graph import decode_graph_top_bucket
                cand, extra, graph_why = decode_graph_top_bucket(
                    sustainable, kv_per_tok * exp_len, _V4_DECODE_GRAPH_BYTES_AT_128,
                    ceiling=_MAX_SUPPORTED_ROWS)
                if cand > top:
                    more_rings = v4_request_ring_bytes_from_config(hf, cand) - rings
                    store_c = _v4_plane_store_bytes(hf, args, bs, cand) if planes_on else 0
                    pool_c = _estimate_pool_tokens(
                        args, w_bytes + more_rings + store_c + extra, kv_per_tok, vram)
                    sust_c = _sustainable_max_num_seqs(pool_c, exp_len)
                    rows_c = min(sust_c, cand)
                    if rows_c > top:
                        w_bytes += more_rings
                        rings += more_rings
                        store, pool_tokens, sustainable = store_c, pool_c, sust_c
                        graph_top, graph_extra, rows = cand, extra, rows_c
                        graph_why += (f"; max_num_seqs {rows_c}: the rows left once the graphs, "
                                      f"request rings and plane store at {cand} rows are paid, "
                                      f"captured as their own rung")
                    else:
                        graph_why += (f"; but once the graphs, request rings and plane store "
                                      f"at {cand} rows are paid the pool holds {sust_c} rows, "
                                      f"not more than {top}; capped at {top}")
            # The per-seq cap is resolved later (`_serve_tnd`, `_default_max_blocks_per_seq`).
            # Hand it the pool this branch just priced: a sequence longer than the whole pool
            # can never be served, so the cap is bounded by it instead of by the checkpoint's
            # declared window alone.
            args._auto_pool_tokens = int(pool_tokens)
            logger.info("auto-config: DeepSeek-V4 measured: weights %.2f GiB/GPU (experts over "
                        "%d rank%s: EP %d, TP %d), kv=%d B/token%s, request rings %.1f MiB, "
                        "est pool=%d tokens%s, "
                        "expected_seq_len=%d (%s) -> %d sustainable rows, top decode graph %d -> "
                        "max_num_seqs %d (layout %s)",
                        (w_bytes - rings) / 1024**3, shard, "" if shard == 1 else "s", ep, tp,
                        kv_per_tok, f" (window planes, store {store / 1024**3:.2f} GiB)"
                        if planes_on else "", rings / 1024**2,
                        pool_tokens, pool_why, exp_len, exp_rule, sustainable, graph_top,
                        int(args.max_num_seqs) if explicit_max_num_seqs else rows,
                        layout.describe())
            logger.info("auto-config: decode graph top bucket = %d -- %s", graph_top, graph_why)
            if sess_why:
                logger.info("auto-config: DeepSeek-V4 row ceiling = %d -- %s; "
                            "--max-num-seqs overrides it", row_top, sess_why)
            if shard == 1:
                # One GPU: price the prefill budget's startup reserve against the KV the
                # rows need (`v4_prefill_budget_for_memory`), used below when nobody set it.
                from tnd.config import default_gpu_memory_utilization
                util = getattr(args, "gpu_memory_utilization", None)
                util = default_gpu_memory_utilization(vram) if util is None else float(util)
                need_rows = int(args.max_num_seqs) if explicit_max_num_seqs else int(rows)
                need = max(512 * bs, max(1, need_rows) * fit_len)
                # What the rows need at the default expected length: the budget to keep
                # when the operator's --expected-seq-len fits no budget.
                base = max(512 * bs, max(1, need_rows) * _DEFAULT_EXPECTED_SEQ_LEN)
                # One sequence at the longest context the server admits: the first tier.
                # That is the cap `_serve_tnd`
                # builds, bounded by the pool priced above, not the declared
                # window: on 1x B200 916,224 tokens, not 1,048,576.
                # (`seq_cap` above is the declared window, which the row count reads.)
                seq_floor = per_seq_cap_blocks(args, hf, bs) * bs
                # The pool grows into the whole GPU less one prompt step when the util share
                # is not kept (one GPU, auto-config's utilisation): price against that.
                from tnd.kv_growth import kv_growth_keeps_util_share
                keep_share, _ = kv_growth_keeps_util_share(args)
                v4_fit = v4_prefill_budget_for_memory(vram, util if keep_share else 1.0,
                                                      w_bytes + store + graph_extra, kv_per_tok,
                                                      need, fallback_tokens=base,
                                                      floor_tokens=seq_floor)
            # The pool priced here is this process's; it holds the sessions the router sends
            # here, an even share of the node's (before 2026-11-24 every EP rank and replica
            # copy compared all of them with its own pool and warned on any node of 2+ GPUs).
            sessions = int(getattr(args, "expected_sessions", 0) or 0)
            here = -(-sessions // max(1, layout.ranks)) if sessions > 0 else 0
            if here > 0 and here * fit_len > pool_tokens:
                logger.warning(
                    "auto-config: --expected-sessions %d (%d on this %s process) x "
                    "expected_seq_len %d = %d tokens, "
                    "but the KV pool holds about %d. Blocks of conversations between turns "
                    "are evicted before their next turn and the prefix hit rate falls "
                    "toward 0. A smaller pool per conversation (window planes: %s) or more "
                    "GPUs is the fix; a bigger --expected-seq-len is not.",
                    sessions, here, layout.kind, fit_len, here * fit_len, pool_tokens,
                    "on" if planes_on else "off")
        else:
            pool_tokens, rows = 0, top
            logger.info("auto-config: DeepSeek-V4 checkpoint not on disk yet; max_num_seqs "
                        "= the top decode graph (%d). The real KV pool is checked after load",
                        top)
            logger.info("auto-config: decode graph top bucket = %d -- the checkpoint is not on "
                        "disk, so the pool's rows are unknown; the top every measured run used",
                        top)
        if tp > 1:
            _log_v4_tp_knobs(tp)
    else:
        # `weight_bytes` (the dense formula) still feeds the quantization choice below: that
        # choice asks how long one decode step streams the weights, and a mixture-of-experts
        # step streams only the active experts. The POOL needs what is resident, which is
        # the checkpoint's real size.
        pool_weight_bytes, weight_src = _generic_pool_weight_bytes(args, weight_bytes,
                                                                   dropped_prefixes)
        vram = int(prof["vram_gb"] * 1e9)
        pool_tokens = _estimate_pool_tokens(args, pool_weight_bytes, kv_per_tok, vram,
                                            engine_share=True)
        pool_share, pool_why = _pool_budget_share(args, vram, engine_share=True)
        held_back_bytes = 0  # a window ring or linear-attention state, priced below
        # The declared client concurrency bounds the rows. One scheduler per EP
        # rank and per replica copy; tensor parallelism shares one (`serve_layout`).
        from tnd.config import ep_world_size as _ep_world
        _layout = _serve_layout_of(args)
        _seq_cap_g = _auto_seq_cap_tokens(args, hf, getattr(args, "block_size", None) or 16)
        row_ceiling, sess_why = ((_AUTO_MAX_NUM_SEQS_PROVISIONAL, "") if explicit_max_num_seqs
                                 else _session_rows_ceiling(
                                     args, _AUTO_MAX_NUM_SEQS_PROVISIONAL, _layout.ranks,
                                     seq_cap_tokens=_seq_cap_g, on_bucket=False,
                                     convoy=_layout.convoy))
        if _seats_routing_on() and not explicit_max_num_seqs:
            # F5: with seats on the router places by free seats, so the ceiling is this
            # process's seat budget (min(S, seats + host_seats)), not the watermark share
            # just priced. The seat count is the rows the pool holds at the length the
            # provisional ceiling gives: a prior that reads no router rule, so the two
            # numbers do not chase each other. Auto-config prices no host tier (host_seats
            # 0); the pool priced here is before the storage dtype, and the final
            # `rows = min(sustainable, row_ceiling)` still binds.
            _seat_len, _ = _boot_expected_seq_len(args, pool_tokens,
                                                  _AUTO_MAX_NUM_SEQS_PROVISIONAL, _seq_cap_g)
            row_ceiling, sess_why = _session_rows_ceiling(
                args, _AUTO_MAX_NUM_SEQS_PROVISIONAL, _layout.ranks, seq_cap_tokens=_seq_cap_g,
                on_bucket=False, convoy=_layout.convoy,
                seats=_sustainable_max_num_seqs(pool_tokens, _seat_len))
        # The KV storage dtype, decided before the rows because it sets the bytes per token.
        if getattr(args, "kv_cache_dtype", None) is None:
            from tnd.config import tp_world_size as _tp_world
            _ranks = max(int(getattr(args, "expert_parallel_size", 1) or 1), _ep_world(),
                         int(getattr(args, "tensor_parallel_size", 1) or 1), _tp_world())
            _flag_len = int(getattr(args, "expected_seq_len", 0) or 0)
            args.kv_cache_dtype, kv_why = auto_kv_cache_dtype(
                hf, cc=prof["cc"], pool_tokens=pool_tokens, kv_bytes_per_token=kv_per_tok,
                rows=int(args.max_num_seqs) if explicit_max_num_seqs else row_ceiling,
                seq_len=_flag_len if _flag_len > 0 else min(_DEFAULT_EXPECTED_SEQ_LEN, _seq_cap_g),
                ngram_spec_tokens=_ngram_spec_tokens(args), ranks=_ranks,
                probe=lambda: _fp8_paged_prefill_verdict(hf, args))
            logger.info("auto-config: kv_cache_dtype=%s -- %s; --kv-cache-dtype auto|fp8_e4m3fn "
                        "overrides", args.kv_cache_dtype, kv_why)
        else:
            logger.info("auto-config: kv_cache_dtype=%s kept (operator-supplied)",
                        args.kv_cache_dtype)
        if args.kv_cache_dtype == "fp8_e4m3fn":
            # One byte per element: the pool and the rows are priced at the dtype the runner
            # will allocate (`kv_spec.dense_cache_spec` prices fp8 lanes the same way), whoever
            # chose it, so an explicit fp8 arm and the auto choice derive the same rows.
            kv_per_tok //= 2
            pool_tokens = _estimate_pool_tokens(args, pool_weight_bytes, kv_per_tok, vram,
                                                engine_share=True)
        exp_len, exp_rule = _boot_expected_seq_len(args, pool_tokens, row_ceiling, _seq_cap_g)
        rows = min(_sustainable_max_num_seqs(pool_tokens, exp_len), row_ceiling)
        if ring is not None:
            # The ring pool is memory the blocks do not get: max_num_seqs x R blocks of
            # every window layer. Priced at the rows found without it, then the pool is
            # priced again; the second row count is no larger, so the estimate stays on
            # the safe side (the same two passes as the V4 plane store above).
            bs_r = getattr(args, "block_size", None) or 16
            ring_rows = (int(args.max_num_seqs) if explicit_max_num_seqs
                         else max(1, min(rows, row_ceiling)))
            ring_bytes = ring.ring_pool_bytes(ring_rows, bs_r, 2 * nkv * hd * 2)
            held_back_bytes += ring_bytes
            pool_tokens = _estimate_pool_tokens(args, pool_weight_bytes + ring_bytes, kv_per_tok,
                                                vram, engine_share=True)
            exp_len, exp_rule = _boot_expected_seq_len(
                args, pool_tokens, row_ceiling, _auto_seq_cap_tokens(args, hf, bs_r))
            rows = min(_sustainable_max_num_seqs(pool_tokens, exp_len), row_ceiling)
            logger.info("auto-config: window KV ring: kv=%d B/token on the %d full-attention "
                        "layers (%d B/token if all %d layers held the context); ring pool "
                        "%.2f GiB at %d rows x %d blocks, held back from the estimate",
                        kv_per_tok, len(ring.full_layers), 2 * nkv * hd * 2 * nl, nl,
                        ring_bytes / 1024**3, ring_rows, ring.ring_blocks(bs_r))
        if hybrid_state_per_row > 0:
            # The linear layers' state and the state checkpoint planes are memory the blocks do
            # not get: one store row per request slot (`LinearStateStore`) and up to two planes
            # per slot (`StateCheckpointPlanes`). One rule prices the rows, the state, the planes
            # and the KV pool together, and caps the rows at the decode saturation
            # (`_hybrid_rows_planes_pool`).
            from tnd.models.qwen3_x_moe import (state_checkpoint_plane_bytes,
                                                state_checkpoints_requested)
            _plane_bytes = state_checkpoint_plane_bytes(hf)
            hybrid = _hybrid_rows_planes_pool(
                pool_tokens_for=lambda held: _estimate_pool_tokens(
                    args, pool_weight_bytes + held, kv_per_tok, vram, engine_share=True),
                free_after_weights=vram - pool_weight_bytes,
                state_per_row=hybrid_state_per_row, plane_bytes=_plane_bytes,
                kv_per_token=kv_per_tok, exp_len=exp_len, row_ceiling=row_ceiling,
                gpu_family=_serve_gpu_family(os.environ, prof["name"]),
                explicit_rows=int(args.max_num_seqs) if explicit_max_num_seqs else None,
                checkpoints_on=state_checkpoints_requested())
            pool_tokens, rows = hybrid.pool_tokens, hybrid.rows
            held_back_bytes += hybrid.state_bytes + hybrid.planes * _plane_bytes
            logger.info("auto-config: linear-attention state %.1f MiB per request slot; "
                        "%d rows hold %.2f GiB of it and %d checkpoint planes hold %.2f GiB "
                        "outside the KV pool, both held back from the estimate; kv=%d B/token "
                        "on the full-attention layers only; rows bound by %s: %s",
                        hybrid_state_per_row / 2**20, hybrid.rows, hybrid.state_bytes / 1024**3,
                        hybrid.planes, hybrid.planes * _plane_bytes / 1024**3, kv_per_tok,
                        hybrid.binding, hybrid.reason)
        logger.info("auto-config: weights %.2f GiB/GPU (%s), kv=%d B/token, est pool=%d tokens "
                    "(budget share %.3f of the card: %s; the runner measures the real pool at "
                    "start and logs it as `KV pool after the graph captures`), "
                    "expected_seq_len=%d (%s) -> %d sustainable rows",
                    pool_weight_bytes / 1024**3, weight_src, kv_per_tok, pool_tokens,
                    pool_share, pool_why, exp_len, exp_rule, rows)
        if sess_why:
            logger.info("auto-config: row ceiling = %d -- %s; --max-num-seqs overrides it",
                        row_ceiling, sess_why)
        _refuse_unless_pool_fits(args, pool_tokens=pool_tokens, weight_bytes=pool_weight_bytes,
                                 weight_src=weight_src, kv_bytes_per_token=kv_per_tok,
                                 vram_bytes=vram, gpu_name=prof["name"],
                                 held_back_bytes=held_back_bytes)
        # The per-sequence cap (`per_seq_cap_blocks`, resolved in `_serve_tnd`) reads the pool
        # priced here, as it does on the V4 and V4.1 branches.
        from tnd.config import _declared_context_window
        _bound, _bound_why = _dense_pool_bound_tokens(
            args, pool_tokens, weight_src=weight_src,
            block_size=getattr(args, "block_size", None) or 16)
        if _bound:
            args._auto_pool_tokens = _bound
        _window = _declared_context_window(hf)
        if _bound_why and _window and pool_tokens < _window:
            logger.info("auto-config: per-sequence context: the KV pool estimate (%d tokens) is "
                        "below the checkpoint's declared window (%d tokens); %s",
                        pool_tokens, _window, _bound_why)

    if rows > 0 and not explicit_max_num_seqs:
        # The ceiling here is `_AUTO_MAX_NUM_SEQS_PROVISIONAL` (1,024, the CSR
        # single-block row limit) and the pool binds below it. It is NOT the top
        # captured graph bucket, and this branch does NOT snap the cap to a
        # bucket -- unlike the V4 branch above, which snaps through
        # `_graph_bucket_at_most` (<= 128) so its cap is always a rung.
        #
        # WHAT THAT COSTS, and why the number is missing. `cuda_graph.py:149`
        # builds the ladder as {rungs <= cap} + {cap}, so a derived cap of, say,
        # 734 becomes its own bucket and every decode batch of 129..733 rows
        # replays a 734-row graph. `_DEFAULT_BUCKETS` still stops at 128, so
        # nothing fills 129..1,023. The cost of that padding on Hopper is
        # UNMEASURED: a Hopper A/B of the generic row cap settles it.
        #
        # The history below is the only measured evidence in this file, and it
        # is from the era when this line capped at 128. It is kept because it is
        # what a fresh A/B has to beat, not because it describes this code.
        #
        # The previous cap was 512, sourced from the 2026-08-02 H100 sweep's
        # "n=512 + cp1024 → −8.4%" row. That row is not reproducible in a
        # shipped configuration: its own note says the ladder was "extended to
        # …128, 256, 384, 512 … a diagnostic dev overlay on installed DEB code,
        # reverted after the run. Not a shippable number." Without that overlay
        # `cuda_graph.py` only adds max_batch_size itself (`bset.add`), so every
        # decode batch in 129..511 rounds UP to the 512 bucket and pads.
        #
        # Measured on H100 (Qwen2.5-7B fp16, 512 req, conc 128, in 1000-1200,
        # out 256, same rig, same run — 2026-08-04):
        #
        #   n=128 + cp512   12.86 req/s   −10.82% vs vllm   <- best
        #   n=128 unchunked 12.53 req/s   −13.11%           (shipped default)
        #   n=512 + cp1024  12.32 req/s   −14.56%           (hand-set)
        #   n=512 + cp1024  12.26 req/s   −14.98%           (what auto chose)
        #
        # Every n<=128 cell of that sweep reproduced; every n>128 cell did not.
        # At a cap of 128 `_auto_chunk_budget(128, >2000 GB/s)` returns 512,
        # which is the best measured cell above; a cap over 128 does not.
        args.max_num_seqs = max(1, min(rows, _AUTO_MAX_NUM_SEQS_PROVISIONAL))
        _snapped = _graph_bucket_at_most(args.max_num_seqs)
        logger.info("auto-config: max_num_seqs=%d (%d rows were sustainable, "
                    "ceiling %d = the CSR single-block row limit). Not snapped "
                    "to a decode graph bucket: the nearest rung at or below it "
                    "is %d%s",
                    args.max_num_seqs, rows, _AUTO_MAX_NUM_SEQS_PROVISIONAL,
                    _snapped,
                    "" if _snapped == args.max_num_seqs else
                    ", so decode batches above it pad up to a %d-row graph"
                    % args.max_num_seqs)
    elif explicit_max_num_seqs:
        # On DeepSeek-V4 the pool above was priced for the operator's rows (rings, plane
        # store, graphs), so the count below is what that pool sustains, not an auto choice.
        logger.info("auto-config: max_num_seqs=%s kept (operator-supplied); %s %d",
                    args.max_num_seqs,
                    "priced at those rows, the KV pool sustains" if is_v4
                    else "auto would have chosen",
                    max(1, min(rows, _AUTO_MAX_NUM_SEQS_PROVISIONAL)) if rows > 0 else args.max_num_seqs)

    # Auto-choose only when nobody else has spoken. An explicit flag value —
    # including 0 — is the operator, and so is a pre-set TND_MAX_PREFILL_TOKENS,
    # which is the documented way to set the budget without the flag. Previously
    # this tested falsiness of the flag alone, so an explicit 0 read as "unset"
    # and an operator-set env var was overwritten by the derived budget.
    if (getattr(args, "max_prefill_tokens", None) is None
            and not os.environ.get("TND_MAX_PREFILL_TOKENS")):
        from tnd.kv_cache import v4_ratios_sliced   # recovers compress_ratios the HF class drops
        if v4_ratios_sliced(hf) or is_v41:
            # DeepSeek-V4 (config.json carries `compress_ratios`) attends its own
            # chunked prefill rows, and its per-step budget was measured on a
            # B300: 2,048 tokens. The
            # generic choice below (512 on a high-bandwidth card, measured on
            # Qwen2.5-7B) cost V4 38-52 % of its served throughput on
            # 2026-09-16: c32 772 vs 1,221 gen tok/s, c128 1,087 vs 2,120,
            # TTFT p99 2.3 s vs 0.3 s. The flag and TND_MAX_PREFILL_TOKENS win.
            # V4 with nothing given: the measured 8,192, and not auto mode (the
            # explicit-8,192 config that was measured). `--max-prefill-tokens
            # auto` and V4.1 keep #870's auto mode: 2,048 here, which the runner
            # build reads; a V4 runner's captured chunk graphs replace it
            # afterwards (`publish_auto_prefill_budget`).
            v4_own = not is_v41 and not getattr(args, "auto_prefill_requested", False)
            args.max_prefill_tokens = (_V4_PREFILL_DEFAULT_BUDGET if v4_own
                                       else _CONTEXT_PREFILL_DEFAULT_BUDGET)
            if v4_own:
                args.auto_prefill_budget = False
                # The 8,192 measurement captured 2,048-row chunk graphs only, so the
                # auto-mode sizes `begin_auto_prefill_budget` asked for go away.
                if getattr(args, "auto_chunk_graph_rows", False):
                    os.environ.pop("TND_V4_CHUNK_GRAPH_ROWS", None)
                # One GPU whose memory cannot pay the 16,384 budget's startup reserve
                # (a B200: -11.8 GiB for KV, OOM on the first mixed step) gets the largest
                # budget that leaves the rows their KV. A B300 keeps 16,384.
                if v4_fit is not None and v4_fit[0] < args.max_prefill_tokens:
                    logger.info("auto-config: DeepSeek-V4 prefill budget %d -> %d on one GPU: "
                                "%s", args.max_prefill_tokens, v4_fit[0], v4_fit[2])
                    args.max_prefill_tokens = v4_fit[0]
            os.environ["TND_MAX_PREFILL_TOKENS"] = str(args.max_prefill_tokens)
            logger.info("auto-config: max_prefill_tokens=%d (DeepSeek-V4%s: the "
                        "per-step budget measured for a model that attends its "
                        "own chunked rows; --max-prefill-tokens overrides%s)",
                        args.max_prefill_tokens,
                        ".1, unmeasured on V4.1: the first GPU run measures it" if is_v41 else "",
                        "; auto mode replaces it with the largest captured chunk-graph "
                        "size once the runner is built, and keeps it when none captures"
                        if getattr(args, "auto_prefill_budget", False) and not is_v41 else "")
            # The step's token cap must hold the chunk AND the decode rows, or the
            # chunk shrinks by the decode count every step. It is raised to exactly
            # that, the cap the 16,384 measurement ran with (16,384 + 128 decode
            # rows = 16,512): twice the budget would let two prompts put 32,768
            # tokens in one step, which was never measured.
            need = v4_step_token_cap(args.max_prefill_tokens, args.max_num_seqs,
                                     getattr(args, "max_num_batched_tokens", 0) or 0)
            if getattr(args, "max_num_batched_tokens", need) < need:
                logger.info("auto-config: max_num_batched_tokens %d -> %d (holds a %d-token "
                            "chunk plus %d decode rows)", args.max_num_batched_tokens,
                            need, args.max_prefill_tokens, args.max_num_seqs)
                args.max_num_batched_tokens = need
        elif (hybrid_chunk := (_hybrid_moe_chunk_budget(hf) if hybrid_state_per_row > 0
                                else None)) is not None:
            # Not marked with `_auto_chunk_bandwidth_gbs`: `_resolve_max_num_seqs` must not
            # recompute it with the dense rule when the row cap drops.
            args.max_prefill_tokens, why = hybrid_chunk
            # An operator's step cap is kept: the chunk is held to it instead of the cap being
            # raised (plan W5.6). The chunk then shares the step with the decode rows.
            cap_explicit = _step_cap_is_explicit(args)
            cap = int(getattr(args, "max_num_batched_tokens", 0) or 0)
            if cap_explicit and 0 < cap < args.max_prefill_tokens:
                why = f"{why}; held to the operator's --max-num-batched-tokens {cap}"
                args.max_prefill_tokens = cap
            os.environ["TND_MAX_PREFILL_TOKENS"] = str(args.max_prefill_tokens)
            logger.info("auto-config: max_prefill_tokens=%d (%s)", args.max_prefill_tokens, why)
            # The step's token cap holds the chunk AND the decode rows, or the chunk shrinks by
            # the decode count every step (`v4_step_token_cap`, the same rule).
            need = v4_step_token_cap(args.max_prefill_tokens, args.max_num_seqs,
                                     getattr(args, "max_num_batched_tokens", 0) or 0)
            if cap_explicit and cap < need:
                logger.info("auto-config: max_num_batched_tokens=%d kept (operator-supplied); a "
                            "%d-token chunk plus %d decode rows needs %d, so the chunk shrinks "
                            "by the decode rows in a step that has them",
                            cap, args.max_prefill_tokens, args.max_num_seqs, need)
            elif cap < need:
                logger.info("auto-config: max_num_batched_tokens %d -> %d (holds a %d-token "
                            "chunk plus %d decode rows)", args.max_num_batched_tokens,
                            need, args.max_prefill_tokens, args.max_num_seqs)
                args.max_num_batched_tokens = need
        elif (gpt_oss_chunk := (_gpt_oss_chunk_budget(hf, prof["cc"])
                                if _serving_ranks(args) == 1 else None)) is not None:
            # One GPU only: a model split over GPUs takes the step budget below, and no
            # multi-GPU gpt-oss run measured the chunk. Not marked with
            # `_auto_chunk_bandwidth_gbs`: `_resolve_max_num_seqs` must not recompute it with
            # the dense rule when the row cap drops.
            args.max_prefill_tokens, why = gpt_oss_chunk
            # The step cap is not raised (the measured run left it alone). A cap below the chunk
            # holds the chunk to it: the scheduler could not run a longer one anyway.
            cap = int(getattr(args, "max_num_batched_tokens", 0) or 0)
            if 0 < cap < args.max_prefill_tokens:
                why = f"{why}; held to --max-num-batched-tokens {cap}"
                args.max_prefill_tokens = cap
            os.environ["TND_MAX_PREFILL_TOKENS"] = str(args.max_prefill_tokens)
            logger.info("auto-config: max_prefill_tokens=%d (%s)", args.max_prefill_tokens, why)
        else:
            args.max_prefill_tokens = _auto_chunk_budget(
                args.max_num_seqs, prof["bandwidth_gbs"], ranks=_serving_ranks(args),
                step_tokens=int(getattr(args, "max_num_batched_tokens", 0) or 0))
            # Marks the chunk as auto-config's, for `_resolve_max_num_seqs` to recompute if the cap drops.
            args._auto_chunk_bandwidth_gbs = prof["bandwidth_gbs"]
            # Publish it HERE, not at the call site. The C++ ServeLoop reads
            # TND_MAX_PREFILL_TOKENS, and serve.py exports that env ~120 lines
            # BEFORE this function runs — so a derived budget used to be written to
            # `args` after the export and never reached the engine. Measured on
            # H100 2026-08-04: auto-config logged max_prefill_tokens=512 while the
            # engine served unchunked (12.40 req/s @ ITL 21.58 ms, matching the
            # unchunked arm 12.53 @ 21.45, not the chunked arm 12.86 @ 31.36).
            # Deriving and publishing in one place makes the ordering bug
            # unrepresentable.
            os.environ["TND_MAX_PREFILL_TOKENS"] = str(args.max_prefill_tokens)
            if _serving_ranks(args) > 1:
                logger.info("auto-config: max_prefill_tokens=%d (the step token budget: the "
                            "model spans %d GPUs, where the one-GPU chunk table does not "
                            "apply; UNMEASURED on multi-GPU)",
                            args.max_prefill_tokens, _serving_ranks(args))
            else:
                logger.info("auto-config: max_prefill_tokens=%d (chosen jointly with "
                            "max_num_seqs=%d; the pair matters -- n=512+512 measured -27.8%%)",
                            args.max_prefill_tokens, args.max_num_seqs)
    elif is_v4 or is_v41:
        # The operator chose the budget. The step cap still has to hold it plus the decode
        # rows, exactly as for auto-config's own budget above.
        hold_explicit_v4_budget(args)

    if args.quantization is None:
        # Quantization is OPT-IN. Every other knob auto-config touches is
        # lossless -- it rearranges work and cannot change a single output
        # token -- except the fp8 KV choice (`auto_kv_cache_dtype`), which is
        # taken for one architecture on one GPU family, only where the KV pool
        # binds, and is gated on the turn-matched probes of its A/B.
        # Weight quantization is categorically different: INT8 W8A8 costs a
        # measured +3.06% perplexity (see _auto_quantization). A server that
        # silently serves a degraded model because of a hardware heuristic is
        # not "auto-configured", it is misconfigured, so the recommendation is
        # logged and NOT applied unless --auto-quantization was passed.
        recommended = _auto_quantization(prof, weight_bytes)
        if recommended:
            logger.info(
                "auto-config: quantization=%s would suit this device, but "
                "auto-config NEVER sets quantization -- it changes model "
                "numerics (+3.06%% perplexity for INT8 W8A8). Pass "
                "--quantization %s explicitly if you want it.",
                recommended, recommended,
            )


# Which Server constructor argument each checkpoint value is passed as.
_GENERATION_DEFAULT_ARGS = {
    "temperature": "default_temperature",
    "top_p": "default_top_p",
    "top_k": "default_top_k",
    "min_p": "default_min_p",
    "repetition_penalty": "default_repetition_penalty",
}


def _to_server_kwargs(values: dict) -> dict:
    """Bare sampling keys → the ``_tnd_server.Server`` constructor arguments.

    Done once, after every startup-time tier has been merged. Merging in this
    namespace instead would emit kwargs ``Server`` rejects and silently fail to
    override the fields it does have.
    """
    return {_GENERATION_DEFAULT_ARGS[k]: v for k, v in values.items()}


def _checkpoint_sampling_values(mode: str, model_dir: str) -> dict:
    """Read the checkpoint's sampling values and say what will be served.

    Returns them in the BARE-key namespace (``temperature``), because a launch
    profile merges over them before anything is renamed. Empty whenever the
    request protocol's own defaults stand, which keeps "nothing applied" and
    "the feature is off" the same code path downstream. The loader warns about
    individual bad values; the one status line is emitted here, so there is
    exactly one place that reports what a checkpoint did to the server.
    """
    if mode == "off":
        logger.info("generation_config: disabled by --generation-config off")
        return {}

    from tnd.generation_config import (
        ABSENT, APPLIED, NO_OVERRIDES, read_checkpoint_sampling_defaults,
    )

    d = read_checkpoint_sampling_defaults(model_dir)
    if d.status == APPLIED:
        shown = ", ".join(f"{k}={v}" for k, v in sorted(d.values.items()))
        logger.info("generation_config: applied from %s — %s", d.detail, shown)
        return dict(d.values)
    if d.status == ABSENT:
        logger.info(
            "generation_config: none shipped by %s — serving protocol defaults",
            model_dir)
    elif d.status == NO_OVERRIDES:
        logger.info(
            "generation_config: no applicable values in %s — serving protocol "
            "defaults", d.detail)
    else:
        logger.warning(
            "generation_config: unreadable (%s) — serving protocol defaults",
            d.detail)
    return {}


def _normalize_model_selection(args) -> None:
    """Turn the two empty-string CLI defaults into None, once, at the edge.

    systemd expands an unset ``EnvironmentFile`` variable to an empty argv
    word, so both flags must accept ``""``. Downstream sees ``str | None``:
    passing ``revision=""`` to Hugging Face asks for a ref literally named
    empty string, which is a 404 rather than the repository default.
    """
    args.model_revision = args.model_revision or None
    args.sampling_profile = args.sampling_profile or None


def _apply_sampling_profile(args, checkpoint_values: dict) -> dict:
    """Merge the registry's approved values for this workload over the checkpoint's.

    Tier 2 over tier 3, both in the bare-key namespace. No profile requested is
    today's behaviour byte for byte and never opens the registry file, so the
    registry's `yaml` import stays unreached. That bounds where a missing PyYAML
    can surface; it does not make PyYAML optional for the server, which imports
    `transformers` and through it `huggingface_hub.utils._fixes`, where `import
    yaml` is unconditional.
    """
    profile = args.sampling_profile
    if not profile:
        return checkpoint_values

    from tnd.sampling_profiles import (
        RegistryError, UnknownProfile, load_registry, merge, registry_path,
        resolve,
    )

    try:
        registry = load_registry()
        # The registry keys the approved name and pin, not a model source's local root.
        values = resolve(registry, getattr(args, "model_uri", None) or args.model,
                         getattr(args, "model_revision_uri", args.model_revision), profile)
    except (RegistryError, UnknownProfile) as exc:
        # Never a substitution. The operator named a combination that does not
        # exist; serving something else would misreport what the box runs.
        raise SystemExit(f"--sampling-profile {profile}: {exc}") from exc

    logger.info(
        "sampling_profile: applied %s to %s@%s from %s (registry_version %s) — %s",
        profile, args.model, args.model_revision, registry_path(),
        registry["registry_version"],
        ", ".join(f"{k}={v}" for k, v in sorted(values.items())),
    )
    shadowed = sorted(set(values) & set(checkpoint_values))
    if shadowed:
        logger.info(
            "sampling_profile: %s overrides the checkpoint's value for %s",
            profile, ", ".join(shadowed),
        )
    return merge(values, checkpoint_values)


def _sampling_defaults_kwargs(args, model_dir: str) -> dict:
    """Both startup-time sampling tiers, collapsed into Server arguments.

    Tier 3 is the checkpoint, tier 2 the launch profile; they merge in the
    bare-key namespace and are renamed to ``default_*`` once, at the end.
    Tier 1 (the request) and tier 4 (the protocol constants) belong to the C++
    parser, which uses what this returns as the fallback for any sampling field
    a request body omits.
    """
    checkpoint_values = _checkpoint_sampling_values(args.generation_config, model_dir)
    return _to_server_kwargs(_apply_sampling_profile(args, checkpoint_values))


def resolve_tp_device(device: str, tp_size: int, tp_rank: int) -> str:
    """Give a tensor-parallel rank an EXPLICITLY INDEXED device.

    ``--device`` defaults to the bare string ``"cuda"``. That is not a device,
    it is a lookup: torch resolves it against the CURRENT device of whichever
    thread evaluates it, and ``torch.cuda.set_device`` is thread-local. The
    weights load on the main thread (so, ``cuda:<tp_rank>``); the forward runs
    on the C++ ServeLoop's driver thread (so, ``cuda:0``). Rank 7 then gathers
    a ``cuda:0`` index against a ``cuda:7`` embedding table and dies. Rank 0 is
    unaffected, which is how this reached an 8-GPU node.

    Naming the index removes the lookup. Rules, in order:

    * ``tp_size <= 1`` -- return unchanged. One rank has no ambiguity to
      resolve, and rewriting it would change the single-GPU path for nothing.
    * an already-indexed device (``cuda:3``) -- return unchanged. The operator
      said which GPU; overriding that would be surprising and would break the
      one workaround available before this function existed.
    * a non-CUDA device (``cpu``, ``meta``) -- return unchanged. There is no
      index to add.
    * a bare ``cuda`` -- return ``cuda:<tp_rank>``.

    Pure, so it is tested without a GPU:
    ``tests/test_tp_rank_device_binding.py``.
    """
    if tp_size <= 1:
        return device
    text = str(device).strip()
    if text != "cuda":
        # "cuda:N" (already explicit), "cpu", "meta", or anything else the
        # caller meant literally.
        return device
    return f"cuda:{int(tp_rank)}"


def _bind_rank_context_device(args, manifest_path: str | None = None):
    """Bind this process to the CUDA device its ``RankContext`` resolves.

    The distributed replacement for the ``--tp-rank`` → ``cuda:<tp_rank>``
    conflation: with a rank manifest, the process-visible ordinal comes from
    ACTUAL CUDA enumeration against the manifest's GPU UUID
    (``RankContext.cuda_ordinal``), not from a launcher coordinate. With
    ``CUDA_VISIBLE_DEVICES=3`` the visible ordinal is 0 while the local rank is
    3 — the two must never be equated.

    Returns the ``RankContext`` when a manifest was consumed, else ``None``.
    ``None`` is the CPU-only default: ``args.device`` and the current torch
    device are left untouched, byte-identical to pre-RDMA.

    Raises (never silently skips) when the manifest is set but the native
    backend is not importable — see ``kv_cache.build_rank_context``.
    """
    manifest = manifest_path or os.environ.get("TND_DISTRIBUTED_MANIFEST", "")
    if not manifest:
        return None
    from tnd import kv_cache as distributed_ops

    rank_ctx = distributed_ops.build_rank_context(manifest)
    ordinal = int(rank_ctx.cuda_ordinal)
    import torch

    torch.cuda.set_device(ordinal)
    # Indexed device, exactly as the TP path does: the forward runs on the C++
    # driver thread, where a bare "cuda" would resolve to 0.
    args.device = f"cuda:{ordinal}"
    # Held for the process lifetime: the mesh it pins must not be reparsed, and
    # the shutdown path reads its epoch for the final log.
    args.rank_ctx = rank_ctx
    # The adapter module (`from tnd import kv_cache as distributed_ops`) that
    # `InferenceWorker._drive` binds through — `distributed_ops.bind_thread`
    # takes exactly `args.rank_ctx` and `distributed_ops.unbind_thread` the
    # handle. Stored on `args` beside the context so a construction site passes
    # BOTH without importing the adapter a second time (a second import would
    # be a second source of truth for `rdma_enabled()`).
    #
    # NOTE: this module builds no `InferenceWorker`. The tnd serve path drives
    # `GenerationModelRunner` through the C++ `ServeLoop`, and THAT driver
    # thread binds natively from the same manifest (`Server::serve()` →
    # `ServeLoop::set_rank_context`). The Python worker is constructed in
    # `tnd.llm.LLM.__init__`, a separate entry point.
    args.distributed_ops = distributed_ops
    logger.info(
        "distributed placement: node=%s global_rank=%d/%d local_rank=%d "
        "group_rank=%d cuda_ordinal=%d epoch=%s",
        getattr(rank_ctx, "node_id", "?"),
        int(rank_ctx.global_rank), int(rank_ctx.world_size),
        int(rank_ctx.local_rank), int(rank_ctx.group_rank), ordinal,
        getattr(rank_ctx, "epoch_id", "?"),
    )
    return rank_ctx


def _report_degraded(forward_cb) -> None:
    """Print the one ``[TND-DEGRADED]`` line every serving process emits at exit.

    A harness never has to infer health from the absence of a traceback.
    ``degraded_batches=0`` is the positive statement that this process's
    numbers are trustworthy; scripts/bench-node.sh voids the arm on any
    non-zero count.
    """
    _stats = getattr(forward_cb, "degraded_stats", None)
    _d = _stats() if callable(_stats) else {"batches": 0, "rows": 0,
                                            "first_exc": None}
    print(
        f"[TND-DEGRADED] degraded_batches={_d['batches']} "
        f"degraded_rows={_d['rows']} first_exc={_d['first_exc']}",
        flush=True,
    )
    if _d["batches"]:
        logger.error(
            "THIS PROCESS DEGRADED %d BATCH(ES) / %d ROW(S) (first exception: "
            "%s). The forward raised and every in-flight request was drained "
            "to failed{engine_unavailable}, so any throughput or latency "
            "figure from this run is invalid.",
            _d["batches"], _d["rows"], _d["first_exc"],
        )
    if _d.get("ep_ledger_distrust"):
        # A second line, so the first keeps the format the bench scripts read.
        print(f"[TND-DEGRADED] ep_exchange_ledger: {_d['ep_ledger_distrust']}", flush=True)


def _teardown_runner(runner, args) -> None:
    """Release the runner's distributed resources, in the only safe order."""
    # Stop any detached host-tier restore worker before destroying CUDA graphs
    # or deregistering RDMA memory regions over the KV pool. Leaves spaces and
    # counters intact so the atexit host-tier summary still logs normally.
    _tier = getattr(runner, "kv_host_tier", None)
    _stop_w = getattr(_tier, "stop_restore_worker", None)
    if callable(_stop_w):
        _stop_w()
    # EP Phase 0 teardown: the CUDA-graph banks must be destroyed BEFORE the
    # EpDispatcher's ncclCommFinalize (hangs on a live cudaGraphExec; proven).
    # No-op when EP was never wired — non-EP shutdown is byte-identical.
    from tnd._ep_runner import teardown_ep_dispatcher
    teardown_ep_dispatcher(runner)
    # Same ordering rule for the TP group (its dtor finalizes the TP NCCL
    # comm). Both teardowns drop the graph banks first and are idempotent, so
    # running them back to back is safe under EP, TP, or neither.
    from tnd._tp_runner import teardown_tp_group
    teardown_tp_group(runner)
    # DISTRIBUTED PLACEMENT teardown, LAST: deregister the RDMA MRs only after
    # every CUDA graph is gone (the EP/TP teardowns above destroy the graph
    # banks), so no captured launch still addresses a pool being released. A
    # failed deregistration raises here — the process must not keep serving
    # against a quarantined MR. No-op when nothing was registered.
    runner.teardown_distributed()
    _rank_ctx = getattr(args, "rank_ctx", None)
    if _rank_ctx is not None:
        logger.info(
            "distributed placement: KV memory regions deregistered for "
            "epoch=%s", getattr(_rank_ctx, "epoch_id", "?"),
        )


# The FlashInfer ops DeepSeek-V4's fused MXFP8 x MXFP4 MoE loads. The
# `flashinfer-jit-cache` wheel ships them compiled; without them FlashInfer
# compiles them at first use -- 626 s and 1,047 s of "V4 fused-MoE warm" on two
# fresh B300s (2026-10-13). debian/postinst and tnd-setup check the same four.
_FI_V4_MOE_PREBUILT_OPS = (
    "moe_utils", "mxfp8_quantization_sm100", "fused_moe_trtllm_sm100", "trtllm_utils",
)


def flashinfer_aot_status() -> str:
    """One start-up log line: is FlashInfer's AOT dir active, and how many of
    the V4 fused-MoE ops does it hold.

    Reads ``flashinfer.jit.env.FLASHINFER_AOT_DIR``, the directory FlashInfer
    loads an op from when ``<dir>/<op>/<op>.so`` exists (``jit/core.py``,
    ``is_aot``). Imports nothing when FlashInfer is not installed. Never raises:
    a status line must not stop a server.
    """
    import importlib.util
    from pathlib import Path

    n = len(_FI_V4_MOE_PREBUILT_OPS)
    try:
        if "flashinfer" not in sys.modules and importlib.util.find_spec("flashinfer") is None:
            return "FlashInfer AOT dir: FlashInfer is not installed"
        from flashinfer.jit import env as fi_env

        aot = Path(fi_env.FLASHINFER_AOT_DIR)
    except Exception as e:  # noqa: BLE001
        return f"FlashInfer AOT dir unreadable ({type(e).__name__}: {e})"
    if not aot.is_dir():
        return (f"FlashInfer AOT dir inactive ({aot} does not exist): 0/{n} V4 fused-MoE "
                f"ops prebuilt; FlashInfer compiles every op at first use")
    missing = [op for op in _FI_V4_MOE_PREBUILT_OPS if not (aot / op / f"{op}.so").is_file()]
    line = f"FlashInfer AOT dir active ({aot}): {n - len(missing)}/{n} V4 fused-MoE ops prebuilt"
    if missing:
        line += (f"; missing {', '.join(missing)} -- FlashInfer compiles them at first use "
                 f"(10-17 min on a fresh B300)")
    return line


def _serve_tnd(args) -> None:
    """Serve the native TND paged engine over the C++ HTTP server.

    This is the pre-existing tnd.serve body: build the PyTorch runner + the
    C++ ``_tnd_server.Server`` and block in its httplib accept loop. The C++
    HTTP server is used ONLY in this serve mode; ``tnd`` otherwise runs as a
    library / low-level optimizer. Reached only for ``--engine tnd``.
    """
    # Imports are local so `tnd-serve --help` (and the unit-level bridge tests)
    # do not require torch / the CUDA extension to be importable.
    import os
    # Bound here, before its first read below. A `from ... import` lower in this
    # function makes the name local to ALL of it, so a read above that import
    # raises UnboundLocalError and no server starts (PR #900).
    from tnd.config import ep_world_size

    # TP Phase 0: env must be set before the model loader shards weights. It is
    # already set in main() ahead of the NCCL preload guard; repeat here so the
    # _serve_tnd() body is self-contained and the CLI args are the source of
    # truth. World size 1 is the no-op single-GPU path.
    tp_size = args.tensor_parallel_size
    warn_if_single_gpu_on_a_multi_gpu_node(
        tp_size, logger, ep_size=max(int(getattr(args, "expert_parallel_size", 1) or 1),
                                     ep_world_size()))
    if tp_size > 1:
        os.environ["TND_TP_WORLD_SIZE"] = str(tp_size)
        os.environ["TND_TP_RANK"] = str(args.tp_rank)
        if args.tp_master_addr:
            os.environ["TND_TP_MASTER_ADDR"] = args.tp_master_addr
            os.environ["MASTER_ADDR"] = args.tp_master_addr
        if args.tp_master_port > 0:
            os.environ["TND_TP_MASTER_PORT"] = str(args.tp_master_port)
            os.environ["MASTER_PORT"] = str(args.tp_master_port)
        import torch

        torch.cuda.set_device(args.tp_rank)
        # BIND THE RUNNER'S DEVICE TO THIS RANK, EXPLICITLY.
        #
        # `--device` defaults to the bare string "cuda", which resolves against
        # whichever thread is asking. The weights load here, on the main
        # thread, so they land on cuda:<tp_rank> -- but the forward runs on the
        # C++ ServeLoop's driver thread, where "cuda" is still cuda:0. An
        # indexed device is thread-independent and removes the ambiguity at the
        # source; `_pin_thread_device` in model_runner covers the kernels that
        # read the CURRENT device rather than their operands.
        args.device = resolve_tp_device(args.device, tp_size, args.tp_rank)

    # DISTRIBUTED PLACEMENT. When TND_DISTRIBUTED_MANIFEST names a rank mesh,
    # the process-visible CUDA ordinal comes from enumeration against the mesh's
    # GPU UUID, NOT from the TP subgroup coordinate used above — a rank can be
    # local_rank 3 with CUDA_VISIBLE_DEVICES=3 (visible ordinal 0). The C++
    # Server::serve() parses the same manifest independently for the driver
    # thread's binding. Manifest unset => a no-op; the resolved context (when
    # any) lands on args.rank_ctx for the shutdown path.
    _bind_rank_context_device(args)

    # --mtp-speculative auto|on|off becomes a bool here, before its first reader
    # (`apply_layout_settings` below) and before the model load. `on` under EP or TP stops.
    _resolve_mtp_speculative(args)

    # The engine switches whose best value depends on the layout, the GPU family and the model
    # (`tnd.layout_config.LAYOUT_ENV_RULES`), decided once and logged one line each. Before any
    # module reads them: `tnd.model_runner` reads TND_RELEASE_REUSE_CACHE when it is imported.
    if getattr(args, "auto_config", False):
        apply_layout_settings(args)

    # FlashInfer paged-prefill is the engine-wide default now (see
    # python/tnd/attention.py:flashinfer_prefill_active) — no per-process env
    # shim needed here. Operators can force the legacy eager varlen prefill with
    # TND_PREFILL_BACKEND=varlen for A/B/debug.

    # L1-C dual-stream overlap default-on. The runner + KV-pool auto-sizer read
    # TND_OVERLAP_MODE via tnd.config.overlap_enabled() (default "1"). The
    # --overlap / --no-overlap flag (default None == "not forced") only sets the
    # env var when explicitly passed, so an operator-set TND_OVERLAP_MODE wins.
    if args.overlap is not None:
        os.environ["TND_OVERLAP_MODE"] = "1" if args.overlap else "0"
    # TP serving: rank 0 serves and publishes each step; ranks > 0 build no
    # Server and replay those steps (tnd._tp_runner). Not under the EP convoy,
    # which runs its own ServeLoop on every rank.
    from tnd._ep_runner import ep_wiring_requested
    tp_follower_mode = tp_size > 1 and not ep_wiring_requested()
    if tp_follower_mode:
        # Every rank replays rank 0's steps, but the L1-C overlap split runs a
        # replayed graph's NCCL kernels beside eager NCCL kernels on a second
        # stream, and on one communicator those are not ordered against each
        # other: ranks could pair different collectives. Forced off here,
        # before the runner is built, so every reader of overlap_enabled()
        # (KV headroom, prefill workspace, dispatch, the log below) agrees.
        if args.overlap:
            logger.warning("--overlap is ignored at --tensor-parallel-size %d", tp_size)
        os.environ["TND_OVERLAP_MODE"] = "0"
        logger.info(
            "TP=%d: L1-C dual-stream overlap OFF (its two streams cannot "
            "order collectives on one communicator)", tp_size)
        if args.mtp_speculative or (args.ngram_speculative and args.spec_tokens > 0):
            raise SystemExit(
                "speculative decoding does not run under tensor parallelism: "
                "rank 0's speculative callback keeps per-request draft state "
                "that the other ranks, which only replay rank 0's batches, do "
                "not have. Drop --mtp-speculative / --ngram-speculative, or "
                "serve with --tensor-parallel-size 1."
            )
    if ep_wiring_requested() and ep_world_size() > 1:
        # The runner refuses the split under EP with peers (`overlap_mode_allowed`:
        # a graphed decode forward beside an eager prefill forward is two dispatch
        # sequences no peer shares, LOCKSTEP-M). Said here so the log and the KV
        # headroom agree with it; until 2026-10-15 every EP4 rank logged "ON".
        if args.overlap:
            logger.warning("--overlap is ignored under expert parallelism (world %d)",
                           ep_world_size())
        os.environ["TND_OVERLAP_MODE"] = "0"
    # Resolve the prefix-caching tri-state to the bool the rest of the function
    # (and Server) expects, keeping the one bit that distinguishes "asked for it"
    # from "took the default" — the capability gate below needs it.
    explicit_prefix_caching = args.prefix_caching is not None
    if args.prefix_caching is None:
        args.prefix_caching = True
    args.prefix_caching = _mtp_prefix_caching(
        args.mtp_speculative, args.prefix_caching, explicit_prefix_caching,
        _spec_slot_keying_supported())
    # Chunked prefill cap — read by the C++ ServeLoop ctor
    # (TND_MAX_PREFILL_TOKENS). Flag only sets the env when explicitly
    # positive so an operator-set env var wins when the flag is absent.
    # `None` means "flag absent" (auto-config may choose, or an operator-set env
    # var stands). An explicit value — INCLUDING 0 — is the operator speaking and
    # is published verbatim; the C++ side reads 0/negative as unchunked
    # (serve_loop.cpp: `if (v > 0 ...)`), so "0" is how "off" is expressed.
    # Before this, default=0 made "absent" and "explicit 0" the same value and
    # the `> 0` test dropped the explicit off, so `--max-prefill-tokens 0` was a
    # silent no-op and auto-config then set 1024.
    # `auto` (or flag and env both absent) is auto mode: it leaves the flag as
    # None here, and a DeepSeek-V4 runner sets the budget once its chunk graphs
    # are captured (`publish_auto_prefill_budget`, below the runner build).
    begin_auto_prefill_budget(args)
    if getattr(args, "max_prefill_tokens", None) is not None:
        os.environ["TND_MAX_PREFILL_TOKENS"] = str(args.max_prefill_tokens)
    # Prefill-admission cap (TND_MAX_PREFILL_SEQS), read by the C++ ServeLoop
    # ctor like the chunk budget above. Same rule: the flag publishes an
    # explicit value (0 = off); an operator-set env var stands when the flag
    # is absent. The V4 long-prompt study, lever 1: with a large KV pool every long prompt was admitted at once and
    # the per-step prefill budget split among all of them (c64: 0 of 256 done).
    if getattr(args, "max_prefill_seqs", None) is not None:
        os.environ["TND_MAX_PREFILL_SEQS"] = str(args.max_prefill_seqs)
    if os.environ.get("TND_MAX_PREFILL_SEQS", "").strip() not in ("", "0"):
        logger.info("prefill admission cap: max_prefill_seqs=%s (TND_MAX_PREFILL_SEQS / "
                    "--max-prefill-seqs); prompts past the cap wait in arrival order",
                    os.environ["TND_MAX_PREFILL_SEQS"])
    # Cascade env MUST be set before any `tnd.*` import — attention.py snapshots
    # TND_ENABLE_CASCADE at import. tnd.config imports only stdlib today, but
    # set it here (ahead of the config import) to stay robust. --cascade forces
    # ON; an operator-set env var wins when the flag is absent. Self-gated by
    # use_cascade_attention -> no-op outside the long-shared-prefix regime.
    if args.cascade is not None:
        os.environ["TND_ENABLE_CASCADE"] = "1" if args.cascade else "0"
    from tnd.config import overlap_enabled
    logger.info(
        "L1-C dual-stream overlap: %s (TND_OVERLAP_MODE=%s)",
        "ON" if overlap_enabled() else "OFF",
        os.environ.get("TND_OVERLAP_MODE", "1 (default)"),
    )
    from tnd.attention import cascade_mode
    logger.info(
        "Cascade shared-prefix decode: %s (TND_ENABLE_CASCADE=%s)",
        cascade_mode().upper(),
        os.environ.get("TND_ENABLE_CASCADE", "unset (default auto)"),
    )
    logger.info(
        "Prefix caching (shared-prefix KV reuse): %s%s",
        "ON" if args.prefix_caching else "OFF",
        "" if args.prefix_caching
        else " — cascade decode cannot engage without it",
    )
    # Speculative decoding config log (#7 spec-decode serve wiring).
    if args.mtp_speculative:
        # DeepSeek-V4's MTP head drafts one token per step; the model verifies
        # it in a two-row step (`V4ForCausalLM._decode_pairs`). The block is
        # built only when asked for (3.3 GiB of experts): set before the runner
        # constructs the model (`tnd.config.set_mtp_env`). A mixed step takes the
        # two-stream split by the rule it follows with MTP off.
        from tnd.config import set_mtp_env
        set_mtp_env()
        args.spec_tokens = 1
        logger.info("%s Speculative decoding: DeepSeek-V4 MTP head (K=1), greedy verify; "
                    "prefix caching %s", MTP_TAG_CONFIG,
                    "on" if args.prefix_caching else "off")
    elif args.ngram_speculative and args.spec_tokens > 0:
        logger.info(
            "Speculative decoding: n-gram/prompt-lookup (K=%d, n=%d..%d) — "
            "zero-cost draft, no draft model",
            args.spec_tokens, args.ngram_min, args.ngram_max,
        )
        # Overlap mode is incompatible with spec-decode (scheduler_core.cpp:170).
        os.environ["TND_OVERLAP_MODE"] = "0"
    elif args.spec_tokens > 0:
        logger.warning(
            "--spec-tokens=%d set but --ngram-speculative not enabled; "
            "speculative decoding will NOT engage (need a proposer).",
            args.spec_tokens,
        )

    # Publish the RESOLVED draft width. The EP dispatcher sizes its packet
    # slabs from the tightest per-step token bound it can prove, and a
    # spec-verify row is the one row class that escapes the prefill budget
    # while carrying more than one token (scheduler_core.cpp:390-397). Without
    # this value tnd._ep_runner cannot prove a bound and falls back to the
    # loose batched-tokens cap. Exported AFTER the --mtp-speculative branch
    # above, so K=1 forced by MTP is what ships, not the parsed 0.
    os.environ["TND_SPEC_TOKENS"] = str(int(args.spec_tokens))

    # _tnd_server is the pybind module. Installed / DEB layout puts it in the
    # tnd package (site-packages/tnd/_tnd_server*.so), mirroring _paged_core;
    # the build tree also keeps a top-level copy in build/. Try the package
    # member first, fall back to a top-level import (e.g. PYTHONPATH=build).
    try:
        from tnd import _tnd_server  # type: ignore
    except ImportError:
        import _tnd_server  # type: ignore
    # The compile log (`tnd.compile_log`): counts every JIT
    # compile from here on, prints one line per compile after ready, and feeds the C++
    # compile clock the EP convoy's heartbeat reports. Hooked again after the model
    # loads, for the libraries that load with it.
    from tnd import compile_log
    compile_log.set_native(getattr(_tnd_server, "compile_begin", None),
                           getattr(_tnd_server, "compile_end", None),
                           getattr(_tnd_server, "served_step", None))
    compile_log.install()
    from transformers import AutoConfig

    # The C++ Server reads tokenizer.json / tokenizer_config.json directly off
    # the filesystem (csrc/tokenize/tokenizer.cpp::from_pretrained reads
    # "<model_dir>/tokenizer.json"). When --model is an HF repo id rather than a
    # local directory, resolve it to the local snapshot dir in the hub cache
    # first; snapshot_download is a no-op metadata lookup when already cached.
    # The PyTorch runner / AutoConfig accept the repo id directly, so only the
    # C++ Server's model_dir needs this resolution.
    model_dir = args.model
    if not os.path.isdir(model_dir):
        from huggingface_hub import snapshot_download

        try:
            model_dir = snapshot_download(
                args.model,
                revision=args.model_revision,
                allow_patterns=[
                    "*.json",
                    "*.txt",
                    "*.model",
                    "*.jinja",
                    "*.tiktoken",
                    "tokenizer*",
                    "vocab*",
                    "merges*",
                ],
            )
        except Exception as exc:  # noqa: BLE001 -- offline with a partial cache
            # huggingface_hub >= 1.x refuses a cached snapshot offline when one
            # pattern-matched file is absent; the cached folder still holds the
            # tokenizer files this server reads (model_loader._cached_snapshot_folder).
            from tnd.model_loader import _cached_snapshot_folder
            model_dir = _cached_snapshot_folder(args.model, args.model_revision)
            if model_dir is None:
                raise
            model_dir = snapshot_download(
                args.model,
                revision=os.path.basename(model_dir),
                local_files_only=True,
                allow_patterns=[
                    "config.json",
                    "generation_config.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "chat_template.jinja",
                ],
            )
            logger.warning("Using cached snapshot %s for the C++ tokenizer: "
                           "snapshot_download raised %s", model_dir,
                           type(exc).__name__)
        logger.info("Resolved C++ tokenizer model_dir: %s", model_dir)

    # DeepSeek-V4.1 is refused here, with the list of what is missing, before
    # any AutoConfig call below (transformers 5.18 does not know deepseek_v41)
    # and before any weight is downloaded. model_dir holds config.json by now.
    from tnd.models.deepseek_v41 import refuse_deepseek_v41_dir
    refuse_deepseek_v41_dir(model_dir)

    # What the checkpoint asks to be served with. These become the fallback the
    # C++ request parser uses for any sampling field a request body omits, so a
    # client that names the field still wins.
    generation_defaults = _sampling_defaults_kwargs(args, model_dir)

    from tnd.config import _default_max_blocks_per_seq
    from tnd.model_runner import GenerationModelRunner
    from tnd.tokenizer import Tokenizer

    # Resolve max_blocks_per_seq exactly as LLM.__init__ does: the C++ engine,
    # --max-num-seqs auto: the final cap needs the KV pool size, which is only
    # known after the weights load (compute_auto_num_gpu_blocks takes a
    # POST-weight-load memory probe). Resolve the sentinel here to a provisional
    # int so the runner can size its CUDA-graph capture buckets, then narrow it
    # once the pool is resolved. The cap is only ever lowered afterwards —
    # raising it past the captured buckets would drop decode off the graph path.
    # Resolve the --max-num-seqs sentinel BEFORE auto-config runs.
    #
    # Until 2026-08-04 the auto-config block below ran FIRST and rewrote the
    # "auto" sentinel to a plain int, so by the time this block was reached
    # `isinstance(args.max_num_seqs, str)` was already False, `auto_max_num_seqs`
    # stayed False, and `_resolve_max_num_seqs(..., auto=False)` never derived
    # anything. Net effect: `--max-num-seqs auto` silently lost its post-weight-
    # load refinement — the one that uses the REAL KV pool — and was replaced by
    # auto-config's pre-load ESTIMATE. Ordering these two blocks the other way
    # round keeps both: auto-config fills the unset knobs, and the sentinel
    # still reaches the accurate path.
    auto_max_num_seqs = False
    explicit_max_num_seqs = False
    if isinstance(args.max_num_seqs, str):
        if args.max_num_seqs.strip().lower() == "auto":
            if args.expected_seq_len <= 0:
                raise SystemExit(
                    "--max-num-seqs auto requires --expected-seq-len N. The "
                    "engine cannot know request lengths at boot, and the "
                    "worst case (max_blocks_per_seq * block_size) derives an "
                    "unusably small cap."
                )
            auto_max_num_seqs = True
            args.max_num_seqs = _AUTO_MAX_NUM_SEQS_PROVISIONAL
        else:
            args.max_num_seqs = int(args.max_num_seqs)
            explicit_max_num_seqs = True
    elif args.max_num_seqs is None:
        args.max_num_seqs = _DEFAULT_MAX_NUM_SEQS
    else:
        explicit_max_num_seqs = True

    # Recorded BEFORE auto-config, which fills in both of the inputs it reads:
    # the FlashInfer capability gate below refuses an operator-requested chunk
    # budget but only downgrades an auto-derived one.
    explicit_chunk_budget = _chunk_budget_is_explicit(args)

    if getattr(args, "auto_config", False):
        _apply_auto_config(args, explicit_max_num_seqs=explicit_max_num_seqs)
    # Unset and not decided by auto-config (no auto-config, no CUDA device, a DeepSeek-V4 or
    # V4.1 branch): the model dtype, as before the flag became tri-state.
    if args.kv_cache_dtype is None:
        args.kv_cache_dtype = "auto"

    # NOTE: the derived chunk budget is exported inside _apply_auto_config
    # itself (see the TND_MAX_PREFILL_TOKENS comment there) — the env export
    # ~120 lines above runs before this block and cannot carry a derived value.

    # --- --block-size default resolution ------------------------------------
    # The flag's argparse default is None (tri-state, same shape as
    # --max-num-seqs) so "operator set it" is distinguishable from "left
    # unset"; only None is resolved here. An explicit value ALWAYS wins, even
    # a misaligned one: the operator is the one who can see their deployment's
    # memory budget, and a wrong value fails loudly where it matters
    # (V4PagedKVCache / V4PagedCompressor refuse block_size % max_ratio != 0
    # at arena build) instead of being silently "corrected" here.
    #
    # DeepSeek-V4 pools compressor entries per LOGICAL BLOCK
    # (entries_per_block = block_size // ratio, ratios up to 128 on V4-Flash),
    # so the generic 16 is not a smaller version of the right answer: a
    # ratio-128 layer would get 0.125 entries per block — a broken stride, not
    # a layout. 128 is the smallest legal block size for V4.
    #
    # hf_config is loaded once here and reused for the max_blocks_per_seq
    # default below, which needs the same config's context window.
    # Loaded every time, since 2026-12-16: an explicit --max-blocks-per-seq is
    # checked against the model's position table too.
    hf_config = _v41_hf_config(args.model, args.model_revision)
    if hf_config is None:
        hf_config = AutoConfig.from_pretrained(
            args.model, trust_remote_code=args.trust_remote_code,
            revision=args.model_revision,
        )
    if args.kv_cache_dtype == "fp8_e4m3fn":
        # Refuse a combination the kernels cannot serve before the weights load, not on
        # the first request (`tnd.kv_spec.fp8_kv_refusal`).
        from tnd.kv_spec import fp8_kv_refusal
        _fp8_refusal = fp8_kv_refusal(hf_config, ngram_spec_tokens=_ngram_spec_tokens(args))
        if _fp8_refusal is not None:
            raise SystemExit(_fp8_refusal)
    if args.block_size is None:
        # Derive the default block size from the checkpoint's CacheSpec
        # (CacheSpec.resolve_block_size): 16 for dense/MLA, 128 for DeepSeek-V4
        # (lcm of kernel alignment and per-layer compressor strides) and V4.1.
        from tnd.kv_spec import resolve_config_block_size
        args.block_size, _bs_spec = resolve_config_block_size(hf_config, None)
        logger.info(
            "block_size resolved to %d (%s cache spec, min_block_size=%d)",
            args.block_size, _bs_spec.family, _bs_spec.min_block_size(),
        )

    # the CUDAGraphBuffers, AND the C++ Server all size per-seq buffers from
    # this value, so the Python runner and the C++ Server must agree on it.
    max_blocks_per_seq = args.max_blocks_per_seq
    if max_blocks_per_seq is not None:
        max_blocks_per_seq, _cap_why = clamp_explicit_max_blocks_per_seq(
            int(max_blocks_per_seq), hf_config, int(args.block_size))
        if _cap_why is not None:
            logger.warning("auto-config: %s", _cap_why)
            args.max_blocks_per_seq = max_blocks_per_seq
    if max_blocks_per_seq is None:
        # `_apply_auto_config` prices the KV pool for the V4 and V4.1 branches and leaves it
        # on `args`. Bound the cap by it: a sequence longer than the whole pool can never be
        # served, and every per-seq shape (the block_table width, the CSR per-step tensor, the
        # chunk-graph context ladder, `_v41_runtime_reserve`) is sized from this number.
        pool_tokens = getattr(args, "_auto_pool_tokens", None)
        declared = _default_max_blocks_per_seq(hf_config, args.block_size)
        max_blocks_per_seq = per_seq_cap_blocks(args, hf_config, args.block_size)
        logger.info(
            "auto-config: max_blocks_per_seq=%d (per-seq token cap=%d) -- derived from the "
            "checkpoint's declared window (%d blocks)%s; --max-blocks-per-seq overrides",
            max_blocks_per_seq, max_blocks_per_seq * args.block_size, declared,
            (f", bounded by the KV pool this node priced ({pool_tokens} tokens)"
             if pool_tokens and max_blocks_per_seq < declared else ""),
        )

    # The engine's vocab size is len(tokenizer) (NOT the padded LM-head dim) —
    # it sizes the BatchAssembler bitmask + CUDAGraphBuffers; a mismatch with
    # the C++ Server's vocab_size causes an OOB read in graph populate.
    tokenizer = Tokenizer(
        args.model, trust_remote_code=args.trust_remote_code,
        revision=args.model_revision,
    )
    engine_vocab_size = tokenizer.vocab_size

    # Build the runner FIRST. ``--num-gpu-blocks 0`` (the AUTO default) makes
    # BaseModelRunner probe GPU memory after the weights load and size the KV
    # pool itself; the resolved count lands on ``runner.num_gpu_blocks``. We
    # then hand that SAME number to the C++ Server below so the Python KV cache
    # (already allocated inside the runner) and the C++ BlockManager size from
    # an identical block count. ``--num-gpu-blocks N`` (N>0) forces a static
    # pool and is honoured verbatim by both.

    # Which ids end a sequence. Resolved HERE, not inside the runner: this is
    # the only place that holds all three sources at once — the downloaded
    # snapshot dir (generation_config.json), the HF config, and the tokenizer.
    # It must happen before the runner is constructed, because the runner
    # captures its CUDA graphs during __init__ and the EOS comparison is baked
    # into the captured graph.
    from tnd.generation_config import resolve_eos_token_ids

    eos_ids = resolve_eos_token_ids(
        model_dir=model_dir, tokenizer=tokenizer,
    )
    logger.info("eos ids: %s", eos_ids.describe())

    _v41_window_planes(args)
    v4_window_planes_auto(os.environ, args)
    _v4_window_planes(args)
    _v41_check_hardware(args)
    _v41_check_fit(args, max_blocks_per_seq)
    # Before the runner, whose V4 fused-MoE warm is where a missing op compiles.
    logger.info("%s", flashinfer_aot_status())
    # Before the runner: the model allocates checkpoint planes while it is built.
    state_checkpoints_off_where_unwired(args, _tnd_server.Server)
    runner = GenerationModelRunner(
        model_name_or_path=args.model,
        dtype=args.dtype,
        device=args.device,
        # 0 => AUTO. The runner treats None/0 identically as the AUTO sentinel.
        num_gpu_blocks=args.num_gpu_blocks or None,
        block_size=args.block_size,
        trust_remote_code=args.trust_remote_code,
        revision=args.model_revision,
        enable_cuda_graph=not args.no_cuda_graph,
        max_batch_size=args.max_num_seqs,
        max_blocks_per_seq=max_blocks_per_seq,
        max_num_batched_tokens=args.max_num_batched_tokens,
        engine_vocab_size=engine_vocab_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        kv_cache_dtype=args.kv_cache_dtype,
        quantization=args.quantization,
        eos_token_ids=eos_ids.ids,
        mtp_entry="serve",
        mtp_requested=bool(args.mtp_speculative),
    )

    # TP Phase 0: attach the process-wide TpGroup to the model after the load
    # (the loader already sharded the weights from the same env) and before any
    # CUDA-graph capture. The runner's own maybe_attach_tp_group normally does
    # this; the explicit call here is the serve.py seam and is idempotent.
    if tp_size > 1:
        from tnd._tp_ops import make_tp_group

        if getattr(runner.model, "_tp_group", None) is None:
            tp_group = make_tp_group(
                tp_size, args.tp_rank, runner.config.hidden_size
            )
            runner.model.attach_tp_group(tp_group)
            logger.info(
                "TP Phase 0: TpGroup world=%d rank=%d hidden=%d attached to model.",
                tp_size, args.tp_rank, runner.config.hidden_size,
            )

        # TP weight sharding: shard the model for the attached TP group if the
        # model exposes a shard_for_tp method.
        tp_group = getattr(runner.model, "_tp_group", None)
        if tp_group is not None and hasattr(runner.model, "shard_for_tp"):
            runner.model.shard_for_tp(tp_group)
            # `shard_for_tp` DOCUMENTS that it takes either a real
            # `torch.classes.tnd_tp.TpGroup` (world_size()/rank() METHODS) or a
            # `tnd.config.TpShard` geometry object (world/rank FIELDS) -- the
            # loader passes the latter, the runner attaches the former later.
            # This log line assumed only the first, so on the loader's object it
            # raised AFTER the sharding had already succeeded:
            #
            #   AttributeError: 'TpShard' object has no attribute 'world_size'
            #
            # Measured on 8xB300 (2026-08-24): GLM-5.2-FP8 loaded, sharded, and
            # then died on the line announcing it. Nothing reached this code
            # before because every earlier attempt failed further up.
            _w = tp_group.world_size() if callable(
                getattr(tp_group, "world_size", None)) else getattr(
                    tp_group, "world", -1)
            _r = tp_group.rank() if callable(
                getattr(tp_group, "rank", None)) else getattr(
                    tp_group, "rank", -1)
            logger.info(
                "TP Phase 0: shard_for_tp applied (world=%s rank=%s).", _w, _r,
            )

    tp_channel = None
    if tp_follower_mode:
        tp_channel = getattr(runner, "_tp_batch_channel", None)
        if tp_channel is None:
            raise SystemExit(
                f"--tensor-parallel-size {tp_size} needs the TP batch channel "
                "to send rank 0's steps to the other ranks, and this build's "
                "_paged_core has none (see the warning above)."
            )

    # Single source of truth for the block count: whatever the runner resolved
    # (auto-probe or the explicit override) is what the C++ Server's
    # BlockManager must allocate. They MUST agree.
    num_gpu_blocks = runner.num_gpu_blocks
    if tp_channel is not None:
        # Rank 0's scheduler hands out the block ids every rank writes, so it
        # uses the smallest pool in the group.
        from tnd._tp_runner import tp_agree_num_blocks
        num_gpu_blocks = tp_agree_num_blocks(tp_channel, args.tp_rank, num_gpu_blocks)
    logger.info(
        "KV pool: %d blocks (%d tokens) — %s",
        num_gpu_blocks, num_gpu_blocks * args.block_size,
        "explicit" if args.num_gpu_blocks else "auto-sized",
    )
    import torch as _torch
    _pool_kvc = getattr(runner, "kv_cache", None)
    if _fp8_kv_in_use(runner):
        logger.info("%s", fp8_kv_pool_line(
            pool_tokens=num_gpu_blocks * args.block_size,
            pool_bytes=int(_pool_kvc.memory_bytes()),
            kv_itemsize=_torch.empty((), dtype=_pool_kvc.dtype).element_size(),
            model_itemsize=_torch.empty((), dtype=runner.dtype).element_size(),
            model_dtype=str(runner.dtype).replace("torch.", "")))
    # The buckets that actually captured, not the ones that were requested.
    # Warmup already ran inside the runner's __init__, so this is an
    # observation. 0 when there is no graph runner or nothing captured, which
    # means "do not apply the bucket bound" rather than "clamp to zero" -- except
    # when the warmup recorded no decode graph on purpose: then the runner's row
    # count (`_decode_row_ceiling`). It is also what AutoTune is told below.
    captured_max, graphs_skipped = _decode_row_ceiling(runner)
    args.max_num_seqs = _resolve_max_num_seqs(
        args, num_gpu_blocks * args.block_size, auto=auto_max_num_seqs,
        captured_max=captured_max, explicit=explicit_max_num_seqs,
        graphs_skipped=graphs_skipped,
    )
    args.max_num_seqs = agree_ep_max_num_seqs(runner, args.max_num_seqs)
    args.max_num_seqs = cap_ep_max_num_seqs(runner, args.max_num_seqs)
    tighten_ep_pad_bound(runner, args.max_num_seqs)
    # The buckets the convoy rounds T_group to: what every family captured on every rank
    # (a collective under EP, after the one above on every rank).
    export_convoy_buckets(os.environ, runner, args.max_num_seqs,
                          max_num_tokens=int(args.max_num_batched_tokens or 0))
    _apply_window_ring_limits(runner, args)
    # AutoTune rule 4 (csrc/server/autotune.cpp) runs in the C++ loop built below and needs these two
    # facts; both are known only here, after warmup and before the server exists.
    _export_autotune_inputs(os.environ, captured_max=captured_max,
                            explicit_max_num_seqs=explicit_max_num_seqs)

    # FP8 KV calibration:
    # a no-op when --kv-cache-dtype is "auto". Must run before the C++
    # server's accept loop — both the CUDA-graph v1 arm (length-1 GPU tensor
    # scale slice) and the FlashInfer eager arm (CPU-mirror float, see
    # flashinfer_attention.py) read PagedKVCache.k_scale/v_scale live on every
    # call, so calibrating here (after model load + graph warmup, before
    # accept) needs no recapture and guarantees the first served request
    # already sees calibrated scales instead of the scale=1.0 default.
    # DeepSeek-V4 + fp8 KV: the per-ratio compressed pools are ALWAYS the
    # model dtype — model_runner_base's V4 early-out ignores
    # ``kv_cache_dtype`` (fp8 KV is a non-goal for V4, the same call as MLA
    # latent KV). Keep the startup log honest about what the arenas hold,
    # and refuse --calibrate-kv instead of crashing: calibration writes
    # per-layer scales via ``PagedKVCache.update_scales``, which
    # ``V4PagedKVCache`` does not define, so running it would die with
    # AttributeError before the accept loop starts. Detection keys on the
    # model's class identity (name + module) — the same stable seam the
    # paged-prefill gate below uses.
    _calib_model_t = type(getattr(runner, "model", None))
    _v4_fp8_kv = (
        args.kv_cache_dtype == "fp8_e4m3fn"
        and _calib_model_t.__name__ == "V4ForCausalLM"
        and _calib_model_t.__module__.endswith("deepseek_v4_runner")
    )
    if _v4_fp8_kv:
        logger.warning(
            "kv_cache_dtype='fp8_e4m3fn' is ignored for DeepSeek-V4: the "
            "per-ratio compressed KV pools run in the model dtype (%s); "
            "fp8 KV is a non-goal for V4, same as for MLA latent KV.",
            getattr(runner, "dtype", None),
        )
        if args.calibrate_kv > 0:
            logger.warning(
                "--calibrate-kv requires per-layer fp8 KV scales "
                "(PagedKVCache.update_scales); the V4 per-ratio pools run "
                "in the model dtype and do not support calibration -- "
                "skipping --calibrate-kv."
            )
    kv_calibrated = False
    if (
        args.kv_cache_dtype == "fp8_e4m3fn"
        and args.calibrate_kv > 0
        and not _v4_fp8_kv
    ):
        kv_calibrated = _calibrate_kv_cache(
            runner, tokenizer, args.block_size, max_blocks_per_seq,
            engine_vocab_size, args.calibrate_kv,
        )
    if kv_calibrated:
        calib_status = f"{args.calibrate_kv} batches"
    elif args.calibrate_kv > 0 and args.kv_cache_dtype == "fp8_e4m3fn":
        calib_status = "skipped, see warning above"
    else:
        calib_status = "off"
    logger.info("KV cache dtype: %s (calibration: %s)", args.kv_cache_dtype, calib_status)

    # --- FlashInfer paged-prefill capability gate ---------------------------
    # Decided here: after the runner exists (so the backend is known) and before
    # the socket binds or anything consumes these flags (prefix caching is read
    # at Server construction). Before this gate, the first prefill row carrying
    # cached context raised inside the forward callback and killed the process.
    #
    # The env var, not args, is the effective chunk budget the C++ ServeLoop
    # will read -- auto-config publishes straight to it.
    try:
        eff_chunk = int(os.environ.get("TND_MAX_PREFILL_TOKENS", "") or 0)
    except ValueError:
        eff_chunk = 0
    # Three independent routes can attend a prefill row that carries cached
    # context. The standard FlashInfer paged-prefill runner is one. The second
    # is the absorbed MLA wrapper: MLA's query head dim is 192, outside the
    # {(128,16),(64,16)} the standard wrapper serves, so MLA never gets a
    # _flashinfer_prefill_runner — but folding W_UK into q turns its attention
    # into MQA over the 512-wide latent, which the MLA wrapper serves at any
    # query length. Keying this gate on the standard runner alone is what forced
    # prefix caching OFF for every DeepSeek-family model.
    #
    # The third is DeepSeek-V4's own paged path: V4ForCausalLM._forward_paged
    # attends through its window arena (V4PagedWindow) and per-ratio
    # compressor pools (V4PagedCompressor), both sized from the runner's cache
    # and addressed by the same block ids — a prefill row with a cached
    # suffix (kv_len > q_len) is just another gather over resident blocks.
    # Detection keys on the loaded model's CLASS IDENTITY (name + module of
    # tnd.models.deepseek_v4_runner.V4ForCausalLM), not on any method or
    # attribute the runner may grow or rename: the registry routes
    # DeepseekV4ForCausalLM to TndDeepseekV4ForCausalLM.__new__, which
    # returns exactly that class, so this is the stable identity of a served
    # V4 however its internals evolve. The kv_cache is NOT V4-specific (a
    # generic PagedKVCache), so the check must read the model, not _kvc.
    from tnd.config import mla_paged_prefill_mode

    _kvc = getattr(runner, "kv_cache", None)
    _mla_r = getattr(_kvc, "_mla_runner", None)
    _mla_paged_prefill = (
        _mla_r is not None
        and hasattr(_mla_r, "prepare_prefill")
        and mla_paged_prefill_mode() != "never"
    )
    _model = getattr(runner, "model", None)
    _model_t = type(_model)
    _is_v4_runner = (
        _model_t.__name__ == "V4ForCausalLM"
        and _model_t.__module__.endswith("deepseek_v4_runner")
    )
    # Arenas, not just the class: _win/_comps are built lazily by the first
    # paged forward (warmup inside the runner's __init__ normally does it).
    # _win alone is NOT enough — _window() assigns _win BEFORE building the
    # compressor pools, so a misaligned block_size (operator-forced, e.g. 16)
    # leaves _win set with _comps empty, which is exactly the "arenas missing"
    # case: prefix caching must stay disabled until the pools exist.
    _v4_paged_prefill = (
        _is_v4_runner
        and getattr(_model, "_win", None) is not None
        and bool(getattr(_model, "_comps", None))
    )
    # A model whose own arenas hold everything a cached-prefix suffix needs
    # (DeepSeek-V4.1's V41ServeModel) says so with `paged_context_prefill`.
    _model_paged_prefill = bool(getattr(_model, "paged_context_prefill", False))
    has_paged_prefill = (
        getattr(_kvc, "_flashinfer_prefill_runner", None) is not None
        or _mla_paged_prefill
        or _v4_paged_prefill
        or _model_paged_prefill
    )
    if _model_paged_prefill:
        logger.info(
            "%s runs prompt chunks and cached-prefix suffixes in its own paged "
            "arenas; chunked prefill and prefix caching are supported.",
            type(_model).__name__)
    if _mla_paged_prefill:
        logger.info(
            "MLA paged prefill available (absorbed latent attention); prefix "
            "caching and chunked prefill are supported on this model."
        )
    _model_chunks = bool(getattr(getattr(runner, "model", None),
                                 "handles_context_prefill", False))
    if _v4_paged_prefill:
        logger.info(
            "V4 paged prefill available (window + compressor arenas "
            "resident); chunked prefill is supported on this model, and "
            "prefix caching is %s.",
            ("ON (default since the COW fix; TND_V4_PREFIX_CACHE=0 disables)"
             if args.prefix_caching
             else "OFF (--no-prefix-caching, or forced off by --mtp-speculative)")
            if _v4_prefix_cache_opt_in()
            else "disabled by TND_V4_PREFIX_CACHE=0",
        )
    elif _is_v4_runner:
        # V4 detected but its paged arenas are not built — keep the loud
        # disable path: has_paged_prefill stays False and
        # _resolve_paged_prefill_dependents refuses an explicit
        # --prefix-caching / downgrades the default with a warning.
        logger.warning(
            "DeepSeek-V4 runner detected but its paged arenas are missing "
            "(window=%s, compressor pools=%d). A prefill row with a cached "
            "suffix cannot be attended correctly, so prefix caching and "
            "chunked prefill remain gated OFF for this model. Check the "
            "block size (V4 requires a multiple of 128) and the warmup logs.",
            getattr(_model, "_win", None) is not None,
            len(getattr(_model, "_comps", None) or {}),
        )
    _v4_prefix_cache = (
        _v4_prefix_cache_opt_in() if _is_v4_runner else None
    )
    # Auto mode on DeepSeek-V4: the runner has captured its chunk graphs by now,
    # so the budget becomes the largest captured size (2,048 when none) and the
    # captured sizes go out as TND_PREFILL_CHUNK_BUCKETS. Set before the gate
    # below reads the budget and before the C++ Server reads the env.
    if _is_v4_runner and getattr(args, "auto_prefill_budget", False):
        sizes = captured_chunk_graph_rows(_model)
        probe = getattr(runner, "memory_probe", None)
        if probe is not None and any(s > probe.rows for s in sizes):
            # The KV pool was sized for steps of at most `probe.rows` prefill
            # rows; a larger budget would run steps whose transient it did not
            # reserve.
            logger.info("auto prefill budget: chunk graphs of %s rows exceed the %d rows the "
                        "memory probe priced; they do not raise the budget",
                        [s for s in sizes if s > probe.rows], probe.rows)
            sizes = tuple(s for s in sizes if s <= probe.rows)
        eff_chunk = publish_auto_prefill_budget(
            args, sizes, ep_convoy=ep_wiring_requested())
    declare_state_checkpoint_entry(_model, _tnd_server.Server)
    args.prefix_caching = _model_prefix_caching(
        _model, args.prefix_caching, explicit_prefix_caching)
    eff_chunk, args.prefix_caching, gate_warnings = (
        _resolve_paged_prefill_dependents(
            has_paged_prefill=has_paged_prefill,
            chunk_budget=eff_chunk,
            explicit_chunk_budget=explicit_chunk_budget,
            prefix_caching=args.prefix_caching,
            explicit_prefix_caching=explicit_prefix_caching,
            model_handles_context_prefill=_model_chunks,
            v4_prefix_cache=_v4_prefix_cache,
        )
    )
    for w in gate_warnings:
        logger.warning("%s", w)
    args.max_prefill_tokens = eff_chunk
    _fp8_route = fp8_kv_route_line(
        kv_cache_fp8=_fp8_kv_in_use(runner),
        prefill_runner_attached=getattr(_kvc, "_flashinfer_prefill_runner", None) is not None,
        note=getattr(_kvc, "_fp8_paged_prefill_note", ""),
        chunk_budget=eff_chunk, prefix_caching=bool(args.prefix_caching))
    if _fp8_route is not None:
        logger.log(_fp8_route[0], "%s", _fp8_route[1])
    # Unset, not "0": the C++ side treats both as unchunked, and leaving it
    # unset keeps the documented "unset = OFF" invariant plus model_runner's
    # error text ("TND_MAX_PREFILL_TOKENS unset") literally true.
    if eff_chunk > 0:
        os.environ["TND_MAX_PREFILL_TOKENS"] = str(eff_chunk)
    else:
        os.environ.pop("TND_MAX_PREFILL_TOKENS", None)

    # DeepSeek-V4 context-prefill flags: the model type is known now, and the
    # C++ serve loop that reads TND_V4_CONTEXT_BATCH does not exist yet.
    for _name, _value in _apply_v4_context_defaults(_is_v4_runner).items():
        logger.info("V4 context prefill: %s=%s", _name, _value)
    # DeepSeek-V4's prefill-admission cap (the C++ ServeLoop reads it in its ctor,
    # not built yet). Default 16 for V4: the best c64 arm on the SWE-bench
    # contract on a B300 (wall 106.3 s against 112.8 s uncapped, TTFT p50 48.9 s
    # against 63.1 s, 2026-10-13). Measured on V4 only, so other models keep no
    # cap. The flag or an operator-set env var wins (0 = off).
    if _is_v4_runner and not os.environ.get("TND_MAX_PREFILL_SEQS", "").strip():
        os.environ["TND_MAX_PREFILL_SEQS"] = "16"
        logger.info("prefill admission cap: max_prefill_seqs=16 (DeepSeek-V4 default; "
                    "TND_MAX_PREFILL_SEQS / --max-prefill-seqs override)")
    publish_prefill_itl_target(
        args,
        captured_chunk_graph_rows(_model),
        is_v4_runner=_is_v4_runner,
        tp_world_size=int(os.environ.get("TND_TP_WORLD_SIZE", "1") or 1),
        ep_convoy=ep_wiring_requested(),
    )

    # LPM cache-aware admission. The flag publishes to the env var the C++
    # ServeLoop reads, same as the chunk budget above; an operator-set env var
    # wins when the flag was not passed. Asking for it without prefix caching is
    # a contradiction — every cache probe would return 0 — so refuse rather than
    # start something that cannot do what was asked.
    if getattr(args, "lpm_scheduling", None) is not None:
        if args.lpm_scheduling and not args.prefix_caching:
            raise SystemExit(
                "--lpm-scheduling reorders waiting requests by how much of "
                "their prefix is already cached, which is always zero with "
                "prefix caching off. Enable prefix caching, or drop "
                "--lpm-scheduling."
            )
        os.environ["TND_LPM_SCHEDULING"] = "1" if args.lpm_scheduling else "0"

    publish_kv_eviction(args, os.environ)
    publish_kv_admission(args, os.environ)
    kv_host_tier_request(args)      # refuse a bad combination before the model loads

    # "UNCHUNKED prefill" must mean unchunked. Clearing the chunk budget above
    # does NOT stop the C++ scheduler from splitting a prompt: the plain
    # per-step token budget (max_num_batched_tokens, default 8192) clamps
    # prefill rows too, both when one prompt exceeds it and when earlier rows
    # already spent part of it. The second chunk then arrives with cached
    # context (kv_len > q_len) that no fallback attention arm can attend, and
    # model_runner's guard kills the server through the forward bridge — run
    # 31893969718 (DeepSeek-V2-Lite on B200: MLA has no paged-prefill runner,
    # 55k-token prompts, 8192 budget; the first long prompt took the arm down).
    #
    # So when the paged-prefill runner is absent, make the scheduler atomic:
    # every prefill row is scheduled whole or deferred (TND_ATOMIC_PREFILL,
    # read by the C++ ServeLoop). That needs a step budget a whole row can fit:
    # raise max_num_batched_tokens to the per-seq token cap (the largest row
    # block allocation will ever admit) plus max_num_seqs decode slack. A
    # request too large to ever fit is 400-rejected at admission by the C++
    # side, not crashed on. An operator-set TND_ATOMIC_PREFILL (any value,
    # including 0) wins over this default.
    # A model that attends its own chunked rows needs none of this: a split
    # prompt is exactly what its context-prefill path is for, and the per-step
    # budget above is what bounds a step. Forcing atomic prefill on it raised
    # the step budget to ~1 M tokens and let 20-45 prompts into one step
    # (ladder v93).
    if (not has_paged_prefill and not _model_chunks
            and os.environ.get("TND_ATOMIC_PREFILL") is None):
        per_seq_cap = max_blocks_per_seq * args.block_size
        needed_budget = per_seq_cap + int(args.max_num_seqs)
        if args.max_num_batched_tokens < needed_budget:
            logger.warning(
                "atomic prefill: raising max_num_batched_tokens %d -> %d "
                "(per-seq token cap %d + max_num_seqs %d) so a whole prompt "
                "always fits one step; the paged-prefill runner is "
                "unavailable and a split prompt cannot be attended by the "
                "fallback path.",
                args.max_num_batched_tokens, needed_budget,
                per_seq_cap, args.max_num_seqs,
            )
            args.max_num_batched_tokens = needed_budget
        os.environ["TND_ATOMIC_PREFILL"] = "1"
        logger.info(
            "atomic prefill ENABLED (paged-prefill runner unavailable): "
            "prefill rows are scheduled whole; prompts over %d tokens "
            "(+max_new_tokens) are rejected at admission with "
            "finish_reason=prompt_too_long.",
            per_seq_cap,
        )

    proposer = None
    spec_k = 0
    _use_cpp_ngram = False
    if args.mtp_speculative:
        if not getattr(runner.model, "handles_spec_verify", False):
            raise SystemExit(
                "--mtp-speculative needs a model with an MTP block that verifies its "
                "own drafts (DeepSeek-V4 built with TND_V4_MTP=1); this model has none.")
        from tnd.speculative import ModelDraftProposer
        # `spec_active` is a read-only property (`stack.mtp is not None`), true
        # once TND_V4_MTP=1 built the block; the `handles_spec_verify` check
        # above is the same condition. Assigning it raised AttributeError and
        # killed every `--mtp-speculative` launch (found 2026-09-16 -- the MTP
        # runs before that went through the `LLM` API).
        proposer = ModelDraftProposer()
        # the K the serve loop hands the C++ side (`num_spec_tokens`), the one the EP
        # convoy's bucket cap reads too (`export_convoy_buckets`)
        spec_k = proposer.num_spec_tokens
        logger.info("%s MTP speculative proposer initialized (K=1; the model drafts): the "
                    "MTP block is built, each decode row drafts 1 token and the next step "
                    "checks it in a 2-token verify row", MTP_TAG_LOAD)
    elif args.ngram_speculative and args.spec_tokens > 0:
        if (
            getattr(getattr(runner, "kv_cache", None), "_flashinfer_prefill_runner", None)
            is None
        ):
            logger.warning(
                "--ngram-speculative requested but FlashInfer paged-prefill verify runner "
                "is unavailable; speculative decoding DISABLED."
            )
        else:
            if hasattr(_tnd_server.Server, "enable_ngram_proposer"):
                from tnd.speculative import CppNgramProposer

                proposer = CppNgramProposer(
                    num_spec_tokens=args.spec_tokens,
                    min_ngram=args.ngram_min,
                    max_ngram=args.ngram_max,
                    eos_token_ids=runner.eos_token_ids,
                )
                spec_k = args.spec_tokens
                _use_cpp_ngram = True
                logger.info(
                    "C++ N-gram speculative proposer initialized "
                    "(K=%d, n=%d..%d; zero-GIL + adaptive-K governor)",
                    spec_k, args.ngram_min, args.ngram_max,
                )
            else:
                from tnd.ngram_proposer import NgramProposer

                proposer = NgramProposer(
                    num_spec_tokens=args.spec_tokens,
                    min_ngram=args.ngram_min,
                    max_ngram=args.ngram_max,
                    eos_token_ids=runner.eos_token_ids,
                )
                spec_k = args.spec_tokens
                logger.info(
                    "N-gram speculative proposer initialized (K=%d, n=%d..%d)",
                    spec_k, args.ngram_min, args.ngram_max,
                )

    _forward_cb = make_forward_cb(
        runner,
        proposer=proposer,
        num_spec_tokens=spec_k,
        eos_token_ids=runner.eos_token_ids,
        tp_size=tp_size,
    )

    if tp_channel is not None:
        from tnd import _tp_runner

        tp_hello = _tp_runner.tp_hello_values(
            # The name and pin the operator gave, not a model source's local root: ranks
            # compare these, and each rank's root may differ.
            runner, model=getattr(args, "model_uri", None) or args.model,
            revision=getattr(args, "model_revision_uri", args.model_revision),
            block_size=args.block_size, max_blocks_per_seq=max_blocks_per_seq,
            vocab_size=engine_vocab_size,
            max_num_batched_tokens=args.max_num_batched_tokens,
            quantization=args.quantization, kv_cache_dtype=args.kv_cache_dtype,
        )
        if args.tp_rank > 0:
            # A follower: no Server, no HTTP, no scheduler. It replays rank 0's
            # steps through the same callback until rank 0's stop frame.
            logger.info(
                "TP rank %d/%d follows rank 0's steps; it serves no HTTP",
                args.tp_rank, tp_size)
            # H2: rank 0 freezes after its served-step warm (below); the follower
            # returns before that point, so without this its automatic collection stays on
            # and can pause one rank inside a collective. The follower's steps collect only
            # at the forced step index (`make_forward_cb` with `tp_size`).
            from tnd import served_gc as _follower_gc
            logger.info("%s", _follower_gc.freeze_after_warm("tp-follower"))

            def _follower_teardown():
                _follower_gc.unfreeze()
                _teardown_runner(runner, args)

            _tp_runner.tp_follower_main(
                tp_channel, _forward_cb, hello_values=tp_hello,
                max_batch_size=runner.max_batch_size,
                num_gpu_blocks=runner.num_gpu_blocks,
                report=lambda: _report_degraded(_forward_cb),
                teardown=_follower_teardown,
                check=_tp_runner.tp_follower_check_from_env(),
            )
            return
        _forward_cb = _tp_runner.tp_wrap_forward_cb(_forward_cb, tp_channel)

    # The async loop under MTP: the default when no refusal applies
    # (async_spec_choice; TND_ASYNC_SPEC=0 overrides it). Passed to the C++
    # Server only when granted, so a refused call is the one an older
    # _tnd_server build also accepts.
    _async_spec, _async_spec_line = async_spec_choice(
        os.environ, model=runner.model, spec_k=spec_k,
        ep_convoy=ep_wiring_requested(), trash_block=_spec_trash_block(runner))
    if _async_spec_line is not None:
        # The default path is news only at info; a refusal or the override is a warning.
        (logger.info if _async_spec else logger.warning)(_async_spec_line)
    _async_spec_kw = {}
    if _async_spec:
        _async_spec_kw = {"async_spec": True,
                          "spec_trash_block": int(_spec_trash_block(runner))}

    # The C++ ServeLoop reads TND_KV_HOST_* in the Server constructor, so the tier
    # is built and published first.
    # The host tier sizes a session at the per-sequence context cap, not the pool's
    # share per row (`_boot_expected_seq_len`): that share is a row-cap prior, and
    # divided by it (49,772 = pool / 128 rows) to count 587
    # sessions against ~146 served. The HTTP pool counts sessions at the share, below.
    from tnd.kv_host_tier import session_host_tokens
    _sess_len = int(max_blocks_per_seq) * int(args.block_size)
    attach_kv_host_tier(runner, args, os.environ,
                        session_tokens=session_host_tokens(args.max_num_seqs, _sess_len),
                        session_len=_sess_len)
    # After the host tier: the HTTP pool holds a worker for every session the GPU
    # pool plus the host tier can keep. Read by the C++ server when it binds
    # (http_server.cpp).
    _pool_tokens = int(num_gpu_blocks) * int(args.block_size)
    _tier = getattr(runner, "kv_host_tier", None)
    _host_tokens = (int(_tier.host_slots("blocks")) * int(args.block_size)
                    if _tier is not None else 0)
    # A session here is the pool's share per row, at most the context cap: the length
    # the C++ queue cap starts from (`queue_session_blocks`, csrc/server/serve_loop.cpp).
    # At the context cap (1,048,576 tokens) 2x B300 counted 88 sessions where 256 a rank of
    # ~205,000 tokens fit, and the queue refused the rest (2026-12-11).
    # Too many sessions here costs idle threads; too few costs refused requests.
    _http_len = max(1, min(_sess_len, _pool_tokens // max(1, int(args.max_num_seqs))))
    _sess_rule = (f"the GPU pool's share per row at {int(args.max_num_seqs)} rows, at most the "
                  f"per-sequence context cap {_sess_len}; UNMEASURED")
    _sessions = http_sessions_held(_pool_tokens, _host_tokens, _http_len)
    _room = container_task_room()
    from tnd.cpu_quota import node_server_procs as _node_procs
    _procs = _node_procs()
    _http_threads = http_pool_threads(args.max_num_seqs, sessions=_sessions, task_room=_room,
                                      procs=_procs)
    if _http_threads is not None:
        os.environ["TND_SERVER_HTTP_THREADS"] = str(_http_threads)
        logger.info("auto-config: http threads = %d -- max(floor %d, 2 x max_num_seqs %d, "
                    "max_num_seqs + %d sessions%s) + %d control headroom; "
                    "sessions = (%d GPU pool + %d host tier tokens) / session length %d (%s); %s",
                    _http_threads, _HTTP_THREADS_FLOOR, args.max_num_seqs, _sessions,
                    f" capped at {_HTTP_HELD_CAP}" if _room is None else "",
                    _HTTP_CONTROL_HEADROOM, _pool_tokens, _host_tokens,
                    _http_len, _sess_rule,
                    ("no container task limit" if _room is None else
                     f"at most 1/{_HTTP_TASK_ROOM_SHARE * _procs} of the {_room} threads the "
                     f"container can still start ({_procs} TND server process(es) on this "
                     f"node, TND_NODE_SERVER_PROCS)"))
    else:
        logger.info("auto-config: http threads = %s -- operator TND_SERVER_HTTP_THREADS",
                    os.environ.get("TND_SERVER_HTTP_THREADS"))

    # Last, after every setting above is written (the HTTP pool included): one line per variable or flag in force that auto-config did not choose, then the final
    # settings as JSON, so a benchmark asserts the choices instead of setting them.
    from tnd import autoconfig_report as _acr
    _acr.log_report(args, os.environ, _ACR_SNAPSHOT, _ACR_ARGV,
                    resolved={"max_blocks_per_seq": max_blocks_per_seq,
                              "num_gpu_blocks": num_gpu_blocks})

    # C1: an operator's --max-blocks-per-seq is checked against the whole
    # KV pool before readiness (`ServeLoop::check_seq_capacity`). The pool is the
    # reserved capacity when KV growth maps blocks later, else the blocks mapped now.
    # A cap tnd-serve's plan added is not the operator's (`TND_AUTOCONFIG_ARGS`).
    _cap_explicit, _kv_capacity = kv_cap_check_inputs(
        args, os.environ, num_gpu_blocks, runner, tp_channel is not None)
    server = _tnd_server.Server(
        model_dir=model_dir,
        model_id=getattr(args, "model_uri", None) or args.model,
        forward_cb=_forward_cb,
        host=args.host,
        port=args.port,
        num_blocks=num_gpu_blocks,
        block_size=args.block_size,
        max_num_seqs=args.max_num_seqs,
        max_num_tokens=args.max_num_batched_tokens,
        max_blocks_per_seq=max_blocks_per_seq,
        vocab_size=engine_vocab_size,
        enable_caching=args.prefix_caching,
        # #7: thread K to the C++ scheduler (reserves K+1 positions per verify
        # step) only when a proposer mode was actually selected.
        num_spec_tokens=spec_k,
        # Structured output: the model's logits width, the LM head's
        # output dimension (config.vocab_size), which can exceed len(tokenizer).
        # The C++ server serves a grammar only when both give the same number
        # of mask words per row; 0 (a runner with no config) makes it answer 400.
        logits_vocab_size=structured_output_logits_width(runner),
        kv_capacity_blocks=_kv_capacity,
        max_blocks_per_seq_explicit=_cap_explicit,
        **generation_defaults,
        **_async_spec_kw,
    )
    if _use_cpp_ngram and hasattr(server, "enable_ngram_proposer"):
        server.enable_ngram_proposer(
            min_ngram=args.ngram_min,
            max_ngram=args.ngram_max,
            max_spec_tokens=spec_k,
        )
    # DeepSeek-V4 MTP: every decode row gets two positions, a row without a draft
    # padded by the assembler, so the model runs one decode road. Only where the
    # model says so (`mtp_skips_load_decode_graphs`: MTP on and no TP group): the same
    # predicate the graph skips read. Under expert parallelism the flag is equal on every
    # rank by construction: its inputs are --mtp-speculative and the MTP block (agreed at
    # load, `GenerationModelRunner._agree_ep_start`), the server's build (one per group)
    # and the predicate (the same model with the same peers), so no late agreement runs.
    _pad_mode = bool(spec_k and args.mtp_speculative and hasattr(server, "set_pad_decode_rows")
                     and getattr(runner.model, "mtp_skips_load_decode_graphs",
                                 lambda: False)())
    # Under the EP convoy a model that runs the MTP convoy step needs pad mode, and the
    # async loop was granted from the model's predicate above (`_runs_mtp_convoy_step`).
    # If the server cannot turn pad mode on (a build without set_pad_decode_rows), stop
    # here, before serving: every input of this condition is the same on every rank (see
    # above), so every rank stops at this point, none mid-step.
    mtp_pad_mode_refusal(ep_wiring_requested(), _runs_mtp_convoy_step(runner.model),
                         _pad_mode)
    if _pad_mode:
        server.set_pad_decode_rows(True)
        logger.info("%s pad mode on: a decode row without a draft runs as two positions "
                    "beside the verify rows", MTP_TAG_LOAD)
    apply_reasoning_parser(server, getattr(args, "reasoning_parser", "auto"))

    # The C++ graph planner (tnd.graph_family): every batch the server assembles
    # carries its plan. Older _tnd_server builds have no setter: no plans, and
    # every runner keeps its no-planner rule.
    _gp = getattr(runner, "graph_planner_handle", lambda: None)()
    if _gp is not None and hasattr(server, "set_graph_planner"):
        server.set_graph_planner(_gp)
        logger.info("graph planner attached to the server's engine")
    # The priced lockstep route (convoy wire v7):
    # rank 0 prices each EP convoy step's DeepSeek-V4 route (per-kind or ragged) from
    # its timed steps; every rank reads the answer. None: the model keeps its token rule.
    _lr = getattr(runner, "lockstep_route_static_tokens", lambda: None)()
    if _lr is not None and hasattr(server, "set_lockstep_route"):
        if server.set_lockstep_route(int(_lr)):
            logger.info("EP lockstep route: rank 0 prices each convoy step's route "
                        "(token rule above %d tokens until both routes are measured)",
                        int(_lr))
    # KV growth (`tnd.kv_growth`): the
    # runner maps more blocks between steps and hands them to this engine. An
    # older _tnd_server has neither method; its pool stays fixed.
    _attach = getattr(runner, "attach_kv_engine", None)
    if _attach is not None and hasattr(server, "grow_kv_blocks"):
        from tnd.kv_growth import kv_growth_keeps_util_share
        _keep, _why = kv_growth_keeps_util_share(args)
        _attach(server.grow_kv_blocks, server.set_prefill_memory_cap,
                keep_util_share=_keep, why=_why,
                budget=server if hasattr(server, "prompt_memory_decision") else None)
    # The served-step warm's wall time (EP: `_warm_serve_steps_ep`, inside the attach
    # above) seeds the convoy's busy bound: rank 0 waits for a busy rank whose heartbeats
    # arrive up to 2x the longer of the largest seed and the slowest step.
    _warm_s = getattr(runner, "ep_serve_warm_seconds", None)
    if _warm_s is not None and hasattr(server, "set_convoy_busy_seed_ms"):
        if server.set_convoy_busy_seed_ms(int(1000 * float(_warm_s))):
            logger.info("EP convoy: busy bound seeded with this rank's serve warm, %.1f s",
                        float(_warm_s))
    logger.info("%s", compile_log.install())
    # The grower has settled `keep`: seed the depth caps from the walk. Outside
    # the branch above: under EP the seeds are agreed between the ranks, and
    # every rank must reach that agreement.
    seed_prefill_depth_caps(runner, server, args.block_size)
    connect_kv_host_tier(runner, server)
    # A model that keeps state per request (DeepSeek-V4-Flash's HCA
    # accumulators) binds it by the engine's request slot.
    if getattr(runner, "needs_request_slots", lambda: False)():
        server.set_request_slots(True)
        logger.info("request slots enabled on the server's engine")
        # The hybrid linear-attention model takes its slot owner table from the
        # engine (GenerationModelRunner.needs_slot_owner_table).
        if (getattr(runner, "needs_slot_owner_table", lambda: False)()
                and hasattr(server, "set_slot_owner_table")):
            server.set_slot_owner_table(True)
            logger.info("slot owner table enabled on the server's engine")
        wire_state_checkpoints(server, runner.model, args.block_size, bool(args.prefix_caching))
    # gpt-oss's window ring: the engine hands each request its ring and every batch
    # carries the ring's arrays (logs `auto-config: window KV ring = on, ...`).
    if getattr(runner, "window_ring_layout", lambda: None)() is not None:
        runner.enable_window_ring(server)
    # The route of a mixed step (whole or split), priced per shape on this GPU now that the
    # KV pool has settled and before the first request (`price_mixed_routes`,
    # the mixed-route price). One GPU only: the method refuses TP and EP.
    _price = getattr(runner, "price_mixed_routes", None)
    if _price is not None and tp_channel is None:
        _price()
    # A hybrid linear-attention MoE chose its rows from a table price before any graph existed
    # (`_hybrid_rows_planes_pool`); say what this node's own replay prices imply.
    try:
        from tnd.models.qwen3_x_moe import is_hybrid_config, linear_state_bytes_per_request
        _hcfg = getattr(getattr(runner, "model", None), "config", None)
        if _hcfg is not None and is_hybrid_config(_hcfg):
            _line = hybrid_decode_node_check(
                getattr(getattr(runner, "_graph_runner", None), "_replay_cost", None),
                _serve_gpu_family(os.environ), int(getattr(args, "max_num_seqs", 0) or 0),
                linear_state_bytes_per_request(_hcfg))
            if _line:
                logger.info("auto-config: %s", _line)
    except Exception as e:  # noqa: BLE001 -- a log line only; serving does not depend on it
        logger.warning("auto-config: hybrid decode price check skipped (%s: %s)",
                       type(e).__name__, e)

    attach_sleep_handler(server, runner, tp_size=(tp_size if tp_channel is not None else 1),
                         ep=_ep_world_on() or int(getattr(args, "expert_parallel_size", 1) or 1) > 1,
                         remote=bool(getattr(args, "sleep_remote", False)))

    if tp_channel is not None:
        # After the Server is built, so the followers' wait for the ready
        # round does not include its construction.
        _tp_runner.tp_publish_hello(tp_channel, tp_hello,
                                    max_num_seqs=args.max_num_seqs,
                                    num_blocks=num_gpu_blocks)
        _tp_runner.tp_ready(tp_channel)
        logger.info(
            "TP=%d: every rank is ready; ranks 1..%d replay rank 0's steps",
            tp_size, tp_size - 1)

    # What the start-up cache gave this start: entries reused and measured, and whether this
    # GPU / driver / model / version started here before (`tnd.startup_cache.start_report`).
    # After the last cached measurement (the KV-growth attach's warms and probes, the
    # mixed-route price above), so the line counts every one.
    from tnd import startup_cache as _sc
    logger.info("%s", _sc.start_report(_sc.run_identity(
        getattr(args, "model_uri", None) or args.model,
        getattr(args, "model_revision_uri", args.model_revision), model_dir)))

    # From here a compile is inside a served step: one [TND-COMPILE] line each.
    compile_log.mark_ready()
    logger.info("%s; %s", compile_log.summary_line(), compile_log.LOG.hooks())
    # Python's collector: the heap is built and the served-step warm has run
    # (inside `_attach` above). Collect it once and freeze it here, before
    # server.serve() starts the driver thread, so no served step walks it. Under
    # the EP convoy a pause on one rank's driver thread longer than its host slack
    # (about 9 ms of a 10.9 ms decode step on 4x B300) stalls every rank
    # (`tnd.served_gc`). TND_STEP_PROFILE=1 times each
    # collection while serving ([TND_GC] at shutdown).
    from tnd import served_gc
    logger.info("%s", served_gc.freeze_after_warm("served"))
    gc_pauses = served_gc.GcPauses.from_env()
    logger.info(
        "TND server listening on http://%s:%d (model=%s) -- start-up %.0f s "
        "from process start to ready",
        args.host, args.port, getattr(args, "model_uri", None) or args.model,
        (time.monotonic() - _T_START) if _T_START else float("nan"),
    )

    # Clean-shutdown pattern: server.serve() blocks in the C++ httplib accept
    # loop with the GIL released, so Python signal handlers never run while it
    # is on the calling stack. CPython also ONLY runs signal handlers on the
    # main thread. So we run serve() on a NON-main, non-daemon thread and keep
    # the main thread free to receive SIGTERM/SIGINT and drive shutdown:
    #
    #   main thread:  install handlers -> wait on an Event -> on wake, stop()
    #                 the server and join the serve thread.
    #   serve thread: server.serve() (blocks in C++ accept loop until stop()).
    #
    # The signal interrupts the main thread's Event.wait(); the handler runs on
    # the main thread and sets the Event; server.stop() (http stop + driver
    # drain/join) then unblocks serve() so the serve thread exits.
    import signal
    import threading

    shutdown = threading.Event()
    received: dict[str, int] = {}

    def _handler(signum, _frame):
        received["sig"] = signum
        shutdown.set()

    signal.signal(signal.SIGTERM, _handler)
    signal.signal(signal.SIGINT, _handler)

    serve_exc: dict[str, BaseException] = {}

    def _serve():
        try:
            server.serve()  # blocks in the httplib accept loop (GIL released)
        except BaseException as e:  # noqa: BLE001 - surface to main thread
            # Say it now: the teardown below can take seconds before the
            # re-raise. A port in use arrives here as "cannot bind <host>:<port>:
            # Address already in use" (tnd_httplib.h).
            logger.error("serve failed: %s", e)
            serve_exc["err"] = e
        finally:
            # If serve() returns/raises on its own (e.g. bind failure), wake the
            # main thread so it stops waiting and tears down.
            shutdown.set()

    serve_thread = threading.Thread(target=_serve, name="tnd-serve", daemon=False)
    serve_thread.start()

    # Block the main thread until a signal handler (or _serve) sets the Event.
    # Event.wait() is interruptible by signals on the main thread.
    while not shutdown.wait(timeout=1.0):
        pass

    sig = received.get("sig")
    if sig is not None:
        logger.info("shutting down (%s)", signal.Signals(sig).name)
    else:
        logger.info("shutting down (serve loop exited)")

    # SIGTERM: finish the in-flight requests first (bounded), then today's stop.
    drain_then_stop(server, sig)
    serve_thread.join(timeout=30.0)
    if serve_thread.is_alive():
        logger.warning("serve thread did not exit within 30s")
    if tp_channel is not None:
        # Before teardown: followers tear down their NCCL group on this frame.
        _tp_runner.tp_stop_followers(
            _forward_cb, serve_thread_alive=serve_thread.is_alive(),
            server_failed=bool(getattr(server, "failed", lambda: False)()),
        )

    _report_degraded(_forward_cb)
    # Compiles inside served steps, counted (`tnd.compile_log`).
    print(compile_log.summary_line(), flush=True)
    # TND_STEP_PROFILE shutdown flush: must run after the driver drain/join
    # above (no forward is still recording) and before the EP teardown below.
    # run_arm's SIGTERM drives this path.
    from tnd.step_profile import STEP_PROFILE
    try:
        STEP_PROFILE.flush()
    except Exception:
        pass
    if gc_pauses is not None:
        gc_pauses.uninstall()
        print(gc_pauses.line(), flush=True)
    # Graph hits per kind (decode, first chunk, later chunk, mixed) against the
    # recordings, always on (tnd.graph_fit).
    from tnd.graph_fit import GRAPH_HITS
    try:
        GRAPH_HITS.flush()
        # The opt-in lockstep refusal counter (TND_V4_REFUSAL_COUNTER): one line
        # per rank next to the STEP_PROFILE/GRAPH_HITS flushes.
        from tnd.graph_fit import LOCKSTEP_REFUSALS
        LOCKSTEP_REFUSALS.flush()
        _host = getattr(runner, "_graph_host", None)
        if _host is not None:
            _host.flush()        # the C++ graph planner's route log and counters
    except Exception:
        pass
    # The teardown sees the collector as it was before the freeze above.
    served_gc.unfreeze()
    _teardown_runner(runner, args)

    if "err" in serve_exc:
        raise serve_exc["err"]

    # An engine death and a requested shutdown both simply make serve() return,
    # so ask which it was. Exiting 0 after the engine died would read as a clean
    # stop to a service manager and suppress the restart.
    if sig is None and getattr(server, "failed", lambda: False)():
        raise SystemExit(
            "engine stopped serving after an unrecoverable forward failure "
            "(see the FATAL line above); exiting non-zero"
        )

    logger.info("stopped cleanly")


def _read_config_json(model: str, revision: str | None = None) -> Optional[dict]:
    """The checkpoint's raw ``config.json``, or ``None`` when it cannot be read.

    Accepts a local directory or an HF repo id. Never imports torch; uses the
    hub's config.json download when needed so the pre-torch decisions in
    :func:`main` (the DeepSeek-V4 TP refusal, EP hybrid composition) can be
    made before the NCCL preload guard re-execs the process.
    """
    try:
        if os.path.isdir(model):
            path = os.path.join(model, "config.json")
        else:
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(
                repo_id=model, filename="config.json", revision=revision,
            )
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _text_config(cfg: dict) -> dict:
    """``cfg["text_config"]`` when the checkpoint nests its text model there
    (DeepSeek-V4.1), else ``cfg`` itself."""
    text = cfg.get("text_config")
    return text if isinstance(text, dict) else cfg


def _declares_compress_ratios(cfg: Optional[dict]) -> bool:
    """A DeepSeek-V4 / V4.1 compressed-attention checkpoint (top level or nested)."""
    return bool(cfg) and bool(cfg.get("compress_ratios") or _text_config(cfg).get("compress_ratios"))


def _v41_hf_config(model: str, revision: str | None = None):
    """TND's config adapter for DeepSeek-V4.1 under ``TND_V41_SERVE=1``, else
    None (the caller reads ``AutoConfig``). V4.1 has no transformers class, so
    ``AutoConfig`` cannot read it (``deepseek_v41_serve.hf_config_for``)."""
    from tnd.models.deepseek_v41 import is_v41_raw_config, serve_enabled
    if not serve_enabled():
        return None
    raw = _read_config_json(model, revision)
    if not is_v41_raw_config(raw):
        return None
    from tnd.models.deepseek_v41_serve import hf_config_for
    return hf_config_for(raw, model)


def _v41_window_planes(args) -> int:
    """Window planes for DeepSeek-V4.1 (TND_V41_WINDOW_PLANES=1, default off).

    Sizes the plane pool and publishes it once, in the environment, for the two
    readers that must agree: the V4.1 loader (``load_v41_for_serving`` sets the
    model's window store) and the C++ engine (``ServeLoop`` turns the block
    manager's planes on). P = 4 x max_num_seqs bounds every running row's holds;
    TND_V41_WINDOW_PLANES_CACHED (default 2 x max_num_seqs) more keep finished
    conversations' last windows for exact prefix hits.
    """
    if os.environ.get("TND_V41_WINDOW_PLANES", "0") != "1":
        return 0
    raw = _read_config_json(args.model, args.model_revision)
    from tnd.models.deepseek_v41 import V41Config, is_v41_raw_config, serve_enabled
    if raw is None or not serve_enabled() or not is_v41_raw_config(raw):
        logger.warning("TND_V41_WINDOW_PLANES=1 ignored: %s is not a DeepSeek-V4.1 checkpoint "
                       "served with TND_V41_SERVE=1", args.model)
        return 0
    window = int(V41Config.from_dict(raw).window_size)
    if int(args.block_size) != window:
        raise SystemExit(f"TND_V41_WINDOW_PLANES=1 needs --block-size {window} (the window); "
                         f"got {args.block_size}")
    seqs = int(args.max_num_seqs)
    planes = _v41_plane_count(seqs)
    cached = planes - 4 * seqs
    os.environ["TND_WINDOW_PLANES"] = str(planes)
    os.environ["TND_WINDOW_PLANE_TOKENS"] = str(window)
    logger.info("DeepSeek-V4.1 window planes: %d (4 x %d running rows + %d cached), "
                "window %d tokens", planes, seqs, cached, window)
    return planes


def kv_host_tier_request(args):
    """``--kv-host-tier-gib`` as GiB: None = auto, 0 = off (also when unset).
    Refuses combinations the tier cannot serve: no prefix caching, or TP (rank
    0 schedules every rank's blocks, so every rank would need rank 0's copy
    lists; plan §5). EP is served: each rank schedules its own pool, its copy
    lists are its own and ride its own convoy steps, and the ranks on one node
    split the node's RAM (`attach_kv_host_tier`)."""
    from tnd.kv_host_tier import parse_host_tier_gib
    raw = getattr(args, "kv_host_tier_gib", None)
    if raw is None:
        return 0.0
    try:
        gib = parse_host_tier_gib(raw)
    except ValueError as e:
        raise SystemExit(f"--kv-host-tier-gib: {e}")
    if gib == 0:
        return 0.0
    if getattr(args, "prefix_caching", None) is False:
        raise SystemExit("--kv-host-tier-gib keeps evicted cached prefixes, and "
                         "--no-prefix-caching caches none; drop one of them")
    if int(getattr(args, "tensor_parallel_size", 1) or 1) > 1:
        raise SystemExit("--kv-host-tier-gib is not served under TP: rank 0 schedules every "
                         "rank's blocks, so every rank would need rank 0's copy lists")
    return gib


KV_HOST_ENV = ("TND_KV_HOST_SLOTS", "TND_KV_HOST_MAX_SPILL", "TND_KV_HOST_PLANE_SLOTS",
               "TND_KV_HOST_PLANE_MAX_SPILL", "TND_KV_HOST_ARM", "TND_KV_HOST_COPY_US",
               "TND_KV_HOST_RECOMPUTE_US")


def publish_kv_host_tier(tier, env, arm: str = "start", costs=None) -> None:
    """Hand the tier's sizes to the C++ ServeLoop, which reads them in the
    Server constructor (csrc/server/serve_loop.cpp). ``tier`` None clears them.

    Only a tier this process built turns the C++ tier on (`attach_kv_host_tier`:
    the flag, or the no-flag default): values an operator exported by hand are
    dropped, so the scheduler can never list copies that no KVHostTier executes.
    The spill bounds are `tnd.kv_host_tier.spill_bounds` (none in practice:
    KVHostTier copies any list in staging-sized chunks). ``arm``: "start", "demand" or "gate"
    (`host_tier_arm`). ``costs``: `host_tier_start_costs`' ``(copy_us,
    recompute_us)``, the spill gate's prices before the run measures its own;
    a value <= 0 is not published."""
    from tnd.kv_host_tier import spill_bounds
    bounds = spill_bounds(tier) if tier is not None else None
    stale = [k for k in KV_HOST_ENV if k in env]
    for k in KV_HOST_ENV:
        env.pop(k, None)
    if tier is None:
        if stale:
            logger.warning("kv host tier: ignoring %s; only a tier tnd.serve built turns the "
                           "C++ tier on (it also allocates the host memory)", ", ".join(stale))
        return
    env["TND_KV_HOST_SLOTS"] = str(tier.host_slots("blocks"))
    env["TND_KV_HOST_MAX_SPILL"] = str(bounds[0])
    env["TND_KV_HOST_PLANE_SLOTS"] = str(tier.host_slots("planes"))
    env["TND_KV_HOST_PLANE_MAX_SPILL"] = str(bounds[1])
    env["TND_KV_HOST_ARM"] = arm if arm in ("demand", "gate") else "start"
    copy_us, rec_us = costs if costs is not None else (0.0, 0.0)
    if copy_us and copy_us > 0:
        env["TND_KV_HOST_COPY_US"] = f"{float(copy_us):.3f}"
    if rec_us and rec_us > 0:
        env["TND_KV_HOST_RECOMPUTE_US"] = f"{float(rec_us):.3f}"


#: Cache families `tnd.serve` gives the host tier with no flag
#: (the per-family host-tier defaults; family strings come from
#: `tnd.kv_host_tier.host_tier_spec_for`):
#:   "v4" (`V4PagedKVCache` + `V4ForCausalLM`): ON, gated (`host_tier_arm`). UNMEASURED on B300 until the
#:     c512 coding-session run. The one measurement is negative and was taken on
#:     a different arm: 1x B200, DeepSeek-V4-Flash, 2026-11-17, START-armed. Its
#:     GPU staging took 1.25 GiB = 17 % of an 821,120-token pool, which fell to
#:     678,144 tokens; 4 sessions of ~200k tokens went from 127.8 to 111.7 out
#:     tok/s and 8 from 135.0 to 82.8; it pinned 123.6 GiB and added 30 s to start.
#:     The demand arm stages ~1 % of the pool (`tnd.kv_host_tier.stage_rows`,
#:     at most 96 MiB) and pins nothing before the first KV demand above the pool.
#: Why on: (2x B300, 2 replicas, c60) logged `KV DEMAND >
#:     POOL` at 30 sessions/GPU against a 8,400,896-token pool that holds 38
#:     sessions of 221k tokens; at c512 on 4x B300 (128 sessions/GPU) about 90 of
#:     128 sessions would re-prefill their whole prompt every turn.
#:   "dense" (`PagedKVCache`: Qwen3-MoE, gpt-oss, Llama/Qwen dense) is NOT
#:     listed: `dense_host_tier_rule` decides it at start from costs measured on
#:     this node (2026-11-23). Before that rule it was off by family; its
#:     only measurement was TinyLlama on an RTX 5080 (steady -0.6 % mean over 11
#:     pairs, 71.2 % against 58.4 % hits on an overfull pool).
#:   "mla" (`MLAPagedKVCache`) and "v41" (`ArenaOwnedKVCache` + `V41ServeModel`)
#:     declare a `HostTierSpec` and are served through `--kv-host-tier-gib auto`
#:     or `<GiB>`, but are NOT listed here yet (UNMEASURED end to end on a GPU).
#: A family listed here gets the tier with no condition. `--kv-host-tier-gib auto`
#: turns the tier on for any family that declares a `HostTierSpec`.
#: A listed family, and a cache the measured rule turns on, get the gated arm
#: (`host_tier_arm`): staging (~1 % of the
#: pool) reserved at start, host memory reserved but not pinned before the first
#: spill, and the C++ tier on from the start, spilling an evicted block while
#: P(its conversation returns) x (recompute - restore) > spill cost. Until
#: 2026-11-23 it was demand-armed: the tier
#: stayed off until KvDemand first found the returning conversations' tokens above
#: the pool, and on a fresh server that dropped every turn-1 block evicted before
#: a conversation came back (1x B200, V4-Flash, j8: 218.1 out tok/s, 87.2 % hits
#: on turns 2+, against 300.1 and 99.9 % with the start arm).
HOST_TIER_DEFAULT_FAMILIES: tuple = ("v4",)

#: The reason `default_kv_host_tier` logs for a "v4" cache that gets the tier. Behind it: the
#: 2026-11-17 1x B200 negative had 1.25 GiB staging = 17 % of an 821,120-token pool; the c512
#: run on B300 is still to come.
_V4_HOST_TIER_DEFAULT_WHY = (
    "DeepSeek-V4, spills gated by expected value: GPU staging ~1 % of the pool, nothing "
    "pinned before the first spill; an earlier staging design took 17 % of the pool on one "
    "B200; on-by-default is UNMEASURED on B300")


def _host_tier_spec_or_none(kv_cache, model=None):
    """Resolve `tnd.kv_host_tier.HostTierSpec` via `host_tier_spec_for`, or
    return None when ``kv_cache`` is missing or declares no ready spec.

    When ``host_tier_spec_for`` raises `RuntimeError` because a model has not
    yet bound its lazy KV arenas (e.g. `V41ServeModel` before the first
    forward), invokes ``model.prepare_kv_cache(kv_cache)`` when present and
    retries once."""
    if kv_cache is None:
        return None
    from tnd.kv_host_tier import host_tier_spec_for
    try:
        return host_tier_spec_for(kv_cache, model)
    except RuntimeError:
        prepare = getattr(model, "prepare_kv_cache", None)
        if callable(prepare):
            try:
                prepare(kv_cache)
                return host_tier_spec_for(kv_cache, model)
            except (NotImplementedError, ValueError, RuntimeError):
                return None
        return None
    except (NotImplementedError, ValueError):
        return None


def host_tier_cache_family(kv_cache, model=None) -> str:
    """Cache family declared by `tnd.kv_host_tier.host_tier_spec_for`
    (``"dense"``, ``"mla"``, ``"v4"``, ``"v41"``, or any model-declared family),
    or ``"other"`` when no ready `HostTierSpec` exists."""
    spec = _host_tier_spec_or_none(kv_cache, model)
    return spec.family if spec is not None else "other"


def dense_host_tier_rule(kv_bytes_per_token: float, link_gbs: float,
                         recompute_us_per_token: float, session_len: int,
                         refill_tokens: int = 0, recompute_from: str = "",
                         family: str = "dense") -> tuple:
    """``(on, reason)``: whether a cache gets the host tier with no flag from
    start-time economics. On when one session the tier serves costs less GPU
    time to copy out and back than to recompute:

        2 x L x B / R  <  (L - F) x C

    - L ``session_len``: a session at the per-sequence context cap, the length
      the tier is sized for (`attach_kv_host_tier`).
    - B ``kv_bytes_per_token``: what the tier copies per token of this pool,
      one block of every pool tensor over the block size (plus any amortized
      plane bytes from `HostTierSpec.plane_policy`).
    - R ``link_gbs``: the host link, the slower direction of a pinned copy
      measured on this node at start (`measure_host_link_gbs`). A block crosses
      it twice: out when the pool evicts it, back on the hit.
    - C ``recompute_us_per_token``: what one more token costs a forward on this
      GPU, measured at start (`decode_row_cost_us`). It is a floor of what a
      recomputed prompt token costs: that token runs the same layers and also
      attends over its depth, which the measured rows do not.
    - F ``refill_tokens``: tokens a restored hit runs again anyway
      (`HostTierSpec.refill_tokens`, e.g., gpt-oss's window ring refill); 0
      without a ring.

    The reason also gives the break-even share ``L B/R / ((L - F) C - L B/R)``:
    the tier pays only when more than that share of the spilled blocks come
    back. The window log's restored and spilled counts check it on a run."""
    L, F = int(session_len or 0), max(0, int(refill_tokens or 0))
    B, R = float(kv_bytes_per_token or 0), float(link_gbs or 0)
    C = float(recompute_us_per_token or 0)
    label = f"{family} cache"
    if L <= 0 or B <= 0 or R <= 0 or C <= 0:
        return False, (f"{label}: restore against recompute not measured on this node "
                       f"(session {L} tokens, {B:.0f} B/token, link {R:.1f} GB/s, recompute "
                       f"{C:.1f} us/token); --kv-host-tier-gib auto turns it on")
    one_way_ms = L * B / (R * 1e6)                      # R GB/s = R x 1e6 bytes per ms
    recompute_ms = max(0, L - F) * C / 1e3
    refill = f", less the {F:,} tokens the window ring re-runs on a hit" if F else ""
    costs = (f"a {L:,}-token session crosses the host link out and back in "
             f"{2 * one_way_ms:,.1f} ms ({B:,.0f} B/token at {R:.1f} GB/s, the slower "
             f"direction measured at start) against {recompute_ms:,.1f} ms to recompute it "
             f"({C:.1f} us/token, a floor{': ' + recompute_from if recompute_from else ''}"
             f"{refill})")
    if recompute_ms <= 2 * one_way_ms:
        return False, (f"{label}: recompute beats restore -- {costs}; "
                       "--kv-host-tier-gib auto turns it on")
    share = one_way_ms / (recompute_ms - one_way_ms)
    ab = " (A/B: qwen3moe-hosttier-h200, gptoss-hosttier-h100)" if family == "dense" else ""
    return True, (f"{label}, gated: restore beats recompute -- {costs}; the tier "
                  f"pays once {100.0 * share:.1f} % of the spilled blocks come back; on by "
                  f"default UNMEASURED end to end{ab}")


def decode_row_cost_us(runner) -> tuple:
    """``(us, source)``: what one more row costs a forward on this GPU, from the
    decode-graph replay prices the runner took at start
    (`CUDAGraphRunner.measure_replay_costs`: one replay per captured bucket,
    every row a dummy at length 1). ``us`` = (price of the largest bucket -
    price of the smallest) / the rows between them, so the step's fixed cost
    drops out. ``us`` None, with the reason, when fewer than two buckets were
    priced (graphs off, a forward with an EP/TP collective, a failed pricing).

    A model that records its own decode graphs in place of the runner's (DeepSeek-V4)
    gives the same all-dummy-row prices of its non-selecting lane
    (`plain_decode_pad_prices`); they are read when the runner priced nothing."""
    prices = getattr(getattr(runner, "_graph_runner", None), "_replay_cost", None) or {}
    what = "decode-graph"
    if len(prices) < 2:
        own = getattr(getattr(runner, "model", None), "plain_decode_pad_prices", None)
        mine = own() if callable(own) else None
        if mine and len(mine) >= 2:
            prices, what = mine, "the model's own decode-graph"
    if len(prices) < 2:
        return None, ("the runner priced no decode graphs at start (graphs off, an EP/TP "
                      "forward, or the pricing failed)")
    lo, hi = min(prices), max(prices)
    src = (f"{what} replay prices at start, {lo} rows {float(prices[lo]):.2f} ms -> "
           f"{hi} rows {float(prices[hi]):.2f} ms")
    us = 1e3 * (float(prices[hi]) - float(prices[lo])) / (int(hi) - int(lo))
    if us <= 0:
        return None, f"{src}: the price does not rise with the rows"
    return us, src


def measure_host_link_gbs(device=None, nbytes: int = 0, reps: int = 3):
    """GB/s of the slower direction of a pinned host <-> GPU copy, measured on
    this node: ``nbytes`` each way (default: one staging buffer,
    `kv_host_tier.STAGE_MAX_BYTES / STAGE_BUFFERS`, the most one tier copy
    moves), one untimed copy, then the median of ``reps`` timed with CUDA events
    (`graph_fit.time_replays`). None without CUDA or on any failure (logged).
    The pinned buffer stays in torch's host cache; the GPU buffer is released."""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        from tnd.graph_fit import time_replays
        from tnd.kv_host_tier import STAGE_BUFFERS, STAGE_MAX_BYTES
        n = int(nbytes) or STAGE_MAX_BYTES // STAGE_BUFFERS
        dev = torch.device(device) if device is not None else torch.device("cuda")
        with torch.cuda.device(dev):
            host = torch.empty(n, dtype=torch.uint8, pin_memory=True)
            gpu = torch.empty(n, dtype=torch.uint8, device=dev)
            h2d = time_replays(lambda: gpu.copy_(host, non_blocking=True), reps)
            d2h = time_replays(lambda: host.copy_(gpu, non_blocking=True), reps)
            del gpu
            torch.cuda.empty_cache()
        ms = max(h2d, d2h)
        return n / (ms * 1e6) if ms > 0 else None
    except Exception as e:  # noqa: BLE001 -- a failed probe leaves the rule unmeasured
        logger.warning("kv host tier: host link not measured (%s)", e)
        return None


def measure_dense_host_tier(runner, session_len: int, link=None) -> tuple:
    """`dense_host_tier_rule` with this runner's inputs, measured now. Reads the
    copied spaces, plane policy, and ephemeral-ring refill tokens declaratively
    from `tnd.kv_host_tier.host_tier_spec_for`. The host link (``link``: a
    callable of the device, `measure_host_link_gbs` when None) is measured only
    once the recompute side is, so a rule that cannot decide pins no buffer.

    B, the bytes a token costs to copy, is the block bytes over the block size.
    A `StateCheckpointPolicy` adds its plane bytes over its declared
    ``session_tokens`` (Qwen3.6-35B-A3B: 20,480 B of KV + 64,389,120 B / 21,654
    tokens = 23,453 B a token). A `WindowPlanePolicy` amortizes one plane over
    ``session_len``."""
    from tnd.kv_host_tier import StateCheckpointPolicy, WindowPlanePolicy, host_tier_spec_for
    cache = getattr(runner, "kv_cache", None)
    model = getattr(runner, "model", None)
    if cache is None:
        return False, "kv host tier: not measured on this node (no kv_cache)"
    bs = int(getattr(cache, "block_size", 0) or 0)
    try:
        tier_spec = host_tier_spec_for(cache, model)
        per_block = tier_spec.bytes_per_block()
        per_plane = tier_spec.bytes_per_plane()
    except (NotImplementedError, ValueError, RuntimeError, KeyError) as e:
        return False, f"kv host tier: not measured on this node ({e})"
    fam = tier_spec.family
    kv_token = per_block / bs if bs > 0 else 0.0
    per_token = kv_token
    if per_plane:
        policy = tier_spec.plane_policy
        if isinstance(policy, StateCheckpointPolicy):
            sess_tokens = max(1, int(policy.session_tokens))
            per_token += per_plane / sess_tokens
            logger.info("kv host tier: the restore price counts the state-checkpoint plane: %.0f B a "
                        "token = %.0f B of KV + %d B a plane / %d tokens a session (%s)",
                        per_token, kv_token, per_plane, sess_tokens, policy.session_why)
        elif int(session_len or 0) > 0:
            sess_tokens = int(session_len)
            per_token += per_plane / sess_tokens
            kind = "window plane" if isinstance(policy, WindowPlanePolicy) else "plane"
            logger.info("kv host tier: the restore price counts the %s: %.0f B a "
                        "token = %.0f B of KV + %d B a plane / %d tokens a session",
                        kind, per_token, kv_token, per_plane, sess_tokens)
    us, src = decode_row_cost_us(runner)
    if us is None or bs <= 0:
        return False, (f"{fam} cache: recompute cost not measured on this node ({src}); "
                       "--kv-host-tier-gib auto turns it on")
    gbs = (link or measure_host_link_gbs)(getattr(runner, "device", None))
    if not gbs:
        return False, (f"{fam} cache: host link not measured on this node (no CUDA or the "
                       "probe failed); --kv-host-tier-gib auto turns it on")
    refill = int(tier_spec.refill_tokens)
    if not refill:
        ring_fn = getattr(runner, "window_ring_layout", None)
        ring = ring_fn() if callable(ring_fn) else None
        if ring is not None:
            refill = int(ring.refill_blocks(bs)) * bs
    return dense_host_tier_rule(per_token, gbs, us, session_len, refill, src, family=fam)


#: Whether the dense restore-against-recompute rule (`dense_host_tier_rule`) may turn the tier on with no flag for a
#: dense cache whose model keeps no state checkpoints. False until the A/B passes (`qwen3moe-hosttier-h200` with the
#: reference engines' tiers on, models plan §9.1 F4): CLAUDE.md § "Baseline" forbids flipping a default on partial
#: evidence. A model with state-checkpoint planes gets the rule with no flag (`default_kv_host_tier` ``checkpoints``,
#: `_CHECKPOINT_HOST_TIER_DEFAULT_WHY`), and so does a model with a sliding-window KV ring (``window_ring``,
#: `_WINDOW_RING_HOST_TIER_DEFAULT_WHY`). `--kv-host-tier-gib auto` turns the tier on for any dense cache.
DENSE_HOST_TIER_DEFAULT = False

#: The reason `default_kv_host_tier` logs for a dense cache whose model keeps state-checkpoint planes and gets the
#: tier with no flag. At c128 the running sessions' KV alone (128 x 21,654 tokens, about 2.7M) is larger than the
#: device pool (2.26M tokens), so a returning turn finds its checkpoint only in host RAM (1x H200, Qwen3.6, run
#: 31 % of returning turns hit at c128). The 64-session crash of, the reason the
#: dense default stayed off, reads in its log as the GPU running out of memory: 21 steps in 88 s found 1.69 MiB free,
#: then a 24-row GEMM failed with `CUBLAS_STATUS_EXECUTION_FAILED`. The KV growth had left the 0.14 GiB probe floor
#: for a serving step measured at 1.47 GiB; `kv_growth.Grower.attach_budget` now prices every rung with that step
#: (2026-12-16). No `compute-sanitizer` run of the copy path exists.
_CHECKPOINT_HOST_TIER_DEFAULT_WHY = (
    "state checkpoints: a returning turn at c128+ finds its checkpoint only in host RAM (the "
    "2026-12-16 1x H200 agent-session run); on with no flag UNMEASURED end to end, the qwen36-auto-h200 A/B (tier on "
    "against --kv-host-tier-gib 0) decides whether it stays")


#: The reason `default_kv_host_tier` logs for a dense cache whose model keeps a sliding-window KV ring (gpt-oss) and
#: gets the tier with no flag. (gpt-oss-120b, 1x H100, build 15a2977, tier off): the 310,064-token
#: pool held 8.4-10.5 sessions at the p50 prompt against 32-128 running, the c128 server evicted 549,400 blocks
#: (8.79M tokens), 41-48 % of returning requests missed the cache in full and carried 79-83 % of the fresh prompt
#: tokens (`findings.md` of that run, cause 1). The measured rule still decides per node (`dense_host_tier_rule`
#: counts the ring's refill tokens). No run has served gpt-oss with the tier on.
_WINDOW_RING_HOST_TIER_DEFAULT_WHY = (
    "window KV ring: with the tier off the pool held 8-10 of 32-128 sessions and 41-48 % of "
    "returning requests recomputed their whole prompt (the 2026-12-16 gpt-oss run); on with no flag "
    "UNMEASURED end to end, the gptoss-auto-h100 A/B (tier on against --kv-host-tier-gib 0) "
    "decides whether it stays")


def default_kv_host_tier(args, kv_cache, measure=None, checkpoints: bool | None = None,
                         window_ring: bool | None = None, model=None) -> tuple:
    """``(gib, reason)`` when ``--kv-host-tier-gib`` is not given: ``gib`` None
    = auto-sized on, 0.0 = off. On when prefix caching is on, the engine runs
    no tensor parallelism (the copy lists would have to reach every rank in
    step, which is not built), and either the cache family declared by
    `tnd.kv_host_tier.host_tier_spec_for` is in `HOST_TIER_DEFAULT_FAMILIES` or
    the cache declares a `HostTierSpec` eligible for ``measure()`` (the caller's
    `measure_dense_host_tier`: ``checkpoints`` via `StateCheckpointPolicy`,
    ``window_ring`` via ``refill_tokens > 0`` or `window_ring_layout`, or
    ``family == "dense"`` when `DENSE_HOST_TIER_DEFAULT` is True) and
    ``measure()`` finds restore beats recompute on this node. Under expert
    parallelism only ``"v4"`` gets the default (served with
    ``--kv-host-tier-gib``, UNMEASURED under EP); other families stay off
    there. The host-memory floor (`HOST_TIER_DEFAULT_MIN_POOLS` GPU pools of
    host room) and the session bound (off when the sessions fit the GPU pool)
    apply when the tier is sized (`attach_kv_host_tier`)."""
    from tnd.config import ep_world_size, tp_world_size
    if getattr(args, "prefix_caching", None) is False:
        return 0.0, "prefix caching is off"
    if max(int(getattr(args, "tensor_parallel_size", 1) or 1), tp_world_size()) > 1:
        return 0.0, "TP: the tier is not served under tensor parallelism"
    tier_spec = _host_tier_spec_or_none(kv_cache, model)
    fam = tier_spec.family if tier_spec is not None else "other"
    if checkpoints is None:
        from tnd.kv_host_tier import StateCheckpointPolicy
        checkpoints = bool(tier_spec is not None
                           and isinstance(tier_spec.plane_policy, StateCheckpointPolicy))
    if window_ring is None:
        window_ring = bool(tier_spec is not None and tier_spec.refill_tokens > 0)
    ep = max(int(getattr(args, "expert_parallel_size", 1) or 1), ep_world_size()) > 1
    if ep and fam != "v4":
        return 0.0, ("EP: not measured under expert parallelism; --kv-host-tier-gib auto "
                     "turns it on (each rank of a node takes its share of the node's RAM)")
    if fam == "other":
        return 0.0, f"{type(kv_cache).__name__}: the tier has no tensor list for it"
    if fam not in HOST_TIER_DEFAULT_FAMILIES:
        if fam == "dense" or checkpoints or window_ring:
            if not (DENSE_HOST_TIER_DEFAULT or checkpoints or window_ring):
                return 0.0, ("dense cache: restore against recompute not measured on a serving GPU (the rule is "
                             "built, its A/B has not run); --kv-host-tier-gib auto turns it on")
            if measure is None:
                return 0.0, (f"{fam} cache: restore against recompute not measured (no runner to "
                             "measure); --kv-host-tier-gib auto turns it on")
            on, why = measure()
            if on and checkpoints and not DENSE_HOST_TIER_DEFAULT:
                why = f"{why}; {_CHECKPOINT_HOST_TIER_DEFAULT_WHY}"
            elif on and window_ring and not DENSE_HOST_TIER_DEFAULT:
                why = f"{why}; {_WINDOW_RING_HOST_TIER_DEFAULT_WHY}"
            return (None, f"{why}; prefix caching on, one GPU") if on else (0.0, why)
        return 0.0, (f"{fam} cache: not in serve.HOST_TIER_DEFAULT_FAMILIES; "
                     "--kv-host-tier-gib auto turns it on")
    if fam == "v4":
        where = ("EP: each rank takes its share of the node's RAM; UNMEASURED under EP"
                 if ep else "one GPU")
        return None, f"{_V4_HOST_TIER_DEFAULT_WHY}; prefix caching on, {where}"
    return None, f"{fam} cache, prefix caching on, one GPU"


#: With no flag, the tier is built only when the host room it gets holds at
#: least this many GPU pools of blocks: below one pool it would keep less than
#: the GPU already does, and its pinned RAM is taken from everything else.
HOST_TIER_DEFAULT_MIN_POOLS = 1.0


def host_tier_arm(args, explicit: bool) -> str:
    """Which evicted blocks the tier spills: ``--kv-host-tier-arm`` if given;
    else "gate" for the no-flag default rule and for ``--kv-host-tier-gib
    auto``, and "start" for a size given in GiB (unchanged).

    History. Before 2026-11-22 ``auto`` armed at the start
    (Qwen3-30B-A3B, 1x H200, 32 sessions) spilled 6,109 blocks and restored 53
    in 7 minutes that way and lost 36 % (1,817,073 against 2,838,152
    tok/min/GPU). From 2026-11-22 to 2026-11-23 the default was "demand": on a
    fresh server it dropped every turn-1 block evicted before a conversation
    came back (1x B200, V4-Flash, j8: 218.1 out tok/s and 87.2 % hits on turns
    2+, against 300.1 and 99.9 % with "start"). "gate" spills from the first
    eviction while P(return) x (recompute - restore) > spill cost, all
    measured at run time."""
    arm = getattr(args, "kv_host_tier_arm", None)
    if arm in ("start", "demand", "gate"):
        return arm
    raw = getattr(args, "kv_host_tier_gib", None)
    if explicit and not (isinstance(raw, str) and raw.strip().lower() == "auto"):
        return "start"
    return "gate"


def host_tier_pin_policy(kv_cache, arm: str, env=None) -> str:
    """How the tier pins host memory (`tnd.kv_host_tier.PIN_POLICIES`): "start",
    every slot registered before the server reports ready, on every family,
    layout and arm (`tnd.kv_host_tier.default_pin_policy`); ``TND_KV_HOST_PIN_POLICY``
    = lazy or arm is an A/B override.

    Why. A ``cudaHostRegister``
    holds the CUDA driver while it runs. DeepSeek-V4 pinned lazily: on 4x B300
    EP4 the 16.85 GiB of plane slots of each rank were registered while a cell
    ran (23.2 s of registration per rank, longest call 129 ms), every decode
    step of the group waited 4.6 ms for it on average (15.8 ms per step against
    11.6 ms after), and the cell that happened to run first lost 7.2 % (lg4
    c128) while the same cell without it gained 16.9 % (j120). The dense family
    pinned under "arm" (from the first copy list on, also while serving):
    logged steps waiting 1.5-37 ms under "lazy" there."""
    from tnd.kv_host_tier import default_pin_policy
    return default_pin_policy(env)


# Depth-cap seeds (the prefill depth cap):
# a walked chunk whose prompt-only peak exceeds this share of `keep` gets a
# prompt-row cap at load. A real step needs more than the prompt-only probe
# step: the failing 2x B300 steps (2026-11-17, 16,384 prompt rows + 5-29 decode
# rows at 155k-270k context) needed at least 1.02x the probe's peak
# (11.44 - 0.74 + 1.00 GiB against 11.44 GiB). Their upper bound is unknown, so
# 0.9 is a first value; an out-of-memory at run time tightens what it misses.
# The value lives in `tnd.memory_probe`: the startup reserve covers the walk's
# deepest peak over it (`prefill_reserve_with_footprint`), so the caps seed only
# when the KV growth kept less than that (an operator's utilisation, EP, TP).
from tnd.memory_probe import DEPTH_CAP_HEADROOM  # noqa: E402


def depth_cap_seeds(walk, probe_rows: int, keep: int, block_size: int,
                    headroom: float = DEPTH_CAP_HEADROOM) -> list:
    """``[(start, rows)]``: for each ``(start, peak)`` of the memory probe's
    context walk whose peak exceeds ``headroom * keep``, the prompt rows that
    scale the peak down to ``headroom * keep`` --
    ``probe_rows * headroom * keep / peak``, rounded down to a block multiple,
    at least one block. ``start`` is the walked position itself, not a
    power-of-two bucket."""
    bs = max(1, int(block_size or 1))
    budget = float(headroom) * float(keep)
    if budget <= 0 or int(probe_rows) <= 0:
        return []
    out = []
    for start, peak in walk or ():
        if float(peak) <= budget:
            continue
        rows = int(int(probe_rows) * budget / float(peak))
        rows = max(bs, rows - rows % bs)
        out.append((int(start), rows))
    return out


def seed_prefill_depth_caps(runner, server, block_size: int, env=None,
                            exchange=None) -> list:
    """Teach the server's scheduler the depth caps `depth_cap_seeds` finds in
    the runner's memory probe, after the KV grower settled ``keep``. Logs one
    line either way. Returns the seeds. Nothing with TND_OOM_DEPTH_CAP=0, no
    grower, no probe, or a server without ``learn_prefill_depth_cap``.

    Under expert parallelism (``exchange``: the EP group's load exchange,
    `tnd._ep_load_agree.runner_exchange` when not given) every rank learns every
    rank's seeds, so per start position the smallest row count wins and every
    rank holds the same table (`tnd._ep_load_agree.agree_depth_cap_seeds`). It is
    a collective: every rank reaches it, a rank with no seeds included, and the
    ranks first agree on TND_OOM_DEPTH_CAP (a mismatch stops every rank)."""
    from tnd import _ep_load_agree as la
    env = os.environ if env is None else env
    exchange = la.runner_exchange(runner) if exchange is None else exchange
    on = la.env_on("TND_OOM_DEPTH_CAP", env)
    learn = getattr(server, "learn_prefill_depth_cap", None)
    grower = getattr(runner, "_kv_grower", None)
    probe = getattr(runner, "memory_probe", None)
    keep = int(getattr(grower, "keep", 0) or 0) if grower is not None else 0
    seeds = []
    # The headroom stands in for the decode rows a real step carries beside the chunk;
    # a probe that ran that mixed step (`MemoryProbe.mixed`) put them in `keep` already,
    # so a depth is capped only when its prompt-only peak does not fit `keep` itself.
    headroom = 1.0 if getattr(probe, "mixed", None) else DEPTH_CAP_HEADROOM
    if on and learn is not None and grower is not None and probe is not None:
        seeds = depth_cap_seeds(getattr(probe, "walk", None) or [], int(probe.rows), keep,
                                block_size, headroom=headroom)
    own = seeds
    if exchange is not None:
        seeds = la.agree_depth_cap_seeds(exchange, seeds, on, getattr(runner, "device", "cpu"))
    if not on:
        logger.info("prefill depth caps: off (TND_OOM_DEPTH_CAP=0); nothing seeded")
        return []
    if learn is None:
        return []
    for start, rows in seeds:
        learn(int(start), int(rows))
    group = "" if exchange is None else (
        f" and the other EP ranks' (this rank's own: {len(own)}; the smallest rows per "
        "position win)")
    if seeds:
        logger.info("prefill depth caps seeded from the context walk%s (peak above %.2f x "
                    "%.2f GiB kept): %s", group, headroom, keep / 2**30,
                    ", ".join(f"{r} rows from position {s}" for s, r in seeds))
    elif grower is not None and probe is not None:
        logger.info("prefill depth caps: nothing seeded (no walked chunk peaked above "
                    "%.2f x %.2f GiB kept%s)", headroom, keep / 2**30,
                    "" if exchange is None else " on any EP rank")
    return seeds


def agree_ep_max_num_seqs(runner, max_num_seqs: int, exchange=None) -> int:
    """Under expert parallelism, the smallest ``max_num_seqs`` of the group;
    otherwise ``max_num_seqs``. ``--max-num-seqs auto`` derives the cap from each
    rank's own KV pool, and the convoy rounds ``T_group`` up to a graph bucket
    from rank 0's list, which stops at rank 0's cap. A rank whose cap is below
    rank 0's would be padded past its batch buffers. A collective under EP."""
    from tnd import _ep_load_agree as la
    exchange = la.runner_exchange(runner) if exchange is None else exchange
    if exchange is None:
        return int(max_num_seqs)
    agreed = la.agree_min(exchange, int(max_num_seqs), getattr(runner, "device", "cpu"))
    if agreed != int(max_num_seqs):
        logger.info("max_num_seqs: %d on this rank, %d agreed by the EP group (the smallest "
                    "rank's; the convoy pads every rank to one bucket list)",
                    int(max_num_seqs), agreed)
    return agreed


def cap_ep_max_num_seqs(runner, max_num_seqs: int) -> int:
    """Under EP with DeepSeek-V4's MTP block built, the engine's ``max_num_seqs`` capped at
    the model's exchange-pad bound (``_ep_pad_bound``, the group's smallest pre-load
    ``max_num_seqs``, agreed in the runner's `_agree_ep_start`); otherwise ``max_num_seqs``.

    ``--max-num-seqs auto`` with no decode graph captured (graphs off, or no graph runner)
    derives the engine's value from the KV pool alone (`_resolve_max_num_seqs`), so it can
    come out above the bound. A rank holding more live sequences than ``W_mtp`` would then
    raise alone in `ep_pad_dispatch_rows`, mid-serve, while its peers wait in the exchange.
    The cap makes the scheduler admit at most ``W_mtp``'s bound. Every input is the same on
    every rank: ``max_num_seqs`` comes from `agree_ep_max_num_seqs`, the bound from
    `agree_min`, and the MTP block (``spec_active``) from `agree_settings`. So no exchange
    runs. MTP off, or no agreed bound (no EP peers): unchanged."""
    model = getattr(runner, "model", None)
    bound = int(getattr(model, "_ep_pad_bound", 0) or 0)
    if bound <= 0 or not getattr(model, "spec_active", False) or int(max_num_seqs) <= bound:
        return int(max_num_seqs)
    logger.info("max_num_seqs: %d -> %d (the EP group's exchange-pad bound under MTP: a rank "
                "never holds more live sequences than its MTP exchange carries)",
                int(max_num_seqs), bound)
    return bound


def tighten_ep_pad_bound(runner, max_num_seqs: int) -> None:
    """Under EP with DeepSeek-V4's MTP block built, lower the model's exchange-pad bound
    (`V4ForCausalLM.set_ep_pad_bound`, the group's smallest pre-load ``max_num_seqs``,
    agreed in the runner's `_agree_ep_start`) to the engine's agreed ``max_num_seqs`` when
    that is smaller. Both values are the group's, so the bound stays equal on every rank: no
    exchange. A model without the bound, or one that was not agreed (no EP peers): nothing.

    MTP off: nothing. There the bound also pads the per-kind route's 1-token forward, and a
    lower bound may not be a captured graph bucket: `_lockstep_single_graph` would refuse
    and the forward would run eagerly where it replayed a graph before. Under MTP with pad
    mode no 1-token decode row exists, so the lower bound costs no graph."""
    model = getattr(runner, "model", None)
    bound = int(getattr(model, "_ep_pad_bound", 0) or 0)
    setter = getattr(model, "set_ep_pad_bound", None)
    if (bound <= 0 or not callable(setter) or int(max_num_seqs) <= 0
            or not getattr(model, "spec_active", False)):
        return
    if int(max_num_seqs) < bound:
        setter(int(max_num_seqs))
        logger.info("EP exchange pad bound: %d -> %d (the engine's agreed max_num_seqs)",
                    bound, int(max_num_seqs))


def _convoy_pair_widths(runner) -> list:
    """Under DeepSeek-V4 MTP on the EP convoy (every decode row a pair, the MTP convoy step,
    `V4ForCausalLM._mtp_convoy_on`): the convoy widths its verify graphs serve, one list per
    lane width (`captured_verify_widths`, ``2 Bb`` tokens per bucket ``Bb``). [] otherwise:
    MTP off, one GPU, or no verify graph captured."""
    model = getattr(runner, "model", None)
    on = getattr(model, "_mtp_convoy_on", None)
    widths = getattr(model, "captured_verify_widths", None)
    if not (callable(on) and callable(widths) and on()):
        return []
    return [list(w) for w in (widths() or []) if w]


def _log_left_out_pair_widths(pairs, mine, agreed, cap: int, agreed_over_ranks: bool) -> None:
    """One warning line naming every captured verify width (``2 Bb``) that the convoy's
    bucket list leaves out, by reason: above the cap (`convoy_bucket_cap`), above the
    largest bucket `agree_buckets` carries (1,024), or missing from a lane width or a rank.
    The convoy rounds ``T_group`` past a left-out width, so a round of that width runs
    eagerly or on a wider key. Logs nothing when every width is exported."""
    from tnd import _ep_load_agree as la
    captured = sorted({int(w) for f in pairs for w in f})
    left = [w for w in captured if w not in set(agreed)]
    if not left:
        return
    over_cap = [w for w in left if w > int(cap)]
    universe = la._BUCKET_UNIVERSE
    over_universe = [w for w in left if w not in over_cap and w > universe and agreed_over_ranks
                     and w in set(mine)]
    other = [w for w in left if w not in over_cap and w not in over_universe]
    logger.warning("auto-config: EP convoy buckets leave out captured MTP verify widths %s -- "
                   "above the cap %d: %s; above %d, the largest bucket the ranks can agree: %s; "
                   "not captured on every lane width or every rank: %s", left, int(cap),
                   over_cap or "none", universe, over_universe or "none", other or "none")


def export_convoy_buckets(env, runner, max_num_seqs: int, exchange=None,
                          max_num_tokens: int = 0) -> str:
    """Hand the C++ convoy the decode buckets every graph family captured on every rank, as
    ``TND_EP_CONVOY_BUCKETS`` (`convoy_config_from_env` reads it when the server is built).

    Before 2026-11-25 the convoy kept its own copy of the bucket list (powers of two) and the
    runner captured the same list by convention. The runner now captures the convoy ladder
    (`tnd.cuda_graph.decode_graph_buckets`), and the list the convoy rounds ``T_group`` to is
    this observation: the model runner's decode graphs (none for DeepSeek-V4, which records
    its own) and each lane width of DeepSeek-V4's decode family, the non-selecting lane
    included (`captured_decode_buckets`), intersected (`tnd.cuda_graph.convoy_bucket_export`),
    then intersected over the ranks (`tnd._ep_load_agree.agree_buckets`). A collective under
    EP: every rank calls it in the same order. Returns the exported value; "" (and the
    environment left alone) when the convoy is off or no decode graph captured.

    Under DeepSeek-V4 MTP on the convoy (E4 of) every decode
    row is a pair of two tokens, no decode graph is captured, and the buckets are token
    widths: ``2 Bb`` for each verify bucket ``Bb`` every lane width captured
    (`_convoy_pair_widths`), at most ``min((K + 1) x max_num_seqs, max_num_tokens)``
    (`convoy_bucket_cap`), K the MTP proposer's draft count
    (`tnd.speculative.ModelDraftProposer.NUM_SPEC_TOKENS`, 1), as `convoy_config_from_env`
    derives it from ``num_spec_tokens``. A round of pairs then rounds ``T_group`` to a width
    every rank replays at ``T_group / 2`` rows."""
    from tnd.cuda_graph import (CONVOY_BUCKETS_ENV, convoy_attached, convoy_bucket_cap,
                                convoy_bucket_export)
    from tnd import _ep_load_agree as la
    if not convoy_attached(env):
        return ""
    pairs = _convoy_pair_widths(runner)
    row_tokens = 1
    if pairs:
        from tnd.speculative import ModelDraftProposer
        row_tokens = ModelDraftProposer.NUM_SPEC_TOKENS + 1     # a verify row: K + 1 tokens
    cap = (convoy_bucket_cap(max_num_seqs, max_num_tokens, row_tokens) if pairs
           else int(max_num_seqs))
    if pairs:
        families = pairs
    else:
        gr = getattr(runner, "_graph_runner", None)
        families = [list(getattr(gr, "captured_buckets", ()) or ())] if gr is not None else []
        model_fn = getattr(getattr(runner, "model", None), "captured_decode_buckets", None)
        if callable(model_fn):
            families += [list(b) for b in (model_fn() or [])]
    local = (convoy_bucket_export([f for f in families if f], max_num_seqs, cap)
             if families else "")
    mine = [int(v) for v in local.split(",") if v] if local else []
    exchange = la.runner_exchange(runner) if exchange is None else exchange
    agreed = (la.agree_buckets(exchange, mine, getattr(runner, "device", "cpu"))
              if exchange is not None else mine)
    if pairs:
        _log_left_out_pair_widths(pairs, mine, agreed, cap, exchange is not None)
    if not agreed:
        logger.warning("auto-config: EP convoy buckets left at the convoy's default -- no decode "
                       "graph bucket captured on every rank (this rank: %s)", mine or "none")
        return ""
    value = ",".join(str(b) for b in agreed)
    before = env.get(CONVOY_BUCKETS_ENV)
    env[CONVOY_BUCKETS_ENV] = value
    dropped = sorted(set(mine) - set(agreed))
    what = ("the token widths (2 x bucket) every MTP verify lane width" if pairs
            else "the decode buckets every graph family")
    bound = (f"min({row_tokens} x max_num_seqs {int(max_num_seqs)}, max_num_tokens "
             f"{int(max_num_tokens) or 'unset'}) = {cap}" if pairs
             else f"max_num_seqs {int(max_num_seqs)}")
    logger.info("auto-config: EP convoy buckets = %s -- %s (%d) captured on every rank, at "
                "most %s%s%s", value, what, len(families), bound,
                f"; not on every rank: {dropped}" if dropped else "",
                f"; operator list was {before}" if before and before != value else "")
    return value


def connect_kv_host_tier(runner, server) -> None:
    """Give the tier the engine's ``set_host_restore_cost`` and
    ``set_host_spill_cost``, so the scheduler reads the measured restore time
    and spill host time per block (BlockManager::host_restore_cost,
    host_spill_cost; the spill gate), and attach the non-blocking detached
    restore-ahead callbacks when supported. Nothing when the tier is off or the
    server has no such method."""
    tier = getattr(runner, "kv_host_tier", None)
    if tier is None:
        return
    fn = getattr(server, "set_host_restore_cost", None)
    if fn is not None:
        tier.cost_sink = fn
    fn = getattr(server, "set_host_spill_cost", None)
    if fn is not None:
        tier.spill_cost_sink = fn
    set_cb = getattr(server, "set_host_restore_callbacks", None)
    poll_fn = getattr(runner, "poll_completed_restores", None)
    enq_fn = getattr(runner, "enqueue_host_restores", None)
    if callable(set_cb) and callable(poll_fn) and callable(enq_fn):
        if set_cb(poll_fn, enq_fn):
            start_w = getattr(tier, "start_restore_worker", None)
            if callable(start_w):
                start_w()


def host_tier_start_costs(runner, tier, link=None) -> tuple:
    """``(copy_us, recompute_us, reason)``: the spill gate's prices before the
    run measures its own.

    - ``copy_us``: one block of the tier's ``blocks`` space over the host link,
      the slower direction measured now (``link``: a callable of the device,
      `measure_host_link_gbs` when None). The timed restores replace it.
    - ``recompute_us``: `decode_row_cost_us` x block size, a floor of what
      recomputing one block costs; 0 when the runner priced no decode graphs.
      The scheduler's step-time fit replaces it once 16 forwards are timed;
      it is used only where that fit is not fed (the EP convoy).
    0 means not measured; the gate is open while a cost it needs is."""
    bs = int(getattr(getattr(runner, "kv_cache", None), "block_size", 0) or 0)
    try:
        per_block = int(tier.bytes_per_slot("blocks"))
    except Exception:  # noqa: BLE001 -- a tier without a blocks space
        per_block = 0
    gbs = (link or measure_host_link_gbs)(getattr(runner, "device", None)) if per_block else None
    copy_us = per_block / (float(gbs) * 1e3) if gbs else 0.0
    us, src = decode_row_cost_us(runner)
    rec_us = float(us) * bs if us and bs > 0 else 0.0
    why = (f"copy {copy_us:.1f} us/block ({per_block / 2**20:.3f} MiB at "
           f"{float(gbs or 0):.1f} GB/s, probed now)" if copy_us else "copy not measured") + (
           f", recompute floor {rec_us:.1f} us/block ({src})" if rec_us else
           f", recompute floor not measured ({src})")
    return copy_us, rec_us, why


def _log_kv_host_tier_at_exit(t) -> None:
    c = getattr(t, "counters", None)
    if c is None:
        return
    if callable(getattr(t, "log_window", None)):
        t.log_window()                  # the last, partial window
    logger.info("kv host tier at exit: %.2f GiB pinned of %.2f GiB reserved; %d blocks spilled, "
                "%d restored; %d steps waited %.1f ms in total for pinning; restore %.1f us/block, "
                "spill %.1f us/block (GPU)",
                t.pinned_bytes() / 2**30, t.reserved_bytes() / 2**30, c["spilled"],
                c["restored"], c["pin_waits"], 1e3 * c["pin_wait_s"], t.restore_cost_us,
                getattr(t, "spill_gpu_us", 0.0))
    if c.get("restore_ahead_jobs", 0) > 0:
        logger.info("kv host tier restore-ahead at exit: %d jobs (%d blocks, %d planes), "
                    "avg %.2f ms, in_flight %d, steps waited on restore %d",
                    c["restore_ahead_jobs"], c["restore_ahead_blocks"], c["restore_ahead_planes"],
                    c["restore_ahead_avg_ms"], c["restore_ahead_in_flight"],
                    c["steps_waited_on_restore"])
    # Per space: what pinning cost, and what the page-size chooser measured and chose.
    for s in getattr(t, "spaces", []):
        lz = getattr(s, "lazy", None)
        if lz is None or not callable(getattr(lz, "page_size_line", None)):
            continue
        k = lz.counters
        gib = k["registered_bytes"] / 2**30
        logger.info("kv host tier pinning at exit [%s]: %.2f GiB registered in %.2f s (%.3f s/GiB), "
                    "fault-in %.2f s; %s", s.name, gib, k["register_s"],
                    k["register_s"] / gib if gib else 0.0, k["fault_s"], lz.page_size_line())


def host_tier_plane_conversations(args, env=None) -> tuple[int, str]:
    """``(conversations, why)`` the host tier's window-plane slots are sized for
    (`tnd.kv_host_tier.host_plane_slots`): the sessions the host tier's block
    slots are sized for (``max_num_seqs``, `tnd.kv_host_tier.session_host_tokens`),
    raised by this process's share of ``--expected-sessions`` when larger, as
    `_v4_plane_counts` raises the GPU's cached planes. ``(0, "")`` with neither."""
    seqs = int(getattr(args, "max_num_seqs", 0) or 0)
    sessions = 0
    if int(getattr(args, "expected_sessions", 0) or 0) > 0:
        sessions = int(_rank_sessions_of(args, env)[0])
    conv = max(seqs, sessions)
    if conv <= 0:
        return 0, ""
    return conv, f"max(max_num_seqs {seqs}, sessions held here {sessions})"


def attach_kv_host_tier(runner, args, env, exchange=None, session_tokens: int = 0,
                        session_len: int = 0) -> None:
    """Build the host tier over the runner's pool and publish its sizes for the
    C++ engine (`publish_kv_host_tier`). ``--kv-host-tier-gib`` given: that
    size (0 = off). Not given: `default_kv_host_tier` decides from
    `tnd.kv_host_tier.host_tier_spec_for` (and `measure_dense_host_tier` at
    ``session_len`` tokens a session when the measured rule applies), and an auto
    size under `HOST_TIER_DEFAULT_MIN_POOLS` GPU pools leaves the tier off. With
    the tier off nothing is allocated and the env names are cleared.

    Under expert parallelism (``exchange``: the EP group's load exchange,
    `tnd._ep_load_agree.runner_exchange` when not given) the ranks count how many
    of them run on this node (`tnd._ep_load_agree.ranks_on_this_node`, a
    collective every rank reaches whether its tier is on or off), and each
    sizes its tier from its share of the node's free RAM. Replicas have no
    exchange, so the share is at least ``TND_NODE_SERVER_PROCS`` (the TND server
    processes tnd-serve started on this node, `tnd.cpu_quota.node_server_procs`).

    ``session_tokens`` (> 0): the KV tokens of the sessions the engine can hold
    at their real length (`tnd.kv_host_tier.session_host_tokens`); an auto size
    keeps only what of them the GPU pool cannot, not all free RAM. Run
    (2x B300, c60) reserved 650 GiB per replica from free RAM and
    pinned 85.7 GiB of it while 0 of 37,831 spilled blocks came back."""
    from tnd import _ep_load_agree as la
    exchange = la.runner_exchange(runner) if exchange is None else exchange
    share = ep_share = 1
    if exchange is not None:
        ep_share = la.ranks_on_this_node(exchange, getattr(runner, "device", "cpu"))
    # Replicas have no exchange to count each other: tnd-serve tells every
    # process how many TND servers share the node (TND_NODE_SERVER_PROCS).
    from tnd.cpu_quota import node_server_procs
    procs = node_server_procs(env)
    share = max(ep_share, procs)
    explicit = getattr(args, "kv_host_tier_gib", None) is not None
    if explicit:
        gib, why, floor = kv_host_tier_request(args), "--kv-host-tier-gib", 0.0
    elif not callable(getattr(runner, "enable_kv_host_tier", None)):
        gib, why, floor = 0.0, f"{type(runner).__name__} has no host tier", 0.0
    else:
        cache = getattr(runner, "kv_cache", None)
        model = getattr(runner, "model", None)
        # `default_kv_host_tier` resolves family, state-checkpoint planes
        # (`StateCheckpointPolicy`), and ring refill (`refill_tokens > 0`) from
        # `tnd.kv_host_tier.host_tier_spec_for(cache, model)`. Keep a fallback to
        # `runner.window_ring_layout()` when a runner attaches a ring outside
        # `kv_cache.window_ring`.
        ring_of = getattr(runner, "window_ring_layout", None)
        window_ring = True if (callable(ring_of) and ring_of() is not None) else None
        gib, why = default_kv_host_tier(
            args, cache,
            measure=lambda: measure_dense_host_tier(runner, session_len),
            window_ring=window_ring,
            model=model)
        floor = HOST_TIER_DEFAULT_MIN_POOLS
    extra = {"session_tokens": int(session_tokens)} if int(session_tokens or 0) > 0 else {}
    conv, conv_why = host_tier_plane_conversations(args, env)
    if conv > 0:
        extra["plane_conversations"] = conv
        extra["plane_conversations_why"] = conv_why
    arm = host_tier_arm(args, explicit)
    extra["pin_policy"] = host_tier_pin_policy(getattr(runner, "kv_cache", None), arm, env)
    if gib != 0:
        # Ensure lazy model-owned arenas (e.g. `V41ServeModel`) are bound before
        # `enable_kv_host_tier` queries `host_tier_spec_for` (covers explicit
        # `--kv-host-tier-gib auto|<GiB>` paths that bypass `default_kv_host_tier`,
        # as well as custom runners without `GenerationModelRunner`'s init).
        _host_tier_spec_or_none(getattr(runner, "kv_cache", None),
                                getattr(runner, "model", None))
    tier = (runner.enable_kv_host_tier(gib, min_pools=floor, share=share, **extra)
            if gib != 0 else None)
    costs, cost_why = None, ""
    if tier is not None:
        # The server exits without closing the runner: log the pinned bytes at exit.
        import atexit
        atexit.register(_log_kv_host_tier_at_exit, tier)
        if arm == "gate":
            copy_us, rec_us, cost_why = host_tier_start_costs(runner, tier)
            costs = (copy_us, rec_us)
    publish_kv_host_tier(tier, env, arm=arm, costs=costs)
    if tier is not None:
        if share > 1:
            who = (f"{ep_share} EP ranks on this node" if ep_share >= procs else
                   f"{procs} TND server processes on this node (TND_NODE_SERVER_PROCS)")
            why = f"{why}; 1/{share} of the node's free RAM, {who}"
        when = {"start": "the start, every eviction spills",
                "demand": "the first KV demand above the pool",
                "gate": ("the start, an eviction spills while P(return) x (recompute - restore) "
                         f"> spill cost; start costs: {cost_why}")}[arm]
        logger.info("kv host tier on (%s), armed at %s: %d block slots + %d plane slots "
                    "(%.1f GiB reserved, %.2f GiB pinned now), GPU staging %.1f MiB "
                    "(%d block rows, %d plane rows)", why, when,
                    tier.host_slots("blocks"), tier.host_slots("planes"),
                    tier.reserved_bytes() / 2**30, tier.pinned_bytes() / 2**30,
                    tier.staging_bytes() / 2**20, tier.cap_of("blocks"), tier.cap_of("planes"))
    else:
        logger.info("kv host tier off (%s)", why if gib == 0 else
                    f"{why}; the host room holds under {floor:g} GPU pool(s)")


def publish_kv_eviction(args, env) -> None:
    """Publish --kv-eviction / --kv-eviction-half-life / --[no-]kv-eviction-depth for the C++
    ServeLoop (TND_KV_EVICTION, TND_KV_EVICTION_HALF_LIFE, TND_KV_EVICTION_DEPTH).

    A flag left unset leaves an operator-set env var alone. The LRFU knobs without
    ``--kv-eviction lrfu`` (flag or env) would change nothing, so they are refused; so is LRFU
    with prefix caching off, where no free block holds a prefix to order."""
    policy = getattr(args, "kv_eviction", None)
    half_life = getattr(args, "kv_eviction_half_life", None)
    depth = getattr(args, "kv_eviction_depth", None)
    if policy is not None:
        env["TND_KV_EVICTION"] = policy
    effective = env.get("TND_KV_EVICTION", "lru")
    if (half_life is not None or depth is not None) and effective != "lrfu":
        raise SystemExit("--kv-eviction-half-life and --[no-]kv-eviction-depth tune LRFU only; "
                         "add --kv-eviction lrfu")
    if effective == "lrfu" and getattr(args, "prefix_caching", None) is False:
        raise SystemExit("--kv-eviction lrfu orders cached prefixes, and --no-prefix-caching "
                         "caches none; drop one of them")
    if half_life is not None:
        if not (half_life > 0) or half_life != half_life or half_life == float("inf"):
            raise SystemExit(f"--kv-eviction-half-life {half_life}: need a number of steps > 0")
        env["TND_KV_EVICTION_HALF_LIFE"] = repr(float(half_life))
    if depth is not None:
        env["TND_KV_EVICTION_DEPTH"] = "1" if depth else "0"


# The KV admission default (auto-config). One engine that owns its KV pool and
# its waiting queue (one GPU, or each replica) runs LPM admission + the fit cap
# + a 1-step linger when prefix caching is on. Measured on 1x B200 with
# DeepSeek-V4-Flash and no flag, one run per cell, 2026-11-16 (the numbers are not
# repeated here or in the log line, where they would go stale). Nothing in the rule names a model.
# The C++ ServeLoop applies the same rule when the env
# names are unset (csrc/server/serve_loop.cpp, kv_admission_auto_on), and
# SchedulerConfig carries it for the in-process LLM path.
KV_ADMISSION_AUTO_LINGER_STEPS = 1


def _int_or_1(v) -> int:
    try:
        return int(v or 1)
    except (TypeError, ValueError):
        return 1


def kv_admission_layout_reason(args, env) -> Optional[str]:
    """Why auto-config leaves KV admission alone for this layout, or None when one
    engine owns its KV and its queue (one GPU, or a replica). Under EP each rank owns
    its own KV pool and queue, and under TP rank 0 schedules for the group; nothing
    has been measured in either layout."""
    tp = max(_int_or_1(getattr(args, "tensor_parallel_size", 1)),
             _int_or_1(env.get("TND_TP_WORLD_SIZE")))
    ep = max(_int_or_1(getattr(args, "expert_parallel_size", 1)),
             _int_or_1(env.get("TND_EP_WORLD_SIZE")))
    if tp > 1:
        return f"tensor parallelism ({tp} ranks) is not measured with it"
    if ep > 1:
        return f"expert parallelism ({ep} ranks) is not measured with it"
    # A world of 1 attaches the EP convoy only with TND_EP_WORLD1=1
    # (csrc/distributed/convoy_coordinator.cpp, convoy_env_present); the C++
    # ServeLoop leaves the default off whenever the convoy is attached.
    if str(env.get("TND_EP_WORLD_SIZE", "")).strip() == "1" and env.get("TND_EP_WORLD1") == "1":
        return "the EP convoy is attached (TND_EP_WORLD_SIZE=1 with TND_EP_WORLD1=1); not measured with it"
    return None


def resolve_kv_admission_auto(args, env, log=None) -> None:
    """Fill TND_LPM_SCHEDULING, TND_KV_FIT_CAP and TND_KV_FIT_CAP_LINGER with the
    auto-config default where neither a flag nor the operator's env set them.

    Rule: prefix caching on and a single-engine layout -> LPM on, fit cap on,
    linger 1 step. Prefix caching off -> all three off. TP or EP -> nothing is
    written (today's behaviour: off unless asked for). A flag or an env value
    always wins; the decision and every override are logged once."""
    log = log or logger
    lpm_flag = getattr(args, "lpm_scheduling", None)
    fit_flag = getattr(args, "kv_fit_cap", None)
    linger_flag = getattr(args, "kv_fit_cap_linger_steps", None)
    if lpm_flag is not None:
        env["TND_LPM_SCHEDULING"] = "1" if lpm_flag else "0"
    if fit_flag is not None:
        env["TND_KV_FIT_CAP"] = "1" if fit_flag else "0"
    caching_on = getattr(args, "prefix_caching", None) is not False
    layout = kv_admission_layout_reason(args, env)
    if layout is not None:
        log.info("auto-config: KV admission left as set (LPM %s, fit cap %s) -- %s",
                 env.get("TND_LPM_SCHEDULING", "off"), env.get("TND_KV_FIT_CAP", "off"), layout)
        return
    on = caching_on
    auto = {"TND_LPM_SCHEDULING": "1" if on else "0",
            "TND_KV_FIT_CAP": "1" if on else "0"}
    overridden = []
    for name, value in auto.items():
        if name in env:
            if env[name] != value:
                overridden.append(f"{name}={env[name]}")
        else:
            env[name] = value
    fit_on = env.get("TND_KV_FIT_CAP") == "1"
    linger_auto = str(KV_ADMISSION_AUTO_LINGER_STEPS) if (on and fit_on) else "0"
    if linger_flag is None:
        if "TND_KV_FIT_CAP_LINGER" in env:
            if env["TND_KV_FIT_CAP_LINGER"] != linger_auto:
                overridden.append(f"TND_KV_FIT_CAP_LINGER={env['TND_KV_FIT_CAP_LINGER']}")
        else:
            env["TND_KV_FIT_CAP_LINGER"] = linger_auto
    elif str(int(linger_flag)) != linger_auto:
        overridden.append(f"TND_KV_FIT_CAP_LINGER={int(linger_flag)}")
    if on:
        log.info("auto-config: KV admission = LPM + fit cap + linger %d -- prefix caching is on "
                 "and this engine owns its KV pool and its queue (--no-lpm-scheduling / "
                 "--no-kv-fit-cap override)", KV_ADMISSION_AUTO_LINGER_STEPS)
    else:
        log.info("auto-config: KV admission = FCFS, no fit cap -- prefix caching is off")
    if overridden:
        log.info("auto-config: KV admission overridden by the operator: %s", ", ".join(overridden))


def publish_kv_admission(args, env) -> None:
    """Publish --[no-]kv-fit-cap / --kv-fit-cap-linger-steps / --lpm-age-steps / --[no-]lpm-hold for
    the C++ ServeLoop (TND_KV_FIT_CAP, TND_KV_FIT_CAP_LINGER, TND_LPM_AGE_STEPS, TND_LPM_HOLD).

    First `resolve_kv_admission_auto` fills the auto-config default where no flag and no
    operator env value set it. A flag left unset leaves an operator-set env var alone. The
    linger needs the fit cap; the age term and the hold need LPM (flag or env), and the linger
    and the hold need prefix caching: asked for without them they would change nothing, so
    they are refused."""
    resolve_kv_admission_auto(args, env)
    fit = getattr(args, "kv_fit_cap", None)
    linger = getattr(args, "kv_fit_cap_linger_steps", None)
    age = getattr(args, "lpm_age_steps", None)
    hold = getattr(args, "lpm_hold", None)
    caching_off = getattr(args, "prefix_caching", None) is False
    for name, v in (("--kv-fit-cap-linger-steps", linger), ("--lpm-age-steps", age)):
        if v is not None and v < 0:
            raise SystemExit(f"{name} {v}: need a number of steps >= 0")
    if fit is not None:
        env["TND_KV_FIT_CAP"] = "1" if fit else "0"
    if linger:
        if env.get("TND_KV_FIT_CAP", "0") != "1":
            raise SystemExit("--kv-fit-cap-linger-steps keeps finished requests counted in the fit "
                             "cap; add --kv-fit-cap")
        if caching_off:
            raise SystemExit("--kv-fit-cap-linger-steps reserves cached prefixes, and "
                             "--no-prefix-caching caches none; drop one of them")
    if linger is not None:
        env["TND_KV_FIT_CAP_LINGER"] = str(int(linger))
    lpm_on = env.get("TND_LPM_SCHEDULING", "0") == "1"
    if (age or hold) and not lpm_on:
        raise SystemExit("--lpm-age-steps and --lpm-hold change the LPM order; add --lpm-scheduling")
    if hold and caching_off:
        raise SystemExit("--lpm-hold holds cached prefixes, and --no-prefix-caching caches none; "
                         "drop one of them")
    if age is not None:
        env["TND_LPM_AGE_STEPS"] = str(int(age))
    if hold is not None:
        env["TND_LPM_HOLD"] = "1" if hold else "0"


def _v41_plane_count(seqs: int) -> int:
    """Window planes for ``seqs`` running rows: 4 per row, plus
    TND_V41_WINDOW_PLANES_CACHED (default 2 per row) for finished conversations."""
    cached = int(os.environ.get("TND_V41_WINDOW_PLANES_CACHED", str(2 * seqs)))
    if cached < 0:
        raise SystemExit(f"TND_V41_WINDOW_PLANES_CACHED={cached} < 0")
    return 4 * seqs + cached


def v4_window_planes_auto(env, args, raw=None, rdma=None) -> bool:
    """Default V4-Flash's window planes on (``env["TND_V4_WINDOW_PLANES"] = "1"``) when the
    operator left the flag unset, the checkpoint is DeepSeek-V4-Flash (compress ratios, not
    V4.1), ``--block-size`` equals the sliding window, and no RDMA KV transfer is loaded (a
    transfer by block id would move the wrong window rows). A V4-Flash token then costs
    10,360 B of KV instead of 54,392 B: on one B300 the pool goes from 11,514 blocks
    (1.47 M tokens) to 56,517 (7.23 M tokens) with the same greedy text
    (4x B300, 2026-11-04). Returns whether it set the flag."""
    if "TND_V4_WINDOW_PLANES" in env:
        return False
    if raw is None:
        raw = _read_config_json(args.model, args.model_revision)
    from tnd.models.deepseek_v41 import is_v41_raw_config
    if raw is None or not _declares_compress_ratios(raw) or is_v41_raw_config(raw):
        return False
    window = int(raw.get("sliding_window") or _text_config(raw).get("sliding_window") or 0)
    if window <= 0 or int(args.block_size) != window:
        return False
    if rdma is None:
        from tnd.kv_cache import rdma_enabled
        rdma = rdma_enabled()
    if rdma:
        return False
    env["TND_V4_WINDOW_PLANES"] = "1"
    logger.info("DeepSeek-V4 window planes: on (auto: V4-Flash, block size = window %d, no "
                "RDMA; TND_V4_WINDOW_PLANES=0 turns them off)", window)
    return True


def _v4_plane_counts(seqs: int, batched_tokens: int, window: int, *,
                     expected_sessions: int = 0, env=None) -> tuple[int, int, int]:
    """``(planes, stages, cached)`` for V4-Flash's window planes. One rule, used by the
    start-up publication (`_v4_window_planes`) and by auto-config's pool estimate, so the
    store the estimate subtracts is the store the engine builds.

    ``cached`` is TND_V4_WINDOW_PLANES_CACHED when set. Otherwise it is 2 x ``seqs``, and
    ``expected_sessions`` raises it when larger: a conversation between turns needs one plane
    to keep its last window for an exact prefix hit. ``planes = 4 x seqs + cached``;
    ``stages = ceil(batched_tokens / window) + 1``."""
    env = os.environ if env is None else env
    raw = env.get("TND_V4_WINDOW_PLANES_CACHED")
    cached = int(raw) if raw is not None else max(2 * int(seqs), int(expected_sessions))
    if cached < 0:
        raise SystemExit(f"TND_V4_WINDOW_PLANES_CACHED={cached} < 0")
    planes = 4 * int(seqs) + cached
    stages = -(-int(batched_tokens) // int(window)) + 1
    return planes, stages, cached


def _v4_window_planes(args) -> int:
    """Window planes for DeepSeek-V4-Flash (TND_V4_WINDOW_PLANES=1, default off).

    The V4.1 rule (`_v41_window_planes`) on a V4 checkpoint: P = 4 x max_num_seqs
    planes bound every running row's holds, TND_V4_WINDOW_PLANES_CACHED (default
    2 x max_num_seqs) more keep finished conversations' last windows for exact
    prefix hits. Published once, in the environment, for the C++ engine
    (``ServeLoop``: TND_WINDOW_PLANES, TND_WINDOW_PLANE_TOKENS) and the model
    (``V4ForCausalLM``: those and TND_V4_WINDOW_STAGE_PLANES). The stages are
    planes only the model hands out, for blocks a step writes that hold no plane:
    a step of T tokens needs at most T / window of them.
    """
    from tnd.models.deepseek_v4_paged_window import window_planes_requested
    if not window_planes_requested():
        return 0
    raw = _read_config_json(args.model, args.model_revision)
    from tnd.models.deepseek_v41 import is_v41_raw_config
    if raw is None or not _declares_compress_ratios(raw) or is_v41_raw_config(raw):
        logger.warning("TND_V4_WINDOW_PLANES=1 ignored: %s is not a DeepSeek-V4 checkpoint",
                       args.model)
        return 0
    window = int(raw.get("sliding_window") or _text_config(raw).get("sliding_window") or 0)
    if int(args.block_size) != window:
        raise SystemExit(f"TND_V4_WINDOW_PLANES=1 needs --block-size {window} (the sliding "
                         f"window); got {args.block_size}")
    seqs = int(args.max_num_seqs)
    # The idle conversations this process keeps are its share of --expected-sessions (an EP
    # rank's or a replica copy's), not the node's: before 2026-11-24 every rank of a 4-GPU
    # launch built cached planes for all of them.
    sessions, sessions_why = _rank_sessions_of(args)
    planes, stages, cached = _v4_plane_counts(
        seqs, int(args.max_num_batched_tokens), window, expected_sessions=sessions)
    os.environ["TND_WINDOW_PLANES"] = str(planes)
    os.environ["TND_WINDOW_PLANE_TOKENS"] = str(window)
    os.environ["TND_V4_WINDOW_STAGE_PLANES"] = str(stages)
    logger.info("DeepSeek-V4 window planes: %d (4 x %d running rows + %d cached%s) + %d stages, "
                "window %d tokens", planes, seqs, cached,
                f"; sessions held here: {sessions_why}" if sessions_why else "", stages, window)
    return planes


def _v41_runtime_reserve(args, *, world: int, block_size: int, max_blocks_per_seq: int,
                         rows: int) -> dict:
    """``deepseek_v41_budget.runtime_reserve_bytes`` for these serve flags: what the engine's
    start-up memory measurement holds back besides weights, EP buffers and KV.

    - Prompt rows per step: the rows the probe measures (`BaseModelRunner._probe_rows`): the
      prefill budget, at most the step's token budget and one full sequence. With no flag and
      no ``TND_MAX_PREFILL_TOKENS``, auto-config gives V4.1 2,048 after this runs.
    - The largest decode graph: ``rows`` rounded up to its batch bucket, at the largest context
      bucket one sequence reaches.
    - The largest chunk graph: captured only under EP with ``TND_V41_ONE_FORWARD=1``.
    A tree without V4.1 graphs (``tnd.models.deepseek_v41_graphs`` absent), or with a family
    switched off, holds no pool for it."""
    import importlib
    import importlib.util
    from tnd.models.deepseek_v41_budget import runtime_reserve_bytes
    seq = int(max_blocks_per_seq) * int(block_size)
    cap = min(int(args.max_num_batched_tokens or 0) or seq, seq)
    budget = getattr(args, "max_prefill_tokens", None)
    if budget is None:
        budget = int(os.environ.get("TND_MAX_PREFILL_TOKENS") or _CONTEXT_PREFILL_DEFAULT_BUDGET)
    prefill_rows = max(1, min(cap, int(budget)) if int(budget) > 0 else cap)
    shapes = {}
    if importlib.util.find_spec("tnd.models.deepseek_v41_graphs") is not None:
        g = importlib.import_module("tnd.models.deepseek_v41_graphs")
        buckets = g.ctx_buckets()
        ctx = max([b for b in buckets if b <= seq] or [buckets[0]])
        if g.graphs_on():
            shapes.update(decode_rows=1 << (max(int(rows), 1) - 1).bit_length(), decode_ctx=ctx)
        if (int(world) > 1 and g.chunk_graphs_on()
                and os.environ.get("TND_V41_ONE_FORWARD", "0") == "1"):
            shapes.update(chunk_rows=max(g.chunk_row_buckets()),
                          chunk_decode_rows=max(g.chunk_dec_buckets()), chunk_ctx=ctx)
    return runtime_reserve_bytes(prefill_rows, **shapes)


def _v41_rank_budget(cfg, args, *, world: int, usable_bytes: int, block_size: int,
                     max_blocks_per_seq: int, rows: int, planes: int):
    """``deepseek_v41_budget.rank_budget`` with the serve flags, for ``rows`` running rows.

    The reserve is what the engine's start-up memory measurement holds back after the load
    (`_v41_runtime_reserve`): the prefill transient, the decode and chunk graph pools and the
    runtime's own memory. The KV sizer's flat headroom (``_auto_safety_headroom_bytes``, 2.0 GB
    on 4x B200) left these out, so the budget predicted 960,943 KV slots per rank where the
    engine sized 677,120 (2026-10-26). ``--max-num-batched-tokens`` sizes the EP buffers.
    ``TND_V41_ENGRAM_OFFLOAD=1`` moves the Engram tables to host memory. Raises
    ``ValueError`` when the layout leaves no room for KV.
    """
    from tnd.models.deepseek_v41_budget import rank_budget
    tokens = int(args.max_num_batched_tokens)
    reserve = _v41_runtime_reserve(args, world=world, block_size=block_size,
                                   max_blocks_per_seq=max_blocks_per_seq, rows=rows)["total"]
    return rank_budget(cfg, int(world), int(usable_bytes), max_tokens=tokens,
                       reserve_bytes=reserve, block_size=int(block_size),
                       window_planes=int(planes),
                       engram_offload=os.environ.get("TND_V41_ENGRAM_OFFLOAD", "0") == "1")


def _v41_check_hardware(args) -> None:
    """Refuse a GPU generation with no verified DeepSeek-V4.1 path before the weights
    load (``TND_V41_SERVE=1`` only; ``deepseek_v41_serve.check_hardware``).

    It runs before `_v41_check_fit`, so a refused GPU reports its own reason and not
    a memory shortfall with advice to add GPUs. ``TND_V41_FIT_CHECK=0`` does not skip
    it. The loader checks again for callers of ``load_model`` that skip this file."""
    from tnd.models.deepseek_v41 import is_v41_raw_config, serve_enabled
    if not serve_enabled():
        return
    raw = _read_config_json(args.model, args.model_revision)
    if raw is None or not is_v41_raw_config(raw):
        return
    from tnd.models.deepseek_v41_serve import V41HardwareRefusal, check_hardware
    try:
        check_hardware(args.device)
    except V41HardwareRefusal as exc:
        raise SystemExit(str(exc)) from exc


def _v41_check_fit(args, max_blocks_per_seq: int = 8192, total_bytes: int | None = None,
                   host_bytes: int | None = None):
    """Refuse a DeepSeek-V4.1 layout whose per-GPU budget leaves no KV, before
    the weights load (``TND_V41_SERVE=1`` only).

    Runs ``deepseek_v41_budget.rank_budget`` with the serve flags: the EP world
    from ``TND_EP_WORLD_SIZE``, ``--gpu-memory-utilization`` of the GPU's total
    memory, ``--max-num-batched-tokens`` (it sizes the EP buffers), and the window
    planes ``_v41_window_planes`` published. Without this check the same layout
    loads for minutes and then runs out of memory (EP2 on a B300 holds 263.8 GB of
    weights per GPU). ``TND_V41_FIT_CHECK=0`` skips it.

    The reserve is what the engine's start-up memory measurement holds back after
    the load (`_v41_runtime_reserve`: prefill transient, graph pools, runtime), so
    the check refuses what the measured pool would also leave without KV.

    Returns the ``RankBudget``, or None when the check does not apply: not a V4.1
    checkpoint, no CUDA device and no ``total_bytes``, or the check is off.
    """
    if os.environ.get("TND_V41_FIT_CHECK", "1") == "0":
        return None
    from tnd.models.deepseek_v41 import V41Config, is_v41_raw_config, serve_enabled
    raw = _read_config_json(args.model, args.model_revision) if serve_enabled() else None
    if raw is None or not is_v41_raw_config(raw):
        return None
    if total_bytes is None:
        import torch
        if not torch.cuda.is_available():
            return None
        total_bytes = torch.cuda.get_device_properties(0).total_memory
    from tnd.config import default_gpu_memory_utilization
    util = args.gpu_memory_utilization
    util = default_gpu_memory_utilization(total_bytes) if util is None else float(util)
    world = int(os.environ.get("TND_EP_WORLD_SIZE", "1"))
    try:
        b = _v41_rank_budget(V41Config.from_dict(raw), args, world=world,
                             usable_bytes=int(total_bytes * util),
                             block_size=args.block_size,
                             max_blocks_per_seq=max_blocks_per_seq, rows=args.max_num_seqs,
                             planes=int(os.environ.get("TND_WINDOW_PLANES", "0")))
    except ValueError as exc:
        raise SystemExit(
            f"{exc} (GPU total {total_bytes / 1e9:.1f} GB x --gpu-memory-utilization "
            f"{util}). Raise the utilization, lower --max-num-batched-tokens (it sizes "
            f"the EP buffers), set TND_V41_WINDOW_PLANES=1, set TND_V41_ENGRAM_OFFLOAD=1 "
            f"(Engram tables in host memory), or add GPUs. "
            f"TND_V41_FIT_CHECK=0 skips this check.") from exc
    if b.host:
        # Every rank of a one-node DEP group holds its shard in this node's memory. vLLM
        # refuses the same case (PR #58310): an offloaded table larger than host memory.
        need = b.host * world
        avail = _host_memory_available_bytes() if host_bytes is None else host_bytes
        if avail is not None and need > avail:
            raise SystemExit(
                f"TND_V41_ENGRAM_OFFLOAD=1: {world} ranks x {b.host / 1e9:.1f} GB of Engram "
                f"rows = {need / 1e9:.1f} GB of host memory, {avail / 1e9:.1f} GB available. "
                f"TND_V41_FIT_CHECK=0 skips this check.")
    parts = _v41_runtime_reserve(args, world=world, block_size=args.block_size,
                                 max_blocks_per_seq=max_blocks_per_seq, rows=args.max_num_seqs)
    logger.info(
        "DeepSeek-V4.1 per-GPU budget at EP world %d: weights %.1f GB, EP buffers "
        "%.1f GB, reserve %.1f GB (prefill %.2f, decode graphs %.2f, chunk graphs %.2f, "
        "runtime %.2f), window planes %.1f GB -> KV %.1f GB = %d token "
        "slots (usable %.1f GB); Engram in host memory %.1f GB", world, b.weights / 1e9,
        b.ep_buffers / 1e9, b.reserve / 1e9, parts["prefill"] / 1e9,
        parts["decode_graphs"] / 1e9, parts["chunk_graphs"] / 1e9, parts["runtime"] / 1e9,
        b.plane_pool / 1e9, b.kv / 1e9, b.kv_tokens, b.usable / 1e9, b.host / 1e9)
    return b


def _host_memory_available_bytes() -> Optional[int]:
    """``MemAvailable`` from ``/proc/meminfo`` in bytes, or None where it cannot be read."""
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


def _read_n_routed_experts(model: str, revision: str | None = None) -> Optional[int]:
    """Lightweight config.json read for MoE routed-expert count."""
    cfg = _read_config_json(model, revision)
    if cfg is None:
        return None
    # The count goes by three names: DeepSeek-V2/V3/GLM-5.2 ``n_routed_experts``,
    # gpt-oss / Mixtral ``num_local_experts``, Qwen-MoE ``num_experts`` (missing
    # until 2026-11-15, so Qwen3-MoE read as no experts).
    # DeepSeek-V4.1 nests them under ``text_config``. Same order as the C++
    # launcher's facts_from_config.
    text = _text_config(cfg)
    for key in ("n_routed_experts", "num_local_experts", "num_experts"):
        for src in (text, cfg):
            value = src.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                return value
    return None


def apply_expert_parallel_env(args) -> None:
    """Translate ``--expert-parallel-size`` into the EP environment.

    PURE EXPERT PARALLELISM, as distinct from the TP+EP hybrid in ``main``. The
    hybrid derives its EP world from the TP world, so a model that refuses TP
    can never reach it — which is exactly DeepSeek-V4's position. This is that
    model's way in.

    MUST BE CALLED BEFORE ``_ep_nccl_preload_guard()`` re-execs, or the EP env
    is not inherited by the re-exec'd process and the dispatcher is never
    created. ``--expert-parallel-size 1`` (the default) touches nothing.

    Exits 2 rather than raising: every failure here is an operator
    misconfiguration that is cheaper to name now than after a
    multi-hundred-GiB checkpoint has been staged on every rank.
    """
    ep_size = int(args.expert_parallel_size)
    from_auto = bool(getattr(args.expert_parallel_size, "auto", False))
    if ep_size > 1:
        # A WORLD OF N ASKED FOR BY A PROCESS THAT CAN SEE N GPUs IS A
        # MIS-LAUNCH, and the way it fails is a hang: this process becomes rank
        # 0 of N and the EP dispatcher blocks on a NCCL rendezvous for peers
        # nobody started. Every EP launcher pins one GPU per rank
        # (`CUDA_VISIBLE_DEVICES=$r` -- start_tnd_dep.sh:51,
        # ep_dp_serve.sh:169, and the benchmark harness), so more than
        # one visible GPU here means the ranks were never started. Naming it
        # costs a line; the hang costs the node.
        seen = visible_gpu_count()
        if seen > 1 and int(args.ep_rank) == 0:
            logger.error(
                "--expert-parallel-size %d in a process that can see %d GPUs: "
                "an EP rank is a whole ONE-GPU process, so this one would "
                "become rank 0 of %d and wait forever for %d peers that no one "
                "started. Start the ranks instead -- rank r with "
                "CUDA_VISIBLE_DEVICES=r, --ep-rank r and the same "
                "--ep-master-port -- or run one rank per GPU through a "
                "launcher. %s",
                ep_size, seen, ep_size, ep_size - 1,
                "`auto` resolved this from the visible GPUs." if from_auto
                else "Pass --expert-parallel-size 1 to serve on one GPU.",
            )
            sys.exit(2)
        if int(args.tensor_parallel_size) > 1:
            # The hybrid owns the TP>1 case and sets the EP world itself from
            # the TP world. Two different answers to "what is the EP world"
            # would silently disagree, so name both flags and stop.
            logger.error(
                "--expert-parallel-size %d and --tensor-parallel-size %d are "
                "both > 1. Pure EP and the TP+EP hybrid set TND_EP_WORLD_SIZE "
                "from different places; pick one. For a TP+EP hybrid pass only "
                "--tensor-parallel-size (the EP world is derived from it). For "
                "pure EP pass only --expert-parallel-size.",
                ep_size, int(args.tensor_parallel_size),
            )
            sys.exit(2)
        if not 0 <= int(args.ep_rank) < ep_size:
            logger.error(
                "--ep-rank %d is out of range for --expert-parallel-size %d; "
                "rank must be in [0, %d).",
                int(args.ep_rank), ep_size, ep_size,
            )
            sys.exit(2)
        # REFUSE A SHARD THE MODEL CANNOT TAKE, BEFORE THE WEIGHTS ARE FETCHED.
        # `ep_expert_shard` raises the same way at construction, but by then a
        # multi-hundred-GiB checkpoint has been staged on every rank. The
        # expert count is read from config.json, which is already local.
        n_routed_ep = _read_n_routed_experts(args.model, args.model_revision)
        if from_auto and n_routed_ep and n_routed_ep % ep_size != 0:
            # `auto` said "every GPU"; the model says that many experts do not
            # divide. An operator who typed the number gets the error below --
            # they asked for a specific world. `auto` asked for "as wide as
            # this node goes", so it steps down to the widest world that runs
            # and says which GPUs are left idle.
            fitted = largest_expert_parallel_size(ep_size, n_routed_ep)
            logger.warning(
                "--expert-parallel-size auto resolved to %d from the visible "
                "GPUs, but %s routes over %d experts and %d %% %d = %d. Using "
                "EP=%d instead; %d GPU(s) will not be used. Pass an explicit "
                "--expert-parallel-size to override.",
                ep_size, args.model, n_routed_ep, n_routed_ep, ep_size,
                n_routed_ep % ep_size, fitted, ep_size - fitted,
            )
            ep_size = fitted
            # Write it back: `_serve_tnd` re-reads args.expert_parallel_size
            # and takes max(it, ep_world_size()), so a stale 6 beside a
            # TND_EP_WORLD_SIZE of 4 would put the convoy back on 6.
            args.expert_parallel_size = ep_size
            if ep_size <= 1:
                logger.info(
                    "Expert parallelism off: no world above 1 divides %d.",
                    n_routed_ep)
                return
        if n_routed_ep and n_routed_ep % ep_size != 0:
            logger.error(
                "--expert-parallel-size %d does not divide %s's "
                "n_routed_experts (%d); %d %% %d = %d. A partial expert shard "
                "never runs.",
                ep_size, args.model, n_routed_ep, n_routed_ep, ep_size,
                n_routed_ep % ep_size,
            )
            sys.exit(2)
        os.environ["TND_EP_WORLD_SIZE"] = str(ep_size)
        os.environ["TND_EP_RANK"] = str(args.ep_rank)
        # NOT the hybrid: attention is replicated, not TP-sharded, so the MoE
        # layer owes no all-reduce and `TND_TP_WORLD_SIZE` stays unset.
        os.environ["TND_MOE_EP_HYBRID"] = "0"
        if args.ep_master_addr:
            os.environ["MASTER_ADDR"] = args.ep_master_addr
        if args.ep_master_port > 0:
            os.environ["MASTER_PORT"] = str(args.ep_master_port)
        # The device is deliberately NOT remapped the way `--tp-rank` remaps it
        # (`resolve_tp_device`). An EP rank is a whole single-GPU process and is
        # launched with CUDA_VISIBLE_DEVICES=<rank>, so its one GPU is cuda:0 —
        # the topology `bench_scripts/ep_dp_serve.sh` and `tnd.dp_router` expect.
        logger.info(
            "Expert parallelism: world=%d rank=%d (TND_EP_WORLD_SIZE/"
            "TND_EP_RANK), tensor parallelism off, experts %s",
            ep_size, args.ep_rank,
            f"{n_routed_ep} -> {n_routed_ep // ep_size} per rank"
            if n_routed_ep else "counted at load",
        )


def _refuse_v4_tensor_parallel(world: int, *, why: str) -> None:
    """Log the DeepSeek-V4 distributed-manifest refusal and exit non-zero.

    Reached only from the ``TND_DISTRIBUTED_MANIFEST`` multi-rank mesh guard.
    ``--tensor-parallel-size`` no longer refuses V4 (since 2026-10-19 the
    model shards itself: `tnd.config.v4_tp_shard`), and ``--expert-parallel-size``
    never did. ``compress_ratios`` is the canonical V4 marker (the field
    ``tnd.kv_cache.v4_ratios_sliced`` keys on); it is read from the raw
    config.json because this runs pre-torch.
    """
    logger.error(
        "DeepSeek-V4 does not run under %s (world=%d): the distributed "
        "manifest mesh has no V4 layout. The multi-GPU paths for this model "
        "are --tensor-parallel-size %d (heads in output groups and experts by "
        "index inside one model, the latent KV replicated) and "
        "--expert-parallel-size %d (one GPU per rank, routed experts sharded, "
        "attention replicated) behind `python -m tnd.dp_router`.",
        why, world, world, world,
    )
    sys.exit(2)


#: Flags the systemd units fill from /etc/tnd-server/tnd-server.conf as `--flag ${KEY}`. systemd
#: turns an unset key into one empty argument, so a commented-out key arrives as `--flag ""`.
_CONFFILE_FLAGS = ("--num-gpu-blocks", "--block-size", "--max-num-seqs", "--max-num-batched-tokens",
                   "--model-revision", "--sampling-profile", "--plugin-config")


def drop_unset_conffile_flags(argv: list[str]) -> list[str]:
    """``argv`` without `--flag ""` / `--flag=` for the conffile-fed flags: an unset key means
    "not given", so auto-config decides it.

    The conffile shipped TND_BLOCK_SIZE=16, TND_NUM_GPU_BLOCKS=4096, TND_MAX_NUM_SEQS=64 and
    TND_MAX_NUM_BATCHED_TOKENS=8192, and explicit flags beat auto-config, so every model served
    through tnd-server.service ran with them; DeepSeek-V4 does not build at block 16
    (review-2026-11-10-autoconfig-optimality, D8). The keys now ship commented out."""
    out, i = [], 0
    while i < len(argv):
        a = argv[i]
        if a in _CONFFILE_FLAGS and i + 1 < len(argv) and argv[i + 1] == "":
            i += 2
            continue
        if a.endswith("=") and a[:-1] in _CONFFILE_FLAGS:
            i += 1
            continue
        out.append(a)
        i += 1
    return out


#: Layout env vars and the value that makes each one say nothing: a world of 1, a rank of 0.
_TRIVIAL_LAYOUT_ENV = (("TND_EP_WORLD_SIZE", "1"), ("TND_EP_RANK", "0"),
                       ("TND_TP_WORLD_SIZE", "1"), ("TND_TP_RANK", "0"))


def drop_trivial_layout_env(env=None) -> list[str]:
    """Remove `TND_EP_WORLD_SIZE=1` / `TND_EP_RANK=0` and their TP twins from ``env``; return the
    names removed. ``TND_EP_WORLD1=1`` keeps them, for rigs that drive the EP path in one process.

    A world of 1 has no peer, yet until 2026-11-10 it wired the EP dispatcher, attached the C++
    convoy and made `tnd-serve` skip the model's profile (one B200 lost its 0.95). One B200 served
    279.4 out tok/s at c64 with it against 290.7 without (review-2026-11-10-autoconfig-optimality,
    D4). Dropping it here, before anything reads it, makes the process the plain one-GPU server."""
    env = os.environ if env is None else env
    if env.get("TND_EP_WORLD1") == "1":
        return []
    ep_world = env.get("TND_EP_WORLD_SIZE", "").strip()
    tp_world = env.get("TND_TP_WORLD_SIZE", "").strip()
    dropped = []
    for name, value in _TRIVIAL_LAYOUT_ENV:
        if env.get(name, "").strip() != value:
            continue
        # a rank of 0 is only meaningless when its world is absent or 1
        world = ep_world if name.startswith("TND_EP") else tp_world
        if name.endswith("_RANK") and world not in ("", "1"):
            continue
        env.pop(name, None)
        dropped.append(name)
    return dropped


_exec = os.execvp  # replaced in tests


def _find_tnd_serve() -> Optional[str]:
    """The C++ ``tnd-serve`` launcher: $TND_SERVE_BIN, else PATH (the DEB's
    /usr/bin/tnd-serve), else a repo build tree. None when there is none."""
    explicit = os.environ.get("TND_SERVE_BIN")
    if explicit:
        return explicit if os.access(explicit, os.X_OK) else None
    found = shutil.which("tnd-serve")
    if found:
        return found
    repo = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
    for build_dir in ("build", "obj-deb"):
        cand = os.path.join(repo, build_dir, "tnd-serve")
        if os.access(cand, os.X_OK):
            return cand
    return None


def _auto_config_layout(args, raw_argv: list[str]) -> None:
    """Hand the launch to the C++ ``tnd-serve``, before any torch import.

    ``tnd-serve`` (csrc/serve_auto/) probes the node, reads config.json, picks
    the model's serving profile, logs every decision (``auto-config: ...``)
    and starts the plan: this same command with the profile's arguments, or
    the EP / replicas ranks behind ``tnd-node-router``. Each process it starts
    carries ``TND_AUTOCONFIG_CHILD=1`` and comes straight back here, so a rank
    never delegates twice. No-op under ``--no-auto-config``.
    """
    if not getattr(args, "auto_config", True):
        return
    if os.environ.get("TND_AUTOCONFIG_CHILD"):
        return
    exe = _find_tnd_serve()
    if exe is None:
        logger.warning(
            "auto-config: tnd-serve not found (no DEB, no build/tnd-serve), so no serving "
            "profile is applied and the layout stays as given. Install the DEB or run "
            "`cmake --build build --target tnd-serve`.")
        return
    cmd = [exe, "--rank-python", sys.executable, "--", *raw_argv]
    logger.info("auto-config: exec %s", " ".join(cmd))
    _exec(cmd[0], cmd)


def main(argv: list[str] | None = None) -> None:
    """Entry point: parse args, select the engine, and dispatch to its server.

    ``--engine tnd`` (default) serves the native TND paged engine over the
    C++ HTTP server (:func:`_serve_tnd`). ``trt`` / ``trt_accel`` are recognised
    CLI choices but not yet wired here — :func:`select_engine` raises
    ``NotImplementedError`` for them until the TRT plugin-hook dispatch lands
    (see the TRT-hook plan). Failing in ``select_engine`` (before any model
    load) keeps the loud-fail contract: we never silently serve ``tnd`` under a
    ``trt`` label.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    global _T_START, _ACR_SNAPSHOT, _ACR_ARGV
    _T_START = time.monotonic()
    from tnd.model_runner_memlog import set_clock_origin
    set_clock_origin(_T_START)
    # The launch environment, before auto-config or this file writes any variable: what the
    # operator (or the launcher) set. Reported at the end of start-up (autoconfig_report).
    from tnd import autoconfig_report as _acr
    _ACR_SNAPSHOT = _acr.snapshot(os.environ)
    # An unset conffile key reaches here as `--flag ""` (systemd): not given (D8).
    argv = drop_unset_conffile_flags(list(sys.argv[1:] if argv is None else argv))
    # The QIX_ settings (tnd.qix_settings). A process tnd-serve started (TND_AUTOCONFIG_CHILD) has
    # them as flags already. Otherwise they are resolved here for this process's parse, while the
    # hand-off to tnd-serve below passes the command line as given, so tnd-serve resolves and logs
    # them once for every process it starts. QIX_CACHE_DIR and the cache variables are set now,
    # before the CuTe-DSL cache below reads FLASHINFER_WORKSPACE_BASE, and every process started
    # from here inherits them.
    raw_argv = list(argv)
    qix = None
    if not os.environ.get("TND_AUTOCONFIG_CHILD"):
        from tnd import qix_settings as _qix
        qix = _qix.resolve(argv, os.environ)
        if qix.error:
            print(f"tnd.serve: {qix.error}", file=sys.stderr)
            raise SystemExit(2)
        argv = qix.argv
        os.environ.update(qix.env)
    _ACR_ARGV = list(argv)
    args = build_arg_parser().parse_args(argv)
    # A bad TND_ASYNC_SPEC stops the start here, before torch and the model load.
    try:
        async_spec_value(os.environ)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    _normalize_model_selection(args)
    # Zero-flag layout: pick the model's profile, log the plan, and either keep
    # serving here (one GPU) or exec the group launcher (EP ranks / replicas
    # behind tnd-node-router). Pre-torch, so it runs before the preload guard.
    # A world of 1 is no layout: drop it before the layout hand-off and every EP reader (D4).
    for _name in drop_trivial_layout_env():
        logger.info("%s set to a world of 1 / rank 0: ignored, this is a one-GPU server "
                    "(TND_EP_WORLD1=1 keeps it)", _name)
    _auto_config_layout(args, raw_argv)
    # Still here: `--tensor-parallel-size auto` takes the widest world the model splits (RT-5).
    _resolve_tp_auto(args)
    # Still here: this process serves, so it reports the settings tnd-serve would have.
    if qix is not None:
        for _line in _qix.lines(qix, os.environ):
            logger.info("%s", _line)
        try:
            os.makedirs(qix.cache_dir, exist_ok=True)
        except OSError as exc:
            logger.warning("cache-dir %s could not be created: %s", qix.cache_dir, exc)
    # Only the process that serves gets here (the hand-off above execs tnd-serve, whose ranks
    # come back to `main` with the launch environment). The compilers' disk caches go under the
    # start-up cache root (`tnd.startup_cache.cache_root`) unless the operator set them:
    # TRITON_CACHE_DIR, FLASHINFER_WORKSPACE_BASE, TORCHINDUCTOR_CACHE_DIR
    # (`tnd.startup_cache.point_compiler_caches`). After the snapshot and the hand-off, so no
    # rank inherits them and reports them as the operator's.
    from tnd import startup_cache as _sc
    for _name, _value, _source in _sc.point_compiler_caches():
        logger.info("auto-config: %s = %s (%s)", _name, _value or "compiler default", _source)
    # The CuTe-DSL compile cache follows the FlashInfer workspace. FlashInfer's
    # own disk cache for its CuTe-DSL kernels lives under
    # $FLASHINFER_WORKSPACE_BASE/.cache/flashinfer, but the DSL compiler keeps a
    # second cache of its own at /tmp/<user>/cutlass_python_cache unless
    # CUTE_DSL_CACHE_DIR says otherwise -- and /tmp dies with the node. A
    # deployment that persists the FlashInfer workspace (the benchmark's cache
    # disk) gets the DSL cache persisted too, without a second setting.
    _ws = os.environ.get("FLASHINFER_WORKSPACE_BASE")
    if _ws and not os.environ.get("CUTE_DSL_CACHE_DIR"):
        os.environ["CUTE_DSL_CACHE_DIR"] = os.path.join(_ws, "cute_dsl_cache")
    # Plugins (the plugin host; ABI in include/tnd/plugin/):
    # before the first read of the model. With a config, a configured model source opens here
    # and args.model becomes its local root (args.model_uri keeps the name); a failure exits 2.
    # With none, this returns at once. Each re-exec below runs it again in its own image (A15).
    from tnd import _plugins
    _plugins.start(args, preload_guard=_libstdcxx_preload_guard)
    # FlashInfer's prebuilt kernels, when this start would otherwise need nvcc and g++ it lacks
    # (a `pip install iturai-qix` or `uvx` start): installed now, before FlashInfer is imported
    # and before lib_facts reads the versions. QIX_PREBUILT_KERNELS=0 turns it off.
    from tnd import flashinfer_toolchain as _fi_toolchain
    _fi_toolchain.fetch_prebuilt()
    # Library and driver versions, read before torch loads; decides
    # FLASHINFER_DISABLE_VERSION_CHECK for the one known-correct mixed install.
    from tnd import lib_facts as _lib_facts
    _lib_facts.apply()
    # Before anything builds a CPU thread pool (torch, OpenMP, tokenizers).
    # The operator's thread variables and the visible CPUs are read before the
    # pin: `_pin_cpus` writes OMP_NUM_THREADS itself and narrows the affinity.
    from tnd import cpu_quota as _cpu_quota
    _thread_env, _visible = _cpu_quota.inherited_thread_env(), _cpu_quota.visible_cpus()
    _pinned = apply_cpu_affinity(args.cpu_affinity)
    # Each process's pools from the container's CPU quota and the number of
    # TND server processes sharing it (TND_NODE_SERVER_PROCS, set by tnd-serve).
    _cpu_quota.apply_cpu_threads(inherited=_thread_env, visible=_visible,
                                 affinity_cpus=len(_pinned) if _pinned else None)
    # The C++ tokenizer pool (TND_TOKENIZER_POOL) from the same quota, before the
    # C++ server builds its tokenizer (csrc/server/py_module.cpp).
    _cpu_quota.apply_tokenizer_pool(visible=_visible)
    _nofile = raise_open_file_limit()
    logger.info("open files: soft %d (was %d), hard %d -- each HTTP stream holds one",
                _nofile[1], _nofile[0], _nofile[2])
    # DISTRIBUTED PLACEMENT GUARD. A manifest names an execution group whose
    # world can exceed 1 (and a rank may get its geometry from the launcher env
    # rather than argv), so check the distributed world too — BEFORE the
    # manifest is parsed and before any rank env is set. World size 1 with a
    # manifest (one process per GPU, each with its own CUDA_VISIBLE_DEVICES) is
    # legal and untouched.
    _dist_manifest = os.environ.get("TND_DISTRIBUTED_MANIFEST", "")
    if _dist_manifest:
        try:
            _dist_world = int(
                os.environ.get("TND_TP_WORLD_SIZE")
                or os.environ.get("WORLD_SIZE")
                or "1"
            )
        except ValueError:
            _dist_world = 1
        if max(int(args.tensor_parallel_size), _dist_world) > 1:
            _dist_cfg = _read_config_json(args.model, args.model_revision)
            if _declares_compress_ratios(_dist_cfg):
                _refuse_v4_tensor_parallel(
                    max(int(args.tensor_parallel_size), _dist_world),
                    why="TND_DISTRIBUTED_MANIFEST with a multi-rank mesh",
                )
    # TP Phase 0: the NCCL preload guard keys on TND_TP_WORLD_SIZE, so the
    # CLI-driven env must be set BEFORE the guard runs (the guard re-execs
    # before any torch import). World size 1 is the no-op single-GPU path.
    if args.tensor_parallel_size > 1:
        tp_size = args.tensor_parallel_size
        # DeepSeek-V4 shards under TP since 2026-10-19 (`tnd.config.v4_tp_shard`):
        # query heads in whole output groups, routed experts by index, the
        # shared expert by width; the one-head latent KV, the compressors and
        # the indexer are replicated. Its geometry refuses an indivisible world
        # itself. The EP+TP hybrid below is DeepseekMoE's (V3/GLM) expert
        # split; V4's MoE already index-shards its experts over the TP ranks,
        # so the hybrid env must NOT be set for it (`V4MoE` refuses TP+EP).
        _cfg_json = _read_config_json(args.model, args.model_revision)
        _is_v4 = _declares_compress_ratios(_cfg_json)
        os.environ["TND_TP_WORLD_SIZE"] = str(tp_size)
        os.environ["TND_TP_RANK"] = str(args.tp_rank)
        if args.tp_master_addr:
            os.environ["TND_TP_MASTER_ADDR"] = args.tp_master_addr
            # The C++ TP NCCL/bootstrap channel reads the torchrun-style
            # MASTER_ADDR env; keep it in sync with the TND-specific CLI arg.
            os.environ["MASTER_ADDR"] = args.tp_master_addr
        if args.tp_master_port > 0:
            os.environ["TND_TP_MASTER_PORT"] = str(args.tp_master_port)
            # The C++ TP port family resolves MASTER_PORT+3/+4; mirror the
            # CLI arg there so the bootstrap/batch channel actually uses it.
            os.environ["MASTER_PORT"] = str(args.tp_master_port)

        # Hybrid EP+TP composition (default OFF): when TP>1 and the routed
        # expert count is evenly divisible by the TP world, route experts via
        # EP on the same rank grid. Attention/dense FFN stay TP-sharded;
        # shared experts stay replicated. This must be decided before the
        # NCCL preload guard re-execs so the EP env is inherited.
        n_routed = None if _is_v4 else _read_n_routed_experts(args.model, args.model_revision)
        if _is_v4:
            logger.info(
                "DeepSeek-V4 under TP=%d: heads and experts shard inside the model "
                "(tnd.config.v4_tp_shard); the EP+TP hybrid does not apply", tp_size)
        if n_routed and n_routed >= tp_size and n_routed % tp_size == 0:
            # Respect an explicit TND_MOE_EP_HYBRID=0 from the environment —
            # the benchmark harness sets this to disable EP for single-VM runs
            # where rank 1 never spawns (EP bootstrap timeout).
            if os.environ.get("TND_MOE_EP_HYBRID", "") == "0":
                logger.info(
                    "EP+TP hybrid disabled by TND_MOE_EP_HYBRID=0 (tp_size=%d n_routed_experts=%d)",
                    tp_size, n_routed,
                )
            else:
                os.environ["TND_EP_WORLD_SIZE"] = str(tp_size)
                os.environ["TND_EP_RANK"] = str(args.tp_rank)
                os.environ["TND_MOE_EP_HYBRID"] = "1"
                logger.info(
                    "Hybrid EP+TP active: tp_size=%d n_routed_experts=%d",
                    tp_size,
                    n_routed,
                )
    # Pure EP (`--expert-parallel-size`) — BEFORE the preload guard re-execs,
    # so the EP env is inherited. No-op at the default world of 1.
    apply_expert_parallel_env(args)
    # EP Phase 0: NCCL 2.28.9 preload guard — re-execs (once) with
    # LD_PRELOAD=libnccl.so.2 when TND_EP_WORLD_SIZE or TND_TP_WORLD_SIZE is
    # set and no libnccl is preloaded yet. Must run BEFORE any torch import;
    # serve.py keeps torch out of module scope so this is still pre-torch here.
    # No-op without a distributed env.
    _ep_nccl_preload_guard()
    # libstdc++ ABI guard — re-execs (once) with a system libstdc++ preloaded
    # when the interpreter's own (conda's) libstdc++ lacks the GLIBCXX version
    # libtnd_server.so needs. Must run BEFORE `from tnd import _tnd_server` in
    # _serve_tnd, which is why it lives here at the top of main(). No-op on a
    # system python whose libstdc++ already has the symbol.
    _libstdcxx_preload_guard()

    engine = select_engine(args.engine)
    logger.info("serving engine: %s", engine)
    if engine == "tnd":
        _serve_tnd(args)
    else:  # pragma: no cover - unreachable while _SERVEABLE_ENGINES == ("tnd",)
        raise NotImplementedError(
            f"engine {engine!r} is serveable but has no dispatch arm"
        )


if __name__ == "__main__":
    main()
