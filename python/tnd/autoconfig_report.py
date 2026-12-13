"""The start-up report of what the engine runs with, and what the operator forced.

`tnd.serve` takes a `snapshot` of the environment as its first act in `main()`, before auto-config
or `serve.py` writes any variable, so the snapshot holds only what the launch environment set (the
operator, the DEB launcher, a systemd unit, or `tnd-serve` for a rank it started). At the end of
start-up, `log_report` writes:

- one `auto-config: override ...` line per variable or flag in force that auto-config did not choose;
- one `auto-config: resolved {json}` line with the final settings and where each came from;
- when `TND_AUTOCONFIG_REPORT_FILE` (or `log_report`'s `report_path` argument) names a path, the
  same resolved object as standalone JSON at that path, for tools that read a file instead of
  scraping the log.

A benchmark contract reads those lines and asserts the choices instead of pinning them. This module
never refuses a launch, never changes a value and never raises. It imports no torch.

Two kinds of input are not overrides:

- `PLACEMENT` variables place or connect a process (rank, world size, rendezvous, log directory).
  `tnd-serve` sets most of them per rank (`csrc/serve_auto/launch.cpp`, `rank_commands`).
- `OPERATOR_CHOICE_FLAGS` name what to serve and where (`--model`, `--port`), not how to tune it.
  A flag that `tnd-serve`'s plan added is listed in `TND_AUTOCONFIG_ARGS` (comma list of flag names
  without `--`, `csrc/serve_auto/tnd_serve_main.cpp`), so it is auto-config's choice, not an override.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

logger = logging.getLogger(__name__)

#: Environment names the snapshot keeps: the prefixes the engine and its libraries read, plus the
#: thread and allocator variables that change speed.
_SNAPSHOT_PATTERN = re.compile(r"^(TND_|FLASHINFER_|CUTE_DSL_|NCCL_)")
_SNAPSHOT_EXTRA = frozenset({"PYTORCH_CUDA_ALLOC_CONF", "OMP_NUM_THREADS", "MKL_NUM_THREADS"})

#: Where `log_report` writes the resolved object as standalone JSON when set. Report plumbing:
#: it changes no setting, so it is `PLACEMENT`, never an override.
REPORT_FILE_ENV = "TND_AUTOCONFIG_REPORT_FILE"

#: Variables that place or connect a process, not tune it. They are reported under `placement`,
#: never as overrides. `TND_NODE_ROUTER_COPY_PIDS` is the one name `launch.cpp` sets that the
#: original list lacked (`set_copy_pids`, the router's environment).
PLACEMENT = frozenset({
    "TND_AUTOCONFIG_CHILD", "TND_AUTOCONFIG_ARGS", "TND_NODE_SERVER_PROCS",
    "TND_EP_RANK", "TND_EP_WORLD_SIZE", "TND_TP_RANK", "TND_TP_WORLD_SIZE",
    "TND_TP_MASTER_ADDR", "TND_TP_MASTER_PORT",
    "TND_CPU_AFFINITY_GPUS", "TND_CPU_AFFINITY_CPUS", "TND_CPU_THREADS_AUTO",
    "TND_EP_NCCL_PRELOADED", "TND_LIBSTDCXX_PRELOADED",
    "TND_SERVE_LOG_DIR", "TND_STEP_TRACE", "TND_SESSION_LOG", "TND_GIT_SHA",
    "TND_DISTRIBUTED_MANIFEST", "TND_NODE_ROUTER_COPY_PIDS",
    # The plugin config tnd-serve hands every rank.
    "TND_PLUGIN_CONFIG",
    # `rank_commands` / `exec_single`: which layout the process serves in, how many processes
    # share its router, and the GPU family the launcher probed (`tnd.layout_config`).
    "TND_SERVE_LAYOUT", "TND_SERVE_RANKS", "TND_SERVE_SLOT", "TND_SERVE_GPU_FAMILY",
    # Adds each reason's evidence to the auto-config lines and changes no setting
    # (`tnd.layout_config.EVIDENCE_ENV`).
    "TND_AUTOCONFIG_EVIDENCE",
    # Where `log_report` exports the resolved object as JSON; changes no setting.
    "TND_AUTOCONFIG_REPORT_FILE",
})

#: Flags that say what to serve and where, never how fast. Not overrides.
OPERATOR_CHOICE_FLAGS = frozenset({
    "--model", "--host", "--port", "--model-revision", "--trust-remote-code",
    "--sampling-profile", "--generation-config", "--device", "--engine",
    "--ep-rank", "--tp-rank", "--ep-master-addr", "--ep-master-port",
    "--tp-master-addr", "--tp-master-port", "--plugin-config",
})

#: Layout flags `tnd-serve` adds to each rank it starts. Placement only inside such a rank.
_CHILD_LAYOUT_FLAGS = frozenset({"--expert-parallel-size", "--ep", "--tensor-parallel-size", "--tp"})

#: Settings read from `args`, in the order they are reported.
_ARG_SETTINGS = (
    "max_num_seqs", "max_prefill_tokens", "max_num_batched_tokens", "max_blocks_per_seq",
    "block_size", "num_gpu_blocks", "gpu_memory_utilization", "prefix_caching", "kv_cache_dtype",
    "expected_seq_len", "tensor_parallel_size", "expert_parallel_size", "quantization",
)

#: Settings read from the environment after start-up (serve.py writes several of them).
_ENV_SETTINGS = (
    "TND_MAX_PREFILL_TOKENS", "TND_MAX_PREFILL_SEQS", "TND_PREFILL_CHUNK_BUCKETS",
    "TND_PREFILL_ITL_TARGET_MS", "TND_OVERLAP_MODE", "TND_LPM_SCHEDULING", "TND_KV_FIT_CAP",
    "TND_KV_FIT_CAP_LINGER", "TND_V4_WINDOW_PLANES", "TND_SERVER_HTTP_THREADS",
    "TND_DECODE_GRAPH_MAX_BUCKET", "TND_EP_CONVOY_BUCKETS", "TND_EP_LOAD_STATS", "OMP_NUM_THREADS",
    "FLASHINFER_DISABLE_VERSION_CHECK",
    # The per-layout switches (`tnd.layout_config.LAYOUT_ENV_RULES`).
    "TND_EARLY_COLLECT", "TND_KV_HOST_PIN_POLICY", "TND_KV_HOST_RESTORE_AHEAD",
    "TND_RUNNER_PACKED_INPUTS", "TND_RELEASE_REUSE_CACHE",
    "TND_V4_DEFER_REFUSALS", "TND_KERNEL_VARIANT_WARM", "TND_AUTOTUNE",
)

#: Other spellings of a setting's flag (`build_arg_parser` aliases and negations).
_FLAG_ALIASES = {
    "tensor_parallel_size": ("--tp",),
    "expert_parallel_size": ("--ep",),
    "prefix_caching": ("--no-prefix-caching",),
}


def snapshot(env: Mapping[str, str]) -> dict[str, str]:
    """The variables of ``env`` this report covers, copied: a later write to ``env`` does not
    show in the result."""
    return {k: str(v) for k, v in env.items()
            if _SNAPSHOT_PATTERN.match(k) or k in _SNAPSHOT_EXTRA}


def _planned_flags(snap: Mapping[str, str]) -> set[str]:
    """`--name` for each name in `TND_AUTOCONFIG_ARGS`: the flags `tnd-serve`'s plan added."""
    raw = str(snap.get("TND_AUTOCONFIG_ARGS", ""))
    return {"--" + s.strip().lstrip("-") for s in raw.split(",") if s.strip()}


def _argv_flags(argv: Iterable[str]) -> dict[str, Optional[str]]:
    """``{--flag: value}`` from ``argv``, for the `--flag value` and `--flag=value` forms. A flag
    followed by another `--flag`, or last, has the value None (a switch). The last repeat wins,
    as in argparse. A token after `--` alone ends the scan."""
    toks = [str(t) for t in argv]
    out: dict[str, Optional[str]] = {}
    i = 0
    while i < len(toks):
        tok = toks[i]
        i += 1
        if tok == "--":
            break
        if not tok.startswith("--"):
            continue
        if "=" in tok:
            name, value = tok.split("=", 1)
            out[name] = value
            continue
        if i < len(toks) and not toks[i].startswith("--"):
            out[tok] = toks[i]
            i += 1
        else:
            out[tok] = None
    return out


def overrides(snap: Mapping[str, str], argv: Iterable[str]) -> list[tuple[str, Optional[str], str]]:
    """Every variable and flag in force that auto-config did not choose, sorted.

    Each entry is ``(name, value, kind)``. ``kind`` is ``env`` for a snapshot variable outside
    `PLACEMENT`, and ``flag`` for a `--flag` in ``argv`` that is neither an operator choice
    (`OPERATOR_CHOICE_FLAGS`; the layout flags too inside a `tnd-serve` rank) nor listed in
    `TND_AUTOCONFIG_ARGS`."""
    out: list[tuple[str, Optional[str], str]] = []
    for name, value in snap.items():
        if name not in PLACEMENT:
            out.append((name, value, "env"))
    skip = set(OPERATOR_CHOICE_FLAGS) | _planned_flags(snap)
    if snap.get("TND_AUTOCONFIG_CHILD"):
        skip |= _CHILD_LAYOUT_FLAGS
    for flag, value in _argv_flags(argv).items():
        if flag not in skip:
            out.append((flag, value, "flag"))
    return sorted(out, key=lambda e: (e[2], e[0]))


def _jsonable(v: Any) -> Any:
    """``v`` if `json.dumps` writes it as standard JSON, else its `str`."""
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else str(v)
    return str(v)


def resolved_object(args: Any, env: Mapping[str, str], ovr: list[tuple[str, Optional[str], str]],
                    resolved: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    """The machine-readable record of what the engine runs with.

    The object holds ``schema`` (1), ``settings`` (each ``{"value", "source"}``), ``overrides``
    (each ``{"name", "value", "kind"}``) and ``placement`` (the `PLACEMENT` variables of ``env``).
    ``resolved`` holds values `serve.py` derived into locals rather than back into ``args``
    (`max_blocks_per_seq`, `num_gpu_blocks`); it wins over ``args``. A setting's source is
    ``operator`` when its variable, or its flag spelled from the arg name, is an override."""
    resolved = resolved or {}
    forced = {name for name, _, _ in ovr}
    settings: dict[str, dict[str, Any]] = {}
    for key in _ARG_SETTINGS:
        value = resolved[key] if key in resolved else getattr(args, key, None)
        spellings = ("--" + key.replace("_", "-"),) + _FLAG_ALIASES.get(key, ())
        source = "operator" if any(s in forced for s in spellings) else "auto"
        settings[key] = {"value": _jsonable(value), "source": source}
    for name in _ENV_SETTINGS:
        settings[name] = {"value": _jsonable(env.get(name)),
                          "source": "operator" if name in forced else "auto"}
    return {
        "schema": 1,
        "settings": settings,
        "overrides": [{"name": n, "value": _jsonable(v), "kind": k} for n, v, k in ovr],
        "placement": {k: str(env[k]) for k in sorted(PLACEMENT) if k in env},
    }


def resolved_line(args: Any, env: Mapping[str, str], ovr: list[tuple[str, Optional[str], str]],
                  resolved: Optional[Mapping[str, Any]] = None) -> str:
    """``auto-config: resolved {json}`` with keys sorted and no spaces.

    The payload is `resolved_object`; see there for the object's shape and sources."""
    return "auto-config: resolved " + json.dumps(
        resolved_object(args, env, ovr, resolved), sort_keys=True, separators=(",", ":"))


def override_line(name: str, value: Optional[str], kind: str) -> str:
    """One `auto-config: override` line, in the prefix `tnd-serve` already uses."""
    if kind == "env":
        return f"auto-config: override {name}={value} (environment, not chosen by auto-config)"
    shown = name if value is None else f"{name} {value}"
    return f"auto-config: override {shown} (flag, not chosen by auto-config)"


def log_report(args: Any, env: Mapping[str, str], snap: Optional[Mapping[str, str]],
               argv: Optional[Iterable[str]], resolved: Optional[Mapping[str, Any]] = None,
               report_path: Optional[str] = None) -> None:
    """Log the override lines, then the resolved line, and, when a path is set, write the same
    resolved object to it as standalone JSON. Multi-rank launches insert the launcher slot
    before the file extension, and each export replaces its destination atomically.

    The path is ``report_path`` when given, else `TND_AUTOCONFIG_REPORT_FILE` from ``env`` (the
    module never reads the process environment itself). ``snap`` None (no `main()` ran) reports
    no environment overrides; ``argv`` None reports no flag overrides. A failure logs one warning
    and returns."""
    try:
        ovr = overrides(snap or {}, list(argv or ()))
        for name, value, kind in ovr:
            logger.info("%s", override_line(name, value, kind))
        obj = resolved_object(args, env, ovr, resolved)
        logger.info("%s", "auto-config: resolved " + json.dumps(
            obj, sort_keys=True, separators=(",", ":")))
    except Exception as exc:  # the report must never stop a launch
        logger.warning("auto-config: resolved report not written: %s: %s", type(exc).__name__, exc)
        return
    path = report_path or str(env.get(REPORT_FILE_ENV, "") or "")
    if not path:
        return
    try:
        destination = Path(path)
        ranks = int(env.get("TND_SERVE_RANKS", "1"))
        if ranks > 1:
            # A launch slot is unique even when EP rank numbers repeat across groups.
            slot = int(env.get("TND_SERVE_SLOT", ""))
            if not 0 <= slot < ranks:
                raise ValueError("TND_SERVE_SLOT is outside the launched rank range")
            destination = destination.with_name(
                f"{destination.stem}.rank{slot}{destination.suffix}")
        _write_report_file(destination, obj)
    except Exception as exc:  # a failed export must never stop a launch either
        logger.warning("auto-config: report file %s not written: %s: %s",
                       path, type(exc).__name__, exc)


def _write_report_file(destination: Path, obj: Mapping[str, Any]) -> None:
    temp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent,
            prefix=f".{destination.name}.", delete=False,
        ) as fh:
            temp = Path(fh.name)
            json.dump(obj, fh, sort_keys=True, indent=1)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(temp, destination)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
