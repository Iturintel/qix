"""Append-only JSONL audit trail of engine init and per-request configuration.

The session log is intended for one job: when a client reports a perf
regression or a crash, we want ground truth on *what was actually loaded*
inside the process, not what the operator says they ran. Reported config
and observed config drift in practice — different env vars, a wrong git
SHA, an unintended ``dtype="auto"`` choice, a stale build of the C++ core.
The log captures the resolved state at runtime so triage does not start
from "maybe the same config".

Format: one JSON object per line.

    {"ts": "<UTC ISO-8601>", "event": "<name>", "pid": <int>, ...}

Events emitted today:

* ``engine_init`` — once per ``PagedAttentionEngine``. Carries the resolved
  ``EngineConfig`` and (on first call in the process) a one-shot
  ``runtime`` block with git SHA, python/torch/CUDA versions, device name.
* ``llm_init`` — once per ``LLM`` (the high-level wrapper). Carries the
  model id, dtype, device.
* ``request`` — once per ``add_request``. Prompt length, max_new_tokens,
  task, sampling params if known at submit time.
* ``generate_summary`` — once per ``LLM.generate`` call. Wall clock,
  prompt/output token counts, throughput.

Location: the value of the ``TND_SESSION_LOG`` env var if set, otherwise
``./tnd_session.log`` in the process's current working directory. Set
``TND_SESSION_LOG`` to an empty string (or ``0``/``off``/``false``/``no``)
to disable the log entirely.

All public functions are no-ops when logging is disabled and never raise.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_path: Path | None = None
_resolved = False
_runtime_logged = False

_DISABLED_VALUES = {"", "0", "off", "false", "no"}
_PKG_ROOT = Path(__file__).resolve().parents[2]


def _resolve_path() -> Path | None:
    global _resolved, _path
    if _resolved:
        return _path
    _resolved = True
    raw = os.environ.get("TND_SESSION_LOG")
    if raw is None:
        _path = Path.cwd() / "tnd_session.log"
    elif raw.strip().lower() in _DISABLED_VALUES:
        _path = None
    else:
        _path = Path(raw).expanduser()
    return _path


def reset_for_test(path: Path | None = None) -> None:
    """Re-resolve the log path. Test-only entry point.

    When ``path`` is provided, the resolver is bypassed and ``path`` is used
    directly. When ``path`` is ``None``, the next call re-reads the env var.
    Also clears the one-shot ``runtime`` block flag so the next
    ``engine_init`` event re-emits it.
    """
    global _resolved, _path, _runtime_logged
    with _lock:
        if path is None:
            _resolved = False
            _path = None
        else:
            _resolved = True
            _path = path
        _runtime_logged = False


def _git_sha() -> str | None:
    """Best-effort git SHA. Empty if not in a repo or git is unavailable."""
    sha = os.environ.get("TND_GIT_SHA")
    if sha:
        return sha
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(_PKG_ROOT),
            capture_output=True,
            text=True,
            timeout=1.0,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def _coerce(obj: Any) -> Any:
    """Make ``obj`` JSON-serialisable. Best-effort, never raises."""
    if obj is None or isinstance(obj, (str, bool, int, float)):
        return obj
    if is_dataclass(obj):
        return _coerce(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _coerce(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_coerce(v) for v in obj]
    return repr(obj)


def event(name: str, payload: dict[str, Any] | None = None) -> None:
    """Append one event line. Silent on disable, never raises."""
    path = _resolve_path()
    if path is None:
        return
    record: dict[str, Any] = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "event": name,
        "pid": os.getpid(),
    }
    if payload:
        for k, v in payload.items():
            record[str(k)] = _coerce(v)
    try:
        with _lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, default=repr) + "\n")
    except OSError as exc:
        logger.debug("session_log write failed (%s): %s", path, exc)


def _runtime_metadata() -> dict[str, Any]:
    meta: dict[str, Any] = {
        "git_sha": _git_sha(),
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "cwd": os.getcwd(),
    }
    try:
        import torch  # local import: avoid hard dep at import time
        meta["torch"] = torch.__version__
        cuda_ok = bool(torch.cuda.is_available())
        meta["cuda_available"] = cuda_ok
        if cuda_ok:
            meta["cuda_version"] = torch.version.cuda
            meta["cuda_device_count"] = torch.cuda.device_count()
            try:
                meta["cuda_device_name"] = torch.cuda.get_device_name(0)
            except (RuntimeError, AssertionError):
                meta["cuda_device_name"] = None
    except Exception as exc:  # noqa: BLE001 - never block on probing
        meta["torch_probe_error"] = repr(exc)
    return meta


def log_engine_init(
    engine_config: Any,
    *,
    free_blocks: int | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    """Log a ``PagedAttentionEngine`` construction."""
    global _runtime_logged
    payload: dict[str, Any] = {"engine_config": engine_config}
    if free_blocks is not None:
        payload["free_blocks_at_init"] = int(free_blocks)
    if extra:
        payload.update(extra)
    if not _runtime_logged:
        payload["runtime"] = _runtime_metadata()
        _runtime_logged = True
    event("engine_init", payload)


def log_llm_init(
    *,
    model: str,
    dtype: str,
    device: str,
    extra: dict[str, Any] | None = None,
) -> None:
    payload: dict[str, Any] = {"model": model, "dtype": dtype, "device": device}
    if extra:
        payload.update(extra)
    event("llm_init", payload)


_SAMPLING_KEYS = (
    "temperature",
    "top_p",
    "top_k",
    "max_new_tokens",
    "repetition_penalty",
    "json_schema",
    "regex",
)


def _sampling_params_dict(params: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in _SAMPLING_KEYS:
        if hasattr(params, k):
            out[k] = getattr(params, k)
    if hasattr(params, "stop_token_ids"):
        stop = getattr(params, "stop_token_ids")
        out["stop_token_ids"] = sorted(stop) if stop else []
    return out


def log_request(
    *,
    request_id: int,
    num_prompt_tokens: int,
    max_new_tokens: int,
    task: str | None = None,
    sampling_params: Any = None,
    grammar: bool = False,
) -> None:
    payload: dict[str, Any] = {
        "request_id": int(request_id),
        "num_prompt_tokens": int(num_prompt_tokens),
        "max_new_tokens": int(max_new_tokens),
        "task": task,
        "grammar": bool(grammar),
    }
    if sampling_params is not None:
        payload["sampling_params"] = _sampling_params_dict(sampling_params)
    event("request", payload)


def log_generate_summary(
    *,
    num_prompts: int,
    duration_s: float,
    prompt_tokens: int,
    output_tokens: int,
    sampling_params: Any = None,
) -> None:
    total = prompt_tokens + output_tokens
    payload: dict[str, Any] = {
        "num_prompts": int(num_prompts),
        "duration_s": round(float(duration_s), 4),
        "prompt_tokens": int(prompt_tokens),
        "output_tokens": int(output_tokens),
        "throughput_tok_per_s": (
            round(total / duration_s, 2) if duration_s > 0 else None
        ),
        "gen_tok_per_s": (
            round(output_tokens / duration_s, 2) if duration_s > 0 else None
        ),
    }
    if sampling_params is not None:
        payload["sampling_params"] = _sampling_params_dict(sampling_params)
    event("generate_summary", payload)
