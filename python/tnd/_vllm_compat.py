"""vLLM version-compatibility shim for :class:`tnd.vllm_adapter.TndScheduler`.

vLLM's v1 ``SchedulerInterface`` is *explicitly non-public and unversioned*
(``integrations/vllm-tnd-scheduler/pyproject.toml`` records this), so its shape
can shift between releases with no deprecation path. This module is the single
place that:

1. imports every vLLM symbol the adapter needs (so a moved module is fixed here,
   not scattered across the adapter),
2. detects the installed vLLM version, and
3. derives capability flags by **inspecting the installed interface** — not by
   trusting the version string. Forks, nightlies and backports move independently
   of the number, so ``inspect.signature`` is a more honest signal than a version
   allow-list.

Validated vLLM range: **0.23.x – 0.24.x**.

Delta 0.23.0 → 0.24.0 (the only differences that touch the adapter):
  * ``SchedulerInterface.schedule(self)`` → ``schedule(self, throttle_prefills: bool = False)``
    — one added *optional* parameter. A single widened signature satisfies both
    (0.23 calls it with no args; 0.24 passes the kwarg), so no per-version method
    split is needed today. ``SCHEDULE_TAKES_THROTTLE_PREFILLS`` records which
    contract is live for callers that want to honor the hint.
  * ``SchedulerOutput`` gained ``num_spec_tokens_to_schedule: int = 0`` — a field
    *with a default*. The adapter never sets it, so hand-construction stays
    forward-compatible; no code change required.

Everything else (import paths, ``NewRequestData``/``CachedRequestData``, the other
15 abstract methods, ``__init__``) is byte-identical across 0.23.0 and 0.24.0.
"""
from __future__ import annotations

import importlib.metadata as _md
import inspect
from typing import Optional


def _detect_version() -> str:
    """Installed vLLM version string, or ``"0"`` if it cannot be determined."""
    try:
        return _md.version("vllm")
    except Exception:
        try:
            import vllm  # noqa: F401

            return getattr(vllm, "__version__", "0")
        except Exception:
            return "0"


VLLM_VERSION_STR: str = _detect_version()

try:  # packaging is a vLLM dependency; degrade gracefully if absent.
    from packaging.version import Version as _Version

    VLLM_VERSION: Optional[object] = _Version(VLLM_VERSION_STR)
except Exception:  # pragma: no cover - packaging virtually always present
    VLLM_VERSION = None

# --- centralized vLLM imports -------------------------------------------------
# Wrapped so THIS module stays importable without vLLM (keeps the pure helpers
# below unit-testable off-GPU). The adapter, which subclasses SchedulerInterface,
# naturally fails at class-definition time if vLLM is genuinely absent — which is
# correct, since the adapter is only ever used when vLLM is the serving engine.
try:
    from vllm.v1.core.sched.interface import PauseState, SchedulerInterface
    from vllm.v1.core.sched.output import (
        CachedRequestData,
        NewRequestData,
        SchedulerOutput,
    )
    from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs
    from vllm.v1.request import FinishReason

    VLLM_AVAILABLE = True
except Exception:  # pragma: no cover - exercised only where vLLM is missing
    PauseState = SchedulerInterface = None  # type: ignore[assignment]
    CachedRequestData = NewRequestData = SchedulerOutput = None  # type: ignore[assignment]
    EngineCoreOutput = EngineCoreOutputs = FinishReason = None  # type: ignore[assignment]
    VLLM_AVAILABLE = False


# --- capability detection (pure; pass a stub `iface` to test without vLLM) -----
def schedule_takes_throttle_prefills(iface=SchedulerInterface) -> bool:
    """True when ``iface.schedule`` accepts ``throttle_prefills`` (vLLM ≥ 0.24)."""
    if iface is None:
        return False
    try:
        return "throttle_prefills" in inspect.signature(iface.schedule).parameters
    except (ValueError, TypeError):
        return False


SCHEDULE_TAKES_THROTTLE_PREFILLS: bool = schedule_takes_throttle_prefills()

# Members the adapter relies on. Presence-checked so a FUTURE vLLM that renames or
# drops one fails loudly at construction instead of producing wrong output.
_REQUIRED_MEMBERS = (
    "schedule",
    "update_from_output",
    "add_request",
    "finish_requests",
    "get_num_unfinished_requests",
    "has_finished_requests",
    "get_request_counts",
    "make_stats",
    "shutdown",
    "reset_prefix_cache",
    "pause_state",
    "set_pause_state",
    "get_grammar_bitmask",
    "reset_encoder_cache",
)


def check_supported(iface=SchedulerInterface):
    """Return ``(ok: bool, missing: list[str])`` for ``iface``.

    Pure — the test suite passes a stub class so this runs without vLLM. When
    ``iface`` is ``None`` (vLLM not importable) it reports every member missing.
    """
    if iface is None:
        return False, list(_REQUIRED_MEMBERS)
    missing = [m for m in _REQUIRED_MEMBERS if not hasattr(iface, m)]
    return (not missing), missing


def assert_supported() -> None:
    """Raise a clear error if the installed vLLM interface is one we haven't
    validated, instead of failing obscurely deep in a scheduling step."""
    ok, missing = check_supported()
    if not ok:
        raise RuntimeError(
            f"TndScheduler: installed vLLM {VLLM_VERSION_STR} exposes a "
            f"SchedulerInterface missing expected members {missing}. vLLM's v1 "
            f"scheduler interface is non-public and unversioned; the validated "
            f"range is 0.23.x–0.24.x. Pin a supported vLLM, or extend "
            f"tnd/_vllm_compat.py (+ tnd/vllm_adapter.py) for this release."
        )
