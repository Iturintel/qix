"""Load-time analytical selector for KV cache lane storage formats.

Evaluates whether a KV lane's declared compact format should be enabled under
``TND_KV_STORAGE=auto`` without requiring a manual entry in
``tnd.kv_spec.MEASURED_SAFE``. The selector enforces four ordered gates:

1. **Exactness gate**: the lane's values lie on the compact format's grid
   (from ``tnd.kv_storage.detect_format``), unless lossy storage is opted in,
   and compact storage strictly reduces bytes per entry.
2. **Per-phase micro-timing + fallback cliff detector**: runs lightweight
   micro-timing probes (or reads a verdict cached by ``(gpu_arch, lane_geom,
   format, kernel_ids)``) across phases ``write``, ``prefill``, ``ragged``, and
   ``decode``. Rejects immediately if any phase crosses both ``cliff_ratio``
   (default ``1.25``) and ``min_cliff_ms`` (default ``0.05`` ms), naming the
   offending phase, kernel pair, and latency delta.
3. **Pareto gate**: auto-accepts when compact storage reduces bytes per entry
   and weighted step latency increases by at most ``pareto_eps`` (default
   ``1%``).
4. **Roofline breakeven gate**: when step latency exceeds ``pareto_eps`` with
   no cliff, accepts if expected eviction avoidance
   ``p_evict * min(restore_ms, recompute_ms)`` exceeds ``step_delta_ms``;
   otherwise rejects and reports the exact phase speedup needed to enter the
   Pareto region.

Also provides ``worth_rule_safe``: an analytical reserve check
(``prompt_reserve_bytes >= ceil(eager_peak_bytes * safety_margin)``) for
deferring chunk CUDA graphs under ``TND_GRAPH_RECORD_ALL=0``.

Set ``TND_KV_ANALYTICAL_SELECT=0`` to disable the analytical selector and fall
back strictly to ``tnd.kv_spec.MEASURED_SAFE``.
"""
from __future__ import annotations

import dataclasses
import functools
import hashlib
import inspect
import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch

from tnd.kv_spec import (
    FORMATS,
    FP8_PAGE,
    MXFP4,
    NATIVE,
    LaneSpec,
    format_entry_bytes,
)

__all__ = [
    "PHASES",
    "ANALYTICAL_SELECT_ENV",
    "CACHE_DIR_ENV",
    "DEFAULT_CLIFF_RATIO",
    "DEFAULT_MIN_CLIFF_MS",
    "DEFAULT_PARETO_EPS",
    "DEFAULT_WORTH_SAFETY_MARGIN",
    "DEFAULT_READER_RTOL",
    "DEFAULT_READER_ATOL",
    "REDUCTION_READER_RTOL",
    "REDUCTION_READER_ATOL",
    "ReaderAccuracyError",
    "check_reader_accuracy",
    "analytical_select_enabled",
    "PhaseTiming",
    "RooflineResult",
    "AnalyticalVerdict",
    "WorthRuleVerdict",
    "register_phase_probe",
    "registered_phase_probe",
    "registered_phase_probes",
    "clear_selector_cache",
    "roofline_breakeven",
    "evaluate_lane_format",
    "select_lane_format",
    "worth_rule_safe",
]

#: Execution phases measured by per-phase micro-timing probes.
PHASES: tuple[str, ...] = ("write", "prefill", "ragged", "decode")

#: Environment switch: "0" disables the analytical selector for A/B against MEASURED_SAFE.
ANALYTICAL_SELECT_ENV = "TND_KV_ANALYTICAL_SELECT"

#: Optional override directory for disk-cached selector verdicts ("0" disables disk cache).
CACHE_DIR_ENV = "TND_KV_SELECTOR_CACHE_DIR"

#: Relative slowdown above which a phase counts as a fallback cliff.
DEFAULT_CLIFF_RATIO: float = 1.25

#: Minimum absolute phase slowdown (ms) required to trigger a fallback cliff.
DEFAULT_MIN_CLIFF_MS: float = 0.05

#: Maximum aggregate step-time overhead fraction for Pareto auto-acceptance (1%).
DEFAULT_PARETO_EPS: float = 0.01

#: Safety multiplier on eager peak transient bytes for chunk-graph deferral.
DEFAULT_WORTH_SAFETY_MARGIN: float = 1.15

#: Default relative and absolute tolerances for exact-unpack/gather reader probes
#: (UNMEASURED on GPU; provisional elementwise parity bound pending hardware measurement).
DEFAULT_READER_RTOL: float = 1e-2
DEFAULT_READER_ATOL: float = 1e-2

#: Relative and absolute tolerances for reduction/attention/scoring reader probes
#: (``index_score_gathered``, ``sparse_attn_2src``, ``decode_fp8_page``), where bf16
#: tensor-core accumulation order and FP8/MXFP4 dequantization rounding accumulate
#: across the head dimension (UNMEASURED on GPU; provisional bound pending hardware
#: measurement).
REDUCTION_READER_RTOL: float = 2e-2
REDUCTION_READER_ATOL: float = 2e-2

#: Disk cache schema version; bumped to 2 when reader accuracy verification was added.
_CACHE_SCHEMA_VERSION = 2

#: ``(read path, format) -> probe_fn(lane, device, *, block_size=128) -> Sequence[PhaseTiming]``.
_PHASE_PROBES: dict[tuple[str, str], Callable] = {}

#: In-memory verdict cache keyed by canonical probe key tuple.
_VERDICT_CACHE: dict[tuple, "AnalyticalVerdict"] = {}


def analytical_select_enabled(env: Mapping[str, str] | None = None) -> bool:
    """True unless ``TND_KV_ANALYTICAL_SELECT`` is set to ``0`` / ``off`` / ``false`` / ``no``."""
    src = os.environ if env is None else env
    raw = (src.get(ANALYTICAL_SELECT_ENV) or "1").strip().lower()
    return raw not in ("0", "off", "false", "no")


class ReaderAccuracyError(RuntimeError):
    """Raised when a compact KV reader output diverges from the native reader."""


def check_reader_accuracy(
    compact_out: torch.Tensor,
    native_out: torch.Tensor,
    *,
    phase: str,
    kernel_name: str,
    rtol: float = DEFAULT_READER_RTOL,
    atol: float = DEFAULT_READER_ATOL,
) -> float:
    """Verify compact-vs-native reader outputs agree on identical grid-aligned inputs.

    Returns the maximum absolute difference as a finite float. Raises
    ``ReaderAccuracyError`` (converted by ``evaluate_lane_format`` into a
    fail-closed ``mode="accuracy"`` rejection) on shape mismatch, non-finite
    values, or elementwise error exceeding ``atol + rtol * |native_out|``.
    """
    if compact_out.shape != native_out.shape:
        raise ReaderAccuracyError(
            f"phase {phase} ({kernel_name}): output shape {tuple(compact_out.shape)} "
            f"does not match native {tuple(native_out.shape)}"
        )
    c = compact_out.float()
    n = native_out.float()
    if not bool(torch.isfinite(n).all()):
        raise ReaderAccuracyError(
            f"phase {phase} ({kernel_name}): native reference output contains non-finite values"
        )
    if not bool(torch.isfinite(c).all()):
        raise ReaderAccuracyError(
            f"phase {phase} ({kernel_name}): compact reader output contains non-finite values"
        )
    diff = (c - n).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    limit = float(atol) + float(rtol) * n.abs()
    bad = diff > limit
    if bool(bad.any()):
        n_bad = int(bad.sum().item())
        worst_rel = float((diff / n.abs().clamp(min=1e-6)).max().item())
        raise ReaderAccuracyError(
            f"phase {phase} ({kernel_name}): compact reader diverges from native "
            f"(max_abs={max_abs:.4g}, max_rel={worst_rel:.4g}, "
            f"{n_bad}/{diff.numel()} elements exceed atol={atol:g}, rtol={rtol:g})"
        )
    return max_abs


@dataclass(frozen=True)
class PhaseTiming:
    """Measured latency and numerical check of one execution phase for compact vs native storage."""
    phase: str
    format: str
    kernel_name: str
    native_ms: float
    compact_ms: float
    native_kernel: str = "native"
    weight: float = 1.0
    max_abs_err: float | None = None
    accuracy_ok: bool = True

    def __post_init__(self):
        if self.phase not in PHASES:
            raise ValueError(f"unknown phase {self.phase!r}; expected one of {PHASES}")
        if self.format not in FORMATS:
            raise ValueError(f"unknown format {self.format!r}; expected one of {FORMATS}")
        if (not math.isfinite(self.native_ms) or not math.isfinite(self.compact_ms)
                or self.native_ms < 0.0 or self.compact_ms < 0.0):
            raise ValueError(
                f"phase timings must be finite and non-negative, got native_ms={self.native_ms}, "
                f"compact_ms={self.compact_ms}"
            )
        if not math.isfinite(self.weight) or self.weight < 0.0:
            raise ValueError(f"phase weight must be finite and non-negative, got {self.weight}")
        if self.max_abs_err is not None:
            if not math.isfinite(self.max_abs_err) or self.max_abs_err < 0.0:
                raise ValueError(
                    f"max_abs_err must be finite and non-negative, got {self.max_abs_err}"
                )

    @property
    def delta_ms(self) -> float:
        return float(self.compact_ms) - float(self.native_ms)

    @property
    def ratio(self) -> float:
        if self.native_ms <= 0.0:
            return 1.0 if self.compact_ms <= 0.0 else float("inf")
        return float(self.compact_ms) / float(self.native_ms)

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "format": self.format,
            "kernel_name": self.kernel_name,
            "native_ms": float(self.native_ms),
            "compact_ms": float(self.compact_ms),
            "native_kernel": self.native_kernel,
            "weight": float(self.weight),
            "max_abs_err": None if self.max_abs_err is None else float(self.max_abs_err),
            "accuracy_ok": bool(self.accuracy_ok),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PhaseTiming":
        raw_err = data.get("max_abs_err")
        return cls(
            phase=str(data["phase"]),
            format=str(data["format"]),
            kernel_name=str(data["kernel_name"]),
            native_ms=float(data["native_ms"]),
            compact_ms=float(data["compact_ms"]),
            native_kernel=str(data.get("native_kernel", "native")),
            weight=float(data.get("weight", 1.0)),
            max_abs_err=None if raw_err is None else float(raw_err),
            accuracy_ok=bool(data.get("accuracy_ok", True)),
        )


@dataclass(frozen=True)
class RooflineResult:
    """Capacity-vs-latency breakeven verdict when step delta exceeds Pareto tolerance."""
    worthy: bool
    step_delta_ms: float
    eviction_benefit_ms: float
    eviction_prob: float
    eviction_cost_ms: float
    needed_speedup_ms: float
    needed_speedup_pct: float
    reason: str


@dataclass(frozen=True)
class AnalyticalVerdict:
    """Outcome of the load-time analytical selector for one KV lane and format."""
    lane: str
    format: str
    accept: bool
    mode: str
    bytes_before: int
    bytes_after: int
    step_delta_ms: float
    step_delta_pct: float
    cliff_phase: str | None = None
    culprit: str = ""
    reason: str = ""
    timings: tuple[PhaseTiming, ...] = ()
    needed_speedup_ms: float = 0.0
    cached: bool = False

    def line(self) -> str:
        """One-line public startup summary for logging."""
        saved_pct = (
            (1.0 - self.bytes_after / self.bytes_before) * 100.0
            if self.bytes_before > 0 else 0.0
        )
        action = "accept" if self.accept else "reject"
        cache_tag = " [cached]" if self.cached else ""
        msg = (
            f"KV selector {self.lane} ({self.format}): {action} [{self.mode}]{cache_tag} "
            f"{self.bytes_before} -> {self.bytes_after} B/entry ({saved_pct:.1f}% saved), "
            f"step delta {self.step_delta_ms:+.3f} ms ({self.step_delta_pct * 100.0:+.2f}%)"
        )
        if self.cliff_phase:
            if self.mode == "accuracy":
                msg += f", accuracy mismatch in {self.cliff_phase} ({self.culprit})"
            else:
                msg += f", cliff in {self.cliff_phase} ({self.culprit})"
        elif self.culprit:
            msg += f", culprit {self.culprit}"
        if self.reason:
            msg += f": {self.reason}"
        return msg

    def to_dict(self) -> dict[str, Any]:
        return {
            "lane": self.lane,
            "format": self.format,
            "accept": bool(self.accept),
            "mode": self.mode,
            "bytes_before": int(self.bytes_before),
            "bytes_after": int(self.bytes_after),
            "step_delta_ms": float(self.step_delta_ms),
            "step_delta_pct": float(self.step_delta_pct),
            "cliff_phase": self.cliff_phase,
            "culprit": self.culprit,
            "reason": self.reason,
            "timings": [t.to_dict() for t in self.timings],
            "needed_speedup_ms": float(self.needed_speedup_ms),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, cached: bool = True) -> "AnalyticalVerdict":
        return cls(
            lane=str(data["lane"]),
            format=str(data["format"]),
            accept=bool(data["accept"]),
            mode=str(data["mode"]),
            bytes_before=int(data["bytes_before"]),
            bytes_after=int(data["bytes_after"]),
            step_delta_ms=float(data["step_delta_ms"]),
            step_delta_pct=float(data["step_delta_pct"]),
            cliff_phase=data.get("cliff_phase"),
            culprit=str(data.get("culprit", "")),
            reason=str(data.get("reason", "")),
            timings=tuple(PhaseTiming.from_dict(t) for t in data.get("timings", ())),
            needed_speedup_ms=float(data.get("needed_speedup_ms", 0.0)),
            cached=cached,
        )


@dataclass(frozen=True)
class WorthRuleVerdict:
    """Analytical safety and capacity verdict for deferring a chunk CUDA graph to eager."""
    safe: bool
    oom_safe: bool
    worth_kv_gain: bool
    prompt_reserve_bytes: int
    required_reserve_bytes: int
    reserve_headroom_bytes: int
    saved_tokens: int
    eager_delta_ms: float
    reason: str

    def __bool__(self) -> bool:
        return self.safe

    def line(self) -> str:
        gib = float(1024 ** 3)
        state = "safe" if self.safe else "unsafe"
        return (
            f"graph worth rule: {state} "
            f"(prompt reserve {self.prompt_reserve_bytes / gib:.2f} GiB vs "
            f"required {self.required_reserve_bytes / gib:.2f} GiB, "
            f"saved {self.saved_tokens} KV tokens, eager delta {self.eager_delta_ms:+.3f} ms): "
            f"{self.reason}"
        )


# ---- probe registry -----------------------------------------------------------

def register_phase_probe(path: str, fmt: str, probe_fn: Callable) -> None:
    """Register a per-phase micro-timing probe for ``(path, fmt)``.

    ``probe_fn(lane, device, *, block_size=128)`` returns a sequence of
    `PhaseTiming` records (or an empty sequence when the probe cannot execute on
    ``device``).
    """
    if fmt not in FORMATS:
        raise ValueError(f"phase probe {path}: unknown format {fmt!r}")
    if not callable(probe_fn):
        raise TypeError(f"phase probe {path}/{fmt}: probe_fn must be callable")
    _PHASE_PROBES[(str(path), str(fmt))] = probe_fn


def registered_phase_probe(path: str, fmt: str) -> Callable | None:
    return _PHASE_PROBES.get((str(path), str(fmt)))


def registered_phase_probes() -> dict[tuple[str, str], Callable]:
    return dict(_PHASE_PROBES)


def clear_selector_cache() -> None:
    """Clear the in-memory analytical verdict cache."""
    _VERDICT_CACHE.clear()


# ---- cache helpers ------------------------------------------------------------

def _gpu_arch(device) -> str:
    dev = torch.device(device) if device is not None else torch.device("cpu")
    if dev.type == "cuda" and torch.cuda.is_available():
        try:
            major, minor = torch.cuda.get_device_capability(dev)
            return f"sm_{major}{minor}"
        except Exception:  # noqa: BLE001
            return "cuda_unknown"
    return dev.type


def _lane_geom(lane: LaneSpec, block_size: int) -> tuple:
    return (
        lane.name,
        int(lane.layers),
        int(lane.width),
        int(lane.ratio),
        int(lane.overlap_tokens),
        lane.retention,
        int(lane.rope),
        str(lane.dtype),
        int(block_size),
    )


def _probe_id(fn: Callable | None, env: Mapping[str, str] | None = None) -> str:
    if fn is None:
        return "none"
    tag = getattr(fn, "__selector_kernel_id__", None)
    if callable(tag):
        return str(tag(env))
    if tag:
        return str(tag)
    if isinstance(fn, functools.partial):
        kw = tuple(sorted((k, repr(v)) for k, v in (fn.keywords or {}).items()))
        return f"partial({_probe_id(fn.func, env)}, {fn.args!r}, {kw!r})"
    mod = getattr(fn, "__module__", "")
    qual = getattr(fn, "__qualname__", getattr(fn, "__name__", type(fn).__name__))
    base = f"{mod}.{qual}" if mod else str(qual)
    if getattr(fn, "__name__", "") == "<lambda>":
        code = getattr(fn, "__code__", None)
        if code is not None:
            return f"{base}:L{code.co_firstlineno}"
    return base


def _resolve_cache_dir(
    cache_dir: str | os.PathLike | None,
    device,
    env: Mapping[str, str] | None,
) -> Path | None:
    if cache_dir is not None:
        return Path(cache_dir)
    src = os.environ if env is None else env
    raw = (src.get(CACHE_DIR_ENV) or "").strip()
    if raw:
        if raw.lower() in ("0", "off", "false", "no"):
            return None
        return Path(raw)
    dev = torch.device(device) if device is not None else torch.device("cpu")
    if dev.type != "cuda":
        return None
    try:
        from tnd import startup_cache
        if startup_cache.mode(src) == "off":
            return None
        return Path(startup_cache.cache_dir(src)) / "kv_selector"
    except Exception:  # noqa: BLE001
        return None


def _disk_cache_path(root: Path, key_payload: dict[str, Any]) -> Path:
    blob = json.dumps(key_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(blob).hexdigest()[:24]
    return root / f"{digest}.json"


def _load_disk_verdict(root: Path | None, key_payload: dict[str, Any]) -> AnalyticalVerdict | None:
    if root is None:
        return None
    path = _disk_cache_path(root, key_payload)
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if raw.get("schema") != _CACHE_SCHEMA_VERSION:
            return None
        if raw.get("key") != key_payload:
            return None
        return AnalyticalVerdict.from_dict(raw["verdict"], cached=True)
    except Exception:  # noqa: BLE001
        return None


def _store_disk_verdict(
    root: Path | None,
    key_payload: dict[str, Any],
    verdict: AnalyticalVerdict,
) -> None:
    if root is None:
        return
    try:
        root.mkdir(parents=True, exist_ok=True)
        path = _disk_cache_path(root, key_payload)
        payload = {
            "schema": _CACHE_SCHEMA_VERSION,
            "key": key_payload,
            "verdict": verdict.to_dict(),
        }
        fd, tmp_name = tempfile.mkstemp(prefix=".kv_sel_", suffix=".tmp", dir=str(root))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, sort_keys=True, indent=2)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
    except OSError:
        # A read-only or unavailable cache directory must never block startup.
        pass


# ---- roofline breakeven & worth rule ------------------------------------------

def roofline_breakeven(
    *,
    step_delta_ms: float,
    native_step_ms: float,
    bytes_before: int,
    bytes_after: int,
    working_set_bytes: int = 0,
    native_capacity_bytes: int = 0,
    eviction_prob: float | None = None,
    restore_ms: float = 0.0,
    recompute_ms: float = 0.0,
    pareto_eps: float = DEFAULT_PARETO_EPS,
) -> RooflineResult:
    """Compare compact-format step overhead against eviction avoidance.

    Accepts when ``bytes_after < bytes_before`` and either:
    - ``step_delta_ms <= native_step_ms * pareto_eps`` (already Pareto-dominant), or
    - ``step_delta_ms < p_evict * min(restore_ms, recompute_ms)`` where
      ``p_evict`` is the eviction probability eliminated by the larger KV pool.

    When rejected, reports the exact step speedup ``needed_speedup_ms`` required
    to enter the Pareto region.
    """
    delta = float(step_delta_ms)
    base_ms = float(native_step_ms)
    pareto_budget = max(0.0, base_ms * float(pareto_eps))
    needed_ms = max(0.0, delta - pareto_budget)
    needed_pct = (needed_ms / base_ms) if base_ms > 0.0 else 0.0

    pos_costs = [float(c) for c in (restore_ms, recompute_ms) if c and float(c) > 0.0]
    eviction_cost = min(pos_costs) if pos_costs else 0.0

    if bytes_after >= bytes_before or bytes_after <= 0 or bytes_before <= 0:
        return RooflineResult(
            worthy=False,
            step_delta_ms=delta,
            eviction_benefit_ms=0.0,
            eviction_prob=0.0,
            eviction_cost_ms=eviction_cost,
            needed_speedup_ms=needed_ms,
            needed_speedup_pct=needed_pct,
            reason=f"compact format saves no KV bytes ({bytes_after} >= {bytes_before} B/entry)",
        )

    if eviction_prob is not None:
        p_evict = min(1.0, max(0.0, float(eviction_prob)))
    elif working_set_bytes > native_capacity_bytes > 0:
        compact_capacity = float(native_capacity_bytes) * (float(bytes_before) / float(bytes_after))
        excess = float(working_set_bytes - native_capacity_bytes)
        unlocked = max(0.0, compact_capacity - float(native_capacity_bytes))
        p_evict = min(1.0, min(excess, unlocked) / float(working_set_bytes))
    else:
        p_evict = 0.0

    benefit_ms = p_evict * eviction_cost

    if delta <= pareto_budget:
        return RooflineResult(
            worthy=True,
            step_delta_ms=delta,
            eviction_benefit_ms=benefit_ms,
            eviction_prob=p_evict,
            eviction_cost_ms=eviction_cost,
            needed_speedup_ms=0.0,
            needed_speedup_pct=0.0,
            reason="within Pareto step-time tolerance",
        )

    if delta < benefit_ms:
        return RooflineResult(
            worthy=True,
            step_delta_ms=delta,
            eviction_benefit_ms=benefit_ms,
            eviction_prob=p_evict,
            eviction_cost_ms=eviction_cost,
            needed_speedup_ms=needed_ms,
            needed_speedup_pct=needed_pct,
            reason=(
                f"capacity gain outweighs step cost "
                f"(delta {delta:+.3f} ms < eviction savings {benefit_ms:.3f} ms "
                f"at p_evict={p_evict:.3f}, eviction cost {eviction_cost:.3f} ms)"
            ),
        )

    return RooflineResult(
        worthy=False,
        step_delta_ms=delta,
        eviction_benefit_ms=benefit_ms,
        eviction_prob=p_evict,
        eviction_cost_ms=eviction_cost,
        needed_speedup_ms=needed_ms,
        needed_speedup_pct=needed_pct,
        reason=(
            f"step cost {delta:+.3f} ms exceeds eviction savings {benefit_ms:.3f} ms; "
            f"needs {needed_ms:.3f} ms ({needed_pct * 100.0:.2f}%) faster phase execution "
            f"to reach Pareto parity"
        ),
    )


def worth_rule_safe(
    prompt_reserve_bytes: int,
    eager_peak_bytes: int,
    eager_delta_ms: float,
    saved_kv_bytes: int,
    bytes_per_token: float,
    *,
    safety_margin: float = DEFAULT_WORTH_SAFETY_MARGIN,
    kv_pool_bytes: int = 0,
    step_ms: float = 0.0,
) -> WorthRuleVerdict:
    """Analytical OOM safety and value check for deferring a chunk CUDA graph.

    Enforces the reserve invariant::

        prompt_reserve_bytes >= ceil(eager_peak_bytes * safety_margin)

    so that running a deferred chunk size eagerly cannot exhaust the general
    allocator's prompt reserve. Also requires positive KV token savings, and
    when ``kv_pool_bytes > 0`` and ``step_ms > 0`` checks that the KV pool
    fraction gained exceeds the step-time fraction lost.
    """
    if prompt_reserve_bytes < 0 or eager_peak_bytes < 0 or saved_kv_bytes < 0 or kv_pool_bytes < 0:
        raise ValueError("byte quantities for worth_rule_safe must be non-negative")
    if not math.isfinite(safety_margin) or safety_margin < 1.0:
        raise ValueError(f"safety_margin must be finite and >= 1.0, got {safety_margin}")
    if not math.isfinite(bytes_per_token) or bytes_per_token <= 0:
        raise ValueError(f"bytes_per_token must be finite and positive, got {bytes_per_token}")
    if not math.isfinite(eager_delta_ms):
        raise ValueError(f"eager_delta_ms must be finite, got {eager_delta_ms}")
    if not math.isfinite(step_ms) or step_ms < 0.0:
        raise ValueError(f"step_ms must be finite and non-negative, got {step_ms}")

    reserve = int(prompt_reserve_bytes)
    required = int(math.ceil(float(eager_peak_bytes) * float(safety_margin)))
    headroom = reserve - required
    oom_safe = reserve >= required
    saved_tokens = int(int(saved_kv_bytes) // float(bytes_per_token))

    if saved_kv_bytes <= 0:
        worth_kv = False
    elif kv_pool_bytes > 0 and step_ms > 0.0:
        kv_share = float(saved_kv_bytes) / float(kv_pool_bytes)
        time_share = max(0.0, float(eager_delta_ms)) / float(step_ms)
        worth_kv = kv_share > time_share
    else:
        worth_kv = True

    safe = oom_safe and worth_kv
    gib = float(1024 ** 3)
    if not oom_safe:
        reason = (
            f"prompt reserve {reserve / gib:.2f} GiB is below required "
            f"{required / gib:.2f} GiB ({eager_peak_bytes / gib:.2f} GiB peak x "
            f"{safety_margin:.2f} margin; deficit {-headroom / gib:.2f} GiB)"
        )
    elif not worth_kv:
        if saved_kv_bytes <= 0:
            reason = "deferring the graph frees no KV bytes"
        else:
            kv_pct = 100.0 * float(saved_kv_bytes) / float(kv_pool_bytes)
            time_pct = 100.0 * max(0.0, float(eager_delta_ms)) / float(step_ms)
            reason = (
                f"KV pool share gained ({kv_pct:.2f}%) does not beat "
                f"eager latency share ({time_pct:.2f}%)"
            )
    else:
        reason = (
            f"prompt reserve covers eager peak with {headroom / gib:.2f} GiB headroom "
            f"and frees {saved_tokens} KV tokens"
        )

    return WorthRuleVerdict(
        safe=safe,
        oom_safe=oom_safe,
        worth_kv_gain=worth_kv,
        prompt_reserve_bytes=reserve,
        required_reserve_bytes=required,
        reserve_headroom_bytes=headroom,
        saved_tokens=saved_tokens,
        eager_delta_ms=float(eager_delta_ms),
        reason=reason,
    )


# ---- core evaluation ----------------------------------------------------------

def _invoke_probe(
    probe_fn: Callable,
    lane: LaneSpec,
    device,
    block_size: int,
    env: Mapping[str, str] | None = None,
) -> tuple[PhaseTiming, ...]:
    """Call a probe function supporting ``(lane, device)``, ``block_size=``, and ``env=``."""
    try:
        sig = inspect.signature(probe_fn)
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        has_bs = "block_size" in params or has_var_kw
        has_env = "env" in params or has_var_kw
    except (TypeError, ValueError):
        has_bs = False
        has_env = False

    kw: dict[str, Any] = {}
    if has_bs:
        kw["block_size"] = block_size
    if has_env:
        kw["env"] = env
    res = probe_fn(lane, device, **kw) if kw else probe_fn(lane, device)
    if res is None:
        return ()
    if isinstance(res, PhaseTiming):
        return (res,)
    return tuple(res)


def _resolve_lane_probes(
    lane: LaneSpec,
    fmt: str,
    probes: Mapping | Callable | None,
) -> tuple[list[tuple[str, Callable | None]], str | None]:
    """Resolve one probe callable per read path of ``lane``."""
    if callable(probes):
        return [("injected", probes)], None
    resolved: list[tuple[str, Callable | None]] = []
    paths = lane.readers if lane.readers else (lane.name,)
    for p in paths:
        fn = None
        if isinstance(probes, Mapping):
            fn = probes.get((p, fmt))
            if fn is None:
                fn = probes.get(p)
        if fn is None:
            fn = _PHASE_PROBES.get((p, fmt))
        resolved.append((p, fn))
    missing = next((p for p, fn in resolved if fn is None), None)
    return resolved, missing


def evaluate_lane_format(
    lane: LaneSpec,
    fmt: str,
    device,
    *,
    exact: bool = True,
    allow_lossy: bool = False,
    timings: Sequence[PhaseTiming] | None = None,
    probes: Mapping | Callable | None = None,
    block_size: int = 128,
    cliff_ratio: float = DEFAULT_CLIFF_RATIO,
    min_cliff_ms: float = DEFAULT_MIN_CLIFF_MS,
    pareto_eps: float = DEFAULT_PARETO_EPS,
    working_set_bytes: int = 0,
    native_capacity_bytes: int = 0,
    eviction_prob: float | None = None,
    restore_ms: float = 0.0,
    recompute_ms: float = 0.0,
    use_cache: bool = True,
    cache_dir: str | os.PathLike | None = None,
    env: Mapping[str, str] | None = None,
    cache_only: bool = False,
) -> AnalyticalVerdict:
    """Evaluate compact storage format ``fmt`` for ``lane`` on ``device``."""
    if fmt not in FORMATS:
        raise ValueError(f"lane {lane.name}: unknown format {fmt!r}")

    dtype = lane.dtype or torch.bfloat16
    bytes_before = int(format_entry_bytes(NATIVE, lane.width, dtype=dtype, rope=lane.rope))
    bytes_after = int(format_entry_bytes(fmt, lane.width, dtype=dtype, rope=lane.rope))

    # Gate 1: exactness and strict byte savings
    if not exact and not allow_lossy:
        return AnalyticalVerdict(
            lane=lane.name,
            format=fmt,
            accept=False,
            mode="exactness",
            bytes_before=bytes_before,
            bytes_after=bytes_after,
            step_delta_ms=0.0,
            step_delta_pct=0.0,
            cliff_phase=None,
            culprit="exactness_probe",
            reason=f"values are not bit-exact on the {fmt} grid and lossy storage is disabled",
        )

    if bytes_after >= bytes_before:
        return AnalyticalVerdict(
            lane=lane.name,
            format=fmt,
            accept=False,
            mode="no_savings",
            bytes_before=bytes_before,
            bytes_after=bytes_after,
            step_delta_ms=0.0,
            step_delta_pct=0.0,
            cliff_phase=None,
            culprit=fmt,
            reason=f"{fmt} saves no memory ({bytes_after} B/entry >= native {bytes_before} B/entry)",
        )

    arch = _gpu_arch(device)
    geom = _lane_geom(lane, block_size)

    resolved_probes: list[tuple[str, Callable | None]] = []
    missing_probe: str | None = None
    kernel_ids: tuple[tuple[str, str], ...] = ()
    if timings is None:
        resolved_probes, missing_probe = _resolve_lane_probes(lane, fmt, probes)
        kernel_ids = tuple((p, _probe_id(fn, env)) for p, fn in resolved_probes)
    else:
        kernel_ids = tuple((t.phase, f"{t.kernel_name}/{t.native_kernel}") for t in timings)

    roofline_key = (
        int(working_set_bytes),
        int(native_capacity_bytes),
        None if eviction_prob is None else round(float(eviction_prob), 6),
        round(float(restore_ms), 6),
        round(float(recompute_ms), 6),
    )
    mem_key = (
        arch,
        geom,
        fmt,
        kernel_ids,
        bool(exact),
        bool(allow_lossy),
        round(float(cliff_ratio), 6),
        round(float(min_cliff_ms), 6),
        round(float(pareto_eps), 6),
        roofline_key,
    )
    disk_key = {
        "gpu_arch": arch,
        "lane_geom": list(geom),
        "format": fmt,
        "kernel_ids": [list(pair) for pair in kernel_ids],
        "exact": bool(exact),
        "allow_lossy": bool(allow_lossy),
        "cliff_ratio": round(float(cliff_ratio), 6),
        "min_cliff_ms": round(float(min_cliff_ms), 6),
        "pareto_eps": round(float(pareto_eps), 6),
        "roofline": list(roofline_key),
    }
    disk_root = _resolve_cache_dir(cache_dir, device, env) if (use_cache and timings is None) else None

    if use_cache and timings is None:
        hit = _VERDICT_CACHE.get(mem_key)
        if hit is not None:
            return dataclasses.replace(hit, cached=True)
        disk_hit = _load_disk_verdict(disk_root, disk_key)
        if disk_hit is not None:
            _VERDICT_CACHE[mem_key] = dataclasses.replace(disk_hit, cached=False)
            return disk_hit

    # Collect per-phase timings
    if timings is not None:
        measured = tuple(timings)
    elif cache_only:
        return AnalyticalVerdict(
            lane=lane.name,
            format=fmt,
            accept=False,
            mode="unprobed",
            bytes_before=bytes_before,
            bytes_after=bytes_after,
            step_delta_ms=0.0,
            step_delta_pct=0.0,
            cliff_phase=None,
            culprit=lane.name,
            reason=f"no cached analytical verdict for {lane.name}/{fmt} on {arch} (cache_only)",
        )
    else:
        if missing_probe is not None:
            return AnalyticalVerdict(
                lane=lane.name,
                format=fmt,
                accept=False,
                mode="unprobed",
                bytes_before=bytes_before,
                bytes_after=bytes_after,
                step_delta_ms=0.0,
                step_delta_pct=0.0,
                cliff_phase=None,
                culprit=missing_probe,
                reason=f"no micro-timing probe registered for read path {missing_probe}/{fmt}",
            )
        collected: list[PhaseTiming] = []
        for path, fn in resolved_probes:
            assert fn is not None
            try:
                pts = _invoke_probe(fn, lane, device, block_size, env=env)
            except ReaderAccuracyError as exc:
                verdict = AnalyticalVerdict(
                    lane=lane.name,
                    format=fmt,
                    accept=False,
                    mode="accuracy",
                    bytes_before=bytes_before,
                    bytes_after=bytes_after,
                    step_delta_ms=0.0,
                    step_delta_pct=0.0,
                    cliff_phase=None,
                    culprit=path,
                    reason=str(exc),
                )
                if use_cache and timings is None:
                    _VERDICT_CACHE[mem_key] = verdict
                    _store_disk_verdict(disk_root, disk_key, verdict)
                return verdict
            except Exception as exc:  # noqa: BLE001 -- probe error falls back safely
                return AnalyticalVerdict(
                    lane=lane.name,
                    format=fmt,
                    accept=False,
                    mode="unprobed",
                    bytes_before=bytes_before,
                    bytes_after=bytes_after,
                    step_delta_ms=0.0,
                    step_delta_pct=0.0,
                    cliff_phase=None,
                    culprit=path,
                    reason=f"probe failed for read path {path}/{fmt}: {type(exc).__name__}: {exc}",
                )
            if not pts:
                return AnalyticalVerdict(
                    lane=lane.name,
                    format=fmt,
                    accept=False,
                    mode="unprobed",
                    bytes_before=bytes_before,
                    bytes_after=bytes_after,
                    step_delta_ms=0.0,
                    step_delta_pct=0.0,
                    cliff_phase=None,
                    culprit=path,
                    reason=f"micro-timing probe for {path}/{fmt} unavailable on {arch}",
                )
            collected.extend(pts)
        measured = tuple(collected)

    if not measured:
        return AnalyticalVerdict(
            lane=lane.name,
            format=fmt,
            accept=False,
            mode="unprobed",
            bytes_before=bytes_before,
            bytes_after=bytes_after,
            step_delta_ms=0.0,
            step_delta_pct=0.0,
            cliff_phase=None,
            culprit=lane.name,
            reason=f"no phase timings available for {lane.name}/{fmt}",
        )

    native_total = sum(t.native_ms * t.weight for t in measured)
    compact_total = sum(t.compact_ms * t.weight for t in measured)
    step_delta_ms = compact_total - native_total
    if native_total > 0.0:
        step_delta_pct = step_delta_ms / native_total
    elif step_delta_ms <= 0.0:
        step_delta_pct = 0.0
    else:
        step_delta_pct = float("inf")

    # Gate 1b: reader numerical accuracy (always fail closed to native before timing gates)
    inaccurate = [t for t in measured if not t.accuracy_ok]
    cliffs = [
        t for t in measured
        if t.ratio > cliff_ratio and t.delta_ms > min_cliff_ms
    ]
    if inaccurate:
        worst = max(inaccurate, key=lambda t: (t.max_abs_err or 0.0))
        err_str = (
            f"max_abs={worst.max_abs_err:.4g}"
            if worst.max_abs_err is not None else "failed tolerance"
        )
        culprit = f"{worst.kernel_name} vs {worst.native_kernel} ({err_str})"
        verdict = AnalyticalVerdict(
            lane=lane.name,
            format=fmt,
            accept=False,
            mode="accuracy",
            bytes_before=bytes_before,
            bytes_after=bytes_after,
            step_delta_ms=step_delta_ms,
            step_delta_pct=step_delta_pct,
            cliff_phase=worst.phase,
            culprit=culprit,
            reason=(
                f"reader accuracy check failed in phase {worst.phase}: "
                f"{worst.kernel_name} vs {worst.native_kernel} ({err_str})"
            ),
            timings=measured,
            needed_speedup_ms=0.0,
        )
    # Gate 2: fallback cliff detector
    elif cliffs:
        worst = max(cliffs, key=lambda t: (t.delta_ms, t.ratio))
        culprit = (
            f"{worst.kernel_name} vs {worst.native_kernel} "
            f"({worst.delta_ms:+.3f} ms, {worst.ratio:.2f}x)"
        )
        verdict = AnalyticalVerdict(
            lane=lane.name,
            format=fmt,
            accept=False,
            mode="cliff",
            bytes_before=bytes_before,
            bytes_after=bytes_after,
            step_delta_ms=step_delta_ms,
            step_delta_pct=step_delta_pct,
            cliff_phase=worst.phase,
            culprit=culprit,
            reason=(
                f"fallback cliff in phase {worst.phase}: {worst.kernel_name} vs "
                f"{worst.native_kernel} adds {worst.delta_ms:+.3f} ms "
                f"({worst.ratio:.2f}x > {cliff_ratio:.2f}x limit)"
            ),
            timings=measured,
            needed_speedup_ms=max(0.0, worst.compact_ms - worst.native_ms * cliff_ratio),
        )
    # Gate 3: Pareto gate
    elif step_delta_pct <= pareto_eps:
        saved_pct = (1.0 - bytes_after / bytes_before) * 100.0
        verdict = AnalyticalVerdict(
            lane=lane.name,
            format=fmt,
            accept=True,
            mode="pareto",
            bytes_before=bytes_before,
            bytes_after=bytes_after,
            step_delta_ms=step_delta_ms,
            step_delta_pct=step_delta_pct,
            cliff_phase=None,
            culprit="",
            reason=(
                f"Pareto-dominant: saves {saved_pct:.1f}% bytes with "
                f"{step_delta_pct * 100.0:+.2f}% step delta (<= {pareto_eps * 100.0:.1f}% limit)"
            ),
            timings=measured,
            needed_speedup_ms=0.0,
        )
    # Gate 4: roofline breakeven gate
    else:
        rr = roofline_breakeven(
            step_delta_ms=step_delta_ms,
            native_step_ms=native_total,
            bytes_before=bytes_before,
            bytes_after=bytes_after,
            working_set_bytes=working_set_bytes,
            native_capacity_bytes=native_capacity_bytes,
            eviction_prob=eviction_prob,
            restore_ms=restore_ms,
            recompute_ms=recompute_ms,
            pareto_eps=pareto_eps,
        )
        slowest = max(measured, key=lambda t: t.delta_ms * t.weight)
        culprit = (
            "" if rr.worthy else
            f"{slowest.phase}:{slowest.kernel_name} vs {slowest.native_kernel} "
            f"({slowest.delta_ms:+.3f} ms)"
        )
        verdict = AnalyticalVerdict(
            lane=lane.name,
            format=fmt,
            accept=rr.worthy,
            mode="roofline",
            bytes_before=bytes_before,
            bytes_after=bytes_after,
            step_delta_ms=step_delta_ms,
            step_delta_pct=step_delta_pct,
            cliff_phase=None,
            culprit=culprit,
            reason=rr.reason,
            timings=measured,
            needed_speedup_ms=rr.needed_speedup_ms,
        )

    if use_cache and timings is None:
        _VERDICT_CACHE[mem_key] = verdict
        _store_disk_verdict(disk_root, disk_key, verdict)

    return verdict


def select_lane_format(
    lane: LaneSpec,
    fmt: str,
    device,
    *,
    exact: bool = True,
    probes: Mapping | Callable | None = None,
    block_size: int = 128,
    env: Mapping[str, str] | None = None,
    **kwargs,
) -> AnalyticalVerdict:
    """Entry point used by ``tnd.kv_spec.decide_lane_storage``.

    Honors ``TND_KV_ANALYTICAL_SELECT=0`` by returning an ``override`` rejection
    without running probes.
    """
    dtype = lane.dtype or torch.bfloat16
    bytes_before = int(format_entry_bytes(NATIVE, lane.width, dtype=dtype, rope=lane.rope))
    bytes_after = int(format_entry_bytes(fmt, lane.width, dtype=dtype, rope=lane.rope))
    if not analytical_select_enabled(env):
        return AnalyticalVerdict(
            lane=lane.name,
            format=fmt,
            accept=False,
            mode="override",
            bytes_before=bytes_before,
            bytes_after=bytes_after,
            step_delta_ms=0.0,
            step_delta_pct=0.0,
            cliff_phase=None,
            culprit=ANALYTICAL_SELECT_ENV,
            reason="TND_KV_ANALYTICAL_SELECT=0 disables analytical selection",
        )
    return evaluate_lane_format(
        lane,
        fmt,
        device,
        exact=exact,
        probes=probes,
        block_size=block_size,
        env=env,
        **kwargs,
    )


# ---- default lightweight CUDA micro-timing probes -----------------------------

def _cuda_ready(device) -> torch.device | None:
    if device is None:
        return None
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return None
    with torch.cuda.device(dev):
        if torch.cuda.is_current_stream_capturing():
            return None
    return dev


def _l2_flush_buffer(dev: torch.device) -> torch.Tensor | None:
    """Allocate a temporary uint8 buffer sized >= 2x device L2 cache (capped safely
    against free VRAM) so micro-timing probes measure cold-L2 HBM bandwidth rather
    than L2-resident cache latency."""
    try:
        free_b, _ = torch.cuda.mem_get_info(dev)
        l2_b = int(getattr(torch.cuda.get_device_properties(dev), "L2_cache_size", 0) or 0)
    except Exception:  # noqa: BLE001
        return None
    if free_b < (512 << 20):
        return None
    target = max(l2_b * 2, 64 << 20)
    nbytes = min(target, int(free_b // 16), 256 << 20)
    if nbytes < (16 << 20):
        return None
    return torch.empty((nbytes,), dtype=torch.uint8, device=dev)


def _probe_table_bytes(dev: torch.device, *, max_bytes: int = 128 << 20) -> int:
    """Target native table size exceeding L2 cache while staying well within free VRAM."""
    try:
        free_b, _ = torch.cuda.mem_get_info(dev)
        l2_b = int(getattr(torch.cuda.get_device_properties(dev), "L2_cache_size", 0) or 0)
    except Exception:  # noqa: BLE001
        return 32 << 20
    want = max(l2_b * 2, 64 << 20)
    cap = min(max_bytes, max(4 << 20, int(free_b // 12)))
    return min(want, cap)


def _cuda_median_ms(
    fn: Callable[[], Any],
    *,
    device=None,
    warmup: int = 3,
    iters: int = 7,
    l2_flush: torch.Tensor | None = None,
) -> float:
    dev = torch.device(device) if device is not None else None
    if dev is not None and dev.type == "cuda":
        with torch.cuda.device(dev):
            for _ in range(warmup):
                if l2_flush is not None:
                    l2_flush.zero_()
                fn()
            torch.cuda.synchronize(dev)
            samples: list[float] = []
            for _ in range(iters):
                if l2_flush is not None:
                    l2_flush.zero_()
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                fn()
                end.record()
                torch.cuda.synchronize(dev)
                samples.append(float(start.elapsed_time(end)))
    else:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        samples = []
        for _ in range(iters):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize()
            samples.append(float(start.elapsed_time(end)))
    samples.sort()
    return samples[len(samples) // 2]


def _make_mxfp4_probe_tables(
    name: str,
    n_blocks: int,
    epb: int,
    width: int,
    dtype: torch.dtype,
    device,
    *,
    tile_blocks: int = 8,
):
    """Build matched, finite, round-trip-packed MXFP4 and native probe tables.

    Packs a small finite tile through ``Mxfp4Lane.store``, unpacks it to form
    the exact grid-aligned native counterpart, and tiles both to ``n_blocks``
    so cold-L2 HBM timing and compact-vs-native accuracy read identical values
    with zero random NaN/Inf bytes."""
    from tnd.kv_storage import Mxfp4Lane

    tb = max(1, min(int(n_blocks), int(tile_blocks)))
    tile_entries = tb * epb
    raw = torch.randn((tile_entries, width), device=device, dtype=dtype) * 0.5
    b_ids = torch.arange(tb, device=device, dtype=torch.long).repeat_interleave(epb)
    e_ids = torch.arange(epb, device=device, dtype=torch.long).repeat(tb)
    tile_lane = Mxfp4Lane(name, 1, tb, epb, width, dtype=dtype, device=device)
    tile_lane.store(0, b_ids, e_ids, raw, check=False)
    native_tile = tile_lane.load(0, b_ids, e_ids).reshape(tb, epb, width)
    reps = (int(n_blocks) + tb - 1) // tb
    packed = Mxfp4Lane(name, 1, int(n_blocks), epb, width, dtype=dtype, device=device)
    packed.data[0].copy_(tile_lane.data[0].repeat(reps, 1)[: int(n_blocks)])
    native_flat = native_tile.repeat(reps, 1, 1)[: int(n_blocks)].reshape(
        int(n_blocks) * epb, width
    ).contiguous()
    return native_flat, packed


def _make_fp8_page_probe_tables(
    name: str,
    n_blocks: int,
    epb: int,
    width: int,
    rope: int,
    dtype: torch.dtype,
    device,
    *,
    tile_blocks: int = 8,
):
    """Build matched, finite, round-trip-packed FP8-page and native probe tables.

    Avoids raw random bytes (which inject FP8 NaNs ``0x7F``/``0xFF`` and
    non-finite scales) and ensures compact and native tables carry identical
    mathematical values for accuracy verification."""
    from tnd.kv_storage import Fp8PageLane

    tb = max(1, min(int(n_blocks), int(tile_blocks)))
    tile_entries = tb * epb
    raw = torch.randn((tile_entries, width), device=device, dtype=dtype) * 0.5
    b_ids = torch.arange(tb, device=device, dtype=torch.long).repeat_interleave(epb)
    e_ids = torch.arange(epb, device=device, dtype=torch.long).repeat(tb)
    tile_lane = Fp8PageLane(
        name, 1, tb, epb, width, rope=rope, dtype=dtype, rope_dtype=dtype, device=device,
    )
    tile_lane.store(0, b_ids, e_ids, raw, check=False)
    native_tile = tile_lane.load(0, b_ids, e_ids).reshape(tb, epb, width)
    reps = (int(n_blocks) + tb - 1) // tb
    packed = Fp8PageLane(
        name, 1, int(n_blocks), epb, width, rope=rope, dtype=dtype, rope_dtype=dtype, device=device,
    )
    packed.data[0].copy_(tile_lane.data[0].repeat(reps, 1)[: int(n_blocks)])
    native_flat = native_tile.repeat(reps, 1, 1)[: int(n_blocks)].reshape(
        int(n_blocks) * epb, width
    ).contiguous()
    return native_flat, packed


def _probe_index_score_mxfp4(
    lane: LaneSpec,
    device,
    *,
    block_size: int = 128,
) -> tuple[PhaseTiming, ...]:
    """Micro-timing and accuracy probe comparing native vs MXFP4 gathered index scoring."""
    dev = _cuda_ready(device)
    if dev is None:
        return ()
    from tnd.kernels import v4_index_score as vis

    if not getattr(vis, "_HAS_TRITON", False):
        return ()
    width = int(lane.width)
    if width < 32 or (width & (width - 1)) or width % 32:
        return ()
    epb = max(1, lane.entries_per_block(block_size))
    dtype = lane.dtype or torch.bfloat16
    elem_b = torch.empty((), dtype=dtype).element_size()
    target_entries = max(2048, _probe_table_bytes(dev) // (width * elem_b))
    n_blocks = max(4, target_entries // epb)
    n_entries = n_blocks * epb
    batch, heads, kc = 64, 64, min(n_entries, 2048)

    with torch.cuda.device(dev), torch.inference_mode():
        l2_flush = _l2_flush_buffer(dev)
        q = torch.randn((batch, heads, width), device=dev, dtype=dtype) * 0.5
        hw = torch.ones((batch, heads), device=dev, dtype=torch.float32)
        ids = torch.randint(0, n_entries, (batch, kc), device=dev, dtype=torch.int64)
        native_flat, packed = _make_mxfp4_probe_tables(
            lane.name, n_blocks, epb, width, dtype, dev,
        )

        handle = vis.Mx4Pages(packed.data[0], epb, width)
        nat_out = vis.index_score_gathered(q, native_flat, ids, hw)
        cmp_out = vis.index_score_gathered(q, handle, ids, hw)
        max_err = check_reader_accuracy(
            cmp_out, nat_out, phase="decode", kernel_name="index_score_gathered_mxfp4",
            rtol=REDUCTION_READER_RTOL, atol=REDUCTION_READER_ATOL,
        )
        del nat_out, cmp_out
        native_ms = _cuda_median_ms(
            lambda: vis.index_score_gathered(q, native_flat, ids, hw),
            device=dev, l2_flush=l2_flush,
        )
        compact_ms = _cuda_median_ms(
            lambda: vis.index_score_gathered(q, handle, ids, hw),
            device=dev, l2_flush=l2_flush,
        )
        del native_flat, packed, l2_flush

    return (
        PhaseTiming(
            phase="decode",
            format=MXFP4,
            kernel_name="index_score_gathered_mxfp4",
            native_ms=native_ms,
            compact_ms=compact_ms,
            native_kernel="index_score_gathered_native",
            max_abs_err=max_err,
            accuracy_ok=True,
        ),
    )


def _probe_index_gather_mxfp4(
    lane: LaneSpec,
    device,
    *,
    block_size: int = 128,
) -> tuple[PhaseTiming, ...]:
    """Micro-timing and accuracy probe comparing native indexing vs MXFP4 ``mx4_gather``."""
    dev = _cuda_ready(device)
    if dev is None:
        return ()
    from tnd.kernels import v4_index_score as vis

    if not getattr(vis, "_HAS_TRITON", False):
        return ()
    width = int(lane.width)
    if width < 32 or (width & (width - 1)) or width % 32:
        return ()
    epb = max(1, lane.entries_per_block(block_size))
    dtype = lane.dtype or torch.bfloat16
    elem_b = torch.empty((), dtype=dtype).element_size()
    target_entries = max(4096, _probe_table_bytes(dev) // (width * elem_b))
    n_blocks = max(4, target_entries // epb)
    n_entries = n_blocks * epb
    n_read = min(n_entries, 65536)

    with torch.cuda.device(dev), torch.inference_mode():
        l2_flush = _l2_flush_buffer(dev)
        ids = torch.randint(0, n_entries, (n_read,), device=dev, dtype=torch.int64)
        native_flat, packed = _make_mxfp4_probe_tables(
            lane.name, n_blocks, epb, width, dtype, dev,
        )

        nat_out = native_flat[ids]
        cmp_out = vis.mx4_gather(packed.data[0], ids, epb, width)
        max_err = check_reader_accuracy(
            cmp_out, nat_out, phase="prefill", kernel_name="mx4_gather",
            rtol=DEFAULT_READER_RTOL, atol=DEFAULT_READER_ATOL,
        )
        del nat_out, cmp_out
        native_ms = _cuda_median_ms(
            lambda: native_flat[ids], device=dev, l2_flush=l2_flush,
        )
        compact_ms = _cuda_median_ms(
            lambda: vis.mx4_gather(packed.data[0], ids, epb, width),
            device=dev, l2_flush=l2_flush,
        )
        del native_flat, packed, l2_flush

    return (
        PhaseTiming(
            phase="prefill",
            format=MXFP4,
            kernel_name="mx4_gather",
            native_ms=native_ms,
            compact_ms=compact_ms,
            native_kernel="native_index_gather",
            max_abs_err=max_err,
            accuracy_ok=True,
        ),
    )


def _sparse_attn_page_fp8_kernel_id(env: Mapping[str, str] | None = None) -> str:
    """Cache-key discriminator for `_probe_sparse_attn_page_fp8` across FlashInfer switches."""
    src = os.environ if env is None else env
    fi_on = src.get("TND_V4_FI_DECODE", "1") != "0"
    fi_page_on = src.get("TND_V4_FI_DECODE_FP8_PAGE", "1") != "0"
    return f"tnd.kv_selector._probe_sparse_attn_page_fp8:fi={int(fi_on)}:fi_page={int(fi_page_on)}"


def _probe_sparse_attn_page_fp8(
    lane: LaneSpec,
    device,
    *,
    block_size: int = 128,
    env: Mapping[str, str] | None = None,
) -> tuple[PhaseTiming, ...]:
    """Micro-timing and accuracy probe comparing native vs FP8-page decode & ragged attention.

    On SM100/SM103 with FlashInfer sparse MLA decode available, compares the active
    decode winner (``min(sparse_attn_2src, fi_decode)`` for native vs
    ``min(sparse_attn_2src_fp8_page, decode_fp8_page)`` when ``TND_V4_FI_DECODE_FP8_PAGE!=0``)
    and verifies compact-vs-native numerical agreement before timing.
    """
    dev = _cuda_ready(device)
    if dev is None:
        return ()
    from tnd.kernels import v4_fi_sparse_decode as fi_dec
    from tnd.kernels import v4_sparse_attn_split as vsas

    if not getattr(vsas, "HAVE_TRITON", False):
        return ()
    width = int(lane.width)
    rope = int(lane.rope)
    pay = width - rope
    if width < 16 or (width & (width - 1)) or pay <= 0 or (pay >= 64 and pay % 64 != 0):
        return ()
    epb = max(1, lane.entries_per_block(block_size))
    dtype = lane.dtype or torch.bfloat16
    elem_b = torch.empty((), dtype=dtype).element_size()
    target_entries = max(512, _probe_table_bytes(dev) // (width * elem_b))
    n_blocks = max(4, target_entries // epb)
    n_entries = n_blocks * epb
    heads, k_win, k_ent = 64, 128, min(n_entries, 512)
    scale = float(width) ** -0.5
    src = os.environ if env is None else env
    fi_allowed = src.get("TND_V4_FI_DECODE", "1") != "0"
    fi_page_allowed = fi_dec.fi_decode_fp8_page_allowed(src)

    with torch.cuda.device(dev), torch.inference_mode():
        l2_flush = _l2_flush_buffer(dev)
        tab1 = torch.randn((4096, width), device=dev, dtype=dtype) * 0.5
        tab2_native, packed = _make_fp8_page_probe_tables(
            lane.name, n_blocks, epb, width, rope, dtype, dev,
        )
        sink = torch.zeros((heads,), device=dev, dtype=torch.float32)

        def _measure_phase(phase: str, rows: int) -> PhaseTiming:
            q = torch.randn((rows, heads, width), device=dev, dtype=dtype) * 0.5
            idx1 = torch.randint(0, tab1.shape[0], (rows, k_win), device=dev, dtype=torch.int64)
            idx2 = torch.randint(0, n_entries, (rows, k_ent), device=dev, dtype=torch.int64)
            nat_kernel = "sparse_attn_2src_native"
            cmp_kernel = "sparse_attn_2src_fp8_page"
            nat_out = vsas.sparse_attn_2src(q, tab1, idx1, tab2_native, idx2, sink, scale)
            cmp_out = vsas.sparse_attn_2src(
                q, tab1, idx1, packed.data[0], idx2, sink, scale, t2_page=epb, page_rope=rope,
            )
            max_err = check_reader_accuracy(
                cmp_out, nat_out, phase=phase, kernel_name=cmp_kernel,
                rtol=REDUCTION_READER_RTOL, atol=REDUCTION_READER_ATOL,
            )
            del nat_out, cmp_out
            nat_ms = _cuda_median_ms(
                lambda: vsas.sparse_attn_2src(q, tab1, idx1, tab2_native, idx2, sink, scale),
                device=dev, l2_flush=l2_flush,
            )
            cmp_ms = _cuda_median_ms(
                lambda: vsas.sparse_attn_2src(
                    q, tab1, idx1, packed.data[0], idx2, sink, scale, t2_page=epb, page_rope=rope
                ),
                device=dev, l2_flush=l2_flush,
            )
            if phase == "decode" and fi_allowed and fi_dec._op() is not None:
                q4 = q.unsqueeze(1)
                if fi_dec.supported(q4, None, k_win):
                    w32 = idx1.int()
                    e32 = idx2.int()
                    fi_nat_out = fi_dec.decode(
                        q4, tab1, tab2_native, fi_dec.index_table(w32, e32), sink, scale,
                    )
                    fi_nat_ms = _cuda_median_ms(
                        lambda: fi_dec.decode(
                            q4, tab1, tab2_native, fi_dec.index_table(w32, e32), sink, scale
                        ),
                        device=dev, l2_flush=l2_flush,
                    )
                    if fi_nat_ms < nat_ms:
                        nat_ms = fi_nat_ms
                        nat_kernel = "fi_sparse_decode_native"
                    if fi_page_allowed:
                        scratch = torch.empty((rows * k_ent, 1, width), dtype=dtype, device=dev)
                        try:
                            fi_cmp_out = fi_dec.decode_fp8_page(
                                q4, tab1, packed.data[0], w32, e32, epb, rope,
                                sink, scale, scratch=scratch,
                            )
                            fi_err = check_reader_accuracy(
                                fi_cmp_out, fi_nat_out, phase=phase,
                                kernel_name="fi_sparse_decode_fp8_page",
                                rtol=REDUCTION_READER_RTOL, atol=REDUCTION_READER_ATOL,
                            )
                            del fi_cmp_out
                            fi_cmp_ms = _cuda_median_ms(
                                lambda: fi_dec.decode_fp8_page(
                                    q4, tab1, packed.data[0], w32, e32, epb, rope,
                                    sink, scale, scratch=scratch,
                                ),
                                device=dev, l2_flush=l2_flush,
                            )
                        finally:
                            del scratch
                        if fi_cmp_ms < cmp_ms:
                            cmp_ms = fi_cmp_ms
                            cmp_kernel = "fi_sparse_decode_fp8_page"
                            max_err = fi_err
                    del fi_nat_out
            return PhaseTiming(
                phase=phase,
                format=FP8_PAGE,
                kernel_name=cmp_kernel,
                native_ms=nat_ms,
                compact_ms=cmp_ms,
                native_kernel=nat_kernel,
                max_abs_err=max_err,
                accuracy_ok=True,
            )

        out = (
            _measure_phase("decode", 64),
            _measure_phase("ragged", 128),
        )
        del tab1, tab2_native, packed, l2_flush
        return out


_probe_sparse_attn_page_fp8.__selector_kernel_id__ = _sparse_attn_page_fp8_kernel_id


def _probe_entries_gather_fp8(
    lane: LaneSpec,
    device,
    *,
    block_size: int = 128,
) -> tuple[PhaseTiming, ...]:
    """Micro-timing and accuracy probe comparing native vs FP8-page ``gather_workspace``."""
    dev = _cuda_ready(device)
    if dev is None:
        return ()
    from tnd.kernels import v4_flashmla_prefill as vfmp

    if not getattr(vfmp, "HAVE_TRITON", False):
        return ()
    width = int(lane.width)
    rope = int(lane.rope)
    pay = width - rope
    if width < 16 or (width & (width - 1)) or pay <= 0 or (pay >= 64 and pay % 64 != 0):
        return ()
    epb = max(1, lane.entries_per_block(block_size))
    dtype = lane.dtype or torch.bfloat16
    elem_b = torch.empty((), dtype=dtype).element_size()
    target_entries = max(2048, _probe_table_bytes(dev) // (width * elem_b))
    n_blocks = max(4, target_entries // epb)
    n_entries = n_blocks * epb
    n1, n2 = 128, min(n_entries, 16384)

    with torch.cuda.device(dev), torch.inference_mode():
        l2_flush = _l2_flush_buffer(dev)
        tab1 = torch.randn((n1, width), device=dev, dtype=dtype) * 0.5
        rows1 = torch.arange(n1, device=dev, dtype=torch.int64)
        rows2 = torch.randint(0, n_entries, (n2,), device=dev, dtype=torch.int64)
        tab2_native, packed = _make_fp8_page_probe_tables(
            lane.name, n_blocks, epb, width, rope, dtype, dev,
        )

        nat_out = vfmp.gather_workspace(tab1, rows1, tab2_native, rows2, dtype=dtype)
        cmp_out = vfmp.gather_workspace(
            tab1, rows1, packed.data[0], rows2, dtype=dtype, t2_page=epb, page_rope=rope,
        )
        max_err = check_reader_accuracy(
            cmp_out, nat_out, phase="prefill", kernel_name="gather_workspace_fp8_page",
            rtol=DEFAULT_READER_RTOL, atol=DEFAULT_READER_ATOL,
        )
        del nat_out, cmp_out
        native_ms = _cuda_median_ms(
            lambda: vfmp.gather_workspace(tab1, rows1, tab2_native, rows2, dtype=dtype),
            device=dev, l2_flush=l2_flush,
        )
        compact_ms = _cuda_median_ms(
            lambda: vfmp.gather_workspace(
                tab1, rows1, packed.data[0], rows2, dtype=dtype, t2_page=epb, page_rope=rope
            ),
            device=dev, l2_flush=l2_flush,
        )
        del tab1, tab2_native, packed, l2_flush

    return (
        PhaseTiming(
            phase="prefill",
            format=FP8_PAGE,
            kernel_name="gather_workspace_fp8_page",
            native_ms=native_ms,
            compact_ms=compact_ms,
            native_kernel="gather_workspace_native",
            max_abs_err=max_err,
            accuracy_ok=True,
        ),
    )


def _register_default_probes() -> None:
    register_phase_probe("index_score", MXFP4, _probe_index_score_mxfp4)
    register_phase_probe("index_gather", MXFP4, _probe_index_gather_mxfp4)
    register_phase_probe("sparse_attn_page", FP8_PAGE, _probe_sparse_attn_page_fp8)
    register_phase_probe("entries_gather", FP8_PAGE, _probe_entries_gather_fp8)


_register_default_probes()
