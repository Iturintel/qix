"""The KV cache spec: what a model says its KV cache holds, lane by lane.

This is step S0 of the KV storage-format work: the formats are named here.

Terms:

- A **lane** is one kind of cached tensor of a model. A dense model has two (the
  keys and the values of every layer). An MLA model (DeepSeek-V2/V3) has one
  (the latent). DeepSeek-V4 has the window, the compressed entries of each
  ratio, the indexer keys, and the fp32 softmax state of the open entries.
- A lane's **index space** says what one of its rows belongs to: ``blocks`` (a
  KV block of the engine's block manager: the lane's bytes scale with the pool),
  ``planes`` (a window plane, `deepseek_v4_paged_window`), or ``requests`` (a
  request slot: a fixed store outside the block pool).
- A lane's **storage format** is how its values sit in memory (`FORMATS`).
- The **cache spec** (`CacheSpec`) is the list of lanes. Each model class
  declares it at load (`kv_cache_spec`), and the pool sizer, the cache builder,
  the host tier and the server's auto-config read their bytes from it.

Rule (plan §1): no code outside a model class names a lane's format. The engine's
own lossy choice for dense models (``--kv-cache-dtype fp8_e4m3fn``) is recorded as
format `ENGINE_FP8` with its reason, so the log says it is the engine's choice and
not the model's.

This module imports only torch and the standard library, so `tnd.config` and the
server's auto-config can use it before a model exists.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import torch

__all__ = [
    "LaneSpec", "CacheSpec", "FORMATS",
    "NATIVE", "ENGINE_FP8", "FP32", "INT64", "MXFP4", "FP8_PAGE", "FP8_SPLIT", "FP8_B32",
    "FP4_E4M3",
    "KV_STORAGE_MODES", "AWAITING_PROBE", "register_lane_reader", "reader_reason",
    "MeasuredSafe", "MEASURED_SAFE", "MEASURED_UNSAFE", "safe_reason", "lane_kind", "stored_format",
    "LaneDecision", "decide_lane_storage", "decided_formats",
    "KV_STORAGE_DEFAULT", "kv_storage_mode", "kv_storage_lanes", "MODEL_LANES", "fp8_page_row_bytes", "fp8_page_bytes",
    "format_entry_bytes", "dense_cache_spec", "mla_cache_spec", "v4_cache_spec",
    "dense_cache_spec_from_config", "mla_cache_spec_from_config", "declared_spec",
    "family_default_spec", "WindowRingLayout", "window_ring_layout", "window_ring_cache_spec",
    "WINDOW_RING_SWITCH", "window_ring_switched_off",
]

# ---- storage formats ----------------------------------------------------------

#: The model's own dtype (the lane's ``dtype``: fp16 or bf16).
NATIVE = "native"
#: The engine's fp8 e4m3 store for a dense model under ``--kv-cache-dtype
#: fp8_e4m3fn``: lossy, calibrated per layer. Not a model format.
ENGINE_FP8 = "fp8_e4m3fn"
#: fp32 softmax state (m, l, acc) of DeepSeek-V4's open compressor entries.
FP32 = "fp32"
#: int64 token ids (DeepSeek-V4.1's per-slot token store).
INT64 = "int64"
#: 4-bit e2m1 codes, one UE8M0 scale byte per 32 values: 68 bytes per 128-wide key.
#: The page layout of `tnd.kernels.v4_index_dg` (DeepGEMM's fused paged layout).
MXFP4 = "mxfp4"
#: FlashMLA's ``ModelType::V4`` page: per token 448 e4m3 values + 64 bf16 RoPE
#: values (576 B), then 7 UE8M0 scales + 1 pad byte (8 B): 584 B a token, the page
#: padded to a multiple of 576 B (`fp8_page_bytes`).
FP8_PAGE = "fp8_page"
#: TND's split fp8 window (``TND_V4_WINDOW_FP8=1``, `V4PagedWindow(fp8=True)`):
#: three tensors, the e4m3 payload, one E8M0 byte per 64 payload values, and the
#: rotated tail in the model dtype. 583 B a row on V4-Flash.
FP8_SPLIT = "fp8_split"
#: DeepSeek-V4.1's window (`V41WindowStore`): e4m3 values + one UE8M0 per 32.
FP8_B32 = "fp8_b32"
#: 4-bit e2m1 codes with one e4m3 scale per 16 values (DeepSeek-V4.1's
#: compressed KV in its reference, `fp4_act_quant_e4m3`).
FP4_E4M3 = "fp4_e4m3"

FORMATS = (NATIVE, ENGINE_FP8, FP32, INT64, MXFP4, FP8_PAGE, FP8_SPLIT, FP8_B32, FP4_E4M3)

#: ``TND_KV_STORAGE`` when unset (the lane-format auto rule below).
#:
#: - ``auto``: each lane is decided at load (`decide_lane_storage`): the compact
#:   format the model declares when the probe finds the values exactly on its grid,
#:   a reader reads that format in place on this GPU, and the format is measured
#:   safe for those readers (`MEASURED_SAFE`). Every other lane stays native.
#: - ``native``: every lane in the model dtype (the off arm; the layout before
#:   plan-2026-11-17).
#: - ``model``: every declared lane in its declared format, unchecked (the A/B arm
#:   of plan-2026-11-17 S2).
KV_STORAGE_DEFAULT = "auto"

KV_STORAGE_MODES = ("auto", "native", "model")


def kv_storage_mode(env=None) -> str:
    """``"auto"``, ``"native"`` or ``"model"``: ``TND_KV_STORAGE``, else
    `KV_STORAGE_DEFAULT`."""
    env = os.environ if env is None else env
    v = (env.get("TND_KV_STORAGE") or KV_STORAGE_DEFAULT).strip().lower()
    if v not in KV_STORAGE_MODES:
        raise ValueError(f"TND_KV_STORAGE={v!r}: expected one of {KV_STORAGE_MODES}")
    return v


#: The lane kinds that may leave the model dtype (``model`` stores all of them in
#: the declared format; ``auto`` decides each one).
MODEL_LANES = ("index_keys", "entries", "window")


def kv_storage_lanes(env=None) -> frozenset:
    """The lane kinds that may be stored in the model's format: none under
    ``native``; under ``model`` and ``auto`` every kind in `MODEL_LANES`, or only
    those ``TND_KV_STORAGE_LANES`` names (comma list; an A/B of one lane, e.g.
    ``index_keys``). Under ``auto`` a kind in this set is a CANDIDATE: the load-time
    decision still applies (`decide_lane_storage`)."""
    env = os.environ if env is None else env
    if kv_storage_mode(env) == "native":
        return frozenset()
    raw = (env.get("TND_KV_STORAGE_LANES") or "").strip()
    if not raw:
        return frozenset(MODEL_LANES)
    lanes = frozenset(x.strip() for x in raw.split(",") if x.strip())
    bad = lanes - set(MODEL_LANES)
    if bad:
        raise ValueError(f"TND_KV_STORAGE_LANES names {sorted(bad)}; known: {MODEL_LANES}")
    return lanes


def _elem(dtype) -> int:
    return torch.empty((), dtype=dtype).element_size()


def fp8_page_row_bytes(width: int, rope: int, rope_dtype=torch.bfloat16) -> tuple[int, int]:
    """``(data stride, scale row bytes)`` of one token in an `FP8_PAGE` page.

    Data: ``width - rope`` e4m3 bytes, then ``rope`` values in ``rope_dtype``.
    Scales: one UE8M0 byte per 64 non-rope values (a narrower toy row is one
    group), plus pad bytes up to a multiple of 8. V4-Flash: (576, 8) -> 584 B.
    FlashMLA ``kv_cache_format.h``: ``TMA_K_STRIDE = 448 + 2 * 64 = 576``,
    ``NUM_SCALES_EACH_TOKEN = 512 / 64 = 8`` (7 used + 1 pad)."""
    pay = int(width) - int(rope)
    group = pay if pay < 64 else 64
    if pay <= 0 or pay % group:
        raise ValueError(f"fp8 page: {pay} non-rope values do not split into groups of 64")
    n_scale = pay // group
    return pay + int(rope) * _elem(rope_dtype), -(-(n_scale + 1) // 8) * 8


def fp8_page_bytes(rows: int, width: int, rope: int, rope_dtype=torch.bfloat16) -> int:
    """Bytes of one `FP8_PAGE` page of ``rows`` tokens: ``rows`` data rows, then
    ``rows`` scale rows, padded to a multiple of the data stride (FlashMLA asserts
    the page stride is a multiple of 576 on V4, ``dequant_utils.cuh``)."""
    data, sc = fp8_page_row_bytes(width, rope, rope_dtype)
    return -(-int(rows) * (data + sc) // data) * data


def format_entry_bytes(fmt: str, width: int, *, dtype=None, rope: int = 0) -> float:
    """Bytes ONE entry of ``width`` values costs in ``fmt``, page padding aside."""
    w = int(width)
    if fmt == NATIVE:
        return w * _elem(dtype)
    if fmt == ENGINE_FP8:
        return w
    if fmt == FP32:
        return 4 * w
    if fmt == INT64:
        return 8 * w
    if fmt == MXFP4:
        return w // 2 + w // 32
    if fmt == FP4_E4M3:
        return w // 2 + w // 16
    if fmt == FP8_B32:
        return w + w // 32
    if fmt == FP8_PAGE:
        data, sc = fp8_page_row_bytes(w, rope, dtype or torch.bfloat16)
        return data + sc
    if fmt == FP8_SPLIT:
        pay = w - int(rope)
        group = pay if pay < 64 else 64
        return pay + pay // group + int(rope) * _elem(dtype or torch.bfloat16)
    raise ValueError(f"unknown KV storage format {fmt!r}; known: {FORMATS}")


# ---- lanes and the spec -------------------------------------------------------

@dataclass(frozen=True)
class LaneSpec:
    """One lane of a model's KV cache.

    ``ratio``: tokens per entry; a block of ``block_size`` tokens holds
    ``block_size // ratio`` entries of each layer. ``ratio = 0``: the lane holds
    ``fixed_entries`` rows per block whatever the block size (the softmax state
    of DeepSeek-V4's open entries). ``width``: values per entry. ``dtype``: the
    element dtype of `NATIVE` (and the RoPE tail of `FP8_PAGE` / `FP8_SPLIT`).
    ``reason``: why the lane is NOT in the format its model defines (a fallback,
    an engine choice, a mode), empty when it is. ``note``: what the model's
    reference stores, when the lane does not follow it yet.

    ``declared``: the compact format the model's own rounding puts this lane's
    values on (its declaration), whatever format the lane is stored in now; empty
    when the model declares none (the model dtype is all it defines).
    ``readers``: the names of every code path that reads this lane (e.g.
    ``index_score``). `decide_lane_storage` stores the lane in ``declared`` only
    when each of them has an in-place reader for that format
    (`register_lane_reader`) and is measured safe (`MEASURED_SAFE`)."""
    name: str
    layers: int
    width: int
    format: str = NATIVE
    space: str = "blocks"
    ratio: int = 1
    fixed_entries: int = 0
    rope: int = 0
    dtype: torch.dtype | None = None
    reason: str = ""
    note: str = ""
    declared: str = ""
    readers: tuple = ()

    def __post_init__(self):
        if self.format not in FORMATS:
            raise ValueError(f"lane {self.name}: unknown format {self.format!r}")
        if self.declared and self.declared not in FORMATS:
            raise ValueError(f"lane {self.name}: unknown declared format {self.declared!r}")
        if self.space not in ("blocks", "planes", "requests"):
            raise ValueError(f"lane {self.name}: unknown index space {self.space!r}")
        if self.format == NATIVE and self.dtype is None:
            raise ValueError(f"lane {self.name}: a native lane needs its dtype")

    def entries_per_block(self, block_size: int) -> int:
        if self.ratio == 0:
            return int(self.fixed_entries)
        if block_size % self.ratio:
            raise ValueError(f"lane {self.name}: block_size {block_size} is not a multiple of "
                             f"ratio {self.ratio}")
        return int(block_size) // self.ratio

    @property
    def bytes_per_entry(self) -> float:
        return format_entry_bytes(self.format, self.width, dtype=self.dtype, rope=self.rope)

    def layer_block_bytes(self, block_size: int) -> int:
        """Bytes one block of ONE layer of this lane occupies, page padding included."""
        n = self.entries_per_block(block_size)
        if self.format == FP8_PAGE:
            return fp8_page_bytes(n, self.width, self.rope, self.dtype or torch.bfloat16)
        return int(n * self.bytes_per_entry)

    def block_bytes(self, block_size: int) -> int:
        """Bytes this lane holds per block of the engine's pool: 0 outside ``blocks``."""
        if self.space != "blocks":
            return 0
        return self.layers * self.layer_block_bytes(block_size)

    def describe(self, block_size: int) -> str:
        fmt = self.format
        if fmt == NATIVE:
            fmt = f"native {str(self.dtype).replace('torch.', '')}"
        s = (f"{self.name} {fmt} {self.layers}x{self.entries_per_block(block_size)}x{self.width}"
             f" {self.layer_block_bytes(block_size) * self.layers} B/{self.space[:-1]}")
        if self.reason:
            s += f" ({self.reason})"
        return s


@dataclass(frozen=True)
class CacheSpec:
    """The lanes of one model's KV cache. ``family``: ``dense``, ``mla``, ``v4``,
    ``v41``, or ``none`` (an encoder: no cache). ``model_owned``: the model
    allocates the lanes itself on its first forward (DeepSeek-V4's window and
    softmax state, DeepSeek-V4.1's whole cache); the runner then hands it an
    arena-owned handle and sizes the pool from `bytes_per_block`."""
    family: str
    lanes: tuple = field(default_factory=tuple)
    model_owned: bool = False

    def lane(self, name: str) -> LaneSpec | None:
        return next((ln for ln in self.lanes if ln.name == name), None)

    def bytes_per_block(self, block_size: int) -> int:
        """Bytes ONE block of context costs across every lane in the ``blocks``
        index space. The number every pool sizer divides the KV budget by."""
        return int(sum(ln.block_bytes(block_size) for ln in self.lanes))

    def summary(self, block_size: int) -> str:
        """One line for the load log: every lane's format and bytes."""
        lanes = ", ".join(ln.describe(block_size) for ln in self.lanes)
        return (f"KV cache spec ({self.family}, block_size {block_size}): {lanes}; "
                f"{self.bytes_per_block(block_size)} B/block")

    def with_lane(self, name: str, **changes) -> "CacheSpec":
        """A copy with lane ``name`` changed (`dataclasses.replace` on it)."""
        from dataclasses import replace
        return replace(self, lanes=tuple(replace(ln, **changes) if ln.name == name else ln
                                         for ln in self.lanes))


# ---- which format a lane is stored in: the load-time decision -----------------
#
# The lane-format auto rule. Under ``TND_KV_STORAGE=auto`` (the default) a
# lane is stored in a compact format when all four hold:
#
#   (a) the model declares that format for the lane (``LaneSpec.declared``);
#   (b) the load-time probe finds the lane's written values exactly on that
#       format's grid (`tnd.kv_storage.detect_format`), so the bytes are exact;
#   (c) every read path of the lane (``LaneSpec.readers``) has a reader of that
#       format on this build and device (`register_lane_reader`, filled by the
#       kernel modules in `READER_MODULES`);
#   (d) the format is measured safe for every one of those read paths
#       (`MEASURED_SAFE`).
#
# Nothing here names a model. A new lane becomes compact by default with one
# `MEASURED_SAFE` entry (plus its measurement) once its readers are registered.

#: The reason a candidate lane carries while it waits for the probe (stored native).
AWAITING_PROBE = "auto: awaiting the load-time probe"

#: ``(read path, format) -> available(device) -> "" | reason``.
_READERS: dict = {}

#: Kernel modules that register readers when imported. A module that fails to
#: import registers nothing, so its readers count as absent.
READER_MODULES = ("tnd.kernels.v4_index_score", "tnd.kernels.v4_sparse_attn_split",
                  "tnd.kernels.v4_flashmla_prefill")


def register_lane_reader(path: str, fmt: str, available) -> None:
    """Record that ``path`` reads lanes stored in ``fmt`` in place.
    ``available(device)`` returns ``""`` when the reader runs on ``device``, else
    the reason it does not (no Triton, not CUDA, ...)."""
    if fmt not in FORMATS:
        raise ValueError(f"reader {path}: unknown format {fmt!r}")
    _READERS[(str(path), str(fmt))] = available


def _load_readers() -> None:
    import importlib
    for mod in READER_MODULES:
        try:
            importlib.import_module(mod)
        except Exception:  # noqa: BLE001 -- a module that cannot import registers nothing
            pass


def reader_reason(path: str, fmt: str, device) -> str:
    """``""`` when ``path`` has a reader of ``fmt`` on ``device``, else why not."""
    _load_readers()
    fn = _READERS.get((path, fmt))
    if fn is None:
        return f"no {fmt} reader registered for read path {path}"
    try:
        why = fn(torch.device(device) if device is not None else None)
    except Exception as e:  # noqa: BLE001 -- an availability check that raises means absent
        why = f"{type(e).__name__}: {e}"
    return f"{path}: {why}" if why else ""


@dataclass(frozen=True)
class MeasuredSafe:
    """One (read path, format) pair whose end-to-end speed was measured not to lose.
    ``archs``: compute-capability majors it holds on (None: any GPU that has the
    reader). ``evidence``: where the measurement is."""
    path: str
    format: str
    evidence: str
    archs: tuple | None = None


#: (d). The next lane is one entry here plus the measurement it cites: a full-matrix
#: run in which the pair does not lose, every arm started together on the same cells.
#: ``archs``: the compute-capability majors that run was on (10: B200 is sm_100, B300
#: sm_103); on any other GPU the lane stays native until a run there is cited.
#:
#: Empty since 2026-11-17, so every lane is native. MXFP4 index keys (``index_score``,
#: ``index_gather``) were here for a few hours on a single-arm 1x B200 run (session
#: 2026-11-17-kv-cache-finish T4: pool +14.3 %, cells a-e +0.2 to +19.0 %). They came out
#: when a synchronized run showed the MXFP4 arm losing 30-40 % with 16 forward
#: out-of-memory events. That loss was NOT the keys: both arms of that run had the
#: chunk-graph worth rule on, and the worth rule alone reproduces it with native keys
#: (session 2026-11-17-kv-cache-round2 section 1.5). So the pair is unmeasured, not
#: measured unsafe. What it has, with every graph recorded and the stay set on: one
#: run (`r2_worth_off`), pool 1,217,152 against 1,091,840-1,098,752 tokens, cell b 631.4
#: against 617.1 / 631.1 out tok/s, 0 out-of-memory events. The pair goes back in with
#: a synchronized run of the kit arms `only_stay_keys` and `only_stay` on a B200 and a
#: B300 (started on 2026-11-17, not finished).
MEASURED_SAFE: dict = {}

#: Pairs that were measured, isolated from every other switch, and LOST: ``{(path,
#: format): the run}``. `safe_reason` reports the entry on the lane's startup line. A
#: pair leaves this table only together with the run that clears it, cited in
#: `MEASURED_SAFE`. Empty: no pair has such a run.
MEASURED_UNSAFE: dict = {}


def safe_reason(path: str, fmt: str, device) -> str:
    """``""`` when ``(path, fmt)`` is measured safe on ``device``, else why not."""
    m = MEASURED_SAFE.get((path, fmt))
    if m is None:
        lost = MEASURED_UNSAFE.get((path, fmt))
        if lost:
            return f"{fmt} measured NOT safe for read path {path} ({lost})"
        return f"{fmt} not measured safe for read path {path}"
    if m.archs is not None:
        dev = torch.device(device) if device is not None else None
        if dev is None or dev.type != "cuda" or not torch.cuda.is_available():
            return f"{path}/{fmt} measured safe only on sm_{m.archs} GPUs"
        major = torch.cuda.get_device_capability(dev)[0]
        if major not in m.archs:
            return f"{path}/{fmt} measured safe on sm_{m.archs}, this GPU is sm_{major}x"
    return ""


def lane_kind(name: str) -> str:
    """``entries_r4`` -> ``entries``: the kind `MODEL_LANES` and
    ``TND_KV_STORAGE_LANES`` name."""
    import re
    return re.sub(r"_r\d+$", "", name)


def stored_format(kind: str, declared: str, *, storage: str | None = None,
                  decided: dict | None = None, env=None) -> tuple[str, str]:
    """``(format, reason)`` a lane of ``kind`` whose model declares ``declared`` is
    allocated in. ``storage``: a mode that overrides ``TND_KV_STORAGE``.
    ``decided``: ``{kind: (format, reason)}`` from the load-time decision
    (`decide_lane_storage`); before it, an ``auto`` candidate is native with
    `AWAITING_PROBE`."""
    if not declared or declared == NATIVE:
        return NATIVE, ""
    mode = storage or kv_storage_mode(env)
    if mode == "native":
        return NATIVE, "TND_KV_STORAGE=native"
    if storage is None and kind not in kv_storage_lanes(env):
        return NATIVE, "TND_KV_STORAGE_LANES leaves it out"
    if mode == "model":
        return declared, ""
    if decided and kind in decided:
        return tuple(decided[kind])
    return NATIVE, AWAITING_PROBE


@dataclass(frozen=True)
class LaneDecision:
    """What `decide_lane_storage` chose for one lane, and the check that decided."""
    lane: str
    declared: str
    format: str
    why: str            # empty when compact; else the first failed check, "(b) ..."
    detected: str = ""
    samples: int = 0
    bytes_per_entry: int = 0

    def line(self) -> str:
        det = f", detected {self.detected} from {self.samples} entries" if self.detected else ""
        if self.format != NATIVE:
            return (f"KV lane {self.lane}: stored {self.format} ({self.bytes_per_entry} B/entry): "
                    f"declared {self.declared}{det}, readers in place, measured safe")
        return (f"KV lane {self.lane}: stored native ({self.bytes_per_entry} B/entry): {self.why}"
                f" [declared {self.declared or 'none'}{det}]")


def _declared_reason(lane: LaneSpec, env) -> str:
    """Check (a) and the ``TND_KV_STORAGE_LANES`` filter."""
    if not lane.declared or lane.declared == NATIVE:
        return "(a) the model declares no compact format" + (f" ({lane.reason})" if lane.reason
                                                            and lane.reason != AWAITING_PROBE
                                                            else "")
    if lane_kind(lane.name) not in kv_storage_lanes(env):
        return "TND_KV_STORAGE_LANES leaves it out"
    return ""


def _reader_reason(lane: LaneSpec, device) -> str:
    """Checks (c) and (d): known before any forward."""
    if not lane.readers:
        return "(c) the model names no read path for this lane"
    for p in lane.readers:
        why = reader_reason(p, lane.declared, device)
        if why:
            return f"(c) {why}"
    for p in lane.readers:
        why = safe_reason(p, lane.declared, device)
        if why:
            return f"(d) {why}"
    return ""


def _candidate(lane: LaneSpec) -> bool:
    """A lane the decision talks about: a kind that may leave the model dtype, or
    one with a declaration."""
    return bool(lane.declared) or lane_kind(lane.name) in MODEL_LANES


def decide_lane_storage(spec: CacheSpec, samples: dict | None, device, *, env=None,
                        assume_exact: bool = False) -> tuple[CacheSpec, list]:
    """The load-time decision of every lane's format (checks (a)-(d) above).

    ``samples``: ``{lane name: (values [N, W], rope)}`` the model's writers stored
    on a pool where the candidate lanes were native (the model's
    ``kv_lane_samples``). ``assume_exact``: skip (b) (auto-config's estimate before
    the load, which has no values yet; the built pool still runs (b)).

    Returns the spec with each candidate lane's ``format`` and ``reason`` set, and
    one `LaneDecision` per candidate lane. Under ``native`` and ``model`` the
    formats follow the mode and the decisions only record it. Lanes of one kind
    (``entries_r4``, ``entries_r128``) share one storage class, so a kind is compact
    only when every lane of it passes."""
    mode = kv_storage_mode(env)
    out: dict[str, tuple[str, str]] = {}
    info: dict[str, tuple[str, int]] = {}
    for ln in spec.lanes:
        if not _candidate(ln):
            continue
        if mode != "auto":
            fmt, why = stored_format(lane_kind(ln.name), ln.declared, storage=mode, env=env)
            out[ln.name] = (fmt, why or f"TND_KV_STORAGE={mode}")
            continue
        why = _declared_reason(ln, env)
        if not why and not assume_exact:
            got = (samples or {}).get(ln.name)
            if samples is None:
                why = "(b) no load-time probe ran (a fixed pool size: no values to check)"
            elif got is None or got[0].shape[0] == 0:
                why = "(b) no values to check: the probe wrote none to this lane"
            else:
                from tnd.kv_storage import detect_format
                vals, rope = got
                det, _ = detect_format(vals, (ln.declared,), rope=rope)
                info[ln.name] = (det, int(vals.reshape(-1, vals.shape[-1]).shape[0]))
                if det != ln.declared:
                    why = (f"(b) the values are not on the {ln.declared} grid "
                           f"(the probe found {det})")
        if not why:
            why = _reader_reason(ln, device)
        out[ln.name] = (ln.declared, "") if not why else (NATIVE, why)
    # one storage class per kind
    for name, (fmt, _) in list(out.items()):
        if fmt == NATIVE or mode != "auto":
            continue
        kind = lane_kind(name)
        bad = next((n for n, (f, _) in out.items() if lane_kind(n) == kind and f == NATIVE),
                   None)
        if bad is not None:
            out[name] = (NATIVE, f"lane {bad} of the same kind stays native ({out[bad][1]})")
    decisions = []
    for ln in spec.lanes:
        if ln.name not in out:
            continue
        fmt, why = out[ln.name]
        spec = spec.with_lane(ln.name, format=fmt, reason="" if fmt != NATIVE else why)
        det, n = info.get(ln.name, ("", 0))
        decisions.append(LaneDecision(ln.name, ln.declared, fmt, why, det, n,
                                      int(spec.lane(ln.name).bytes_per_entry)))
    return spec, decisions


def decided_formats(decisions) -> dict:
    """``{kind: (format, reason)}`` of a decision list, for a model's
    ``set_kv_lane_formats`` (one format per kind)."""
    out = {}
    for d in decisions:
        out[lane_kind(d.lane)] = (d.format, "" if d.format != NATIVE else d.why)
    return out


# ---- the families' declarations -----------------------------------------------

def dense_cache_spec(*, num_layers: int, num_kv_heads: int, head_dim: int, dtype,
                     kv_dtype=None) -> CacheSpec:
    """A dense model (Llama, Qwen, Mistral): keys and values of every layer,
    ``num_kv_heads x head_dim`` values a token each, in the model dtype. Under
    ``--kv-cache-dtype fp8_e4m3fn`` (``kv_dtype`` float8) both lanes are
    `ENGINE_FP8`, recorded as the engine's choice."""
    width = int(num_kv_heads) * int(head_dim)
    fp8 = kv_dtype is not None and kv_dtype != dtype and _elem(kv_dtype) == 1
    kw = dict(format=ENGINE_FP8, dtype=dtype,
              reason="engine choice: --kv-cache-dtype fp8_e4m3fn, lossy") if fp8 else dict(
                  format=NATIVE, dtype=kv_dtype if kv_dtype is not None else dtype)
    return CacheSpec("dense", (LaneSpec("keys", int(num_layers), width, **kw),
                               LaneSpec("values", int(num_layers), width, **kw)))


def mla_cache_spec(*, num_layers: int, kv_lora_rank: int, qk_rope_head_dim: int,
                   dtype) -> CacheSpec:
    """An MLA model (DeepSeek-V2/V3): one latent per layer and token,
    ``kv_lora_rank + qk_rope_head_dim`` values, in the model dtype."""
    return CacheSpec("mla", (LaneSpec("latent", int(num_layers),
                                      int(kv_lora_rank) + int(qk_rope_head_dim),
                                      dtype=dtype),))


def v4_cache_spec(*, n_window_rows: int, head_dim: int, rope_dim: int, ratio_counts: dict,
                  index_head_dims: dict, dtype=torch.bfloat16, window_format: str = NATIVE,
                  window_reason: str = "", window_space: str = "blocks",
                  state_space: str = "blocks",
                  hca_state_in_blocks: bool = False, index_format: str = NATIVE,
                  index_reason: str = "", index_mx4_copy: bool = False,
                  entries_format: str = NATIVE, entries_reason: str = "",
                  declared: dict | None = None, readers: dict | None = None) -> CacheSpec:
    """DeepSeek-V4's lanes. The arithmetic only: `V4ForCausalLM.kv_cache_spec`
    (from the built model) and `v4_cache_spec_from_config` (from the HF config,
    before the model exists) both call it with what they know, so the two
    cannot disagree.

    - ``window``: ``n_window_rows`` layers (the decoder layers plus the MTP
      block), one row of ``head_dim`` per token.
    - ``entries_r{r}``: the closed compressed entries of the layers at ratio r,
      one per r tokens.
    - ``state_r{r}``: the fp32 (m, l, acc) of the ``coff`` open entries per
      block (3 x coff rows). Per request slot for a non-overlap (HCA) ratio
      when the server declared its slots (``hca_state_in_blocks`` False).
    - ``index_keys``: the lightning indexer's keys (ratio-4 layers), one per 4
      tokens; ``index_state``: their open entries' fp32 state.
    - ``index_keys_mx4``: the MXFP4 copies the DeepGEMM decode score reads beside
      native keys (``index_mx4_copy``); absent when the keys ARE MXFP4.

    ``state_space``: the index space of the overlap (CSA) ``state_r{r}`` lane and
    of ``index_state``. ``"planes"`` keeps them on the window plane of each block
    instead of in every block (W6, state at resume points): a
    prefix hit resumes only at a block that still has its window plane, so that
    is the only place the state is read again. Needs ``window_space ==
    "planes"``.

    ``declared`` / ``readers``: ``{kind: format}`` / ``{kind: (read path, ...)}``
    for the kinds of `MODEL_LANES` (``LaneSpec.declared``, ``LaneSpec.readers``).
    """
    from dataclasses import replace as _replace
    from tnd.kernels.v4_compress import coff_for_ratio, is_overlap_ratio

    if state_space not in ("blocks", "planes"):
        raise ValueError(f"v4_cache_spec: state_space must be blocks or planes, got {state_space!r}")
    if state_space == "planes" and window_space != "planes":
        raise ValueError("v4_cache_spec: the compressor state goes on the window planes, so "
                         "state_space='planes' needs window_space='planes'")
    lanes = [LaneSpec("window", int(n_window_rows), int(head_dim), format=window_format,
                      space=window_space, rope=int(rope_dim), dtype=dtype,
                      reason=window_reason)]
    for r, layers in sorted(ratio_counts.items()):
        if not r or not layers:
            continue
        coff = coff_for_ratio(r)
        lanes.append(LaneSpec(f"entries_r{r}", int(layers), int(head_dim), ratio=int(r),
                              format=entries_format, reason=entries_reason,
                              rope=int(rope_dim), dtype=dtype,
                              note="reference: fp8 e4m3, block-64 UE8M0 scales, RoPE bf16"))
        if is_overlap_ratio(r):
            r_space = state_space
        else:
            r_space = "blocks" if hca_state_in_blocks else "requests"
        lanes.append(LaneSpec(f"state_r{r}", int(layers), int(head_dim), format=FP32,
                              space=r_space, ratio=0, fixed_entries=3 * coff))
        idx = index_head_dims.get(r)
        if idx:
            lanes.append(LaneSpec("index_keys", int(layers), int(idx), format=index_format,
                                  ratio=int(r), dtype=dtype, reason=index_reason))
            lanes.append(LaneSpec("index_state", int(layers), int(idx), format=FP32,
                                  space=r_space if is_overlap_ratio(r) else "blocks",
                                  ratio=0, fixed_entries=3 * coff))
            if index_mx4_copy and index_format != MXFP4:
                lanes.append(LaneSpec("index_keys_mx4", int(layers), int(idx), format=MXFP4,
                                      ratio=int(r),
                                      reason="copy for DeepGEMM beside native keys"))
    declared, readers = declared or {}, readers or {}
    lanes = [_replace(ln, declared=declared.get(lane_kind(ln.name), ""),
                      readers=tuple(readers.get(lane_kind(ln.name), ())))
             if lane_kind(ln.name) in MODEL_LANES else ln for ln in lanes]
    return CacheSpec("v4", tuple(lanes), model_owned=True)


# ---- from an HF config, before a model exists -----------------------------------

def _head_dim(cfg) -> int:
    return int(getattr(cfg, "head_dim", None)
               or cfg.hidden_size // cfg.num_attention_heads)


def dense_cache_spec_from_config(cfg, *, dtype, kv_dtype=None) -> CacheSpec:
    """`dense_cache_spec` from an HF config, resolving ``num_key_value_heads`` and
    ``head_dim`` the way `BaseModelRunner.__init__` does."""
    return dense_cache_spec(
        num_layers=cfg.num_hidden_layers,
        num_kv_heads=getattr(cfg, "num_key_value_heads", cfg.num_attention_heads),
        head_dim=getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads),
        dtype=dtype, kv_dtype=kv_dtype)


def mla_cache_spec_from_config(cfg, *, dtype, kv_lora_rank=None,
                               qk_rope_head_dim=None) -> CacheSpec:
    return mla_cache_spec(
        num_layers=cfg.num_hidden_layers,
        kv_lora_rank=kv_lora_rank if kv_lora_rank is not None else cfg.kv_lora_rank,
        qk_rope_head_dim=(qk_rope_head_dim if qk_rope_head_dim is not None
                          else getattr(cfg, "qk_rope_head_dim", 0)),
        dtype=dtype)


def declared_spec(model, config, *, block_size: int, num_layers: int, num_kv_heads: int,
                  head_dim: int, dtype, kv_dtype) -> CacheSpec:
    """The spec ``model`` declares (`kv_cache_spec`), else the family default from
    ``config``: MLA when the config has ``kv_lora_rank``, dense otherwise.
    ``num_kv_heads`` / ``head_dim`` are this rank's (tensor parallelism shards
    the KV heads)."""
    fn = getattr(model, "kv_cache_spec", None)
    if callable(fn):
        spec = fn(block_size, dtype=dtype, kv_dtype=kv_dtype, num_kv_heads=num_kv_heads,
                  head_dim=head_dim, num_layers=num_layers)
        if isinstance(spec, CacheSpec):
            return spec
    from tnd.kv_cache import v4_ratios_sliced
    if v4_ratios_sliced(config):
        # a DeepSeek-V4 config whose model object declares nothing (a stub)
        from tnd.models.deepseek_v4_runner import v4_cache_spec_from_config
        return v4_cache_spec_from_config(config, block_size)
    return family_default_spec(config, num_layers=num_layers, num_kv_heads=num_kv_heads,
                               head_dim=head_dim, dtype=dtype, kv_dtype=kv_dtype)


def family_default_spec(config, *, num_layers: int, num_kv_heads: int, head_dim: int,
                        dtype, kv_dtype=None) -> CacheSpec:
    """The default declaration of a model with no lanes of its own: MLA when the
    config has ``kv_lora_rank`` (one latent lane), dense otherwise (keys and
    values). Dense and MLA model classes return this from ``kv_cache_spec``."""
    kv_lora_rank = int(getattr(config, "kv_lora_rank", 0) or 0)
    if kv_lora_rank > 0:
        return mla_cache_spec(num_layers=num_layers, kv_lora_rank=kv_lora_rank,
                              qk_rope_head_dim=int(getattr(config, "qk_rope_head_dim", 0) or 0),
                              dtype=dtype)
    return dense_cache_spec(num_layers=num_layers, num_kv_heads=num_kv_heads,
                            head_dim=head_dim, dtype=dtype, kv_dtype=kv_dtype)


# ---- the window ring: a window layer keeps only its last window of KV -----------
#
# (W2 of the Hopper gpt-oss work.) gpt-oss has two layer classes: a "window layer" reads only the last
# ``sliding_window`` tokens (128), a "full layer" reads the whole context. With the
# ring on, the block pool holds the full layers' KV only, and each request owns a
# ring of R blocks for its window layers' KV, in a second, fixed pool of
# ``max_num_seqs x R`` blocks (`BlockManager::enable_window_ring`).

@dataclass(frozen=True)
class WindowRingLayout:
    """Which layers keep a window ring, from the checkpoint's config.json.

    ``window``: W, the tokens a window layer's query reads (``sliding_window``).
    ``window_layers`` / ``full_layers``: the layer indices of each class, ascending.
    ``step_tokens``: S, the most tokens one step writes for a request (1: decode;
    gpt-oss has no speculative verify row)."""
    window: int
    window_layers: tuple
    full_layers: tuple
    step_tokens: int = 1

    @property
    def num_layers(self) -> int:
        return len(self.window_layers) + len(self.full_layers)

    def ring_blocks(self, block_size: int) -> int:
        """R = ceil((W + S - 2) / B) + 1, the fewest blocks that hold the W + S - 1
        tokens a step reads wherever they fall against block edges. The same formula
        as `BlockManager::enable_window_ring` (block_manager.cpp); the engine returns
        its own R and the caller checks the two agree."""
        span = self.window + self.step_tokens - 2
        return -(-span // int(block_size)) + 1

    def refill_blocks(self, block_size: int) -> int:
        """Blocks of a prefix hit the engine runs again to refill an empty ring:
        ``ceil(N * (W - 1) / B)``, N = window layers. A window layer's KV is exact only
        from ``N - 1`` windows after the restart, because each window layer before it
        reads one window of the restart's missing past. gpt-oss-120b (N=18, W=128,
        B=16): 143 blocks, 2,288 tokens. The same formula as
        `BlockManager::enable_window_ring` (`window_ring_refill_blocks`)."""
        span = len(self.window_layers) * (self.window - 1)
        return -(-span // int(block_size))

    def prefix_caching_note(self, block_size: int) -> str:
        """The `auto-config: prefix caching = on -- ...` reason with the ring on."""
        n = self.refill_blocks(block_size)
        return (f"the window KV ring re-prefills the last {n * int(block_size)} tokens of "
                f"each hit ({n} blocks) to refill the ring")

    def kv_index(self, layer_idx: int) -> int:
        """The layer's index inside its own class's cache: the window pool for a
        window layer, the block pool for a full layer."""
        if layer_idx in self.window_layers:
            return self.window_layers.index(layer_idx)
        return self.full_layers.index(layer_idx)

    def ring_pool_bytes(self, max_seqs: int, block_size: int, token_layer_bytes: int) -> int:
        """Bytes of the window pool: ``max_seqs x R`` blocks of every window layer.
        ``token_layer_bytes``: K and V of one token in one layer."""
        return (int(max_seqs) * self.ring_blocks(block_size) * int(block_size)
                * len(self.window_layers) * int(token_layer_bytes))

    def describe(self, block_size: int) -> str:
        return (f"W={self.window}, R={self.ring_blocks(block_size)} blocks per request -- "
                f"{len(self.window_layers)} of {self.num_layers} layers are sliding-window "
                f"(config.json)")


def _is_gpt_oss(cfg) -> bool:
    archs = getattr(cfg, "architectures", None) or ()
    return (getattr(cfg, "model_type", None) == "gpt_oss"
            or "GptOssForCausalLM" in archs)


def fp8_kv_refusal(cfg, *, ngram_spec_tokens: int = 0) -> str | None:
    """Why ``--kv-cache-dtype fp8_e4m3fn`` cannot serve this model or flag set, else None.

    Both cases used to fail late, on the first request that reached the kernel. They are
    refused at startup instead (`tnd.serve` before the weights load, and
    `BaseModelRunner.__init__` for a caller that builds a runner directly).

    - gpt-oss (attention sink): its sink kernels (FlashInfer's
      ``BatchAttentionWithAttentionSinkWrapper`` and the native decode op) take no per-call
      k/v scales. ``FlashInferPrefillRunner`` raises ``NotImplementedError`` for
      ``sink_window_left`` with fp8 KV (`flashinfer_attention.py:835`) and
      `decode_attention_cuda` raises for a sink over an fp8 cache (`attention.py:329`).
    - n-gram speculative decoding: the verify step reads the quantized cache through the
      paged-prefill runner. No parity test covers that read, and the verify CUDA graph
      bakes the scalar scales with no recapture. Before the fp8 paged-prefill runner
      attached (2026-11-22) this flag silently disabled itself under fp8.
    """
    if _is_gpt_oss(cfg):
        return ("--kv-cache-dtype fp8_e4m3fn does not serve gpt-oss: its attention-sink "
                "kernels take no per-call k/v scales (flashinfer_attention.py:835, "
                "attention.py:329). Serve it with --kv-cache-dtype auto.")
    if ngram_spec_tokens > 0:
        return ("--kv-cache-dtype fp8_e4m3fn with --ngram-speculative is not supported: the "
                "verify step would read the quantized cache through paged prefill, a "
                "combination no parity test covers. Drop one of the two flags.")
    return None


WINDOW_RING_SWITCH = "TND_GPT_OSS_WINDOW_RING"


def window_ring_switched_off() -> bool:
    """Whether `TND_GPT_OSS_WINDOW_RING=0` turns the window ring off. Unset, or any other
    value, keeps it on. This is the one place the switch is read.

    An A/B override for a GPU run, never set by auto-config or a benchmark contract: with
    it, a gpt-oss window layer keeps its full KV in the block pool, as every layer did
    before the ring. The model, the pool sizers and the engine all take the ring from
    `window_ring_layout`, so the one switch moves them together. The KV bytes per token
    double (73,728 B on gpt-oss-120b, against 36,864 B with the ring) and no prefix hit
    is refilled. Decode graphs capture either way (`gpt_oss.GraphRingBuffers` carries the
    ring's rows into a replay)."""
    return os.environ.get(WINDOW_RING_SWITCH, "") == "0"


def window_ring_layout(cfg, *, switch: bool = True) -> WindowRingLayout | None:
    """The window ring layout of a gpt-oss config, else None (every other model).

    The layer classes come from ``layer_types`` (``sliding_attention`` /
    ``full_attention``); a config without it gets gpt-oss's own default, window on
    the even layers (the rule `tnd.models.gpt_oss.window_left_of` follows). None
    also when the config has no window (``sliding_window`` unset or 0), no window
    layer, or no full layer: then one pool serves every layer, as before. None as
    well under `window_ring_switched_off`; ``switch=False`` ignores that switch and
    says what the config alone gives (the model's start line reads both)."""
    if cfg is None or not _is_gpt_oss(cfg):
        return None
    if switch and window_ring_switched_off():
        return None
    window = int(getattr(cfg, "sliding_window", 0) or 0)
    n = int(getattr(cfg, "num_hidden_layers", 0) or 0)
    if window <= 0 or n <= 0:
        return None
    types = getattr(cfg, "layer_types", None)
    kinds = (list(types[:n]) if types else
             ["sliding_attention" if i % 2 == 0 else "full_attention" for i in range(n)])
    win = tuple(i for i, k in enumerate(kinds) if k == "sliding_attention")
    full = tuple(i for i, k in enumerate(kinds) if k == "full_attention")
    if len(win) + len(full) != n or not win or not full:
        return None
    return WindowRingLayout(window=window, window_layers=win, full_layers=full)


def window_ring_cache_spec(layout: WindowRingLayout, *, num_kv_heads: int, head_dim: int,
                           dtype, kv_dtype=None) -> CacheSpec:
    """A dense model with a window ring: keys and values of the FULL layers in the
    block pool (``blocks``), and the window layers' keys and values in the ring pool,
    a store per request (``requests``: 0 bytes per block). So `bytes_per_block`, the
    number every pool sizer divides by, counts the full layers only."""
    base = dense_cache_spec(num_layers=len(layout.full_layers), num_kv_heads=num_kv_heads,
                            head_dim=head_dim, dtype=dtype, kv_dtype=kv_dtype)
    width = int(num_kv_heads) * int(head_dim)
    kw = dict(format=base.lanes[0].format, dtype=base.lanes[0].dtype,
              reason=f"window ring: the last {layout.window} tokens, R blocks per request")
    ring = (LaneSpec("window_keys", len(layout.window_layers), width, space="requests", **kw),
            LaneSpec("window_values", len(layout.window_layers), width, space="requests", **kw))
    return CacheSpec("dense", base.lanes + ring)
