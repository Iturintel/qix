"""DeepSeek-V4 sparse prefill through FlashMLA's SM100 kernel.

WHAT THE KERNEL COMPUTES. ``torch.ops.tnd_paged.flashmla_sparse_prefill`` is
FlashMLA's head-64 sparse-attention forward for Blackwell, vendored under
``csrc/attention/flashmla_sm100/`` (MIT). For query row ``t`` and head ``h`` it
attends the rows of ONE bf16 key table ``kv [N, 1, 512]`` named by
``indices[t, 0, :topk_length[t]]`` (an id below 0 or at/after ``N`` is skipped),
value equal to key, with ``exp(sink[h])`` added to the softmax denominator. A
row with nothing to attend comes out as zeros. That is the function
``v4_sparse_attn_split.sparse_attn_2src`` computes.

WHY THIS MODULE EXISTS. ``sparse_attn_2src`` reads TWO tables in place. FlashMLA
reads one. So the prefill roads build one table, the workspace, and one index
list into it:

  * fresh prompt (``V4Attention.forward``, start 0): the workspace is the
    prompt's own kv followed by its compressed entries (``attend_tables``);
  * chunk 2+ (``V4Attention._chunk_attend``, start ``p``, ``s`` rows):
    ``gather_workspace`` copies the window rows of positions
    ``p - min(p, 127) .. p + s - 1`` (by slot, dequantised when the window
    arena is fp8), then the compressed entries ``0 .. (p + s) // ratio - 1`` (by
    flat id), into one bf16 table (``attend_arenas``).

``combine_indices`` turns the window list and the entry list into the kernel's
form. Per row: the valid ids first (entry ids shifted past the window rows),
``-1`` after, and ``topk_length`` = how many are valid, so the kernel stops at
the last 64-key block that holds one. The width is padded to a multiple of 128:
640 on a CSA layer (128 window + 512 selected), ``round_up(128 + n_ent, 128)`` on
an HCA layer, 128 on a sliding-window-only layer.

WHEN IT RUNS. ``enabled(q)`` is True only when all five hold:

  1. ``TND_V4_FLASHMLA_PREFILL`` is unset or ``1`` (default on since #871;
     ``=0`` turns it off; see ``requested``);
  2. the op is registered, i.e. ``libtnd_paged_cuda.so`` was built with
     ``-DTND_FLASHMLA_SM100=ON`` on CUDA >= 12.9 (in CI only the cu130 builds
     can);
  3. ``q`` is on a compute-capability 10.x device (B200, B300);
  4. ``q`` is bf16 ``[T, 64, 512]`` (DeepSeek-V4 with all 64 heads on the rank);
  5. the start-up probe passed on this device and head count (`probe`)
     FlashMLA launched, matched ``sparse_attn_2src`` within `PROBE_MAX_REL_ERR`
     and was faster at `PROBE_SHAPE`.

Otherwise the caller runs ``sparse_attn_2src``, the road it ran before. The
decision is logged once per distinct outcome, for example::

    V4 FlashMLA sparse prefill: on (sm_103, tnd_paged::flashmla_sparse_prefill, start-up
      probe at 2048 rows x 64 heads: faster than the Triton kernel (...), rel err ...,
      flashmla ... ms, triton ... ms, max err ...)
    V4 FlashMLA sparse prefill: off (TND_V4_FLASHMLA_PREFILL is not 1)

Decode never comes here: it keeps ``sparse_attn_2src``.

GRAPH CAPTURE. Every function on the CUDA path is launches only: no ``.item()``,
no host read of a device tensor, every shape from tensor metadata. So
``_ChunkGraphs`` can capture the chunk road with this path on.

The torch twins (``gather_workspace_torch``, ``combine_indices_torch``,
``sparse_prefill_torch``) are the CPU oracles. The gather and combine fall back
to them off-CUDA or without Triton.
"""
from __future__ import annotations

import logging
import os

import torch

from tnd.kernels.v4_compress_prefill import param_f32
from tnd.kernels.v4_sparse_attn_split import (_dequant_window_torch,
                                              sparse_attn_2src_torch)

__all__ = [
    "ENV_FLAG", "EntryPrefix", "HAVE_TRITON", "attend_arenas", "attend_tables",
    "combine_indices", "combine_indices_torch", "decide", "enabled",
    "gather_workspace", "gather_workspace_torch", "pad_heads", "padded_topk", "pick", "probe",
    "requested", "reset", "sparse_prefill", "sparse_prefill_torch",
]

logger = logging.getLogger(__name__)

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:                                     # pragma: no cover
    triton = None
    tl = None
    HAVE_TRITON = False

ENV_FLAG = "TND_V4_FLASHMLA_PREFILL"
#: ``1``: the kernel's fp8 epilogue writes `wo_a`'s FP8 input (`sparse_prefill(rope_fp8=)`),
#: so the o path skips `heads_rope_fp8_dg`. Default OFF until the prompt window and the
#: contract measure it; then the default flips and this stays an override.
ENV_FP8_OUT = "TND_V4_FLASHMLA_FP8_OUT"
#: Megabytes of gather workspace a single prefill attention call may build
#: before this road hands back to ``sparse_attn_2src``. Unset or 0 = no ceiling,
#: which is what every run before 2026-10-15 did.
ENV_WS_MAX_MB = "TND_V4_PREFILL_WS_MAX_MB"
OP_NAME = "flashmla_sparse_prefill"
HEADS = 64            # the vendored kernel is FlashMLA's head-64 one
HEAD_DIM = 512        # d_qk == d_v == 512: DeepSeek-V4's latent, rotated dims included
TOPK_ALIGN = 128      # index-list width granule; the kernel needs a multiple of 64, >= 128


def requested() -> bool:
    """``TND_V4_FLASHMLA_PREFILL``, DEFAULT ON since 2026-10-13: +10 % c64 prompt
    tok/s on a B300 (6,095 -> 6,710). It still runs only where the op is built
    and the GPU is sm_100/sm_103 (the checks below); elsewhere the Triton
    prefill attention serves, as before. ``TND_V4_FLASHMLA_PREFILL=0`` turns it
    off. Read on every call, like the other V4 switches."""
    return os.environ.get(ENV_FLAG, "1") == "1"


class EntryPrefix:
    """The entry list of a layer that does not select, before anyone builds it.

    Row ``t`` attends entries ``0 .. nv[t] - 1`` of its own sequence. They sit at
    ``row_off[t] + j`` in the step's entry table (``row_off`` None means 0: one
    sequence, the chunk road). ``width`` is the built list's width (the chunk's
    entry count, or the widest segment's on the ragged road).

    The built form is two int64 ``[rows, width]`` lists, ``(sel, ent_flat)``:
    ``sel[t, j] = row_off[t] + j`` for ``j < nv[t]``, ``-1`` after, and ``ent_flat``
    the entry arena's row of each. At 16,384 rows and 8,192 entries (a 1M-token
    context at ratio 128) they are 2 GiB of prompt-step transient, the whole growth
    of the startup reserve with depth. FlashMLA's
    prefill reads the prefix as it is (`combine_indices`), so on sm_100 they are
    never built. Every other reader calls `lists()`: ``build`` makes them once and
    caches them where the old code did."""

    __slots__ = ("nv", "row_off", "width", "_build")

    def __init__(self, nv: torch.Tensor, row_off: torch.Tensor | None, width: int, build):
        self.nv, self.row_off, self.width, self._build = nv, row_off, int(width), build

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.nv.shape[0]), self.width)

    def lists(self) -> tuple[torch.Tensor, torch.Tensor]:
        """``(sel, ent_flat)``, built by the road that made this prefix."""
        return self._build()

    def ids(self) -> torch.Tensor:
        """``sel`` alone, from the prefix (no ``ent_flat``): the CPU oracle's input."""
        j = torch.arange(self.width, device=self.nv.device).view(1, -1)
        off = (self.row_off.view(-1, 1) if self.row_off is not None
               else torch.zeros(1, 1, dtype=torch.long, device=self.nv.device))
        return torch.where(j < self.nv.view(-1, 1), j + off, torch.full_like(j + off, -1))


def padded_topk(k: int) -> int:
    """Index-list width for ``k`` candidate keys: a multiple of 128, at least 128.

    The kernel walks the list 64 keys at a time and always takes at least two
    steps, so it needs a multiple of 64 that is at least 128. Rounding to 128
    gives the three V4 layer types 128 (window only), 640 (CSA) and
    ``round_up(128 + n_ent, 128)`` (HCA).
    """
    return max(TOPK_ALIGN, -(-int(k) // TOPK_ALIGN) * TOPK_ALIGN)


def combine_block(K: int) -> int:
    """`_combine_kernel`'s ``B1`` / ``B2`` (constexprs) for a list of ``K`` ids a row: ``K``
    rounded up to a power of two, 1 for none. `tnd.kernels.v4_variant_warm` compiles each
    ``B2`` a served step can reach before the server is ready."""
    return 1 << (max(int(K), 1) - 1).bit_length()


# ---------------------------------------------------------------------------
# the decision: flag, op, device, shape -- probed once, logged once

_PROBE: dict = {}
_LOGGED: set = set()
_LOGGED_BAD: set = set()


def reset() -> None:
    """Forget the cached probe and the logged decisions. For tests, and for a
    process that loads ``libtnd_paged_cuda.so`` after its first prefill."""
    _PROBE.clear()
    _LOGGED.clear()


def _op_registered() -> bool:
    # tnd.sampler loads libtnd_paged_cuda.so (the same import models/bert.py
    # makes for its own op probe); without it a standalone script would see no
    # tnd_paged ops at all.
    try:
        import tnd.sampler  # noqa: F401
    except Exception:
        pass
    try:
        return hasattr(torch.ops.tnd_paged, OP_NAME)
    except Exception:
        return False


def fp8_out_built() -> bool:
    """Whether the built op carries the fp8 epilogue: its schema has ``rope_freqs``.
    A ``.so`` older than this Python keeps the bf16 output + `heads_rope_fp8_dg`."""
    if "fp8_out" not in _PROBE:
        try:
            args = getattr(torch.ops.tnd_paged, OP_NAME).default._schema.arguments
            _PROBE["fp8_out"] = any(a.name == "rope_freqs" for a in args)
        except Exception:
            _PROBE["fp8_out"] = False
    return _PROBE["fp8_out"]


def ws_budget_bytes() -> int:
    """The workspace ceiling in bytes, or 0 for "no ceiling".

    Read per call rather than cached: an operator who raises the ceiling
    between two requests gets the new one, and a test can set it without
    reloading the module. A value that is not a non-negative number is ignored
    with a warning -- a typo must not silently disable FlashMLA."""
    raw = (os.environ.get(ENV_WS_MAX_MB) or "").strip()
    if not raw:
        return 0
    try:
        mb = float(raw)
    except ValueError:
        mb = -1.0
    if mb < 0 or mb != mb:
        if raw not in _LOGGED_BAD:
            _LOGGED_BAD.add(raw)
            logger.warning("%s=%r is not a non-negative number of megabytes; "
                           "ignoring it (no workspace ceiling)", ENV_WS_MAX_MB, raw)
        return 0
    return int(mb * (1 << 20))


def ws_refusal(rows: int, q: torch.Tensor) -> str | None:
    """Why the ceiling refuses a workspace of ``rows`` keys, or None to allow it.

    This is the one judgement about COST rather than correctness, which is why
    it lives beside ``decide`` instead of inside it: ``decide`` answers "can
    the kernel compute this call", and that answer does not depend on how much
    the operator is willing to spend. Pure, and free of CUDA, so it is tested
    on any host."""
    budget = ws_budget_bytes()
    if not budget:
        return None
    need = workspace_bytes(rows, q)
    if need <= budget:
        return None
    return (f"the gather workspace would be {need / (1 << 20):.0f} MiB "
            f"({rows} keys x {q.shape[-1]} x {q.element_size()} B), over the "
            f"{ENV_WS_MAX_MB}={budget / (1 << 20):.0f} MiB ceiling; "
            f"sparse_attn_2src reads the two arenas in place instead")


def workspace_bytes(rows: int, q: torch.Tensor) -> int:
    """Bytes ``gather_workspace`` allocates for ``rows`` keys of ``q``'s latent
    width, in ``q``'s dtype -- the one tensor this road builds that
    ``sparse_attn_2src`` does not.

    ``rows`` is the window span plus the visible compressed entries, both known
    from tensor SHAPES, so this never reads device memory and stays safe under
    CUDA-graph capture."""
    return int(max(0, rows)) * int(q.shape[-1]) * q.element_size()


# ---------------------------------------------------------------------------
# the start-up probe: FlashMLA must launch, match and be faster before it serves
#
# WHY. Before this probe, `decide` turned FlashMLA on for every
# compute-capability 10.x GPU where the op was registered. Nothing checked that
# the op's output matched the Triton kernel it replaces (`sparse_attn_2src`) on
# THIS card and THIS build, or that it was faster here. The probe runs both once
# per process, device and head count, at one representative shape, and keeps
# `sparse_attn_2src` unless FlashMLA (1) launches, (2) matches and (3) is faster.
#
# WHERE IT RUNS. `V4ForCausalLM._calibrate_flashmla_prefill`
# (`models/deepseek_v4_runner.py`) calls `enabled` on a one-row query, so the
# decision is probed and logged with the other V4 start-up calibrations, outside
# any capture, before a graph records the choice. `decide` runs it lazily on the first prefill of a device that was never
# probed (a script, the V4.1 reference model); inside a CUDA-graph capture it does
# not run (it synchronises and times), so an unprobed device keeps Triton there and
# nothing is cached.

#: The probe's shape: ``(rows, window keys, selected entries)``. A CSA layer's
#: fresh-prompt call: 2,048 query rows, each attending the 128 positions before it
#: (the sliding window) and 512 of ``rows // 4`` compressed entries (ratio 4).
#: UNMEASURED: that this one shape ranks the two kernels as the served chunks
#: (up to 16,384 rows, HCA and window-only layers too) would. The P5 number
#: (24 ms FlashMLA against 175 ms Triton on an 8,192-row chunk,
#:) says the ranking held there.
#: UNMEASURED: the probe runs `attend_tables` on bf16 tables (the fresh-prompt
#: road) only. The same cached decision also gates `attend_arenas` (chunk 2 and
#: later: fp8 window arena, FP8 entry pages, `gather_workspace` dequantisation)
#: and the ``rope_fp8`` epilogue (``TND_V4_FLASHMLA_FP8_OUT``, off by default);
#: neither road's correctness nor speed is checked here.
PROBE_SHAPE = (2048, 128, 512)
#: Largest relative L2 error ``|fm - tri| / |tri|`` the probe accepts. The two
#: kernels compute the same function with a different reduction order (FlashMLA's
#: 64-key blocks and online-softmax rescale against `sparse_attn_2src`'s split
#: tiles) and both round the probabilities to bf16 before the value product, so
#: they differ by bf16 rounding, not by zero. 2e-2 is the bar
#: `tests/test_v4_flashmla_prefill_gpu.py` holds the op to against the same Triton
#: kernel. UNMEASURED on a card through this probe until the B200 run.
PROBE_MAX_REL_ERR = 2e-2
#: Timed calls per kernel, after one warm-up call (`tnd.gpu_timing.gpu_ms`).
#: UNMEASURED: one sample of 5 calls; when the two kernels are close, timing noise
#: can make ranks or restarts choose differently. The logged line names the device
#: (``cuda:<i>``) so a disagreement between ranks shows in the log.
PROBE_CALLS = 5


def pick(launched: bool, finite: bool, rel_err: float, fm_ms: float, tri_ms: float,
         launch_error: str = "", tol: float = PROBE_MAX_REL_ERR) -> tuple[bool, str]:
    """``(use_flashmla, reason)`` from the probe's numbers. FlashMLA only when it
    launched, gave a finite output within ``tol`` of `sparse_attn_2src`, and took
    less device time. Pure: tested on any host."""
    if not launched:
        return False, f"FlashMLA did not launch ({launch_error or 'unknown error'})"
    if not finite:
        return False, "FlashMLA gave a non-finite output"
    if not rel_err <= tol:
        return False, f"FlashMLA differs from the Triton kernel by {rel_err:.3g} > {tol:g}"
    if not fm_ms < tri_ms:
        return False, "FlashMLA is not faster than the Triton kernel"
    return True, f"faster than the Triton kernel ({tri_ms / fm_ms:.2f}x)"


def _probe_inputs(device, heads: int) -> dict:
    """Synthetic inputs at `PROBE_SHAPE`: the prompt's kv as table 1, its
    compressed entries as table 2, a causal sliding window and random selected
    entries per row. Seeded, so every rank and every start probes the same data."""
    rows, win, sel = PROBE_SHAPE
    n_ent = max(sel, rows // 4)
    g = torch.Generator(device=device).manual_seed(0)
    q = torch.randn(rows, heads, HEAD_DIM, device=device, generator=g).bfloat16()
    tab1 = (torch.randn(rows, HEAD_DIM, device=device, generator=g) * 0.5).bfloat16()
    tab2 = (torch.randn(n_ent, HEAD_DIM, device=device, generator=g) * 0.5).bfloat16()
    t = torch.arange(rows, device=device).view(-1, 1)
    w = t - torch.arange(win, device=device).view(1, -1)          # positions t, t-1, ...
    i1 = torch.where(w >= 0, w, torch.full_like(w, -1))
    i2 = torch.randint(0, n_ent, (rows, sel), device=device, generator=g)
    sink = torch.randn(heads, device=device, generator=g)
    return {"q": q, "tab1": tab1, "i1": i1, "tab2": tab2, "i2": i2, "sink": sink,
            "scale": HEAD_DIM ** -0.5}


def _run_flashmla(x: dict) -> torch.Tensor:
    return attend_tables(x["q"], x["tab1"], x["i1"], x["tab2"], x["i2"], x["sink"], x["scale"])


def _run_triton(x: dict) -> torch.Tensor:
    from tnd.kernels.v4_sparse_attn_split import sparse_attn_2src
    return sparse_attn_2src(x["q"], x["tab1"], x["i1"], x["tab2"], x["i2"], x["sink"], x["scale"])


def _sync(device) -> None:
    torch.cuda.synchronize(device)


def _device_scope(idx: int):
    """Make ``cuda:idx`` the current device while probing: `gpu_ms` records its
    events on the current stream and Triton launches on the current device, so a
    process that drives several devices must not probe on whichever is current."""
    return torch.cuda.device(idx)


def _time_ms(run) -> float:
    """Device ms per call: one warm-up call, then `PROBE_CALLS` calls between two
    CUDA events behind a pre-roll (`tnd.gpu_timing.gpu_ms`)."""
    from tnd.gpu_timing import gpu_ms
    return float(gpu_ms(run, PROBE_CALLS).ms)


def _measure(device, heads: int) -> tuple[bool, str, dict]:
    """Run both kernels at `PROBE_SHAPE`, compare, time, `pick`. Returns
    ``(use_flashmla, reason, numbers)``; ``numbers`` holds what was measured
    (``flashmla_ms``, ``triton_ms``, ``max_err``, ``rel_err``).

    A failed FlashMLA launch leaves the Triton kernel chosen. try/except catches
    a launch that RAISES (a missing kernel image, a bad argument, an allocation
    failure). It cannot undo a STICKY CUDA error (an illegal address inside the
    kernel): that poisons the CUDA context, and every later call in the process
    fails whichever kernel it picks. The synchronize inside the try makes such an
    error surface here, at start-up, under this probe's name."""
    x = _probe_inputs(device, heads)
    nums: dict = {}
    with torch.inference_mode():
        tri = _run_triton(x)
        _sync(device)
        try:
            got = _run_flashmla(x)
            _sync(device)
        except Exception as e:  # noqa: BLE001 -- any launch failure keeps Triton
            on, why = pick(False, False, float("inf"), 0.0, 0.0,
                           launch_error=f"{type(e).__name__}: {e}")
            return on, why, nums
        d = got.float() - tri.float()
        finite = bool(torch.isfinite(got.float()).all())
        if finite:
            nums["rel_err"] = float(d.norm() / tri.float().norm().clamp(min=1e-30))
            nums["max_err"] = float(d.abs().max())
        rel = nums.get("rel_err", float("inf"))
        nums["triton_ms"] = _time_ms(lambda: _run_triton(x))
        try:
            nums["flashmla_ms"] = _time_ms(lambda: _run_flashmla(x))
        except Exception as e:  # noqa: BLE001 -- failed while timed: keep Triton
            on, why = pick(False, False, rel, 0.0, nums["triton_ms"],
                           launch_error=f"{type(e).__name__} while timed: {e}")
            return on, why, nums
    on, why = pick(True, finite, rel, nums["flashmla_ms"], nums["triton_ms"])
    return on, why, nums


def _fmt(nums: dict, key: str, unit: str = "") -> str:
    v = nums.get(key)
    return "n/a" if v is None else (f"{v:.3f}{unit}" if unit else f"{v:.3g}")


def probe(device, heads: int = HEADS) -> tuple[bool, str]:
    """``(use_flashmla, reason)`` for ``device`` at ``heads`` query heads, measured
    once per process, device and head count (`_measure`) and cached in `_PROBE`.
    The reason ends ``flashmla <t> ms, triton <t> ms, max err <e>``; `enabled`
    logs it in its one ``V4 FlashMLA sparse prefill: on|off (...)`` line. A
    measurement that raises (out of memory, no Triton) keeps the Triton kernel,
    with the error as the reason."""
    dev = torch.device(device)
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    key = ("flashmla", idx, int(heads))
    if key not in _PROBE:
        nums: dict = {}
        try:
            with _device_scope(idx):
                on, why, nums = _measure(torch.device("cuda", idx), int(heads))
        except Exception as e:  # noqa: BLE001 -- the probe never stops a start
            on, why = False, f"the start-up probe failed ({type(e).__name__}: {e})"
        _PROBE[key] = (on, (f"start-up probe on cuda:{idx} at {PROBE_SHAPE[0]} rows x {int(heads)} heads: "
                            f"{why}, rel err {_fmt(nums, 'rel_err')}, "
                            f"flashmla {_fmt(nums, 'flashmla_ms', ' ms')}, "
                            f"triton {_fmt(nums, 'triton_ms', ' ms')}, "
                            f"max err {_fmt(nums, 'max_err')}"))
    return _PROBE[key]


def _capturing() -> bool:
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


def decide(q: torch.Tensor) -> tuple[bool, str]:
    """``(use_flashmla, reason)`` for this query. No logging; see ``enabled``."""
    if not requested():
        return False, f"{ENV_FLAG} is not 1"
    if "op" not in _PROBE:
        _PROBE["op"] = _op_registered()
    if not _PROBE["op"]:
        return False, (f"tnd_paged::{OP_NAME} is not registered: libtnd_paged_cuda.so "
                       f"was built without TND_FLASHMLA_SM100 (it needs CUDA >= 12.9 "
                       f"and 100/103 in the arch scope)")
    if not q.is_cuda:
        return False, "the query is not on a CUDA device"
    dev = q.device.index if q.device.index is not None else torch.cuda.current_device()
    if ("arch", dev) not in _PROBE:
        major, minor = torch.cuda.get_device_capability(dev)
        _PROBE[("arch", dev)] = (major == 10, f"sm_{major}{minor}")
    arch_ok, arch = _PROBE[("arch", dev)]
    if not arch_ok:
        return False, (f"{arch}: the kernel is one sm_100f cubin, for compute "
                       f"capability 10.x only")
    if q.dtype != torch.bfloat16:
        return False, f"the query is {q.dtype}; the kernel takes bfloat16"
    if q.dim() != 3 or not (1 <= q.shape[1] <= HEADS) or q.shape[2] != HEAD_DIM:
        tail = ", ".join(str(d) for d in q.shape[1:])
        return False, (f"the query is [*, {tail}]; the kernel takes [*, {HEADS}, {HEAD_DIM}] "
                       f"(fewer heads are padded up to {HEADS})")
    res = _PROBE.get(("flashmla", dev, int(q.shape[1])))
    if res is None:
        if _capturing():
            # the probe synchronises and times; a capture cannot hold that. Not
            # cached: the first eager call (or `_calibrate_kernels`) still probes.
            return False, (f"{arch}: the start-up probe has not run on this device; a "
                           f"CUDA-graph capture keeps sparse_attn_2src")
        res = probe(torch.device("cuda", dev), int(q.shape[1]))
    fast, probed = res
    if not fast:
        return False, f"{arch}, tnd_paged::{OP_NAME}, {probed}"
    if q.shape[1] != HEADS:
        return True, (f"{arch}, tnd_paged::{OP_NAME}, {q.shape[1]} of {HEADS} heads: the query "
                      f"is zero-padded to {HEADS} (tensor parallel), the pad heads' output "
                      f"dropped; {probed}")
    return True, f"{arch}, tnd_paged::{OP_NAME}, {probed}"


def enabled(q: torch.Tensor, ws_rows: int | None = None) -> bool:
    """True when the prefill roads should run FlashMLA for ``q``; False sends
    them to ``sparse_attn_2src``. Logs ``V4 FlashMLA sparse prefill: on|off
    (reason)`` the first time each outcome is seen: a warning when an explicit
    ``TND_V4_FLASHMLA_PREFILL=1`` could not be honoured, info otherwise.

    ``ws_rows`` is how many keys the workspace would hold (window span +
    visible entries). Pass it and the call is also measured against
    ``TND_V4_PREFILL_WS_MAX_MB``; omit it and only correctness gates apply."""
    on, why = decide(q)
    key = None
    if on and ws_rows is not None:
        refused = ws_refusal(ws_rows, q)
        if refused is not None:
            # Log once for "over the ceiling", not once per distinct row
            # count: a run meets many chunk widths and each would otherwise
            # add a line that says the same thing.
            on, why, key = False, refused, "workspace over the ceiling"
    if (on, key or why) not in _LOGGED:
        _LOGGED.add((on, key or why))
        asked = os.environ.get(ENV_FLAG) == "1"
        logger.log(logging.WARNING if asked and not on else logging.INFO,
                   "V4 FlashMLA sparse prefill: %s (%s)", "on" if on else "off", why)
    return on


# ---------------------------------------------------------------------------
# torch twins: the CPU oracles and the fallbacks

def _take_rows(tab: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """``tab[idx]``. CPU torch 2.8 cannot index a float8 tensor (`index_cpu` is not
    implemented for ``Float8_e4m3fn``), so an fp8 table is indexed as its uint8 bytes."""
    if tab.dtype == torch.float8_e4m3fn:
        return tab.view(torch.uint8)[idx].view(torch.float8_e4m3fn)
    return tab[idx]


def _rows_torch(tab: torch.Tensor, rows: torch.Tensor, dtype: torch.dtype,
                scale: torch.Tensor | None = None, rope: torch.Tensor | None = None,
                scale_block: int = 64) -> torch.Tensor:
    r = rows.long()
    ok = (r >= 0) & (r < tab.shape[0])
    safe = torch.where(ok, r, torch.zeros_like(r))
    if scale is not None and rope is not None:
        got = _dequant_window_torch(_take_rows(tab, safe), scale[safe], rope[safe], scale_block)
    else:
        got = _take_rows(tab, safe)
    return got.to(dtype).masked_fill(~ok.unsqueeze(-1), 0)


def gather_workspace_torch(tab1: torch.Tensor, rows1: torch.Tensor,
                           tab2: torch.Tensor | None = None,
                           rows2: torch.Tensor | None = None, *,
                           t1_scale: torch.Tensor | None = None,
                           t1_rope: torch.Tensor | None = None,
                           t1_scale_block: int = 64,
                           dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """``cat(tab1[rows1], tab2[rows2])`` as ``dtype`` ``[n1 + n2, D]``; a row id
    below 0 or past its table gives a zero row. ``t1_scale``/``t1_rope`` make
    ``tab1`` an fp8 window arena (payload, E8M0 exponent per ``t1_scale_block``
    lanes, bf16 rotated tail), dequantised on the way."""
    parts = [_rows_torch(tab1, rows1, dtype, t1_scale, t1_rope, t1_scale_block)]
    if tab2 is not None and rows2 is not None:
        parts.append(_rows_torch(tab2, rows2, dtype))
    return torch.cat(parts, 0) if len(parts) > 1 else parts[0]


def combine_indices_torch(i1: torch.Tensor, i2: torch.Tensor | None = None,
                          off2: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Two id lists -> the kernel's one: ``(indices int32 [T, 1, W],
    topk_length int32 [T])``.

    ``i1`` ``[T, K1]`` are workspace rows already; ``i2`` ``[T, K2]`` are rows of
    the second table, so they move by ``off2``. ``-1`` is nothing. Per row the
    valid ids keep their order and go first (``i1``'s, then ``i2``'s), ``-1``
    fills the rest, and ``topk_length`` counts the valid ones.
    ``W = padded_topk(K1 + K2)``. ``i2`` may be an `EntryPrefix` (``K2`` = its width)."""
    if isinstance(i2, EntryPrefix):
        i2 = i2.ids()
    cols = [i1.long()]
    if i2 is not None:
        b = i2.long()
        cols.append(torch.where(b >= 0, b + int(off2), torch.full_like(b, -1)))
    allv = torch.cat(cols, 1) if len(cols) > 1 else cols[0]
    T, K = allv.shape
    width = padded_topk(K)
    valid = allv >= 0
    # destination = how many valid ids precede this one; invalid ids go to a
    # spill column past the end, which is cut off
    dst = torch.where(valid, valid.long().cumsum(1) - 1, torch.full_like(allv, width))
    out = torch.full((T, width + 1), -1, dtype=torch.long, device=allv.device)
    out.scatter_(1, dst, torch.where(valid, allv, torch.full_like(allv, -1)))
    idx = out[:, :width].to(torch.int32).unsqueeze(1).contiguous()
    return idx, valid.sum(1).to(torch.int32)


def sparse_prefill_torch(q: torch.Tensor, kv: torch.Tensor, indices: torch.Tensor,
                         topk_length: torch.Tensor, sink: torch.Tensor,
                         scale: float,
                         scratch: dict | None = None,
                         rope_fp8: tuple | None = None) -> torch.Tensor:
    # ``scratch`` and ``rope_fp8`` are accepted so the twin stands in for
    # `sparse_prefill` at every call site (`attend_tables` and `attend_arenas`
    # always pass both). The torch form pads per call and needs no buffer. It has
    # no fp8 epilogue: ``rope_fp8`` other than None raises, and the call sites
    # pass it only when the op is built with that epilogue (`fp8_out_built`).
    if rope_fp8 is not None:
        raise ValueError("sparse_prefill_torch has no fp8 epilogue; rope_fp8 must be None")
    """The op's function in torch. ``kv`` ``[N, 1, D]`` or ``[N, D]``; row ``t``
    attends ``indices[t, 0, :topk_length[t]]`` that lie in ``[0, N)``. Same
    numerics as ``sparse_attn_2src_torch`` (fp32 logits, bf16 probabilities into
    the value product, sink in the denominator)."""
    kv2 = kv.reshape(kv.shape[0], kv.shape[-1])
    idx = indices[:, 0, :].long()
    pos = torch.arange(idx.shape[1], device=idx.device).view(1, -1)
    ok = (idx >= 0) & (idx < kv2.shape[0]) & (pos < topk_length.long().view(-1, 1))
    idx = torch.where(ok, idx, torch.full_like(idx, -1))
    return sparse_attn_2src_torch(q, kv2, idx, None, None, sink, scale)


# ---------------------------------------------------------------------------
# the kernels

if HAVE_TRITON:

    # ``n1`` (the chunk's window slots: the chunk's rows plus the window before it) changes
    # with the step; ``N1`` / ``N2`` (the two tables' rows, bound checks) with the layer's
    # arena. All three are scalars in a compare, and the row lists (``r1_ptr``, ``r2_ptr``)
    # are read one id a program and may be views into a step's lists: no class of theirs
    # widens an access. Specialised, the first served prompt step of the 099c3bd64 EP4 run
    # compiled three variants on every rank (``n1`` 16-divisible, ``N2`` either). The table
    # strides stay specialised: they set the width of the row copy, and they are the
    # model's, the same on every step.
    @triton.jit(do_not_specialize=["r1_ptr", "N1", "n1", "r2_ptr", "N2"])
    def _gather_ws_kernel(
        ws_ptr, stride_ws,
        t1_ptr, stride_t1, r1_ptr, N1, n1,
        s1_ptr, stride_s1, rp_ptr, stride_rp,
        t2_ptr, stride_t2, r2_ptr, N2,
        D: tl.constexpr, FP8_1: tl.constexpr, RD: tl.constexpr, SB: tl.constexpr,
        HAS2: tl.constexpr, PAGE2: tl.constexpr = 0, RD2: tl.constexpr = 0,
        SB2: tl.constexpr = 64, ROWB2: tl.constexpr = 1, SROW2: tl.constexpr = 8,
    ):
        """One workspace row per program: row < n1 from table 1, else table 2.
        ``PAGE2`` = P > 0: table 2 is one layer of FlashMLA V4 pages of P rows
        (`tnd.kv_storage.Fp8PageLane`; ``t2_ptr`` uint8, ``stride_t2`` the page
        bytes, ``N2`` = pages x P), dequantised to the values
        `tnd.kv_storage.fp8_page_unpack_rows` gives: e4m3 times its power-of-two
        scale in fp32 (exact), rounded once to bf16 (exact for every value the
        reference's rounding produces), the RoPE tail as stored."""
        row = tl.program_id(0)
        offs = tl.arange(0, D)
        dst = ws_ptr + row.to(tl.int64) * stride_ws + offs
        if row < n1:
            src = tl.load(r1_ptr + row).to(tl.int64)
            ok = (src >= 0) & (src < N1)
            safe = tl.where(ok, src, 0)
            if FP8_1:
                # the dequantisation `_tiles` does in v4_sparse_attn_split: an
                # E8M0 exponent e is the bf16 bit pattern e << 7, and an e4m3
                # value times a power of two is exact in bf16
                is_pay = offs < (D - RD)
                pv = tl.load(t1_ptr + safe * stride_t1 + offs,
                             mask=ok & is_pay, other=0.0)
                se = tl.load(s1_ptr + safe * stride_s1 + offs // SB,
                             mask=ok & is_pay, other=127)
                sc = (se.to(tl.uint16) << 7).to(tl.bfloat16, bitcast=True)
                rv = tl.load(rp_ptr + safe * stride_rp + (offs - (D - RD)),
                             mask=ok & (offs >= (D - RD)), other=0.0)
                # select, not add: payload -0.0 + a masked +0.0 would read back as +0.0
                v = tl.where(is_pay, pv.to(tl.bfloat16) * sc, rv.to(tl.bfloat16))
            else:
                v = tl.load(t1_ptr + safe * stride_t1 + offs, mask=ok & (offs < D), other=0.0)
            tl.store(dst, v.to(ws_ptr.dtype.element_ty))
        else:
            if HAS2:
                src = tl.load(r2_ptr + (row - n1)).to(tl.int64)
                ok = (src >= 0) & (src < N2)
                safe = tl.where(ok, src, 0)
                if PAGE2:
                    pbase = t2_ptr + (safe // PAGE2) * stride_t2
                    r = safe % PAGE2
                    prow = pbase + r * ROWB2
                    is_pay = offs < (D - RD2)
                    pv = tl.load(prow + offs, mask=ok & is_pay, other=0)
                    pv = pv.to(tl.float8e4nv, bitcast=True).to(tl.float32)
                    se = tl.load(pbase + PAGE2 * ROWB2 + r * SROW2 + offs // SB2,
                                 mask=ok & is_pay, other=127)
                    # UE8M0 byte e -> 2^(e - 127) as the fp32 bit pattern e << 23. The
                    # product runs in fp32, then one cast to bf16. Under Triton
                    # 3.4's CPU interpreter the earlier bf16 x bf16 product gave a wrong
                    # payload on every page row while the bf16 loads (RoPE, window) were
                    # right; the addresses match `Fp8PageLane` (checked by reading), so the
                    # interpreter's bf16 arithmetic is the likely cause (not run: no Triton
                    # here). On a GPU both forms are exact and give the same value.
                    sc = (se.to(tl.int32) << 23).to(tl.float32, bitcast=True)
                    pay_v = (pv * sc).to(tl.bfloat16)
                    rpp = (prow + (D - RD2)).to(tl.pointer_type(tl.bfloat16))
                    rv = tl.load(rpp + (offs - (D - RD2)), mask=ok & (offs >= (D - RD2)),
                                 other=0.0)
                    # select, not add: payload -0.0 + a masked +0.0 would read back as +0.0
                    v = tl.where(ok, tl.where(is_pay, pay_v, rv), 0.0)
                else:
                    v = tl.load(t2_ptr + safe * stride_t2 + offs, mask=ok & (offs < D), other=0.0)
                tl.store(dst, v.to(ws_ptr.dtype.element_ty))

    # ``off2`` (the window slots before the entries: the gather's ``n1``) is added to stored
    # values, never to an address; ``K2`` (the entry ids a row: ``index_topk``, or every
    # entry of a layer that does not select) and its row stride follow the step, and the
    # second list may be a view into a step's lists. Unspecialised, that list's load reads
    # one id a lane in place of two at ``K2`` = 512 (one row a program, unmeasured); every
    # other access is a scatter or masked by a count read at run time. Specialised, the
    # first served prompt step of the 099c3bd64 EP4 run compiled both forms on every rank
    # (``off2`` 16-divisible). ``W`` is a multiple of 128 on every step (`padded_topk`).
    # ``B2`` stays a constexpr: `tnd.kernels.v4_variant_warm` compiles every bucket at load.
    @triton.jit(do_not_specialize=["i2_ptr", "stride_i2", "K2", "off2"])
    def _combine_kernel(
        i1_ptr, stride_i1, K1, i2_ptr, stride_i2, K2, off2,
        idx_ptr, len_ptr, W,
        B1: tl.constexpr, B2: tl.constexpr, BF: tl.constexpr, HAS2: tl.constexpr,
    ):
        """One query row per program: compact the valid ids, count them, fill -1."""
        t = tl.program_id(0).to(tl.int64)
        base = idx_ptr + t * W
        o1 = tl.arange(0, B1)
        a = tl.load(i1_ptr + t * stride_i1 + o1, mask=o1 < K1, other=-1)
        v1 = a >= 0
        c1 = tl.cumsum(v1.to(tl.int32), axis=0)
        tl.store(base + (c1 - 1), a.to(tl.int32), mask=v1)
        n = tl.sum(v1.to(tl.int32), axis=0)
        if HAS2:
            o2 = tl.arange(0, B2)
            b = tl.load(i2_ptr + t * stride_i2 + o2, mask=o2 < K2, other=-1)
            v2 = b >= 0
            c2 = tl.cumsum(v2.to(tl.int32), axis=0)
            tl.store(base + (n + c2 - 1), (b + off2).to(tl.int32), mask=v2)
            n = n + tl.sum(v2.to(tl.int32), axis=0)
        for lo in range(0, W, BF):
            of = lo + tl.arange(0, BF)
            tl.store(base + of, tl.full((BF,), -1, tl.int32), mask=(of >= n) & (of < W))
        tl.store(len_ptr + t, n)

    # ``K2`` (a loop bound) and ``off2`` (added to stored values, never to an address) change
    # from step to step and buy nothing specialised; each class compiled once more inside a
    # served step (2026-11-24, rank 1, step 3193). ``nv_ptr`` / ``roff_ptr`` are read one
    # scalar per row and may be row slices of a step's lists: their alignment buys nothing.
    @triton.jit(do_not_specialize=["K2", "off2", "nv_ptr", "roff_ptr"])
    def _combine_prefix_kernel(
        i1_ptr, stride_i1, K1, nv_ptr, roff_ptr, K2, off2,
        idx_ptr, len_ptr, W,
        B1: tl.constexpr, BF: tl.constexpr, HAS_ROFF: tl.constexpr,
    ):
        """`_combine_kernel` with the second list an `EntryPrefix`: after the row's
        valid window ids come ``off2 + row_off[t] + j`` for ``j < min(nv[t], K2)``,
        computed, not read, so no ``[T, K2]`` list exists anywhere."""
        t = tl.program_id(0).to(tl.int64)
        base = idx_ptr + t * W
        o1 = tl.arange(0, B1)
        a = tl.load(i1_ptr + t * stride_i1 + o1, mask=o1 < K1, other=-1)
        v1 = a >= 0
        c1 = tl.cumsum(v1.to(tl.int32), axis=0)
        tl.store(base + (c1 - 1), a.to(tl.int32), mask=v1)
        n = tl.sum(v1.to(tl.int32), axis=0)
        nv = tl.minimum(tl.maximum(tl.load(nv_ptr + t).to(tl.int32), 0), K2)
        first = off2
        if HAS_ROFF:
            first = first + tl.load(roff_ptr + t).to(tl.int32)
        for lo in range(0, K2, BF):
            j = lo + tl.arange(0, BF)
            tl.store(base + n + j, (first + j).to(tl.int32), mask=j < nv)
        n = n + nv
        for lo in range(0, W, BF):
            of = lo + tl.arange(0, BF)
            tl.store(base + of, tl.full((BF,), -1, tl.int32), mask=(of >= n) & (of < W))
        tl.store(len_ptr + t, n)


def gather_workspace(tab1: torch.Tensor, rows1: torch.Tensor,
                     tab2: torch.Tensor | None = None,
                     rows2: torch.Tensor | None = None, *,
                     t1_scale: torch.Tensor | None = None,
                     t1_rope: torch.Tensor | None = None,
                     t1_scale_block: int = 64,
                     dtype: torch.dtype = torch.bfloat16,
                     t2_page: int = 0, page_rope: int = 0) -> torch.Tensor:
    """One launch: ``cat(tab1[rows1], tab2[rows2])`` as ``dtype`` ``[n1 + n2, D]``.

    Same contract as ``gather_workspace_torch``; that twin runs instead off-CUDA,
    without Triton, or for a width that is not a power of two.

    ``t2_page`` = P > 0: ``tab2`` is one layer of FP8 pages of P rows with
    ``page_rope`` bf16 RoPE values (`V4PagedCompressor.page_table`), dequantised on
    the way; ``rows2`` are flat entry ids (``page * P + row``). The workspace then
    holds the values the pages hold, as an unpacked bf16 arena would, and FlashMLA
    reads them unchanged."""
    fp8 = t1_scale is not None and t1_rope is not None
    D = tab1.shape[-1] + (t1_rope.shape[-1] if fp8 else 0)
    if t2_page and tab2 is not None and rows2 is not None:
        if not (HAVE_TRITON and tab1.is_cuda) or D & (D - 1) or dtype != torch.bfloat16:
            from tnd.kernels.v4_sparse_attn_split import _page_rows_torch
            tab2, rows2 = _page_rows_torch(tab2, rows2, int(t2_page), D, int(page_rope))
            t2_page = 0
    if not (HAVE_TRITON and tab1.is_cuda) or D & (D - 1):
        return gather_workspace_torch(tab1, rows1, tab2, rows2, t1_scale=t1_scale,
                                      t1_rope=t1_rope, t1_scale_block=t1_scale_block,
                                      dtype=dtype)
    has2 = tab2 is not None and rows2 is not None
    n1 = rows1.shape[0]
    n2 = rows2.shape[0] if has2 else 0
    ws = torch.empty(n1 + n2, D, dtype=dtype, device=tab1.device)
    if n1 + n2 == 0:
        return ws
    t1 = tab1 if tab1.stride(-1) == 1 else tab1.contiguous()
    r1 = rows1.contiguous()
    s1 = t1_scale if fp8 else t1
    rp = t1_rope if fp8 else t1
    page_kw = {}
    if has2:
        t2 = tab2 if tab2.stride(-1) == 1 else tab2.contiguous()
        r2 = rows2.contiguous()
        n_t2 = t2.shape[0]
        if t2_page:
            from tnd.kv_spec import fp8_page_row_bytes
            rowb, srow = fp8_page_row_bytes(D, int(page_rope))
            pay = D - int(page_rope)
            n_t2 = t2.shape[0] * int(t2_page)
            page_kw = dict(PAGE2=int(t2_page), RD2=int(page_rope),
                           SB2=pay if pay < 64 else 64, ROWB2=rowb, SROW2=srow)
    else:
        t2, r2, n_t2 = t1, r1, t1.shape[0]             # never read: HAS2 is False
    _gather_ws_kernel[(n1 + n2,)](
        ws, ws.stride(0),
        t1, t1.stride(0), r1, t1.shape[0], n1,
        s1, s1.stride(0), rp, rp.stride(0),
        t2, t2.stride(0), r2, n_t2,
        D=D, FP8_1=fp8, RD=int(t1_rope.shape[-1]) if fp8 else 0, SB=int(t1_scale_block),
        HAS2=has2, **page_kw)
    return ws


def combine_indices(i1: torch.Tensor, i2: torch.Tensor | None = None,
                    off2: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """One launch: the two id lists as the kernel's ``(indices [T, 1, W],
    topk_length [T])``. Same contract as ``combine_indices_torch``."""
    if not (HAVE_TRITON and i1.is_cuda):
        return combine_indices_torch(i1, i2, off2)
    if isinstance(i2, EntryPrefix):
        return _combine_prefix(i1, i2, off2)
    T, K1 = i1.shape
    has2 = i2 is not None and i2.shape[1] > 0
    K2 = i2.shape[1] if has2 else 0
    width = padded_topk(K1 + K2)
    idx = torch.empty(T, 1, width, dtype=torch.int32, device=i1.device)
    length = torch.empty(T, dtype=torch.int32, device=i1.device)
    if T == 0:
        return idx, length
    a = i1.contiguous()
    b = i2.contiguous() if has2 else a                 # never read when HAS2 is False
    _combine_kernel[(T,)](
        a, a.stride(0), K1, b, b.stride(0), K2, int(off2), idx, length, width,
        B1=combine_block(K1), B2=combine_block(K2), BF=TOPK_ALIGN, HAS2=has2)
    return idx, length


def _combine_prefix(i1: torch.Tensor, p: EntryPrefix,
                    off2: int) -> tuple[torch.Tensor, torch.Tensor]:
    """`combine_indices` of the window ids and an `EntryPrefix`, one launch. The output
    equals ``combine_indices(i1, p.ids(), off2)``: same width, same ids, same lengths."""
    T, K1 = i1.shape
    K2 = int(p.width)
    width = padded_topk(K1 + K2)
    idx = torch.empty(T, 1, width, dtype=torch.int32, device=i1.device)
    length = torch.empty(T, dtype=torch.int32, device=i1.device)
    if T == 0:
        return idx, length
    a = i1.contiguous()
    nv = p.nv.contiguous()
    roff = p.row_off.contiguous() if p.row_off is not None else nv   # never read without it
    _combine_prefix_kernel[(T,)](
        a, a.stride(0), K1, nv, roff, K2, int(off2), idx, length, width,
        B1=triton.next_power_of_2(max(K1, 1)), BF=TOPK_ALIGN,
        HAS_ROFF=p.row_off is not None)
    return idx, length


def padded_query(q: torch.Tensor, scratch: dict | None) -> torch.Tensor:
    """The ``[T, HEADS, D]`` buffer a TP rank's ``[T, H, D]`` query is padded
    into, zeroed, from the step's ``scratch`` (one per rows x dim x dtype x
    device per step) or fresh when there is none. The attention writes its
    rotated query into ``padded_query(...)[:, :H]`` (`heads_rope(out=)`) so
    `pad_heads` finds it there and copies nothing (P6 of plan-2026-10-26: the
    copy was 43 x 134 MB per chunk)."""
    key = ("flashmla_q64", int(q.shape[0]), int(q.shape[2]), q.dtype, q.device)
    qp = scratch.get(key) if scratch is not None else None
    if qp is None:
        qp = torch.zeros((q.shape[0], HEADS, q.shape[2]), dtype=q.dtype, device=q.device)
        if scratch is not None:
            scratch[key] = qp
    return qp


def pad_heads(q: torch.Tensor, sink: torch.Tensor,
              scratch: dict | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """``q`` ``[T, H, D]`` and ``sink`` ``[H]`` with ``H < HEADS`` -> the same
    with ``HEADS`` heads, the pad heads zero. The kernel is FlashMLA's head-64
    one; a tensor-parallel rank holds 64/N heads (`tnd.config.V4TpShard`:
    32 at TP=2), so its query is padded up and the pad heads' output is
    dropped by `sparse_prefill`. A zero query row attends with uniform
    weights and a zero sink: finite, and never read. The kernel still does
    the work of 64 heads, so a rank pays for the heads it does not hold; at
    64 heads the kernel measured 24 ms against 175 ms for the Triton
    attention it replaces on an 8,192-row chunk (`v4_flashmla_prefill` P5 of
    ), which is why padding beats the
    fallback. Unmeasured at 32 heads. ``H == HEADS`` returns both as given."""
    H = q.shape[1]
    if H == HEADS:
        return q, sink
    if not (1 <= H < HEADS):
        raise ValueError(f"pad_heads: {H} heads; the kernel takes at most {HEADS}")
    # ``scratch`` (P6 of): a
    # per-STEP dict the stack threads through `paged`. The padded query is
    # [T, 64, 512] bf16, 537 MB at 8,192 rows; zeroing it once per layer was
    # 43 fills and 5.9 ms of a 181 ms chunk at TP=4 (the kernel census of
    # 2026-10-26). With the dict, layer 0 zeroes it and every later layer of
    # the step writes only its H heads: the pad heads are never written, so
    # they stay zero. Per step, never across steps: a captured chunk graph
    # allocates it inside its own pool and an eager step frees it.
    qp = padded_query(q, scratch)
    if not (scratch is not None and q.data_ptr() == qp.data_ptr()
            and q.stride() == qp[:, :H].stride()):
        # the query is not already in the buffer (`padded_query`'s view):
        # copy its H heads in; the pad heads stay zero
        qp[:, :H].copy_(q)
    skey = ("flashmla_sink64", int(H), sink.dtype, sink.device)
    sp = scratch.get(skey) if scratch is not None else None
    if sp is None:
        sp = torch.zeros((HEADS,), dtype=sink.dtype, device=sink.device)
        if scratch is not None:
            scratch[skey] = sp
    sp[:H].copy_(sink)
    return qp, sp


def sparse_prefill(q: torch.Tensor, kv: torch.Tensor, indices: torch.Tensor,
                   topk_length: torch.Tensor, sink: torch.Tensor, scale: float,
                   out: torch.Tensor | None = None, scratch: dict | None = None,
                   rope_fp8: tuple | None = None):
    """The op: ``q`` bf16 ``[T, H, 512]`` with ``H <= 64`` (`pad_heads` fills
    the rest), ``kv`` bf16 ``[N, 512]`` or ``[N, 1, 512]``, ``indices`` int32
    ``[T, 1, W]``, ``topk_length`` int32 ``[T]``, ``sink`` ``[H]``. Returns
    ``out`` ``[T, H, 512]`` (allocated when not given; with ``H < 64`` it is
    the first ``H`` heads of the kernel's ``[T, 64, 512]`` output, a view).
    A parameter ``sink`` (``attn_sink``, bf16 after load) is read through its fp32
    copy built once (`param_f32`, census row 9), not converted per call."""
    kv3 = kv.unsqueeze(1) if kv.dim() == 2 else kv
    H = q.shape[1]
    # a head-contiguous, row-strided q (the padded buffer's view) stays as it is
    qs = q if (q.stride(2) == 1 and q.stride(1) == q.shape[2]) else q.contiguous()
    qc, sink64 = pad_heads(qs, param_f32(sink), scratch)
    if rope_fp8 is not None:
        # ``rope_fp8 = (freqs_cis, positions)``: the fp8 epilogue. Returns what
        # `heads_rope_fp8_dg(out, freqs_cis, positions, 64)` returns for the bf16 ``out``
        # -- (e4m3 [T, 64*512], int32 scales [T, 64] with column stride round_up(T, 4))
        # -- from the one launch, no bf16 ``out`` written. 64 heads only.
        from tnd.kernels.v4_decode_fused import _real_freqs
        if H != HEADS:
            raise ValueError(f"sparse_prefill(rope_fp8=): {H} heads; the fp8 epilogue needs {HEADS}")
        T = qc.shape[0]
        q8 = torch.empty((T, HEADS * HEAD_DIM), dtype=torch.float8_e4m3fn, device=q.device)
        sf = torch.empty((HEADS * HEAD_DIM // 512, -(-T // 4) * 4), dtype=torch.int32,
                         device=q.device)
        torch.ops.tnd_paged.flashmla_sparse_prefill(
            qc, kv3, indices, topk_length, sink64.contiguous(), float(scale), q8,
            _real_freqs(rope_fp8[0]), rope_fp8[1].long(), sf)
        return q8, sf.t()[:T]
    if H == HEADS:
        o = torch.empty_like(qc) if out is None else out
        torch.ops.tnd_paged.flashmla_sparse_prefill(
            qc, kv3, indices, topk_length, sink64.contiguous(), float(scale), o)
        return o
    o64 = torch.empty_like(qc)
    torch.ops.tnd_paged.flashmla_sparse_prefill(
        qc, kv3, indices, topk_length, sink64.contiguous(), float(scale), o64)
    if out is None:
        return o64[:, :H]
    out.copy_(o64[:, :H])
    return out


# ---------------------------------------------------------------------------
# the two prefill roads

def attend_tables(q: torch.Tensor, tab1: torch.Tensor, i1: torch.Tensor,
                  tab2: torch.Tensor | None, i2: torch.Tensor | None,
                  sink: torch.Tensor, scale: float, scratch: dict | None = None,
                  rope_fp8: tuple | None = None):
    """The fresh-prompt road. Same arguments and result as
    ``sparse_attn_2src(q, tab1, i1, tab2, i2, sink, scale)``: ``tab1`` is the
    prompt's kv ``[N1, D]``, ``tab2`` its compressed entries ``[N2, D]`` or None,
    ``i1``/``i2`` rows of each (``-1`` = nothing). The workspace is the two
    tables stacked, in ``q``'s dtype; ``i2`` moves by ``N1``."""
    if tab2 is not None and i2 is not None:
        kv = torch.cat([tab1.to(q.dtype), tab2.to(q.dtype)], 0)
        idx, length = combine_indices(i1, i2, tab1.shape[0])
    else:
        kv = tab1.to(q.dtype).contiguous()
        idx, length = combine_indices(i1)
    return sparse_prefill(q, kv, idx, length, sink, scale, scratch=scratch, rope_fp8=rope_fp8)


def attend_arenas(q: torch.Tensor, win_table: torch.Tensor, slot_tab: torch.Tensor,
                  win_ids: torch.Tensor, ent_table: torch.Tensor | None,
                  ent_rows: torch.Tensor | None, ent_ids: torch.Tensor | None,
                  sink: torch.Tensor, scale: float, *,
                  scratch: dict | None = None,
                  win_scale: torch.Tensor | None = None,
                  win_rope: torch.Tensor | None = None,
                  win_scale_block: int = 64,
                  rope_fp8: tuple | None = None,
                  ent_page: int = 0, page_rope: int = 0):
    """The chunk 2+ road, ``s`` query rows starting at position ``p``.

    ``ent_page`` = P > 0: ``ent_table`` is one layer of the entry lane's FP8 pages
    (`V4PagedCompressor.page_table`), dequantised into the workspace by the gather
    that copies a bf16 arena's rows: no unpack pass, no extra memory.

    ``win_table`` is the layer's window arena (``window.pool[layer]``; with
    ``win_scale``/``win_rope`` it is the fp8 payload). ``slot_tab``
    ``[n_prev + s]`` holds the slots of positions ``p - n_prev .. p + s - 1``;
    ``win_ids`` ``[s, W]`` are rows of ``slot_tab`` (``-1`` = nothing).
    ``ent_table`` is the compressed-entry arena (``comp.entries_flat(row)``),
    ``ent_rows`` ``[n_ent]`` the flat ids of entries ``0 .. n_ent - 1``,
    ``ent_ids`` ``[s, K]`` the entry numbers each row attends; all three None on
    a sliding-window-only layer. Returns ``[s, H, D]``."""
    has_ent = ent_table is not None and ent_rows is not None and ent_ids is not None
    ws = gather_workspace(win_table, slot_tab,
                          ent_table if has_ent else None, ent_rows if has_ent else None,
                          t1_scale=win_scale, t1_rope=win_rope,
                          t1_scale_block=win_scale_block, dtype=q.dtype,
                          t2_page=ent_page if has_ent else 0, page_rope=page_rope)
    idx, length = combine_indices(win_ids, ent_ids if has_ent else None, slot_tab.shape[0])
    return sparse_prefill(q, ws, idx, length, sink, scale, scratch=scratch, rope_fp8=rope_fp8)


# ---- in-place reader this module provides (tnd.kv_spec) ----

def _page_gather_reason(device) -> str:
    """Why the FP8-page workspace gather (`_gather_ws_kernel` ``PAGE2``) does not run on
    ``device``; "" when it does. The chunk prompt's entry reads take this gather (the
    FlashMLA road) or `v4_sparse_attn_split`'s page tile (the split road); both read the
    pages in place on CUDA with Triton."""
    if not HAVE_TRITON:
        return "Triton is not importable"
    if device is None or device.type != "cuda":
        return f"device {device} is not CUDA"
    return ""


def _register_readers() -> None:
    from tnd.kv_spec import FP8_PAGE, register_lane_reader
    register_lane_reader("entries_gather", FP8_PAGE, _page_gather_reason)


_register_readers()
