"""FlashInfer attention backend for TND.

The cliff diagnosis (the long-context kernel study): per-step KV-cache memory bandwidth
dominates long-context decode. FlashInfer's `BatchDecodeWithPagedKVCacheWrapper`
uses online softmax + tiled HBM reads — the same access pattern that gives
SGLang/vLLM their flat throughput curves.

This module provides:
  - `flashinfer_available()` — graceful fallback when the pip dep is missing.
  - `FLASHINFER_SUPPORTED` — set of (head_size, page_size) configs we route to.
  - `FlashInferDecodeRunner` — owns one workspace buffer, wraps
    `BatchDecodeWithPagedKVCacheWrapper`, reused across steps.
  - `FlashInferPrefillRunner` — verify-attention paged-prefill (one forward over
    a spec-decode verify request's K+1 query window against the paged KV);
    wraps `BatchPrefillWithPagedKVCacheWrapper`.
  - `build_verify_qo_indptr(...)` — K+1 query tokens per verify req →
    cumulative qo_indptr (the PREFILL plan()'s first positional arg).
  - `block_table_to_csr(...)` — TND `(block_table, seq_lens)` → FlashInfer
    `(paged_kv_indptr, paged_kv_indices, paged_kv_last_page_len)`.

Dispatch order in `python/tnd/attention.py:decode_attention_cuda` after K1.3:
  FlashInfer → paged_attention_v2 (opt-in) → paged_attention_v1 (fallback).
"""

from __future__ import annotations

import contextlib
import logging
import os
import sys
import time
from typing import TYPE_CHECKING

import torch

from tnd import _cuda_ops as _cops
from tnd.step_profile import STEP_PROFILE

if TYPE_CHECKING:
    from tnd.kv_cache import MLAPagedKVCache, PagedKVCache

logger = logging.getLogger(__name__)


# TND_PLAN_PROFILE=1 — split the prefill runner's per-step host cost into
# CSR conversion, buffer population, and FlashInfer's own plan(). A mixed step
# spends ~25 ms of host time enqueuing prefill (2026-08-11 ITL/TTFT profile), and
# op-level torch.profiler cannot see it: plan() is third-party Python, so its
# time lands between recorded ops rather than in one. Wall-clock marks can.
_PLAN_PROF = os.environ.get("TND_PLAN_PROFILE", "0") == "1"
# Print interval, in prepare() calls. 50 matches TND_OVERLAP_PROFILE; a short
# probe run needs a smaller one or it never reaches the first print.
_PLAN_PROF_EVERY = int(os.environ.get("TND_PLAN_PROFILE_EVERY", "50"))

# TND_PREFILL_CSR_FAST=1 — route the prefill runner's CSR build through the
# fused CUDA op (`block_table_to_csr_fast`) instead of the pure-PyTorch builder.
# The op already exists and the decode/MLA path already uses it; the prefill path
# does not. Measured 2026-08-11, the Python builder is 0.54 ms per prefill-bearing
# step — the larger half of prepare() — and it carries a masked-select D2H sync.
# Opt-in until an A/B says the default should flip.
_CSR_FAST = os.environ.get("TND_PREFILL_CSR_FAST", "0") == "1"
_plan_stats = {"n": 0, "csr": 0.0, "buf": 0.0, "plan": 0.0,
               "rows": 0, "blocks": 0}


def _rf(name: str):
    """`record_function` while profiling, a no-op context otherwise.

    This is what makes `prepare()` legible in an op-level table. `torch.profiler`
    aggregates by operator TYPE, not by call site, so prepare's ~40 small
    dispatches are scattered across `aten::index`, `cudaMemcpyAsync`,
    `cudaLaunchKernel` and friends, and the function has no row of its own. A
    labelled region gets one — and its Self CPU is wall-minus-children, which is
    a direct read of the time inside FlashInfer's `plan()` that no operator row
    can show.
    """
    if _PLAN_PROF:
        return torch.profiler.record_function(name)
    return contextlib.nullcontext()


#: runner configurations whose resolved backend this process has already logged
_BACKENDS_LOGGED: set = set()

_DECODE_BACKEND_ENV = "TND_FI_DECODE_BACKEND"


def decode_backend_choice(device, q_dtype: torch.dtype, kv_dtype: torch.dtype) -> tuple[str, str]:
    """``(backend, reason)`` for the decode wrapper's ``backend=`` argument.

    The default is ``"auto"``, so FlashInfer decides. Read from the ``flashinfer-python==0.6.18``
    wheel the repo installs (``debian/postinst``, ``docker/bench-node-install.sh``): on the
    tensor-core decode path (``use_tensor_cores=True``, which both decode wrappers here set),
    ``plan()`` resolves ``"auto"`` to ``fa2`` whenever neither q nor KV is fp8
    (``decode.py:1675-1691``), on every GPU. It calls ``determine_attention_backend`` (which
    returns ``fa3`` on sm_90a) only for fp8, and then FA3 is refused for bf16 q over fp8 KV
    (``utils.py:463-468``), so the answer is ``fa2`` again. The paged-prefill wrapper calls
    ``determine_attention_backend`` for every dtype (``prefill.py:2505-2515``), so on Hopper
    with bf16 q and KV it runs ``fa3``. Decode on Hopper therefore runs fa2 while prefill
    runs fa3, by FlashInfer's own rule.

    No measurement in this repo says fa3 decode is faster for Qwen3-30B-A3B (32 q heads over
    4 KV heads, head_dim 128, page 16), so auto stays the default. ``TND_FI_DECODE_BACKEND``
    is the GPU A/B arm: ``fa3`` is honoured on sm_90 with fp16/bf16 q and KV (the case
    FlashInfer's FA3 covers), ``fa2`` anywhere; any other request is refused with a warning
    and auto runs.
    """
    want = (os.environ.get(_DECODE_BACKEND_ENV, "") or "auto").strip().lower()
    if want == "auto":
        return "auto", ("FlashInfer auto: fa2 for non-fp8 tensor-core decode "
                        "(flashinfer 0.6.18 decode.py:1675-1691); fa3 decode UNMEASURED here")
    if want == "fa2":
        return "fa2", f"{_DECODE_BACKEND_ENV}=fa2 (A/B override)"
    if want == "fa3":
        try:
            major, _minor = torch.cuda.get_device_capability(device)
        except Exception:
            major = -1
        half = (torch.float16, torch.bfloat16)
        if major == 9 and q_dtype in half and kv_dtype in half:
            return "fa3", f"{_DECODE_BACKEND_ENV}=fa3 (A/B override, sm_90, {q_dtype} q and KV)"
        logger.warning(
            "%s=fa3 refused: FlashInfer's FA3 decode needs sm_90 and fp16/bf16 q and KV "
            "(got sm_%s, q %s, kv %s); FlashInfer auto runs", _DECODE_BACKEND_ENV,
            "%d" % major if major >= 0 else "?", q_dtype, kv_dtype)
        return "auto", f"{_DECODE_BACKEND_ENV}=fa3 refused for this device or dtype; auto"
    logger.warning("%s=%r is not one of auto, fa2, fa3; FlashInfer auto runs",
                   _DECODE_BACKEND_ENV, want)
    return "auto", f"{_DECODE_BACKEND_ENV}={want!r} not recognised; auto"


def _log_resolved_backend(runner, kind: str) -> None:
    """Log which FlashInfer backend the runner's wrapper resolved, after its first ``plan()``.

    WHY. Both wrappers are built with ``backend="auto"`` (the sink wrapper passes it
    explicitly, `FlashInferPrefillRunner.__init__`; the others take the constructor default,
    ``prefill.py:1652`` and ``decode.py:827`` in FlashInfer 0.6.18). ``plan()`` replaces
    ``"auto"`` with ``fa2`` or ``fa3``: the paged prefill wrapper at ``prefill.py:2505-2515``
    (``determine_attention_backend``), the decode wrapper, on the tensor-core path this repo
    uses, at ``decode.py:1675-1691`` (``fa2``, unless an fp8 dtype asks
    ``determine_attention_backend``). The wrapper keeps the answer in ``self._backend``
    (``prefill.py:1812``, ``decode.py:967``). Nothing in TND printed it, so a profile named
    an attention kernel and the backend that chose it was inferred.

    One line per distinct runner configuration and process: a model builds a decode runner
    per graph bucket and a prefill runner per bucket, all identical, and eight copies of one
    line say nothing more than one. Reads an attribute and logs; it pins and changes nothing,
    and a failure is logged, never raised into ``prepare()``."""
    runner._backend_logged = True
    try:
        import flashinfer

        w = runner._wrapper
        backend = getattr(w, "_backend", "<no _backend attribute on this wrapper>")
        sig = (kind, backend, str(runner.dtype), str(runner._kv_dtype), runner.num_qo_heads,
               runner.num_kv_heads, runner.head_dim, runner.page_size,
               getattr(runner, "_sink_window_left", None), bool(runner.enable_cuda_graph))
        if sig in _BACKENDS_LOGGED:
            return
        _BACKENDS_LOGGED.add(sig)
        try:
            cap = "sm_%d%d" % torch.cuda.get_device_capability(runner.device)
        except Exception:
            cap = "no CUDA device"
        logger.info(
            "FlashInfer %s %s wrapper resolved backend=%s on %s: q_dtype=%s kv_dtype=%s "
            "qo_heads=%d kv_heads=%d head_dim=%d page_size=%d cuda_graph=%s "
            "sink_window_left=%s wrapper=%s reason=%s",
            getattr(flashinfer, "__version__", "?"), kind, backend, cap, runner.dtype,
            runner._kv_dtype, runner.num_qo_heads, runner.num_kv_heads, runner.head_dim,
            runner.page_size, bool(runner.enable_cuda_graph),
            getattr(runner, "_sink_window_left", None), type(w).__name__,
            getattr(runner, "_backend_reason", "FlashInfer auto"))
    except Exception:
        logger.warning("could not read the FlashInfer %s wrapper's resolved backend", kind,
                       exc_info=True)


def _plan_prof_record(
    t0: int, t_csr: int, t_buf: int, t_plan: int,
    rows: int = 0, blocks: int = 0,
) -> None:
    """Accumulate one prepare() call's phase times (ns marks) and print every 50.

    `rows` and `blocks` are the batch geometry that call planned over — the
    number of prefill rows and the total CSR block count. Without them a
    "plan() costs X ms" figure cannot be compared across load: plan() schedules
    tiles over (rows, blocks), so a change in X means nothing until you know
    whether the geometry moved.
    """
    st = _plan_stats
    st["n"] += 1
    st["csr"] += (t_csr - t0) / 1e6
    st["buf"] += (t_buf - t_csr) / 1e6
    st["plan"] += (t_plan - t_buf) / 1e6
    st["rows"] += rows
    st["blocks"] += blocks
    if st["n"] % _PLAN_PROF_EVERY == 0:
        n = st["n"]
        print(
            f"[TND_PLAN_PROFILE] prefill_prepare n={n} "
            f"csr={st['csr']/n:.3f}ms "
            f"buf={st['buf']/n:.3f}ms "
            f"plan={st['plan']/n:.3f}ms "
            f"total={(st['csr']+st['buf']+st['plan'])/n:.3f}ms "
            f"rows={st['rows']/n:.2f} blocks={st['blocks']/n:.1f}",
            file=sys.stderr, flush=True,
        )


def _engage(name: str) -> None:
    """Say ONCE per process that a FlashInfer path actually executed.

    SAME CONVENTION AS THE C++ CORE -- `[TND-ENGAGE][core] <thing> LIVE - first
    invocation`, csrc/attention/paged_attention_tma.cu -- because the benchmark
    greps `TND-ENGAGE.*LIVE` to prove a kernel ran, and a Python-side path has
    to be provable the same way.

    WHY THIS IS NOT DECORATION. FlashInfer IS the long-context decode path:
    `decode_attention_cuda` dispatches FlashInfer -> paged_attention_v2 ->
    paged_attention_v1, and the fallback is the kernel FlashInfer was written
    to replace. The degradation is SILENT and it has happened -- run
    32577108141 lost the pip install to a read timeout from
    files.pythonhosted.org and would have published a 48,000-token `tnd_serve`
    number measured on paged_attention_v1, against competitors whose fast paths
    were intact.

    `flashinfer_available()` proves the IMPORT resolved. Only this proves the
    KERNEL RAN -- which is the claim a published number actually rests on.
    """
    if name in _ENGAGED:
        return
    _ENGAGED.add(name)
    print(f"[TND-ENGAGE][py] {name} LIVE - first invocation",
          file=sys.stderr, flush=True)


# Names already printed by this process. The callers guard per wrapper object, and graph capture
# builds one wrapper per bucket: a default start of Qwen2.5-7B on 2x B200 printed the line 762
# times (528 prefill, 234 decode; qix 0.1.3, 2026-12-10). One line per name per process is the
# proof the benchmarks grep.
_ENGAGED: set[str] = set()


_flashinfer_available = False
try:
    import flashinfer  # noqa: F401
    _flashinfer_available = True
except Exception as e:
    logger.warning("FlashInfer unavailable (%s); using built-in paged_attention_v1 decode path.", e)
    # AND SAY IT WHERE A GATE CAN SEE IT. The logger line above depends on the
    # host's logging configuration; this one does not, and the two facts a
    # reader needs are DIFFERENT: "the kernel did not run" (no LIVE marker
    # above) is legitimate when this model's (head_size, page_size) is outside
    # FLASHINFER_SUPPORTED, and is a broken install when the import itself
    # failed. Only the second invalidates a published number, so the two are
    # distinguishable by token rather than by inference.
    print(f"[TND-ENGAGE][py] flashinfer UNAVAILABLE - import failed ({e}); "
          f"decode falls back to paged_attention_v1",
          file=sys.stderr, flush=True)


def flashinfer_available() -> bool:
    """True when `flashinfer` is importable. Cheap; safe to call repeatedly."""
    return _flashinfer_available


# (head_size, page_size) combinations we route to FlashInfer.
# Each entry is bit-exact-tested vs paged_attention_v1 (see
# tests/test_flashinfer_decode.py).
#   (128, 16) — Qwen2.5 (1.5B/3B/7B/14B/32B/72B), Llama-3 (1B-405B), Mistral.
#   (64, 16)  — TinyLlama-1.1B, Llama-2-7B (head_dim=64 family).
#   (256, 16) — Qwen3.6 full-attention layers (16 query heads, 2 KV heads, head_dim 256, GQA group 8).
#     Without this entry `model_runner_base` attaches no paged-prefill runner for Qwen3.6, so `serve`
#     downgrades chunked prefill to UNCHUNKED (a prompt over the chunk budget hangs) and the
#     mixed-route pricer raises "chunked/context prefill rows require the FlashInfer paged-prefill
#     backend" (build 48673281227, 1x H100, 2026-12-11).
#     FlashInfer supports this shape in the pinned range (`flashinfer-python>=0.6.13,<0.6.18`),
#     read at tag v0.6.13: `include/flashinfer/utils.cuh:189-215` `DISPATCH_HEAD_DIM` accepts
#     64/128/256/512; `utils.cuh:137-155` `DISPATCH_GQA_GROUP_SIZE` accepts 1/2/3/4/8;
#     `tests/attention/test_batch_prefill_kernels.py:57` and `test_batch_decode_kernels.py:68` run
#     head_dim 256; the `flashinfer-jit-cache` wheel holds head size 256 ops
#     (`flashinfer_toolchain.py:316`). Numerics against the native paged path are UNMEASURED: lane A2
# of gates this entry on a
#     1k/16k/64k prompt-logit KL on H100 (<= 0.0065). If that gate fails, remove the entry.
FLASHINFER_SUPPORTED: set[tuple[int, int]] = {(128, 16), (64, 16), (256, 16)}

# A/B knob (see attention.py): empty the set HERE, at the source, so every
# consumer sees it — attention.py's eager dispatch AND model_runner_base's
# FlashInferDecodeRunner attach gate (which controls flashinfer_active and
# therefore FI-graph capture). Before 2026-07-03 only attention.py's local
# re-export was emptied, so TND_DISABLE_FLASHINFER=1 still attached the FI
# runner and captured/replayed FI graphs: the documented "including inside
# the captured CUDA graph" promise silently did not hold.
import os as _os  # noqa: E402

if _os.environ.get("TND_DISABLE_FLASHINFER", "0") == "1":
    FLASHINFER_SUPPORTED = set()


def block_table_to_csr(
    block_table: torch.Tensor,   # [num_seqs, max_blocks_per_seq] int32
    seq_lens: torch.Tensor,      # [num_seqs] int32
    page_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert TND's padded block table + seq_lens into FlashInfer's CSR shape.

    Returns:
        paged_kv_indptr: [num_seqs + 1] int32 — cumulative block counts
        paged_kv_indices: [total_blocks] int32 — flat block ids
        paged_kv_last_page_len: [num_seqs] int32 — tokens in last page per seq
    """
    if seq_lens.dtype != torch.int32:
        seq_lens = seq_lens.to(torch.int32)
    if block_table.dtype != torch.int32:
        block_table = block_table.to(torch.int32)

    num_seqs = seq_lens.shape[0]
    device = seq_lens.device

    # blocks_per_seq[i] = ceil(seq_lens[i] / page_size)
    blocks_per_seq = (seq_lens + page_size - 1) // page_size  # [num_seqs] int32

    # CSR offsets: [0, blocks_per_seq[0], blocks_per_seq[0]+blocks_per_seq[1], ...]
    cumsum = torch.cumsum(blocks_per_seq, dim=0).to(torch.int32)
    paged_kv_indptr = torch.empty(num_seqs + 1, dtype=torch.int32, device=device)
    paged_kv_indptr[0] = 0
    paged_kv_indptr[1:] = cumsum

    # Flat indices: per request, take block_table[i, 0:blocks_per_seq[i]].
    # Pure-PyTorch implementation: use a mask + masked_select.
    max_blocks_per_seq = block_table.shape[1]
    block_idx = torch.arange(max_blocks_per_seq, device=device, dtype=torch.int32)  # [B]
    valid = block_idx.unsqueeze(0) < blocks_per_seq.unsqueeze(1)                    # [num_seqs, B]
    paged_kv_indices = block_table[valid]                                           # [total_blocks]

    # last_page_len[i] = ((seq_lens[i] - 1) % page_size) + 1, clamped to page_size
    # for the case seq_lens[i] == 0 → 0 (FlashInfer handles 0 gracefully).
    last = ((seq_lens - 1) % page_size + 1).clamp(min=0, max=page_size).to(torch.int32)
    last = torch.where(seq_lens > 0, last, torch.zeros_like(last))

    return paged_kv_indptr, paged_kv_indices, last


def _tnd_block_table_to_csr_available() -> bool:
    """True if the fused CUDA CSR op is loaded."""
    try:
        return _cops.available("block_table_to_csr")
    except Exception:
        return False


def block_table_to_csr_fast(
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    page_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """CSR build via the fused CUDA op (one kernel, NO host sync) when available,
    else the pure-PyTorch ``block_table_to_csr``.

    The fused op was added because the Python builder's ~10 kernel launches +
    ``block_table[valid]`` masked-select host-sync were **66% of the MLA decode
    ``prepare()``** (v45 profile: 354 µs of 540 µs/step at bs=32).

    The op's ``indices`` is OVER-ALLOCATED to ``[num_seqs * max_blocks_per_seq]``
    (its logical length is ``indptr[-1]``); FlashInfer reads per-seq ranges via
    ``indptr`` so trailing entries are ignored — identical to the graph-mode CSR
    buffer convention. Falls back to the exact-size Python builder on CPU, when
    the op is absent, or for ``num_seqs > 1024`` (the single-block kernel limit).
    """
    if (
        block_table.is_cuda
        and _tnd_block_table_to_csr_available()
        and seq_lens.shape[0] <= 1024
    ):
        bt = block_table if block_table.dtype == torch.int32 else block_table.to(torch.int32)
        sl = seq_lens if seq_lens.dtype == torch.int32 else seq_lens.to(torch.int32)
        indptr, indices, last = _cops.block_table_to_csr(
            bt, sl, int(page_size),
        )
        return indptr, indices, last
    return block_table_to_csr(block_table, seq_lens, page_size)


def host_paged_csr(seq_lens_cpu, page_size: int) -> tuple["np.ndarray", "np.ndarray"]:
    """The paged-KV indptr and last_page_len of ``block_table_to_csr``, computed on the host from
    host lengths: blocks = ceil(len / page_size), indptr = their prefix sum, last_page_len =
    (len - 1) % page_size + 1, and 0 for a length of 0. Both int32."""
    import numpy as np

    sl = np.asarray(seq_lens_cpu, dtype=np.int64).reshape(-1)
    blocks = (sl + page_size - 1) // page_size
    indptr = np.zeros(sl.shape[0] + 1, dtype=np.int32)
    indptr[1:] = np.cumsum(blocks)
    last = np.where(sl > 0, (sl - 1) % page_size + 1, 0).astype(np.int32)
    return indptr, last


def gather_csr_indices(block_table: torch.Tensor, indptr_dev: torch.Tensor,
                       total: int) -> torch.Tensor:
    """The flat block ids ``block_table_to_csr`` returns (``block_table[valid]``), without its
    masked select: the masked select reads the mask back to size its output, which blocks the
    host until the stream drains. Here the size ``total`` (indptr's last entry) comes from the
    host, so nothing is read back. ``indptr_dev`` is the device copy of the host indptr."""
    n = block_table.shape[0]
    device = block_table.device
    if total == 0 or n == 0:
        return torch.empty(0, dtype=torch.int32, device=device)
    blocks = (indptr_dev[1:] - indptr_dev[:-1]).to(torch.long)
    row = torch.repeat_interleave(torch.arange(n, device=device), blocks, output_size=total)
    col = torch.arange(total, device=device) - indptr_dev.to(torch.long)[row]
    out = block_table[row, col]
    return out if out.dtype == torch.int32 else out.to(torch.int32)


def _host_tensor(arr) -> torch.Tensor:
    """An int32 CPU tensor of ``arr``, pinned when CUDA is present, so FlashInfer's
    ``non_blocking`` copy to the device is asynchronous. torch's caching host allocator keeps a
    pinned block alive until the copies that read it have run."""
    import numpy as np

    t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.int32))
    return t.pin_memory() if torch.cuda.is_available() else t


class FlashInferDecodeRunner:
    """Owns workspace buffer + decode wrapper. One instance per ModelRunner.

    `run()` does:
      1. Convert (block_table, seq_lens) → CSR via block_table_to_csr.
      2. Call wrapper.plan(...) — sets up tile schedule.
      3. Call wrapper.run(q, paged_kv_cache_layer) — returns the attention out.

    Per-step plan() is ~10–30 µs at our batch sizes (FlashInfer docs); skip
    plan-cache in K1, revisit per profiler.

    Corroborated 2026-08-11 (H100/14B/conc-128) without measuring it directly:
    steady-state `dec_enqueue` is 1.794 ms and the decode graph's single
    `cudaGraphLaunch` is 1.768 ms, so everything else in the decode enqueue —
    this plan() included — is bounded by ~26 µs. Do NOT read the prefill
    runner's measured 0.31 ms plan() as applying here: it plans over ~511 query
    tokens per row against ~69 KV blocks, this one over a single query token.
    """

    def __init__(
        self,
        max_num_seqs: int,
        max_blocks_per_seq: int,
        page_size: int,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: str = "cuda",
        workspace_mb: int = 64,
        enable_cuda_graph: bool = False,
        shared_workspace: torch.Tensor | None = None,
        kv_dtype: "torch.dtype | None" = None,
    ):
        if not _flashinfer_available:
            raise RuntimeError(
                "flashinfer-python is not installed; "
                "FlashInferDecodeRunner cannot be constructed."
            )
        import flashinfer

        self.max_num_seqs = max_num_seqs
        self.max_blocks_per_seq = max_blocks_per_seq
        self.page_size = page_size
        self.num_qo_heads = num_qo_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = device
        self.enable_cuda_graph = enable_cuda_graph

        # KV storage dtype for plan()'s kv_data_type + run()'s scale kwargs.
        # None (every pre-fp8 caller) -> compute dtype, so q_data_type ==
        # kv_data_type == self.dtype everywhere — byte-identical current
        # behavior. fa2 (non-SM90) requires fp16/bf16 query with fp8 KV (fp8
        # query is fa3/SM90-only).
        self._kv_dtype = kv_dtype if kv_dtype is not None else dtype
        if self._kv_dtype is torch.float8_e4m3fn:
            assert dtype in (torch.float16, torch.bfloat16), (
                f"FlashInferDecodeRunner: kv_dtype=float8_e4m3fn requires a "
                f"fp16/bf16 compute dtype (fa2 fp8-KV path), got {dtype}"
            )

        # Workspace buffer — FlashInfer uses it for scheduling state.
        # K4.3c: bucket runners share one workspace to avoid 64 MB × N_buckets.
        # Caller passes `shared_workspace` (already zero-initialised); otherwise
        # we allocate a private one.
        if shared_workspace is not None:
            self._workspace = shared_workspace
            self._owns_workspace = False
        else:
            workspace_bytes = workspace_mb * 1024 * 1024
            self._workspace = torch.zeros(
                workspace_bytes, dtype=torch.uint8, device=device,
            )
            self._owns_workspace = True

        # CUDA-graph mode (K4): wrapper is locked to a fixed batch size and
        # uses caller-provided CSR buffers at fixed addresses. plan()
        # populates the wrapper's own auxiliary state into the workspace;
        # run() reads from the static CSR + workspace and is captureable.
        # Smaller batches are padded up to max_num_seqs with seq_lens=0
        # (FlashInfer treats those rows as no-op).
        # use_tensor_cores=True: required for non-power-of-2 GQA group sizes
        # (Qwen2.5-1.5B 6:1, Qwen2.5-7B 7:1).
        self._backend_request, self._backend_reason = decode_backend_choice(
            device, dtype, self._kv_dtype)
        if enable_cuda_graph:
            # Pre-allocated CSR buffers — fixed addresses for graph capture.
            self._indptr_buf = torch.zeros(
                max_num_seqs + 1, dtype=torch.int32, device=device,
            )
            self._indices_buf = torch.zeros(
                max_num_seqs * max_blocks_per_seq, dtype=torch.int32, device=device,
            )
            self._last_page_len_buf = torch.zeros(
                max_num_seqs, dtype=torch.int32, device=device,
            )
            self._wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                self._workspace,
                kv_layout="HND",
                use_cuda_graph=True,
                use_tensor_cores=True,
                paged_kv_indptr_buffer=self._indptr_buf,
                paged_kv_indices_buffer=self._indices_buf,
                paged_kv_last_page_len_buffer=self._last_page_len_buf,
                backend=self._backend_request,
            )
        else:
            # Eager-only wrapper (K1.6 hybrid path).
            self._indptr_buf = None
            self._indices_buf = None
            self._last_page_len_buf = None
            self._wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                self._workspace,
                kv_layout="HND",
                use_tensor_cores=True,
                backend=self._backend_request,
            )

        # Last-known plan inputs — if shapes match across calls we *could*
        # skip plan(), but K1 always re-plans (cheap). K3 will optimise.
        self._last_planned_signature: tuple | None = None
        # Extra plan() keywords. Empty for every dense model; the gpt-oss sink-decode
        # subclass (`FlashInferSinkDecodeRunner`) sets its layer class's window_left.
        self._plan_extra: dict = {}

        # K4.3 split state. prepare() sets _plan_valid + _actual_n;
        # run_only() reads them. Defensive defaults so a stray run_only()
        # without prepare() trips an assert.
        self._plan_valid: bool = False
        self._actual_n: int = 0

        # Host-side plan inputs (graph mode, `prepare(seq_lens_cpu=...)`). Pinned
        # indptr / last_page_len, allocated on first use, and the event recorded
        # after the last plan() that read them. See `_plan_from_host`.
        self._indptr_host: torch.Tensor | None = None
        self._last_page_len_host: torch.Tensor | None = None
        self._host_plan_done: "torch.cuda.Event | None" = None
        # `_log_resolved_backend` runs after the first plan() only.
        self._backend_logged = False

    # ------------------------------------------------------------------
    # K4.3 split: prepare() once per step (host-side, NOT captureable),
    # run_only() per layer (kernel-only, captureable in CUDA graph).
    # FlashInfer's own docs at decode.py:1620 say plan() can't be inside a
    # captured graph; this split is the production-correct architecture.
    # ------------------------------------------------------------------

    def prepare(
        self,
        block_table: torch.Tensor,   # [num_seqs, max_blocks_per_seq] int32
        seq_lens: torch.Tensor,      # [num_seqs] int32
        scale: float | None = None,
        seq_lens_cpu: "np.ndarray | None" = None,  # [num_seqs] int32, host copy of seq_lens
    ) -> int:
        """Convert (block_table, seq_lens) → CSR, write into static buffers,
        call wrapper.plan(). Returns `actual_n` (unpadded sequence count) so
        run_only() can slice the output.

        Must be called once per step OUTSIDE any captured CUDA graph region.
        Cheap (~10–30 µs at our batch sizes).

        scale defaults to 1/sqrt(head_dim) when not specified — same scaling
        the model layer would compute itself.

        ``seq_lens_cpu`` (graph mode only): the same lengths as ``seq_lens``,
        on the host. With it, plan() gets host indptr / last_page_len and never
        reads a device tensor back, so the host does not wait for the previous
        replay (`_plan_from_host`). Without it, plan() copies the device CSR to
        the host, which blocks until the stream drains.
        """
        # M3 `plan` phase (step_profile.py): one branch on a flag read at import.
        _prof = STEP_PROFILE.enabled
        _t0 = time.perf_counter() if _prof else 0.0
        self._engaged = False
        if scale is None:
            scale = 1.0 / (self.head_dim ** 0.5)
        actual_n = block_table.shape[0]
        self._actual_n = actual_n  # latched for run_only()

        if self.enable_cuda_graph:
            assert actual_n <= self.max_num_seqs, (
                f"actual num_seqs={actual_n} exceeds wrapper's "
                f"max_num_seqs={self.max_num_seqs}"
            )

            # Graph mode copies the CSR into fixed buffers (FlashInfer reads only
            # the per-seq ranges via indptr), so the fused C++ builder's
            # over-allocated indices are safe here — and it eliminates the
            # ~354 µs/step Python masked-select host-sync (v45 profile).
            indptr_full, indices_full, last_full = block_table_to_csr_fast(
                block_table, seq_lens, self.page_size,
            )
            if seq_lens_cpu is not None:
                self._plan_from_host(indices_full, seq_lens_cpu, actual_n, scale)
                self._plan_valid = True
                if not self._backend_logged:
                    _log_resolved_backend(self, "decode")
                if _prof:
                    STEP_PROFILE.record("plan", actual_n, (time.perf_counter() - _t0) * 1e3)
                return actual_n
            # Pad indptr to max_num_seqs+1; trailing entries equal the last
            # valid offset (so padded sequences own zero blocks).
            self._indptr_buf[: actual_n + 1].copy_(indptr_full)
            if actual_n < self.max_num_seqs:
                last_offset = self._indptr_buf[actual_n].item()
                self._indptr_buf[actual_n + 1 :].fill_(last_offset)
            # Indices: copy actual data; padded region untouched (kernel won't
            # read past indptr's bounds).
            n_indices = indices_full.shape[0]
            assert n_indices <= self._indices_buf.shape[0], (
                f"indices count {n_indices} exceeds buffer "
                f"{self._indices_buf.shape[0]}"
            )
            self._indices_buf[:n_indices].copy_(indices_full)
            # last_page_len: pad with 0 (no-op rows).
            self._last_page_len_buf[:actual_n].copy_(last_full)
            if actual_n < self.max_num_seqs:
                self._last_page_len_buf[actual_n:].fill_(0)

            self._wrapper.plan(
                self._indptr_buf,
                self._indices_buf,
                self._last_page_len_buf,
                self.num_qo_heads, self.num_kv_heads, self.head_dim, self.page_size,
                pos_encoding_mode="NONE",
                q_data_type=self.dtype, kv_data_type=self._kv_dtype,
                sm_scale=scale, **self._plan_extra,
            )
        elif seq_lens_cpu is not None:
            # Eager mode from host lengths: indptr and last_page_len are built on the host and
            # handed to plan() as host tensors, and the indices are gathered with a host-known
            # size. FlashInfer's `.to("cpu")` of a host tensor is a no-op, so no step waits for
            # the stream here (three blocking reads before: the masked select and two copies).
            indptr_np, last_np = host_paged_csr(seq_lens_cpu, self.page_size)
            if indptr_np.shape[0] != actual_n + 1:
                raise ValueError(
                    f"FlashInferDecodeRunner.prepare: seq_lens_cpu has {indptr_np.shape[0] - 1} "
                    f"rows, the device seq_lens has {actual_n}")
            self._eager_indptr = _host_tensor(indptr_np)
            self._eager_last_page_len = _host_tensor(last_np)
            self._eager_indices = gather_csr_indices(
                block_table, self._eager_indptr.to(block_table.device, non_blocking=True),
                int(indptr_np[-1]))
            self._wrapper.plan(
                self._eager_indptr, self._eager_indices, self._eager_last_page_len,
                self.num_qo_heads, self.num_kv_heads, self.head_dim, self.page_size,
                pos_encoding_mode="NONE",
                q_data_type=self.dtype, kv_data_type=self._kv_dtype,
                sm_scale=scale, **self._plan_extra,
            )
        else:
            # Eager mode: store the per-call CSR tensors on self so they don't
            # get garbage-collected and overwritten by activations before the
            # async FlashInfer kernels run.
            self._eager_indptr, self._eager_indices, self._eager_last_page_len = block_table_to_csr(
                block_table, seq_lens, self.page_size,
            )
            self._wrapper.plan(
                self._eager_indptr, self._eager_indices, self._eager_last_page_len,
                self.num_qo_heads, self.num_kv_heads, self.head_dim, self.page_size,
                pos_encoding_mode="NONE",
                q_data_type=self.dtype, kv_data_type=self._kv_dtype,
                sm_scale=scale, **self._plan_extra,
            )

        self._plan_valid = True
        if not self._backend_logged:
            _log_resolved_backend(self, "decode")
        if _prof:
            STEP_PROFILE.record("plan", actual_n, (time.perf_counter() - _t0) * 1e3)
        return actual_n

    def _plan_from_host(self, indices_full: torch.Tensor, seq_lens_cpu,
                        actual_n: int, scale: float) -> None:
        """Graph-mode plan() from host indptr / last_page_len.

        Why. FlashInfer 0.6.18 `BatchDecodeWithPagedKVCacheWrapper.plan`
        (`flashinfer/decode.py:1522-1523`) runs ``indptr.to("cpu")`` and
        ``last_page_len.to("cpu")``. On the device buffers this runner used to
        pass, each is a blocking device-to-host copy, so the host waited for the
        previous replay to finish before it could plan the next step. On a CPU
        tensor ``.to("cpu")`` returns the tensor itself.

        What FlashInfer does with host inputs in CUDA-graph mode
        (`decode.py:1497-1503`): it copies indptr and last_page_len into the
        wrapper's own device buffers (our `_indptr_buf`, `_last_page_len_buf`,
        the ones the captured kernel reads) with ``non_blocking=True``, which is
        asynchronous from pinned memory. ``indices`` stays a device tensor: its
        copy is asynchronous only when it is already on the device. The tile
        schedule is computed on the host from ``indptr_host`` and
        ``kv_lens_arr_host`` (`decode.py:1556`; the tensor-core branch this
        runner takes, `use_tensor_cores=True`, at `decode.py:1670-1736`) and
        lands in the workspace by ``cudaMemcpyAsync`` from the wrapper's pinned
        buffer (`include/flashinfer/attention/scheduler.cuh:887` for fa2,
        `:1156` for fa3). No stream sync anywhere in that path.

        The hazard that removing the sync opens. Two host buffers are now read
        by copies that run later on the stream: our pinned indptr /
        last_page_len, and FlashInfer's pinned int workspace. Writing either
        before the previous step's copies ran would corrupt that step's plan.
        So each host plan records `_host_plan_done` after plan(), and the next
        host plan on this runner waits for it first. The event sits before the
        previous replay in stream order, so the host waits at most for the
        replay before that one, not the one it just enqueued.

        The host CSR equals the device op's (`csrc/cache_kernels.cu`
        `block_table_to_csr_kernel`): blocks = ceil(len / page_size), indptr =
        their prefix sum, last_page_len = (len - 1) % page_size + 1, 0 for len 0.
        Rows past ``actual_n`` own no blocks.
        """
        import numpy as np

        n_max = self.max_num_seqs
        if self._indptr_host is None:
            self._indptr_host = torch.zeros(n_max + 1, dtype=torch.int32, pin_memory=True)
            self._last_page_len_host = torch.zeros(n_max, dtype=torch.int32, pin_memory=True)
            self._host_plan_done = torch.cuda.Event()
        else:
            self._host_plan_done.synchronize()

        sl = np.asarray(seq_lens_cpu, dtype=np.int32).reshape(-1)
        if sl.shape[0] != actual_n:
            raise ValueError(
                f"FlashInferDecodeRunner.prepare: seq_lens_cpu has {sl.shape[0]} rows, "
                f"the device seq_lens has {actual_n}; the host plan would describe "
                f"another batch than the kernel reads.")
        ps = self.page_size
        ip = self._indptr_host.numpy()
        lp = self._last_page_len_host.numpy()
        ip[0] = 0
        np.cumsum((sl + ps - 1) // ps, out=ip[1:actual_n + 1])
        ip[actual_n + 1:] = ip[actual_n]
        lp[:actual_n] = np.where(sl > 0, (sl - 1) % ps + 1, 0)
        lp[actual_n:] = 0

        n_indices = indices_full.shape[0]
        if n_indices > self._indices_buf.shape[0]:
            raise ValueError(
                f"indices count {n_indices} exceeds buffer {self._indices_buf.shape[0]}")
        self._indices_buf[:n_indices].copy_(indices_full)
        self._wrapper.plan(
            self._indptr_host,
            self._indices_buf,
            self._last_page_len_host,
            self.num_qo_heads, self.num_kv_heads, self.head_dim, self.page_size,
            pos_encoding_mode="NONE",
            q_data_type=self.dtype, kv_data_type=self._kv_dtype,
            sm_scale=scale, **self._plan_extra,
        )
        self._host_plan_done.record()

    def run_only(
        self,
        query: torch.Tensor,         # [actual_n, num_qo_heads, head_dim]
        kv_cache: "PagedKVCache",
        layer_idx: int,
    ) -> torch.Tensor:
        """Run only the FlashInfer attention kernel — no plan(). Captureable.

        Assumes prepare() has been called this step. Returns
        [actual_n, num_qo_heads, head_dim].
        """
        if not self._engaged:
            self._engaged = True
            _engage("flashinfer_decode")
        return self._run(query, kv_cache, layer_idx)

    def _run(self, query: torch.Tensor, kv_cache: "PagedKVCache", layer_idx: int,
             return_lse: bool = False):
        """The wrapper's run() for this step's plan. With ``return_lse`` it returns
        ``(out, lse)``; ``lse`` is ``[actual_n, num_qo_heads]`` float32, sliced like ``out``."""
        assert getattr(self, "_plan_valid", False), (
            "FlashInferDecodeRunner.run_only() called before prepare(). "
            "Call kv_cache._flashinfer_runner.prepare(block_table, seq_lens, scale) "
            "once per step before invoking the model forward."
        )
        actual_n = self._actual_n if self.enable_cuda_graph else query.shape[0]

        # Pad query up to max_num_seqs in graph mode (FlashInfer's
        # captured kernel was sized to max_num_seqs and always reads that
        # many rows; padded rows produce zeros).
        if self.enable_cuda_graph and actual_n < self.max_num_seqs:
            query_padded = torch.zeros(
                self.max_num_seqs, self.num_qo_heads, self.head_dim,
                dtype=query.dtype, device=query.device,
            )
            query_padded[:actual_n] = query
            query = query_padded

        # Slice K and V for this layer; force contiguous (FlashInfer needs it
        # and our cache view across [layer_idx, 0/1] is non-contiguous).
        k_cache = kv_cache.cache[layer_idx, 0]
        v_cache = kv_cache.cache[layer_idx, 1]
        if not k_cache.is_contiguous():
            k_cache = k_cache.contiguous()
        if not v_cache.is_contiguous():
            v_cache = v_cache.contiguous()
        lse = None
        if self._kv_dtype is torch.float8_e4m3fn:
            # Per-call scalar scales from the CPU mirror — no device sync
            # (same rationale as the v1 kernel arm's GPU-tensor-slice rule;
            # here the wrapper wants Python floats, not tensors).
            out = self._wrapper.run(
                query, (k_cache, v_cache),
                k_scale=kv_cache.k_scale_cpu[layer_idx],
                v_scale=kv_cache.v_scale_cpu[layer_idx],
            )
        elif return_lse:
            out, lse = self._wrapper.run(query, (k_cache, v_cache), return_lse=True)
        else:
            out = self._wrapper.run(query, (k_cache, v_cache))

        if self.enable_cuda_graph and out.shape[0] > actual_n:
            out = out[:actual_n]
            if lse is not None:
                lse = lse[:actual_n]
        return (out, lse) if return_lse else out

    def run_only_native(
        self,
        query: torch.Tensor,
        kv_cache: "PagedKVCache",
        layer_idx: int,
        sink: torch.Tensor | None = None,
        window_left: int = -1,
    ) -> torch.Tensor:
        """Torch-free-kernel decode via ``torch.ops.tnd_paged.flashinfer_decode``
        (Phase 2 of the torch-free work) — the C++ ``tnd::flashinfer_paged_decode`` that links no
        libtorch (csrc/attention/flashinfer_decode.{h,cu}). Drop-in for run_only()
        on the EAGER path: hands the kernel the same q / per-layer K,V slices and
        the CSR the eager prepare() already latched. fp8-KV is NOT handled here
        (the native kernel takes no k/v scales yet) — callers must exclude fp8.
        Graph-mode native is future (fixed CSR buffers).

        ``sink`` (gpt-oss, plan G3a): ``[num_heads]`` fp32 learned logit per
        head, or None (every other model). ``window_left``: -1 (full
        attention) or a sliding window size. Both forward straight to the op;
        see flashinfer_decode.h for the exact correction."""
        if not self._engaged:
            self._engaged = True
            _engage("flashinfer_decode")
        assert getattr(self, "_plan_valid", False), (
            "run_only_native() called before prepare()."
        )
        assert not self.enable_cuda_graph, (
            "run_only_native: eager path only (graph-mode native decode is future)."
        )
        ind = getattr(self, "_eager_indptr", None)
        assert ind is not None, (
            "run_only_native: eager CSR not latched — prepare() must have run eagerly."
        )
        k_cache = kv_cache.cache[layer_idx, 0]
        v_cache = kv_cache.cache[layer_idx, 1]
        if not k_cache.is_contiguous():
            k_cache = k_cache.contiguous()
        if not v_cache.is_contiguous():
            v_cache = v_cache.contiguous()
        out = torch.empty_like(query)
        # sm_scale = 1/sqrt(head_dim) — matches FlashInfer's default + the wrapper path.
        scale = 1.0 / (self.head_dim ** 0.5)
        torch.ops.tnd_paged.flashinfer_decode(
            out, query, k_cache, v_cache,
            self._eager_indptr, self._eager_indices, self._eager_last_page_len,
            float(scale), sink, int(window_left),
        )
        return out

    def run(
        self,
        query: torch.Tensor,
        kv_cache: "PagedKVCache",
        layer_idx: int,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        scale: float,
        max_seq_len: int,
    ) -> torch.Tensor:
        """Eager-mode convenience: prepare + run_only in one call. Not
        captureable. Production path uses prepare()/run_only() separately
        so plan() runs outside the captured region.
        """
        del max_seq_len  # not needed; FlashInfer uses indptr/last_page_len
        self.prepare(block_table, seq_lens, scale)
        return self.run_only(query, kv_cache, layer_idx)


# ----------------------------------------------------------------------------
# Verify-attention (FlashInfer paged-prefill): K+1 query tokens per verify request.
#
# A spec-decode verify request enters the batch as a PREFILL row carrying K+1
# query tokens (the proposed window). The correct conditioning for each of those
# K+1 positions is "full confirmed prefix + window[0..j]" — i.e. the paged KV
# cache, NOT the K+1-token query window's own K/V (which is all the existing
# `prefill_attention` varlen path sees). A single
# `BatchPrefillWithPagedKVCacheWrapper.run` over the K+1 queries against the
# paged KV with causal=True end-aligns query row i to KV position prefix_len+i,
# giving exactly the per-position greedy-verify conditioning in ONE forward
# (vs the K+1-sequential-decode workaround).
# ----------------------------------------------------------------------------


def build_verify_qo_indptr(
    num_verify: int,
    K: int,
    device: str = "cuda",
) -> torch.Tensor:
    """Cumulative query-offset pointer for the verify prefill.

    Each verify request contributes K+1 query tokens (the proposed window of
    length K plus the bonus/last confirmed position). In the linear-K-chain case
    all verify rows have the same K+1 count, so:

        qo_indptr = [0, K+1, 2*(K+1), ..., num_verify*(K+1)]

    Mirrors the CSR `indptr` convention of `block_table_to_csr` (offset 0 first,
    then cumulative). For the single-request verify driver (num_verify=1) this is
    simply [0, K+1].

    Returns:
        qo_indptr: [num_verify + 1] int32 on `device`.
    """
    qo_lens = torch.full((num_verify,), K + 1, dtype=torch.int32, device=device)
    qo_indptr = torch.zeros(num_verify + 1, dtype=torch.int32, device=device)
    qo_indptr[1:] = torch.cumsum(qo_lens, dim=0).to(torch.int32)
    return qo_indptr


_LOG2E = 1.4426950408889634  # log2(e)


def apply_sink_correction(out: torch.Tensor, lse: torch.Tensor,
                          sink: torch.Tensor) -> torch.Tensor:
    """Attention with a learned sink logit per head, from attention without it.

    A sink adds ``exp(sink)`` to the softmax denominator and contributes no value, so
    ``out_sink = out * S / (S + exp(sink))`` with ``S = exp(lse_natural)``. FlashInfer returns
    ``lse`` in base 2 (``lse2 = lse_natural * log2(e)``, `tests/test_attention_sink.py`), so the
    factor is ``1 / (1 + 2 ** (sink * log2(e) - lse2))``: the formula of
    ``csrc/attention/flashinfer_decode.cu`` ``sink_correction_kernel``. A ``-inf`` sink gives a
    factor of exactly 1.0.

    ``out`` ``[rows, heads, dim]`` (fp16/bf16), ``lse`` ``[rows, heads]`` float32 (base 2),
    ``sink`` ``[heads]`` float32 (natural units). Elementwise torch, so it captures into a CUDA graph.
    """
    factor = torch.reciprocal(1.0 + torch.exp2(sink.float() * _LOG2E - lse.float()))
    return (out.float() * factor.unsqueeze(-1)).to(out.dtype)


class FlashInferSinkDecodeRunner(FlashInferDecodeRunner):
    """gpt-oss decode rows on FlashInfer's decode kernel, with the attention sink applied after.

    Why: a benchmark run on 2026-11-23 (1x H100)
    measured gpt-oss full-layer decode attention on the sink prefill wrapper at 20.6 ms per step
    for 12 rows at 17k context, 9.1x its bandwidth floor. A decode row is a one-token query; this
    runner plans FlashInfer's decode wrapper (tensor cores, fa2, split over the KV length) with
    the layer class's ``window_left``, runs it with ``return_lse=True`` and applies
    :func:`apply_sink_correction`. Same interface as the sink ``FlashInferPrefillRunner``:
    ``prepare(block_table, seq_lens, qo_indptr, scale)`` (``qo_indptr`` must be one query token per
    row and is not read) and ``run_only(query, kv_cache, layer_idx, sink)``.

    Decode rows only. fp8 KV is refused, as on the sink prefill runner.
    """

    def __init__(self, *args, sink_window_left: int, **kwargs):
        if kwargs.get("kv_dtype") is torch.float8_e4m3fn:
            raise NotImplementedError(
                "FlashInferSinkDecodeRunner: an fp8 KV cache is not wired (the sink "
                "prefill runner refuses it too).")
        super().__init__(*args, **kwargs)
        self._sink_window_left = int(sink_window_left)
        self._plan_extra = {"window_left": self._sink_window_left}

    def prepare(self, block_table: torch.Tensor, seq_lens: torch.Tensor,
                qo_indptr: torch.Tensor | None = None, scale: float | None = None,
                seq_lens_cpu=None) -> int:
        return super().prepare(block_table, seq_lens, scale=scale, seq_lens_cpu=seq_lens_cpu)

    def run_only(self, query: torch.Tensor, kv_cache: "PagedKVCache", layer_idx: int,
                 sink: torch.Tensor | None = None) -> torch.Tensor:
        if sink is None:
            raise ValueError("FlashInferSinkDecodeRunner.run_only needs this layer's sink")
        if not self._engaged:
            self._engaged = True
            _engage(f"flashinfer_sink_decode(window_left={self._sink_window_left})")
        out, lse = self._run(query, kv_cache, layer_idx, return_lse=True)
        return apply_sink_correction(out, lse, sink)


class FlashInferPrefillRunner:
    """Owns (or shares) a workspace + paged-prefill wrapper for verify rows.

    Mirrors `FlashInferDecodeRunner`: same __init__ signature, same
    workspace-ownership semantics (`shared_workspace` reuses the decode runner's
    buffer), same `prepare()`/`run_only()` split, and reuses `block_table_to_csr`
    unchanged for the paged-KV CSR. The ONLY structural difference vs decode is
    that the PREFILL `plan()` takes `qo_indptr` as its FIRST positional arg (the
    decode `plan()` has no qo_indptr at all — copying the decode prepare()
    verbatim would silently shift every positional arg by one).

    `enable_cuda_graph` is honoured. False (the default, every eager caller:
    the V4 and Llama verify rows, gpt-oss's eager sink runners) builds the
    wrapper over per-step CSR tensors. True builds it over fixed-address
    qo/kv indptr, indices and last-page buffers sized by `max_num_seqs` and
    `max_blocks_per_seq`, so run() (never plan(), which is host work) can be
    captured: the verify graph (`verify_cuda_graph.py`), the single-row prefill
    graph (`prefill_cuda_graph.py`) and gpt-oss's decode graph
    (`TndGptOssForCausalLM._graph_sink_runners`, sink variant) use it.

    Workspace sharing with the decode runner is safe because the decode and
    verify segments are separate kernel launches within a step (never
    concurrent). If a future change runs them on separate streams concurrently,
    they need separate workspaces.
    """

    def __init__(
        self,
        max_num_seqs: int,
        max_blocks_per_seq: int,
        page_size: int,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: str = "cuda",
        workspace_mb: int = 64,
        enable_cuda_graph: bool = False,  # True: fixed-address buffers, see the class docstring
        shared_workspace: torch.Tensor | None = None,
        kv_dtype: "torch.dtype | None" = None,
        sink_window_left: int | None = None,
    ):
        """``sink_window_left`` (plan G3b, gpt-oss): None (default, every model
        before gpt-oss) keeps ``BatchPrefillWithPagedKVCacheWrapper``. An int
        builds FlashInfer's own ``BatchAttentionWithAttentionSinkWrapper``
        instead — a subclass of that same wrapper, same buffers and graph mode,
        whose JIT variant adds one learned sink logit per head to the softmax
        denominator (FA3 on sm_90a, FA2 elsewhere; FlashInfer v0.6.13's
        ``tests/attention/test_attention_sink.py`` covers prefill, chunked
        prefill and incremental generation). The value is the layer class's
        sliding window (-1 = full attention): FlashInfer specialises the kernel
        on it, so a model with window and full layers builds one runner per
        class. ``run_only`` then needs that layer's ``sink``."""
        if not _flashinfer_available:
            raise RuntimeError(
                "flashinfer-python is not installed; "
                "FlashInferPrefillRunner cannot be constructed."
            )
        import flashinfer

        self._sink_window_left = sink_window_left
        if sink_window_left is not None and not hasattr(
                flashinfer, "BatchAttentionWithAttentionSinkWrapper"):
            raise RuntimeError(
                "FlashInferPrefillRunner(sink_window_left=...) needs "
                "flashinfer.BatchAttentionWithAttentionSinkWrapper (FlashInfer "
                ">= v0.6.13, the version CMakeLists.txt pins); this flashinfer "
                "has none.")

        self.max_num_seqs = max_num_seqs
        self.max_blocks_per_seq = max_blocks_per_seq
        self.page_size = page_size
        self.num_qo_heads = num_qo_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = device

        # KV storage dtype — mirrors FlashInferDecodeRunner (see there for the
        # fa2 fp8-KV / fp16-query rationale). None -> compute dtype, so
        # existing (non-fp8) callers are byte-identical.
        self._kv_dtype = kv_dtype if kv_dtype is not None else dtype
        if self._kv_dtype is torch.float8_e4m3fn:
            assert dtype in (torch.float16, torch.bfloat16), (
                f"FlashInferPrefillRunner: kv_dtype=float8_e4m3fn requires a "
                f"fp16/bf16 compute dtype (fa2 fp8-KV path), got {dtype}"
            )
            if sink_window_left is not None:
                # The sink wrapper's JIT variant takes no per-call k/v scales,
                # and upstream tests it with bf16/fp16 KV only.
                raise NotImplementedError(
                    "FlashInferPrefillRunner: sink_window_left with an fp8 KV "
                    "cache is not wired (the sink variant takes no k/v scales).")
        # Set by prepare(); the sink variant takes sm_scale at run(), not plan().
        self._sm_scale: float | None = None

        def _make_wrapper(workspace, **kw):
            if sink_window_left is None:
                return flashinfer.BatchPrefillWithPagedKVCacheWrapper(workspace, **kw)
            return flashinfer.BatchAttentionWithAttentionSinkWrapper(
                workspace, **kw,
                backend="auto",
                q_data_type=dtype,
                kv_data_type=self._kv_dtype,
                head_dim_qk=head_dim,
                head_dim_vo=head_dim,
                window_left=sink_window_left,
            )

        # Graph mode (#7 verify-graph / v41): when enabled the prefill wrapper
        # is locked to a fixed batch size and uses caller-provided CSR + qo
        # buffers at fixed addresses, so the verify forward's run() (not plan())
        # is captureable in a CUDA graph — exactly the pattern the decode runner
        # uses, plus a qo_indptr_buf. Eager-only when False (the legacy V4 path).
        self.enable_cuda_graph = bool(enable_cuda_graph)

        # Workspace buffer — shared with the decode runner when provided
        # (the two wrappers never run concurrently within a step).
        if shared_workspace is not None:
            self._workspace = shared_workspace
            self._owns_workspace = False
        else:
            workspace_bytes = workspace_mb * 1024 * 1024
            self._workspace = torch.zeros(
                workspace_bytes, dtype=torch.uint8, device=device,
            )
            self._owns_workspace = True

        # kv_layout="HND" matches TND's cache
        # [num_blocks, num_kv_heads, block_size, head_dim] — same tuple the
        # decode runner passes. (The FlashInfer prefill DOC example uses "NHD"
        # with a different cache layout; do NOT copy that.)
        if self.enable_cuda_graph:
            # Persistent fixed-address buffers (mirror the decode runner, plus
            # qo_indptr_buf which prefill needs). Sizes bound the max verify
            # batch: qo/kv indptr [max_num_seqs+1], indices
            # [max_num_seqs*max_blocks_per_seq], last_page_len [max_num_seqs].
            self._qo_indptr_buf = torch.zeros(
                max_num_seqs + 1, dtype=torch.int32, device=device,
            )
            self._indptr_buf = torch.zeros(
                max_num_seqs + 1, dtype=torch.int32, device=device,
            )
            self._indices_buf = torch.zeros(
                max_num_seqs * max_blocks_per_seq, dtype=torch.int32, device=device,
            )
            self._last_page_len_buf = torch.zeros(
                max_num_seqs, dtype=torch.int32, device=device,
            )
            self._wrapper = _make_wrapper(
                self._workspace,
                kv_layout="HND",
                use_cuda_graph=True,
                qo_indptr_buf=self._qo_indptr_buf,
                paged_kv_indptr_buf=self._indptr_buf,
                paged_kv_indices_buf=self._indices_buf,
                paged_kv_last_page_len_buf=self._last_page_len_buf,
            )
        else:
            self._qo_indptr_buf = None
            self._indptr_buf = None
            self._indices_buf = None
            self._last_page_len_buf = None
            self._wrapper = _make_wrapper(
                self._workspace,
                kv_layout="HND",
            )

        # K4.3-style split state.
        self._plan_valid: bool = False
        self._actual_n: int = 0
        # `_log_resolved_backend` runs after the first plan() only.
        self._backend_logged = False
        # Latched per-call tensors so they outlive prepare() and aren't
        # garbage-collected before the async FlashInfer kernels run.
        self._eager_qo_indptr: torch.Tensor | None = None
        self._eager_indptr: torch.Tensor | None = None
        self._eager_indices: torch.Tensor | None = None
        self._eager_last_page_len: torch.Tensor | None = None

    def prepare(
        self,
        block_table: torch.Tensor,   # [num_verify, max_blocks_per_seq] int32
        seq_lens: torch.Tensor,      # [num_verify] int32 — FULL paged length
        qo_indptr: torch.Tensor,     # [num_verify + 1] int32 — cumulative K+1
        scale: float | None = None,
        *,
        seq_lens_cpu=None,           # [num_verify] host copy of seq_lens (eager host plan)
        qo_indptr_cpu=None,          # [num_verify + 1] host copy of qo_indptr
    ) -> int:
        """Convert (block_table, seq_lens) → paged-KV CSR (reusing
        `block_table_to_csr` unchanged), then call the PREFILL wrapper's plan()
        with `qo_indptr` FIRST. Returns `actual_n` (verify request count).

        HAZARD (causal end-alignment): `seq_lens` MUST be the FULL paged length
        of each verify request (prefix_len + K+1 = positions[K]+1), NOT just the
        prefix. FlashInfer's causal=True end-aligns query row i to absolute KV
        position `kv_len - qo_len + i = prefix_len + i`; passing prefix_len
        instead mis-aligns the window. The caller (model_runner) is responsible
        for passing the full paged length.

        Must be called once per step OUTSIDE any captured CUDA graph region. In graph mode
        (gpt-oss's sink runners, the verify and prefill graph banks) FlashInfer's plan() copies the
        qo/kv indptr, indices and last-page arrays into the persistent buffers the captured run
        reads. Without host lengths, those arrays are the device buffers themselves and plan()
        reads three of them back to the host (`.to("cpu")`), which blocks until the stream drains.

        ``seq_lens_cpu`` + ``qo_indptr_cpu``: the same lengths on the host. With them, plan() gets
        host qo_indptr / indptr / last_page_len and device indices gathered at a host-known size,
        so the step does not block on the stream (four blocking reads without: the masked select
        and FlashInfer's three `.to("cpu")` copies). In graph mode the host arrays are padded to
        the static buffers' length (`_prepare_graph_from_host`). Give both or neither.
        """
        if (seq_lens_cpu is None) != (qo_indptr_cpu is None):
            raise ValueError(
                "FlashInferPrefillRunner.prepare: pass seq_lens_cpu and qo_indptr_cpu together "
                "(a host plan needs both), or neither")
        self._engaged = False
        if scale is None:
            scale = 1.0 / (self.head_dim ** 0.5)
        self._sm_scale = float(scale)
        # The sink variant (sink_window_left set) takes sm_scale at run() as a
        # JIT scalar and must plan with the same window_left it was built with —
        # FlashInfer's own sink test plans exactly this way. Every other runner
        # plans as before.
        if self._sink_window_left is None:
            _plan_kw = {"pos_encoding_mode": "NONE", "sm_scale": scale}
        else:
            _plan_kw = {"window_left": self._sink_window_left}
        actual_n = block_table.shape[0]
        self._actual_n = actual_n

        if qo_indptr.dtype != torch.int32:
            qo_indptr = qo_indptr.to(torch.int32)

        _t0 = time.perf_counter_ns() if _PLAN_PROF else 0

        if seq_lens_cpu is not None:
            if self.enable_cuda_graph:
                return self._prepare_graph_from_host(
                    block_table, seq_lens_cpu, qo_indptr_cpu, actual_n, _plan_kw, _t0)
            return self._prepare_eager_from_host(
                block_table, seq_lens_cpu, qo_indptr_cpu, actual_n, _plan_kw, _t0)

        # Reuse block_table_to_csr UNCHANGED — it already returns exactly
        # (paged_kv_indptr, paged_kv_indices, paged_kv_last_page_len).
        # `_fast` is the same contract through one fused CUDA op with no host
        # sync; it over-allocates `indices` and FlashInfer reads per-seq ranges
        # through `indptr`, so trailing entries are ignored (its docstring).
        _csr = block_table_to_csr_fast if _CSR_FAST else block_table_to_csr
        with _rf("tnd::fi_prefill_csr"):
            indptr, indices, last_page_len = _csr(
                block_table, seq_lens, self.page_size,
            )

        _t_csr = time.perf_counter_ns() if _PLAN_PROF else 0

        if self.enable_cuda_graph:
            # Graph mode: copy the variable CSR + qo_indptr into the persistent
            # buffers the wrapper was constructed with (their addresses are baked
            # into the captured graph). plan() rewrites the wrapper's auxiliary
            # state into the workspace; the captured run() reads from these fixed
            # buffers. Pad indptr/qo_indptr trailing entries to the last offset so
            # padded rows own zero query/blocks (mirror the decode runner).
            assert actual_n <= self.max_num_seqs, (
                f"verify actual_n={actual_n} exceeds max_num_seqs={self.max_num_seqs}"
            )
            self._qo_indptr_buf[: actual_n + 1].copy_(qo_indptr)
            self._indptr_buf[: actual_n + 1].copy_(indptr)
            if actual_n < self.max_num_seqs:
                # Pad on the device: a broadcast copy of the last offset. `.item()` here was a
                # host<->device sync on every gpt-oss decode step (two per runner, two runners).
                tail = self.max_num_seqs - actual_n
                self._qo_indptr_buf[actual_n + 1 :].copy_(
                    self._qo_indptr_buf[actual_n : actual_n + 1].expand(tail)
                )
                self._indptr_buf[actual_n + 1 :].copy_(
                    self._indptr_buf[actual_n : actual_n + 1].expand(tail)
                )
            n_indices = indices.shape[0]
            assert n_indices <= self._indices_buf.shape[0], (
                f"verify indices {n_indices} exceeds buffer {self._indices_buf.shape[0]}"
            )
            self._indices_buf[:n_indices].copy_(indices)
            self._last_page_len_buf[:actual_n].copy_(last_page_len)
            if actual_n < self.max_num_seqs:
                self._last_page_len_buf[actual_n:].fill_(0)

            _t_buf = time.perf_counter_ns() if _PLAN_PROF else 0

            # plan() stays OUTSIDE the captured region (it does host syncs).
            # disable_split_kv=True for deterministic tiling within the graph.
            _plan_ctx = _rf("tnd::fi_prefill_plan")
            _plan_ctx.__enter__()
            self._wrapper.plan(
                self._qo_indptr_buf,
                self._indptr_buf,
                self._indices_buf,
                self._last_page_len_buf,
                self.num_qo_heads,
                self.num_kv_heads,
                self.head_dim,
                self.page_size,
                causal=True,
                q_data_type=self.dtype,
                kv_data_type=self._kv_dtype,
                disable_split_kv=True,
                **_plan_kw,
            )
            _plan_ctx.__exit__(None, None, None)
            if _PLAN_PROF:
                _plan_prof_record(
                    _t0, _t_csr, _t_buf, time.perf_counter_ns(),
                    actual_n, int(indices.shape[0]),
                )
            self._plan_valid = True
            if not self._backend_logged:
                _log_resolved_backend(self, "paged-prefill")
            return actual_n

        # Latch tensors so they survive until run_only()'s async kernels read
        # them (same defensive pattern as the eager decode path).
        self._eager_qo_indptr = qo_indptr
        self._eager_indptr = indptr
        self._eager_indices = indices
        self._eager_last_page_len = last_page_len

        # PREFILL plan(): qo_indptr is the FIRST positional arg.
        # pos_encoding_mode="NONE": the model applies RoPE to q/k BEFORE
        # write_kv_cache, so FlashInfer must NOT re-apply it.
        _t_buf = time.perf_counter_ns() if _PLAN_PROF else 0
        _plan_ctx = _rf("tnd::fi_prefill_plan")
        _plan_ctx.__enter__()
        self._wrapper.plan(
            qo_indptr,
            indptr,
            indices,
            last_page_len,
            self.num_qo_heads,
            self.num_kv_heads,
            self.head_dim,
            self.page_size,
            causal=True,
            q_data_type=self.dtype,
            kv_data_type=self._kv_dtype,
            **_plan_kw,
        )
        _plan_ctx.__exit__(None, None, None)
        if _PLAN_PROF:
            _plan_prof_record(
                _t0, _t_csr, _t_buf, time.perf_counter_ns(),
                actual_n, int(indices.shape[0]),
            )

        self._plan_valid = True
        if not self._backend_logged:
            _log_resolved_backend(self, "paged-prefill")
        return actual_n

    def _prepare_eager_from_host(self, block_table: torch.Tensor, seq_lens_cpu, qo_indptr_cpu,
                                 actual_n: int, plan_kw: dict, t0: int) -> int:
        """Eager plan() from host qo_indptr / indptr / last_page_len (see `prepare`)."""
        import numpy as np

        indptr_np, last_np = host_paged_csr(seq_lens_cpu, self.page_size)
        qo_np = np.asarray(qo_indptr_cpu, dtype=np.int32).reshape(-1)
        if indptr_np.shape[0] != actual_n + 1 or qo_np.shape[0] != actual_n + 1:
            raise ValueError(
                f"FlashInferPrefillRunner.prepare: host lengths describe "
                f"{indptr_np.shape[0] - 1} / {qo_np.shape[0] - 1} rows, the device block table "
                f"has {actual_n}")
        _t_csr = time.perf_counter_ns() if _PLAN_PROF else 0
        # Latch every tensor until run_only()'s async kernels have read it.
        self._eager_qo_indptr = _host_tensor(qo_np)
        self._eager_indptr = _host_tensor(indptr_np)
        self._eager_last_page_len = _host_tensor(last_np)
        self._eager_indices = gather_csr_indices(
            block_table, self._eager_indptr.to(block_table.device, non_blocking=True),
            int(indptr_np[-1]))
        _t_buf = time.perf_counter_ns() if _PLAN_PROF else 0
        with _rf("tnd::fi_prefill_plan"):
            self._wrapper.plan(
                self._eager_qo_indptr,
                self._eager_indptr,
                self._eager_indices,
                self._eager_last_page_len,
                self.num_qo_heads,
                self.num_kv_heads,
                self.head_dim,
                self.page_size,
                causal=True,
                q_data_type=self.dtype,
                kv_data_type=self._kv_dtype,
                **plan_kw,
            )
        if _PLAN_PROF:
            _plan_prof_record(t0, _t_csr, _t_buf, time.perf_counter_ns(),
                              actual_n, int(self._eager_indices.shape[0]))
        self._plan_valid = True
        if not self._backend_logged:
            _log_resolved_backend(self, "paged-prefill")
        return actual_n

    def _prepare_graph_from_host(self, block_table: torch.Tensor, seq_lens_cpu, qo_indptr_cpu,
                                 actual_n: int, plan_kw: dict, t0: int) -> int:
        """Graph-mode plan() from host qo_indptr / indptr / last_page_len (see `prepare`).

        Why. The graph wrapper's plan() runs ``.to("cpu")`` on its qo_indptr, kv indptr and
        last_page_len arguments (`prefill.py`, the start of `plan`). On the device buffers this
        runner used to pass, each is a blocking device-to-host copy, so the host waited for the
        previous replay to finish before it could plan the next one: three blocking reads per
        replay. On a host tensor `.to("cpu")` returns the tensor itself.

        What plan() does with host inputs in graph mode: it copies all four arrays into the
        wrapper's own device buffers (`_qo_indptr_buf`, `_indptr_buf`, `_indices_buf`,
        `_last_page_len_buf`, the ones the captured kernel reads), so every static address stays
        the same. The indptr and last_page_len copies are non-blocking from pinned memory
        (`_host_tensor`). The indices stay a device tensor: they are gathered on the device, at
        the host-known size, into `_indices_buf` here, and plan() copies that buffer onto itself.

        The arrays have the values the device path gave plan(): the qo and kv indptr repeat their
        last offset up to ``max_num_seqs + 1`` entries and last_page_len is 0 past the real rows,
        so a padded row owns no query tokens and no blocks.
        """
        import numpy as np

        n_max = self.max_num_seqs
        if actual_n > n_max:
            raise ValueError(
                f"FlashInferPrefillRunner.prepare: actual_n={actual_n} exceeds "
                f"max_num_seqs={n_max}")
        indptr_np, last_np = host_paged_csr(seq_lens_cpu, self.page_size)
        qo_np = np.asarray(qo_indptr_cpu, dtype=np.int32).reshape(-1)
        if indptr_np.shape[0] != actual_n + 1 or qo_np.shape[0] != actual_n + 1:
            raise ValueError(
                f"FlashInferPrefillRunner.prepare: host lengths describe "
                f"{indptr_np.shape[0] - 1} / {qo_np.shape[0] - 1} rows, the device block table "
                f"has {actual_n}")
        total = int(indptr_np[-1])
        if total > self._indices_buf.shape[0]:
            raise ValueError(
                f"FlashInferPrefillRunner.prepare: verify indices {total} exceeds buffer "
                f"{self._indices_buf.shape[0]}")
        qo_pad = np.full(n_max + 1, qo_np[-1], dtype=np.int32)
        qo_pad[: actual_n + 1] = qo_np
        kv_pad = np.full(n_max + 1, total, dtype=np.int32)
        kv_pad[: actual_n + 1] = indptr_np
        last_pad = np.zeros(n_max, dtype=np.int32)
        last_pad[:actual_n] = last_np
        _t_csr = time.perf_counter_ns() if _PLAN_PROF else 0
        # Latch every tensor until the async copies and kernels have read it.
        self._eager_qo_indptr = _host_tensor(qo_pad)
        self._eager_indptr = _host_tensor(kv_pad)
        self._eager_last_page_len = _host_tensor(last_pad)
        # The gather takes the real rows' indptr: its length is block_table's row count.
        indices = gather_csr_indices(
            block_table,
            self._eager_indptr[: actual_n + 1].to(block_table.device, non_blocking=True),
            total)
        self._indices_buf[:total].copy_(indices)
        _t_buf = time.perf_counter_ns() if _PLAN_PROF else 0
        # plan() stays OUTSIDE the captured region. disable_split_kv=True for deterministic
        # tiling within the graph.
        with _rf("tnd::fi_prefill_plan"):
            self._wrapper.plan(
                self._eager_qo_indptr,
                self._eager_indptr,
                self._indices_buf,
                self._eager_last_page_len,
                self.num_qo_heads,
                self.num_kv_heads,
                self.head_dim,
                self.page_size,
                causal=True,
                q_data_type=self.dtype,
                kv_data_type=self._kv_dtype,
                disable_split_kv=True,
                **plan_kw,
            )
        if _PLAN_PROF:
            _plan_prof_record(t0, _t_csr, _t_buf, time.perf_counter_ns(), actual_n, total)
        self._plan_valid = True
        if not self._backend_logged:
            _log_resolved_backend(self, "paged-prefill")
        return actual_n

    def run_only(
        self,
        query: torch.Tensor,         # [total_query_tokens, num_qo_heads, head_dim]
        kv_cache: "PagedKVCache",
        layer_idx: int,
        sink: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run only the FlashInfer paged-prefill kernel — no plan().

        `query` packs all verify rows' K+1 query tokens contiguously
        (total_query_tokens = qo_indptr[-1]). Returns the attention output with
        the same leading dimension.

        ``sink``: this layer's ``[num_qo_heads]`` float32 sink logits. Required
        when the runner was built with ``sink_window_left``, refused otherwise —
        the plain wrapper would compute attention without it.

        Assumes prepare() has been called this step.
        """
        if (self._sink_window_left is None) != (sink is None):
            raise ValueError(
                "FlashInferPrefillRunner.run_only: a runner built with "
                "sink_window_left needs this layer's sink, and one built without "
                f"it takes none (sink_window_left={self._sink_window_left}, "
                f"sink {'given' if sink is not None else 'missing'}).")
        if not self._engaged:
            self._engaged = True
            # A sink runner is FlashInfer's AttentionSink JIT variant, not the
            # plain paged prefill, so it names itself; gpt-oss builds two (the
            # sliding window and the full layers), so two lines prove both ran.
            _engage("flashinfer_paged_prefill" if self._sink_window_left is None
                    else f"flashinfer_sink_prefill(window_left={self._sink_window_left})")
        assert getattr(self, "_plan_valid", False), (
            "FlashInferPrefillRunner.run_only() called before prepare(). "
            "Call kv_cache._flashinfer_prefill_runner.prepare("
            "block_table, seq_lens, qo_indptr, scale) once per step before "
            "invoking the model forward."
        )

        # Slice K and V for this layer; force contiguous (FlashInfer needs it
        # and the cache view across [layer_idx, 0/1] is non-contiguous) —
        # identical to the decode runner.
        k_cache = kv_cache.cache[layer_idx, 0]
        v_cache = kv_cache.cache[layer_idx, 1]
        if not k_cache.is_contiguous():
            k_cache = k_cache.contiguous()
        if not v_cache.is_contiguous():
            v_cache = v_cache.contiguous()
        if sink is not None:
            # BatchAttentionWithAttentionSinkWrapper's JIT variant reads its
            # additional tensor (sink) and scalar (sm_scale) positionally, in
            # that order — FlashInfer's own test calls run(q, (k, v), sink, sm_scale).
            return self._wrapper.run(query, (k_cache, v_cache), sink, self._sm_scale)
        if self._kv_dtype is torch.float8_e4m3fn:
            # Per-call scalar scales from the CPU mirror — mirrors the decode
            # runner's run_only (see there for rationale).
            out = self._wrapper.run(
                query, (k_cache, v_cache),
                k_scale=kv_cache.k_scale_cpu[layer_idx],
                v_scale=kv_cache.v_scale_cpu[layer_idx],
            )
        else:
            out = self._wrapper.run(query, (k_cache, v_cache))
        return out


# ----------------------------------------------------------------------------
# Multi-head Latent Attention (MLA) decode — DeepSeek-V2/V3/R1.
#
# DeepSeek's attention stores a SINGLE latent KV per token instead of per-head
# K and V tensors: the paged cache is one [num_blocks, block_size, Lkv+R]
# buffer (Lkv=kv_lora_rank, R=qk_rope_head_dim), with `[..., :Lkv]` the
# compressed KV (ckv) and `[..., Lkv:]` the decoupled RoPE key (kpe). At decode
# the W_UK / W_UV up-projections are *absorbed* into the query/output paths, so
# attention runs as MQA in the Lkv-wide latent space — the model layer feeds
# already-absorbed q_nope (Lkv-wide) + q_pe (R-wide) and consumes a latent-space
# output (Lkv-wide), then applies W_UV + o_proj itself.
#
# FlashInfer exposes this as `flashinfer.mla.BatchMLAPagedAttentionWrapper`.
# It does NOT perform the W_UK/W_UV absorption — that stays in the model layer
# (the MLA backend design). This runner mirrors
# `FlashInferDecodeRunner`'s prepare()/run_only()/_plan_valid lifecycle and
# reuses `block_table_to_csr` unchanged. v1 is eager-only (no CUDA-graph
# capture); MLA graph capture is a follow-up.
# ----------------------------------------------------------------------------


# (kv_lora_rank, qk_rope_head_dim) combinations we route to FlashInfer MLA.
#   (512, 64) — DeepSeek-V2 / V2-Lite / V3 / R1.
FLASHINFER_MLA_SUPPORTED: set[tuple[int, int]] = {(512, 64)}


def mla_prefill_needs_paged_kv(
    seq_lens: "torch.Tensor", query_start_loc: "torch.Tensor"
) -> bool:
    """True when any prefill row carries context it did not bring this step.

    ``seq_lens[i]`` is the FULL paged length of row i; the row's query length is
    ``query_start_loc[i+1] - query_start_loc[i]``. They are equal on a cold
    prefill (every token is new). A prefix-cache hit fast-forwards the prompt,
    so ``seq_lens[i] > q_len[i]`` and the missing prefix lives ONLY in the paged
    cache — the materialized-SDPA path, which attends this step's tokens alone,
    would silently drop it and return a wrong answer.

    Pure tensor arithmetic on whatever device the inputs live on. One host sync
    on the scalar result.
    """
    if seq_lens.numel() == 0:
        return False
    q_lens = query_start_loc[1:] - query_start_loc[:-1]
    n = min(int(q_lens.numel()), int(seq_lens.numel()))
    if n == 0:
        return False
    return bool((seq_lens[:n] > q_lens[:n].to(seq_lens.dtype)).any().item())


def mla_qo_indptr(query_start_loc: "torch.Tensor") -> "torch.Tensor":
    """Normalise a query_start_loc slice into a zero-based int32 qo_indptr.

    The assembler hands out absolute offsets into the whole batch; FlashInfer
    wants offsets relative to the rows being planned, starting at 0.
    """
    qo = query_start_loc - query_start_loc[0]
    return qo.to(torch.int32) if qo.dtype != torch.int32 else qo


def mla_available() -> bool:
    """True when FlashInfer's MLA paged-attention wrapper is importable.

    Stricter than `flashinfer_available()`: the `flashinfer.mla` submodule and
    `BatchMLAPagedAttentionWrapper` only exist on recent FlashInfer builds
    (verified present on FlashInfer 0.6.12). Cheap;
    safe to call repeatedly.
    """
    if not _flashinfer_available:
        return False
    try:
        import flashinfer.mla as _fi_mla
    except ImportError:
        return False
    return hasattr(_fi_mla, "BatchMLAPagedAttentionWrapper")


class FlashInferMLADecodeRunner:
    """Owns workspace buffer + MLA decode wrapper. One instance per ModelRunner.

    Mirrors `FlashInferDecodeRunner`'s prepare()/run_only()/_plan_valid split,
    but wraps `flashinfer.mla.BatchMLAPagedAttentionWrapper` over a single
    latent KV cache instead of separate K/V caches.

    `prepare()` does:
      1. Convert (block_table, seq_lens) → paged-KV CSR via block_table_to_csr.
      2. Build `qo_indptr = arange(bs+1)` (exactly one query token per seq at
         decode).
      3. Call wrapper.plan(...) — sets up the tile schedule. Must run OUTSIDE
         any captured CUDA-graph region.

    `run_only()` calls wrapper.run(q_nope, q_pe, ckv_cache, kpe_cache). The
    model layer is responsible for the W_UK/W_UV absorption: it passes the
    already-absorbed `q_nope` (Lkv-wide) and decoupled-RoPE `q_pe` (R-wide),
    and receives a latent-space output `[bs, num_heads, kv_lora_rank]`.

    v1 is eager-only (`enable_cuda_graph` accepted for signature parity but the
    wrapper is never constructed in graph mode here).
    """

    def __init__(
        self,
        max_num_seqs: int,
        max_blocks_per_seq: int,
        page_size: int,
        num_heads: int,
        kv_lora_rank: int,
        qk_rope_head_dim: int,
        dtype: torch.dtype,
        device: str = "cuda",
        workspace_mb: int = 128,
        enable_cuda_graph: bool = False,
        shared_workspace: torch.Tensor | None = None,
    ):
        if not _flashinfer_available:
            raise RuntimeError(
                "flashinfer-python is not installed; "
                "FlashInferMLADecodeRunner cannot be constructed."
            )
        import flashinfer.mla

        self.max_num_seqs = max_num_seqs
        self.max_blocks_per_seq = max_blocks_per_seq
        self.page_size = page_size
        self.num_heads = num_heads
        self.kv_lora_rank = kv_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim
        self.dtype = dtype
        self.device = device
        # v1: eager only. Accepted for signature parity with the other runners;
        # MLA CUDA-graph capture is a follow-up (cudagraph_support="NEVER").
        self.enable_cuda_graph = bool(enable_cuda_graph)

        # Workspace buffer — FlashInfer uses it for scheduling state. The MLA
        # wrapper's auxiliary state is a touch larger than the plain decode
        # wrapper's, hence the 128 MB default. Shared with the caller when one
        # is provided (the MLA decode wrapper never runs concurrently with any
        # other wrapper within a step).
        if shared_workspace is not None:
            self._workspace = shared_workspace
            self._owns_workspace = False
        else:
            workspace_bytes = workspace_mb * 1024 * 1024
            self._workspace = torch.zeros(
                workspace_bytes, dtype=torch.uint8, device=device,
            )
            self._owns_workspace = True

        # CUDA-graph mode: pre-allocate the persistent CSR buffers (fixed
        # addresses) + a fixed output buffer. The MLA wrapper stashes references
        # to these and plan() copies the live prefix into them in-place; run()
        # writes into out=self._out_buf (no allocation inside the captured
        # region). Mirrors FlashInferDecodeRunner's graph buffers but adds
        # qo_indptr and uses kv_len_arr (per-seq KV length) instead of
        # last_page_len — the SGLang flashinfer_mla_backend pattern.
        if self.enable_cuda_graph:
            # qo_indptr is constant at decode (one query/seq) = arange.
            self._qo_indptr_buf = torch.arange(
                max_num_seqs + 1, dtype=torch.int32, device=device,
            )
            self._indptr_buf = torch.zeros(
                max_num_seqs + 1, dtype=torch.int32, device=device,
            )
            # kv_indices over-allocated to the block_table_to_csr_fast shape.
            self._indices_buf = torch.zeros(
                max_num_seqs * max_blocks_per_seq, dtype=torch.int32, device=device,
            )
            self._kv_len_arr_buf = torch.zeros(
                max_num_seqs, dtype=torch.int32, device=device,
            )
            self._out_buf = torch.empty(
                max_num_seqs, num_heads, kv_lora_rank, dtype=dtype, device=device,
            )
            self._wrapper = flashinfer.mla.BatchMLAPagedAttentionWrapper(
                self._workspace,
                use_cuda_graph=True,
                qo_indptr=self._qo_indptr_buf,
                kv_indptr=self._indptr_buf,
                kv_indices=self._indices_buf,
                kv_len_arr=self._kv_len_arr_buf,
                backend="auto",
            )
        else:
            self._qo_indptr_buf = None
            self._indptr_buf = None
            self._indices_buf = None
            self._kv_len_arr_buf = None
            self._out_buf = None
            # Eager wrapper. backend="auto" lets FlashInfer pick fa2/fa3 per GPU.
            self._wrapper = flashinfer.mla.BatchMLAPagedAttentionWrapper(
                self._workspace,
                backend="auto",
            )

        # K4.3-style split state (mirror FlashInferDecodeRunner). prepare()
        # sets _plan_valid + _actual_n; run_only() reads them. Defensive
        # defaults so a stray run_only() without prepare() trips an assert.
        self._plan_valid: bool = False
        self._actual_n: int = 0
        # Latched per-call CSR tensors so they outlive prepare() and aren't
        # garbage-collected / overwritten by activations before the async
        # FlashInfer kernels run (same defensive pattern as the eager decode
        # path).
        self._eager_qo_indptr: torch.Tensor | None = None
        self._eager_indptr: torch.Tensor | None = None
        self._eager_indices: torch.Tensor | None = None
        self._eager_kv_len_arr: torch.Tensor | None = None

        # Paged-prefill wrapper (absorbed MLA over the latent cache with
        # q_len > 1). Separate instance because a wrapper holds exactly one
        # plan and the decode plan must stay live across the same step. Built
        # lazily: a generate-only deployment that never sees a cached prefill
        # never pays for the second workspace. Always eager — prefill shapes are
        # ragged, so there is nothing to capture.
        self._prefill_wrapper = None
        self._prefill_plan_valid: bool = False
        self._prefill_rows: int = 0
        self._prefill_latch: tuple | None = None

    def prepare(
        self,
        block_table: torch.Tensor,   # [num_seqs, max_blocks_per_seq] int32
        seq_lens: torch.Tensor,      # [num_seqs] int32 — FULL paged length
        scale: float | None = None,
    ) -> int:
        """Convert (block_table, seq_lens) → paged-KV CSR, build qo_indptr, then
        call the MLA wrapper's plan(). Returns `actual_n` (sequence count) so
        run_only() can slice the output.

        Must be called once per step OUTSIDE any captured CUDA-graph region.

        scale defaults to 1/sqrt(kv_lora_rank + qk_rope_head_dim) when not
        specified, but the DeepSeek MLA layer ALWAYS passes an explicit
        sm_scale = 1/sqrt(qk_nope_head_dim + qk_rope_head_dim) (×mscale² when
        YaRN). The default here
        is a defensive fallback only; do not rely on it for parity.
        """
        self._engaged = False
        if scale is None:
            scale = 1.0 / ((self.kv_lora_rank + self.qk_rope_head_dim) ** 0.5)
        actual_n = block_table.shape[0]
        self._actual_n = actual_n

        # Paged-KV CSR — reuse block_table_to_csr UNCHANGED. The MLA wrapper's
        # plan() takes per-request kv length (kv_len_arr), not last_page_len, so
        # we pass seq_lens directly as kv_len_arr (clamped int32). The CSR's
        # last_page_len return value is unused for the MLA wrapper.
        indptr, indices, _last_page_len = block_table_to_csr_fast(
            block_table, seq_lens, self.page_size,
        )

        # kv_len_arr — per-request KV length (the seq_lens themselves).
        kv_len_arr = seq_lens
        if kv_len_arr.dtype != torch.int32:
            kv_len_arr = kv_len_arr.to(torch.int32)

        if self.enable_cuda_graph:
            # Graph mode: copy the live CSR prefixes into the persistent buffers
            # (fixed addresses) + pad trailing entries DEVICE-SIDE (no host sync).
            # Then plan() against the buffers. plan() runs OUTSIDE the captured
            # region (it host-syncs); run() (in run_only) is what gets captured.
            assert actual_n <= self.max_num_seqs, (
                f"actual_n {actual_n} > max_num_seqs {self.max_num_seqs}"
            )
            n_ind = indices.shape[0]
            assert n_ind <= self._indices_buf.shape[0]
            # qo_indptr: arange prefix [0..actual_n] already in the buffer; pad
            # trailing (idle) seqs to actual_n so they own zero query tokens.
            self._qo_indptr_buf[actual_n + 1:] = self._qo_indptr_buf[actual_n]
            self._indptr_buf[: actual_n + 1].copy_(indptr[: actual_n + 1])
            self._indptr_buf[actual_n + 1:] = self._indptr_buf[actual_n]
            self._indices_buf[:n_ind].copy_(indices)
            self._kv_len_arr_buf[:actual_n].copy_(kv_len_arr[:actual_n])
            self._kv_len_arr_buf[actual_n:].zero_()
            self._wrapper.plan(
                self._qo_indptr_buf,
                self._indptr_buf,
                self._indices_buf,
                self._kv_len_arr_buf,
                self.num_heads,
                self.kv_lora_rank,            # head_dim_ckv
                self.qk_rope_head_dim,        # head_dim_kpe
                self.page_size,
                causal=True,
                sm_scale=scale,
                q_data_type=self.dtype,
                kv_data_type=self.dtype,
            )
            self._plan_valid = True
            return actual_n

        # Eager path: ephemeral qo_indptr + latch the CSR tensors so they outlive
        # prepare() until run_only()'s async kernels read them.
        # One query token per sequence at decode → qo_indptr = [0, 1, 2, ..., bs].
        qo_indptr = torch.arange(
            actual_n + 1, dtype=torch.int32, device=block_table.device,
        )
        self._eager_qo_indptr = qo_indptr
        self._eager_indptr = indptr
        self._eager_indices = indices
        self._eager_kv_len_arr = kv_len_arr

        self._wrapper.plan(
            qo_indptr,
            indptr,
            indices,
            kv_len_arr,
            self.num_heads,
            self.kv_lora_rank,            # head_dim_ckv
            self.qk_rope_head_dim,        # head_dim_kpe
            self.page_size,
            causal=True,
            sm_scale=scale,
            q_data_type=self.dtype,
            kv_data_type=self.dtype,
        )

        self._plan_valid = True
        return actual_n

    def run_only(
        self,
        q_nope: torch.Tensor,    # [bs, num_heads, kv_lora_rank]  (W_UK-absorbed)
        q_pe: torch.Tensor,      # [bs, num_heads, qk_rope_head_dim]
        mla_cache: "MLAPagedKVCache",
        layer_idx: int,
    ) -> torch.Tensor:
        """Run only the FlashInfer MLA attention kernel — no plan().

        Assumes prepare() has been called this step. `q_nope` must already be
        W_UK-absorbed into the Lkv-wide latent space (the model layer does the
        absorption bmm). Returns the latent-space output
        `[bs, num_heads, kv_lora_rank]`; the model layer then applies W_UV +
        o_proj.
        """
        if not self._engaged:
            self._engaged = True
            _engage("flashinfer_mla_decode")
        assert getattr(self, "_plan_valid", False), (
            "FlashInferMLADecodeRunner.run_only() called before prepare(). "
            "Call kv_cache._mla_runner.prepare(block_table, seq_lens, scale) "
            "once per step before invoking the model forward."
        )
        assert q_nope.shape[-1] == self.kv_lora_rank, (
            f"q_nope last dim {q_nope.shape[-1]} != kv_lora_rank "
            f"{self.kv_lora_rank}; expected W_UK-absorbed query (Lkv-wide). "
            "A mismatch means the W_UK absorption bmm was skipped."
        )

        ckv_cache = mla_cache.ckv_cache(layer_idx)   # [num_blocks, block_size, Lkv]
        kpe_cache = mla_cache.kpe_cache(layer_idx)   # [num_blocks, block_size, R]

        if self.enable_cuda_graph:
            # Graph mode: write into the fixed out buffer (NO allocation inside
            # the captured region). The bucket runner's captured forward always
            # sees q at the bucket size (n == max_num_seqs), so the pad branch
            # never fires during capture/replay; kept for defensive use.
            n = q_nope.shape[0]
            if n < self.max_num_seqs:
                qn = q_nope.new_zeros(
                    (self.max_num_seqs, self.num_heads, self.kv_lora_rank))
                qp = q_pe.new_zeros(
                    (self.max_num_seqs, self.num_heads, self.qk_rope_head_dim))
                qn[:n].copy_(q_nope)
                qp[:n].copy_(q_pe)
            else:
                qn, qp = q_nope, q_pe
            self._wrapper.run(qn, qp, ckv_cache, kpe_cache, out=self._out_buf)
            return self._out_buf[:n]

        out = self._wrapper.run(q_nope, q_pe, ckv_cache, kpe_cache)
        return out

    # ------------------------------------------------------------------
    # Paged prefill (absorbed MLA with q_len > 1)
    #
    # Why this exists: MLA's query head dim is 192, which FlashInfer's standard
    # paged-prefill wrapper does not serve (it covers {(128,16),(64,16)}), so
    # the DeepSeek layer fell back to per-sequence SDPA over the CURRENT step's
    # tokens. That fallback cannot see the paged cache, so any row with
    # kv_len > q_len — every prefix-cache hit — was unattendable. serve.py's
    # response was to switch prefix caching OFF for MLA entirely.
    #
    # The absorbed form sidesteps the head-dim limit: fold W_UK into q and the
    # attention becomes MQA over the 512-wide latent, which is exactly the shape
    # the MLA wrapper already serves at decode. The absorption identity
    #     q_nope · (W_UK^T c)^T = (q_nope W_UK) · c^T
    # holds for any query length, so this is exact, not an approximation.
    # ------------------------------------------------------------------

    def prepare_prefill(
        self,
        block_table: torch.Tensor,      # [num_prefills, max_blocks_per_seq] int32
        seq_lens: torch.Tensor,         # [num_prefills] int32 — FULL paged length
        qo_indptr: torch.Tensor,        # [num_prefills + 1] int32, zero-based
        scale: float | None = None,
    ) -> int:
        """Plan the paged-prefill wrapper over the prefill rows. Returns the row
        count. Call once per step, outside any captured region.

        ``seq_lens`` MUST be the full paged length (cached prefix + this step's
        tokens), not the query length: causal masking end-aligns each row's
        query window against its KV, which is what makes a fast-forwarded prompt
        attend its cached prefix and nothing beyond its own position.
        """
        import flashinfer.mla

        self._prefill_plan_valid = False
        rows = int(block_table.shape[0])
        self._prefill_rows = rows
        if rows == 0:
            return 0
        if scale is None:
            scale = 1.0 / ((self.kv_lora_rank + self.qk_rope_head_dim) ** 0.5)

        if self._prefill_wrapper is None:
            self._prefill_wrapper = flashinfer.mla.BatchMLAPagedAttentionWrapper(
                self._workspace, backend="auto",
            )

        indptr, indices, _last_page_len = block_table_to_csr_fast(
            block_table, seq_lens, self.page_size,
        )
        kv_len_arr = seq_lens
        if kv_len_arr.dtype != torch.int32:
            kv_len_arr = kv_len_arr.to(torch.int32)
        if qo_indptr.dtype != torch.int32:
            qo_indptr = qo_indptr.to(torch.int32)

        # Latch so the CSR tensors outlive prepare() until the async kernels
        # read them — same defensive pattern as the eager decode path.
        self._prefill_latch = (qo_indptr, indptr, indices, kv_len_arr)

        self._prefill_wrapper.plan(
            qo_indptr,
            indptr,
            indices,
            kv_len_arr,
            self.num_heads,
            self.kv_lora_rank,            # head_dim_ckv
            self.qk_rope_head_dim,        # head_dim_kpe
            self.page_size,
            causal=True,
            sm_scale=scale,
            q_data_type=self.dtype,
            kv_data_type=self.dtype,
        )
        self._prefill_plan_valid = True
        return rows

    def prefill_plan_valid(self) -> bool:
        """True when prepare_prefill() planned rows this step. The model layer
        gates on this so a step whose prepare was skipped falls back rather than
        running against a stale plan."""
        return bool(self._prefill_plan_valid) and self._prefill_rows > 0

    def run_prefill_only(
        self,
        q_nope: torch.Tensor,    # [Tp, num_heads, kv_lora_rank]  (W_UK-absorbed)
        q_pe: torch.Tensor,      # [Tp, num_heads, qk_rope_head_dim]
        mla_cache: "MLAPagedKVCache",
        layer_idx: int,
    ) -> torch.Tensor:
        """Run the paged-prefill MLA kernel. Returns latent-space output
        ``[Tp, num_heads, kv_lora_rank]``; the caller applies W_UV + o_proj."""
        assert self._prefill_plan_valid, (
            "run_prefill_only() called before prepare_prefill() this step"
        )
        assert q_nope.shape[-1] == self.kv_lora_rank, (
            f"q_nope last dim {q_nope.shape[-1]} != kv_lora_rank "
            f"{self.kv_lora_rank}; expected W_UK-absorbed query (Lkv-wide)."
        )
        _engage("flashinfer_mla_paged_prefill")
        ckv_cache = mla_cache.ckv_cache(layer_idx)
        kpe_cache = mla_cache.kpe_cache(layer_idx)
        return self._prefill_wrapper.run(q_nope, q_pe, ckv_cache, kpe_cache)
