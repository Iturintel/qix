"""Paged attention implementations (pure PyTorch fallback + CUDA kernels via torch.ops)."""

import functools
import os
from typing import Literal

import torch
import torch.nn.functional as F

from tnd import _cuda_ops as _cops
from tnd.kv_cache import PagedKVCache

# Try to import flash_attn for optimized attention
_flash_attn_available = False
try:
    from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache  # noqa: F401
    _flash_attn_available = True
except ImportError:
    pass


def _tnd_reshape_and_cache_available() -> bool:
    """Returns True if torch.ops.tnd_paged.reshape_and_cache is loaded."""
    try:
        return _cops.available("reshape_and_cache")
    except Exception:
        return False


# Backward-compatible alias — callers check availability of the KV-write kernel.
_tnd_ops_available = _tnd_reshape_and_cache_available


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Repeat KV heads to match query head count (for GQA)."""
    if n_rep == 1:
        return x
    if x.dim() == 4:
        bs, sl, nkv, hd = x.shape
        return x[:, :, :, None, :].expand(bs, sl, nkv, n_rep, hd).reshape(bs, sl, nkv * n_rep, hd)
    else:
        sl, nkv, hd = x.shape
        return x[:, :, None, :].expand(sl, nkv, n_rep, hd).reshape(sl, nkv * n_rep, hd)


def write_kv_cache(
    layer_idx: int,
    kv_cache: PagedKVCache,
    key: torch.Tensor,
    value: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Write K/V tokens to paged cache. Uses CUDA kernel when available.

    Args:
        layer_idx: Transformer layer index.
        kv_cache: PagedKVCache instance.
        key, value: [num_tokens, num_kv_heads, head_size].
        slot_mapping: [num_tokens] int32 — flat slot (block_id * block_size + offset).
    """
    if _tnd_ops_available() and key.is_cuda:
        # slot_mapping must be int32 for the kernel
        slot_i32 = slot_mapping if slot_mapping.dtype == torch.int32 else slot_mapping.to(torch.int32)
        if kv_cache.dtype is torch.float8_e4m3fn:
            # Pass per-layer scales as length-1 fp32 CUDA tensor slices. The
            # slice's data_ptr is `kv_cache.k_scale.data_ptr() + layer_idx*4`,
            # which is stable across CUDA graph captures (update_scales mutates
            # the backing tensor in-place, never reallocates). Replays re-read
            # the current value behind the captured pointer.
            _cops.reshape_and_cache(
                key, value,
                kv_cache.key_cache(layer_idx),
                kv_cache.value_cache(layer_idx),
                slot_i32,
                kv_cache.k_scale[layer_idx:layer_idx + 1],
                kv_cache.v_scale[layer_idx:layer_idx + 1],
            )
        else:
            _cops.reshape_and_cache(
                key, value,
                kv_cache.key_cache(layer_idx),
                kv_cache.value_cache(layer_idx),
                slot_i32,
            )
    else:
        # Python fallback
        kv_cache.write(layer_idx, slot_mapping, key, value)


# V2 dispatch is currently DISABLED in the runtime path. The op is registered
# and bit-exact-tested (`tests/test_paged_attention_v2.py`) so the kernel is
# proven correct in isolation, but enabling the dispatcher in attention.py /
# model_runner.py escalated the pre-existing shutdown crash (CHANGELOG_PERF.md
# v13 §"Open follow-ups", design doc §S1.1) into a mid-bench crash at the
# in=1000 cell. Diagnosis (full v14 entry in CHANGELOG_PERF.md):
#
#   1. v1 already launches 96 blocks/layer at c=8 × 12 heads — the 4070 Ti
#      (60 SMs) is over-subscribed and v2's extra parallelism is wasted.
#   2. The actual c=8 cliff is per-layer KV-cache memory bandwidth — v2 does
#      not change bytes-read.
#   3. Until S1.1 (destructor crash) is fixed, even adding v2 to the dispatch
#      hot path destabilises the bench.
#
# So: keep _V2_MIN_SEQ_LEN exposed (callers can flip it to opt in), keep the
# runtime branch in decode_attention_cuda gated, but the default threshold is
# set so high that v2 never fires in practice.
_V2_MIN_SEQ_LEN = 1 << 30  # default OFF — opt-in only

# Cascade (shared-prefix) decode attention gate. Never unconditional (design
# 2026-06-24 §8 / 2026-06-27 cascade spec §7): fires only with a long-enough
# shared prefix AND enough co-decoding requests to amortize the two-pass merge.
# The **workload policy** ("should this batch cascade at all?") is
# engine-authoritative — computed in C++ `BatchAssembler` from tuned thresholds
# + the tri-state mode resolved from TND_ENABLE_CASCADE at EngineCore
# construction, then surfaced as `batch["should_cascade"]`. Python owns only
# kernel-capability feasibility (head_size, block_size, dtype, op availability)
# via `use_cascade_attention()` below. Both the eager and CUDA-graph decode
# paths consume the same engine signal (D-017). MAX_SEQS bounds the prefix
# kernel's smem (one query slot per co-decoding seq).
def cascade_mode() -> Literal["off", "auto", "on"]:
    """Resolves cascade attention mode from TND_ENABLE_CASCADE env var.

    Used only for honest startup logging in ``python/tnd/serve.py`` — the
    authoritative gate lives in C++ (see the module docstring above).
    """
    env_val = os.environ.get("TND_ENABLE_CASCADE")
    if env_val == "0":
        return "off"
    elif env_val == "1":
        return "on"
    else:
        return "auto"


# Default 48 blocks = 768 tokens @ block_size 16: the A100 measurement floor
# (A100 cascade benchmark, 2026-06-27) where cascade beats v1 at EVERY
# concurrency tested (1.27-2.90x); below it the win is workload-dependent and
# v1 wave-quantization can flip it to a regression. Raise/lower per hardware.
_CASCADE_MIN_PREFIX_BLOCKS = int(os.environ.get("TND_CASCADE_MIN_PREFIX_BLOCKS", "48"))
_CASCADE_MIN_SEQS = int(os.environ.get("TND_CASCADE_MIN_SEQS", "4"))
_CASCADE_MAX_SEQS = int(os.environ.get("TND_CASCADE_MAX_SEQS", "64"))


def use_cascade_attention(num_cascade_blocks: int, num_decodes: int) -> bool:
    """Feasibility check for cascade shared-prefix decode (capability check only)."""
    return num_cascade_blocks > 0 and 4 <= num_decodes <= 64

# v2 launcher templates are built for head_size ∈ {64, 128, 256} × block_size ∈
# {16, 32} (fp16/bf16) — csrc/attention/paged_attention_v2.cu launcher
# instantiations + csrc/torch_bindings.cpp DISPATCH_V2_HEAD_SIZE/BLOCK_SIZE (B4).
# block_size=8 has NO v2 kernel, so it is intentionally absent (falls back to v1).
# The float v2 path stays restricted to (128, 16) in the C++ dispatch.
_V2_SUPPORTED = {
    (64, 16), (64, 32),
    (128, 16), (128, 32),
    (256, 16), (256, 32),
}

# FlashInfer's tensor-cores backend supports any GQA group size + (head_dim ∈
# {64, 128, 256}) + most page sizes. The exact (head_dim, page_size) supported
# set is owned by `flashinfer_attention.FLASHINFER_SUPPORTED`. We re-export
# under a local name so dispatch checks read clearly.
try:
    from tnd.flashinfer_attention import FLASHINFER_SUPPORTED as _FLASHINFER_SUPPORTED
except ImportError:
    _FLASHINFER_SUPPORTED: set[tuple[int, int]] = set()

# A/B knob: TND_DISABLE_FLASHINFER=1 empties the supported set so decode
# routes to the built-in paged-attention kernel everywhere (including inside
# the captured CUDA graph). Use it to A/B the built-in v1/v2 kernels against
# FlashInfer on one build.
#
# NOT a correctness workaround. a949f1f (2026-06-04) added this on the belief
# that "FlashInfer run_only captured in the decode graph produces garbage."
# That garbage was NOT FlashInfer-specific: it was the capture-time
# slot_mapping=0 KV-corruption bug (warmup reshape_and_cache clobbered
# block-0 prompt KV), root-caused ~30 min later and fixed by seeding
# slot_mapping=-1 during capture (#71 e78482a; hardened by the init-time
# decode-graph warmup and #248's v1/v2 __syncthreads race fix). The
# captured-FlashInfer decode graph is the coherent fp16 default and is
# validated on the same A100/TinyLlama — v60 FP8 FI-in-graph greedy
# agreement 81.25%, identical to the v1 kernel
# (A100 FP8 KV FlashInfer benchmark); in-graph recapture
# parity green (tests/test_fp8_flashinfer_decode.py).
if os.environ.get("TND_DISABLE_FLASHINFER", "0") == "1":
    _FLASHINFER_SUPPORTED = set()

# Threshold below which decode routes to v1 instead of FlashInfer when NO
# FlashInfer graph bucket is available (eager dispatch). Historical: before
# K4.3c the graph could only capture the v1 kernel, so this threshold traded
# graph+v1 (short ctx) against eager FlashInfer (long ctx; crossover ≈
# 256-500 per CHANGELOG_PERF v16). K4.3c landed the prepare()/run_only()
# split — plan() outside capture, run() inside — so FlashInfer is now
# captured in-graph (_capture_fi) and in-bucket decode never consults this
# threshold; it only governs the eager fallthrough (mixed steps,
# out-of-bucket shapes, logprobs/seed cohorts).
_FLASHINFER_MIN_SEQ_LEN = 0

# fp8 KV eager-arm floor (design §2.6 updated the graph story: FI fa2 fp8 is
# captured IN the decode graph with versioned scale recapture, so in-bucket
# fp8 decode ignores this threshold too). For the EAGER arm the fa2 fp8
# kernel pays a per-step plan(); the 2026-07-02 A100 microbench
# has FI plan+run beating eager v1-fp8 in EVERY
# (shape, batch) cell at seq 2048 (e.g. Qwen-7B-shape bs32: 916µs vs
# 4,825µs) while bs1/seq1024 still favors v1 — so 2048 is the eager
# crossover, env-tunable without rebuild.
_FP8_FLASHINFER_MIN_SEQ_LEN = int(
    os.environ.get("TND_FP8_FI_MIN_SEQ_LEN", "2048")
)


# --- Shared-memory fit of the kernels whose dynamic smem grows with the block-table width ---
# `paged_attention_v1` and the cascade tail pass stage one fp32 logit per KV token of the
# WHOLE block table (`max_num_blocks_per_seq * block_size`) plus the query in dynamic shared
# memory. The width is a per-engine constant (the decode graph's block table and the C++
# batch both use it), so on a card with a small opt-in cap every launch fails the same way:
# sm_120 (RTX PRO 6000, RTX 50-series) allows 101,376 B per block, and a 2,048-block table
# at block_size 16 needs 131,584 B. sm_90/sm_100 allow 232,448 B.
# These helpers let the host decide BEFORE a launch, instead of catching the TORCH_CHECK in
# csrc/attention/paged_attention_v1.cu or the failed cudaFuncSetAttribute in
# csrc/attention/cascade_attention.cu.
_DEFAULT_SMEM_CAP = 48 * 1024  # a launch at or below this needs no opt-in


def paged_attention_v1_smem_bytes(head_size: int, block_size: int,
                                  max_num_blocks_per_seq: int) -> int:
    """Dynamic smem `paged_attention_v1_launcher` requests, in bytes.

    Mirrors the two `smem_size` terms in csrc/attention/paged_attention_v1.cu; both equal
    ``(head_size + block_size * max_num_blocks_per_seq) * 4``. The cascade tail pass
    (`cascade_tail_kernel`, csrc/attention/cascade_attention.cu) requests the same amount.
    """
    hs, bs, nb = int(head_size), int(block_size), int(max_num_blocks_per_seq)
    a = (hs + bs * ((nb * bs + bs - 1) // bs)) * 4
    b = hs * 4 + bs * nb * 4
    return max(a, b)


@functools.lru_cache(maxsize=None)
def device_smem_optin_bytes(device_index: int) -> int | None:
    """`cudaDevAttrMaxSharedMemoryPerBlockOptin` of a CUDA device, or None when unknown
    (no CUDA, or a torch without the property). None means: do not pre-judge, launch as before."""
    try:
        v = int(torch.cuda.get_device_properties(int(device_index)).shared_memory_per_block_optin)
    except Exception:
        return None
    return v if v > 0 else None


def paged_attention_v1_fits(head_size: int, block_size: int, max_num_blocks_per_seq: int,
                            device_index: int = 0) -> bool:
    """True when `paged_attention_v1` (and the cascade tail pass) can launch with this
    block-table width on this device. Unknown opt-in max -> True (the old behaviour)."""
    need = paged_attention_v1_smem_bytes(head_size, block_size, max_num_blocks_per_seq)
    if need <= _DEFAULT_SMEM_CAP:
        return True
    cap = device_smem_optin_bytes(device_index)
    return cap is None or need <= cap


# --- What decode does when paged_attention_v1 does not fit (ARCH-1) ---
# `decode_attention_cuda` reaches v1 whenever FlashInfer does not serve a decode step. On a
# card with 101,376 B of opt-in shared memory (sm_86, sm_89, sm_120) v1 stops fitting above
# about 25,000 tokens of block-table width; Qwen3-8B's 40,960-token window needs 164,352 B.
# The kernel's TORCH_CHECK then fails, and the torch-free build turns it into abort().
#
# paged_attention_v2 is NOT the fallback, although its shared memory does not grow with the
# context (HEAD_SIZE*4 + 512*4 B):
#   - its reduce step (`paged_attention_v2_reduce_kernel`, csrc/attention/attention_kernels.cuh)
#     counts partitions as ceil(seq_len / HEAD_SIZE) while the partition kernel writes
#     ceil(seq_len / 512). In a batch whose sequences differ in length, the shorter rows read
#     partition slots nobody wrote (`torch::empty`), so the output can be wrong
# (option (a))
#   - it has no fp8 KV kernel (it passes k_scale = v_scale = nullptr) and no block_size 8;
#   - it caps a sequence at 128 partitions, 65,536 tokens (csrc/torch_bindings.cpp).
# So the host makes FlashInfer serve every decode step when v1 does not fit (the model runner
# plans the FlashInfer runner for every step, fp8 KV included), and refuses at start when no
# FlashInfer runner can.


def flashinfer_serves_decode(kv_cache) -> bool:
    """True when `decode_attention_cuda` sends this cache's decode to the FlashInfer runner.

    That needs a runner on ``kv_cache._flashinfer_runner`` and a (head_dim, block_size) in
    `_FLASHINFER_SUPPORTED` (which `TND_DISABLE_FLASHINFER=1` empties). The runner then serves
    every step the model runner plans; see `model_runner.standard_flashinfer_active`.
    """
    return (getattr(kv_cache, "_flashinfer_runner", None) is not None
            and (int(kv_cache.head_dim), int(kv_cache.block_size)) in _FLASHINFER_SUPPORTED)


def v1_unfit_message(head_size: int, block_size: int, max_num_blocks_per_seq: int,
                     device_index: int, *, is_fp8_kv: bool, flashinfer_note: str) -> str:
    """The refusal text when `paged_attention_v1` cannot launch at this block-table width.

    It names the context length, the bytes v1 needs, the device limit, why neither FlashInfer
    nor v2 serves, and the two fixes. The context that would fit comes from the device limit:
    the widest table with ``(head_size + block_size * blocks) * 4 <= cap``.
    """
    hs, bs, nb = int(head_size), int(block_size), int(max_num_blocks_per_seq)
    need = paged_attention_v1_smem_bytes(hs, bs, nb)
    cap = device_smem_optin_bytes(device_index)
    cap_text = f"{cap} B" if cap is not None else "an unknown amount"
    if is_fp8_kv:
        v2_why = "paged_attention_v2 has no fp8 KV kernel"
    else:
        v2_why = ("paged_attention_v2 is not used: its reduce step can read partitions it never "
                  "wrote when a batch mixes sequence lengths")
    fi_shapes = sorted(_FLASHINFER_SUPPORTED)
    fi_fix = "install FlashInfer (the wheel's [cuda] extra, flashinfer-python)"
    if fi_shapes and (hs, bs) not in _FLASHINFER_SUPPORTED:
        fi_fix += f" and use a (head_dim, block_size) it serves: {fi_shapes}"
    fix = f"Fix: {fi_fix}"
    if cap is not None:
        fit_blocks = (cap // 4 - hs) // bs
        if fit_blocks > 0:
            fix += (f", or lower the context to {fit_blocks * bs} tokens with "
                    f"--max-blocks-per-seq {fit_blocks}")
    return (f"paged_attention_v1 cannot run decode at max_model_len={nb * bs} tokens "
            f"(max_blocks_per_seq={nb} x block_size={bs}, head_size={hs}): it needs {need} B "
            f"of shared memory per thread block and GPU {device_index} allows {cap_text}. "
            f"{flashinfer_note}; {v2_why}. {fix}.")


def v1_decode_refusal(kv_cache, max_num_blocks_per_seq: int, device_index: int) -> str | None:
    """Why this engine cannot serve decode, or None when it can. The model runner raises the
    text at start (ARCH-1).

    None when FlashInfer serves decode (`flashinfer_serves_decode`), when decode never reaches
    v1 (a head size or block size v1 has no kernel for: decode takes the torch fallback), or
    when v1 fits (`paged_attention_v1_fits`; an unknown device limit counts as a fit).
    """
    hs, bs = int(kv_cache.head_dim), int(kv_cache.block_size)
    if flashinfer_serves_decode(kv_cache):
        return None
    if hs not in (64, 128, 256) or bs not in (8, 16, 32):
        return None
    if paged_attention_v1_fits(hs, bs, max_num_blocks_per_seq, device_index):
        return None
    if getattr(kv_cache, "_flashinfer_runner", None) is None:
        note = "No FlashInfer decode runner is attached"
    else:
        note = "TND_DISABLE_FLASHINFER=1 keeps decode off the attached FlashInfer runner"
    return v1_unfit_message(hs, bs, max_num_blocks_per_seq, device_index,
                            is_fp8_kv=kv_cache.dtype is torch.float8_e4m3fn,
                            flashinfer_note=note)


def _v2_available() -> bool:
    try:
        return _cops.available("paged_attention_v2")
    except Exception:
        return False


# P1 (qwen-a100 client gap, plan 2026-06-15): route prompt-prefill rows through
# FlashInfer's BatchPrefillWithPagedKVCache wrapper instead of the in-tree
# `flash_attn_varlen_func`. DEFAULT-ON globally — this is the faster prefill
# path. Eager torch-SDPA / flash_attn varlen is OPT-OUT via
# `TND_PREFILL_BACKEND=varlen` (also accepts "eager"/"sdpa").
#
# The workspace-overflow bug that previously made FlashInfer paged-prefill
# unsafe at concurrency is fixed (config._fi_workspace_bytes sizes from
# max_num_batched_tokens), so default-on is safe.
#
# Even with this returning True, model_runner.py auto-falls-back to varlen
# prefill when (a) the prefill runner is not attached, (b) the
# (head_dim, page_size) is unsupported, or (c) a spec-verify mask is active.
# So unsupported-shape models silently use varlen — no crash. Keep that
# fallback logic in model_runner.py intact.
def flashinfer_prefill_active() -> bool:
    """True unless `TND_PREFILL_BACKEND` opts out (varlen/eager/sdpa). Cheap; safe per-step."""
    backend = os.environ.get("TND_PREFILL_BACKEND", "flashinfer").lower()
    return backend not in ("varlen", "eager", "sdpa")


def decode_attention_cuda(
    query: torch.Tensor,
    kv_cache: PagedKVCache,
    layer_idx: int,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
    max_seq_len: int = 0,
    sink: torch.Tensor | None = None,
    window_left: int = -1,
) -> torch.Tensor:
    """Paged decode attention via the TND custom CUDA kernel. CUDA-graph compatible.

    Routes to `paged_attention_v2` when `max_seq_len > 512` AND the
    (head_size, block_size) is supported (today: only 128/16). Otherwise routes
    to `paged_attention_v1`. Both kernels read exactly `seq_len` tokens per
    request — bandwidth-efficient. v2's seq_len partitioning improves SM
    utilisation at long context.

    Args:
        query: [num_seqs, num_heads, head_size] (fp16 or fp32).
        kv_cache: PagedKVCache.
        layer_idx: transformer layer index.
        block_table: [num_seqs, max_blocks_per_seq] — padded block indices.
        seq_lens: [num_seqs] — actual sequence lengths.
        scale: 1/sqrt(head_size).
        max_seq_len: precomputed max(seq_lens). Required for v2 to size the
                     per-call partition aux buffers without a GPU sync. If 0,
                     v1 is used unconditionally.
        sink: gpt-oss's per-head sink logit, [num_heads] fp32, or None. Forces
              the FlashInfer native kernel regardless of TND_FI_NATIVE — no
              other kernel here carries a sink. Raises if that kernel's own
              preconditions (below) are not met; never silently drops it.
        window_left: -1 (default, every model before gpt-oss) or a sliding
                     window size. Same native-kernel requirement as sink.
    """
    num_seqs, num_heads, head_size = query.shape
    num_kv_heads = kv_cache.num_kv_heads
    _sink_requested = sink is not None or window_left >= 0

    # Route to the custom CUDA kernel when supported.
    #   kernel supports: fp16/bf16/fp32; head_size ∈ {64, 128, 256}; block_size ∈ {8, 16, 32}
    #   GQA requires num_heads % num_kv_heads == 0
    # bf16 v1 + reshape_and_cache kernels are instantiated across the full
    # head×block grid (B1) — bf16 no longer falls through to slow SDPA.
    kernel_ok = (
        _tnd_reshape_and_cache_available()
        and _cops.available("paged_attention_v1")
        and query.is_cuda
        and query.dtype in (torch.float16, torch.float32, torch.bfloat16)
        and head_size in (64, 128, 256)
        and kv_cache.block_size in (8, 16, 32)
        and (num_heads % num_kv_heads == 0)
    )

    if _sink_requested and not kernel_ok:
        raise RuntimeError(
            "decode_attention_cuda: sink/window_left need the FlashInfer native "
            "kernel's own preconditions (CUDA, a supported dtype/head_size/"
            "block_size) met first; falling to the fixed-shape torch path would "
            "silently drop the sink.")

    if kernel_ok:
        # The int32 block_table / seq_lens are made below, after the two FlashInfer
        # returns, because neither FlashInfer arm reads them: its plan already holds the
        # CSR. The decode graph of a non-Llama model passes int64 mirrors (`cuda_graph.py`
        # `_in_block_table`, `_in_seq_lens`; a Llama-family model passes the int32 buffers
        # themselves), so casting here cost two unused copy kernels per layer per step inside
        # the graph (96 per Qwen3-30B-A3B step, the block-table one [bucket, max_blocks_per_seq]
        # wide). Removing them changes no output.

        # FlashInfer dispatch (K4.3 prepare/run_only split — see CHANGELOG v17).
        # ModelRunner is responsible for calling kv_cache._flashinfer_runner.
        # prepare(block_table, seq_lens, scale) once per step BEFORE the model
        # forward. decode_attention here only invokes run_only() (the
        # captureable kernel-only call).
        flashinfer_runner = getattr(kv_cache, "_flashinfer_runner", None)
        _native_ready = (
            flashinfer_runner is not None
            and getattr(flashinfer_runner, "_plan_valid", False)
            and not getattr(flashinfer_runner, "enable_cuda_graph", False)
            and getattr(flashinfer_runner, "_eager_indptr", None) is not None
            and kv_cache.dtype is not torch.float8_e4m3fn
            and hasattr(torch.ops.tnd_paged, "flashinfer_decode")
        )
        if _sink_requested:
            # sink/window_left exist in exactly one kernel (csrc/attention/
            # flashinfer_decode.cu) — not v1/v2, not cascade, not the
            # flashinfer-python wrapper. TND_FI_NATIVE is irrelevant here: a
            # sink request forces this path or fails, rather than silently
            # computing attention without the correction gpt-oss needs.
            if not _native_ready:
                raise RuntimeError(
                    "decode_attention_cuda: sink/window_left need the FlashInfer "
                    "native kernel, which is not ready here (graph mode, fp8 KV, "
                    "no eager plan, or the op was not built) — refusing rather "
                    "than silently dropping the sink.")
            return flashinfer_runner.run_only_native(
                query, kv_cache, layer_idx, sink=sink, window_left=window_left)
        if (
            flashinfer_runner is not None
            and max_seq_len > _FLASHINFER_MIN_SEQ_LEN
            and (head_size, kv_cache.block_size) in _FLASHINFER_SUPPORTED
            and getattr(flashinfer_runner, "_plan_valid", False)
        ):
            # Phase 2 of the torch-free work: opt into the torch-free C++ FlashInfer kernel
            # (tnd::flashinfer_paged_decode) with TND_FI_NATIVE=1. Eager path only,
            # non-fp8 (the native kernel takes no k/v scales yet), and only when the
            # op was compiled in (TND_ENABLE_FLASHINFER). Default stays the proven
            # flashinfer-python wrapper until Phase 3 parity/bench.
            if os.environ.get("TND_FI_NATIVE") == "1" and _native_ready:
                return flashinfer_runner.run_only_native(query, kv_cache, layer_idx)
            return flashinfer_runner.run_only(query, kv_cache, layer_idx)

        bt_i32 = block_table if block_table.dtype == torch.int32 else block_table.to(torch.int32)
        sl_i32 = seq_lens if seq_lens.dtype == torch.int32 else seq_lens.to(torch.int32)
        out = torch.empty_like(query)
        # Graph-capturable cascade decode branch
        _cg_active = getattr(kv_cache, "_cascade_graph_active", False)
        if (_cg_active
                and head_size in (64, 128)
                and kv_cache.block_size == 16
                and kv_cache.dtype is not torch.float8_e4m3fn
                and _cops.available("paged_attention_cascade_graph")
                # The tail pass needs the v1-sized smem; over the opt-in cap
                # cudaFuncSetAttribute fails (an abort in the torch-free build).
                and paged_attention_v1_fits(head_size, kv_cache.block_size,
                                            bt_i32.shape[1], query.device.index or 0)):
            _dev_cbt = getattr(kv_cache, "_dev_common_block_table", None)
            _dev_ncb = getattr(kv_cache, "_dev_num_cascade_blocks", None)
            _max_blocks = int(getattr(kv_cache, "_cascade_graph_max_blocks", 0))
            if _dev_cbt is not None and _dev_ncb is not None:
                _cops.paged_attention_cascade_graph(
                    out, query,
                    kv_cache.key_cache(layer_idx),
                    kv_cache.value_cache(layer_idx),
                    bt_i32, sl_i32, _dev_cbt, _dev_ncb,
                    _max_blocks,
                    float(scale), int(kv_cache.block_size),
                )
                return out

        # Cascade (shared-prefix) decode. Eager-only; gated. The model runner
        # stashes the decode-segment shared prefix + count on the kv_cache once
        # per step (kv_cache._cascade_common_bt / _cascade_num_blocks).
        _cbt = getattr(kv_cache, "_cascade_common_bt", None)
        _ncb = int(getattr(kv_cache, "_cascade_num_blocks", 0) or 0)
        if (_cbt is not None
                and use_cascade_attention(_ncb, num_seqs)
                and head_size in (64, 128)
                and kv_cache.block_size == 16
                and kv_cache.dtype is not torch.float8_e4m3fn
                and _cops.available("paged_attention_cascade")
                and paged_attention_v1_fits(head_size, kv_cache.block_size,
                                            bt_i32.shape[1], query.device.index or 0)):
            cbt_i32 = _cbt if _cbt.dtype == torch.int32 else _cbt.to(torch.int32)
            _cops.paged_attention_cascade(
                out, query,
                kv_cache.key_cache(layer_idx),
                kv_cache.value_cache(layer_idx),
                bt_i32, sl_i32, cbt_i32, _ncb,
                float(scale), int(kv_cache.block_size),
            )
            return out

        # v2 dispatch (re-enabled after S1.1 fix in v15). Default
        # _V2_MIN_SEQ_LEN is high (off) so v1 is used in production until
        # measurement justifies a lower threshold per (hardware, concurrency).
        # See CHANGELOG_PERF.md v14 for the diagnosis of where v2 helps.
        use_v2 = (
            max_seq_len > _V2_MIN_SEQ_LEN
            and (head_size, kv_cache.block_size) in _V2_SUPPORTED
            and _v2_available()
        )

        if use_v2:
            _cops.paged_attention_v2(
                out, query,
                kv_cache.key_cache(layer_idx),
                kv_cache.value_cache(layer_idx),
                bt_i32, sl_i32,
                float(scale),
                int(kv_cache.block_size),
                int(max_seq_len),
            )
        else:
            # ARCH-1: v1's shared memory grows with the block-table width. Over the device's
            # opt-in limit its TORCH_CHECK fails (abort() in the torch-free build). The model
            # runner refuses such an engine at start unless FlashInfer serves decode, and then
            # plans FlashInfer for every step; reaching here means a step FlashInfer did not
            # serve. Raise a Python error that names the cause instead of launching.
            _dev = query.device.index or 0
            if not paged_attention_v1_fits(head_size, kv_cache.block_size,
                                           bt_i32.shape[1], _dev):
                raise RuntimeError(v1_unfit_message(
                    head_size, kv_cache.block_size, bt_i32.shape[1], _dev,
                    is_fp8_kv=kv_cache.dtype is torch.float8_e4m3fn,
                    flashinfer_note=("FlashInfer did not serve this decode step (no runner, "
                                     "an unsupported (head_dim, block_size), or no plan "
                                     "for the step)")))
            if kv_cache.dtype is torch.float8_e4m3fn:
                # Per-layer scale tensor slice (length-1 fp32 view, pointer-
                # stable across graph captures). See `write_kv_cache` above.
                _cops.paged_attention_v1(
                    out, query,
                    kv_cache.key_cache(layer_idx),
                    kv_cache.value_cache(layer_idx),
                    bt_i32, sl_i32,
                    float(scale),
                    int(kv_cache.block_size),
                    kv_cache.k_scale[layer_idx:layer_idx + 1],
                    kv_cache.v_scale[layer_idx:layer_idx + 1],
                )
            else:
                _cops.paged_attention_v1(
                    out, query,
                    kv_cache.key_cache(layer_idx),
                    kv_cache.value_cache(layer_idx),
                    bt_i32, sl_i32,
                    float(scale),
                    int(kv_cache.block_size),
                )
        return out

    # Fallback: fixed-shape torch SDPA (gathers max_blocks_per_seq * block_size tokens).
    return _decode_attention_fixed_shape_torch(
        query, kv_cache, layer_idx, block_table, seq_lens, scale,
    )


def _decode_attention_fixed_shape_torch(
    query: torch.Tensor,
    kv_cache: PagedKVCache,
    layer_idx: int,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Fallback: fixed-shape torch SDPA. CUDA-graph compatible but over-gathers."""
    num_seqs, num_heads, head_size = query.shape
    num_kv_heads = kv_cache.num_kv_heads
    block_size = kv_cache.block_size
    max_blocks_per_seq = block_table.shape[1]
    max_tokens = max_blocks_per_seq * block_size

    k_cache = kv_cache.key_cache(layer_idx)
    v_cache = kv_cache.value_cache(layer_idx)

    safe_block_ids = block_table.clamp(min=0).long()
    k_blocks = k_cache[safe_block_ids]
    v_blocks = v_cache[safe_block_ids]

    k_flat = k_blocks.permute(0, 1, 3, 2, 4).reshape(
        num_seqs, max_tokens, num_kv_heads, head_size)
    v_flat = v_blocks.permute(0, 1, 3, 2, 4).reshape(
        num_seqs, max_tokens, num_kv_heads, head_size)

    nrep = num_heads // num_kv_heads
    if nrep > 1:
        k_flat = k_flat.repeat_interleave(nrep, dim=2)
        v_flat = v_flat.repeat_interleave(nrep, dim=2)

    q_sdpa = query.unsqueeze(2)
    k_sdpa = k_flat.transpose(1, 2)
    v_sdpa = v_flat.transpose(1, 2)

    pos = torch.arange(max_tokens, device=query.device).unsqueeze(0)
    valid = pos < seq_lens.long().unsqueeze(1)
    attn_mask = torch.where(
        valid.unsqueeze(1).unsqueeze(1),
        query.new_zeros(()),
        query.new_full((), float("-inf")),
    )

    out = F.scaled_dot_product_attention(
        q_sdpa, k_sdpa, v_sdpa, attn_mask=attn_mask, scale=scale,
    )
    return out.squeeze(2)


def decode_attention(
    query: torch.Tensor,
    kv_cache: PagedKVCache,
    layer_idx: int,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    num_queries_per_kv: int,
    max_seq_len: int = 0,
    scale: float | None = None,
    sink: torch.Tensor | None = None,
    window_left: int = -1,
) -> torch.Tensor:
    """Paged attention for decode (1 new token per request).

    Dispatches to the CUDA kernel path when available; otherwise uses a
    Python gather + SDPA fallback.

    ``sink`` (gpt-oss, plan G3a): a ``[num_heads]`` fp32 learned logit per
    head, or None for every model before gpt-oss (the default, zero change).
    Only the FlashInfer native kernel (``csrc/attention/flashinfer_decode.cu``)
    carries the correction; nothing else here does. ``sink is not None`` with
    that path unavailable raises — there is no fallback that applies a sink
    correctly, and silently dropping it would serve wrong attention output.
    ``window_left`` (gpt-oss's window layers): -1 = full attention (default);
    w >= 0 restricts decode to the last w+1 tokens, FlashInfer's own
    convention. Ignored unless ``sink`` or ``window_left >= 0`` select the
    native path.
    """
    head_dim = query.shape[2]
    if scale is None:
        scale = 1.0 / (head_dim ** 0.5)

    # Preferred path: fixed-shape torch impl — CUDA-graph compatible.
    if query.is_cuda and query.dtype in (torch.float16, torch.float32, torch.bfloat16):
        return decode_attention_cuda(
            query, kv_cache, layer_idx, block_table, seq_lens, scale,
            max_seq_len=max_seq_len, sink=sink, window_left=window_left,
        )

    if sink is not None or window_left >= 0:
        raise NotImplementedError(
            "decode_attention: sink/window_left need the CUDA FlashInfer native "
            "kernel; this call fell to the CPU/SDPA path, which has neither.")

    # Fallback: Python gather + SDPA (variable-shape, NOT CUDA-graph compatible).
    return _decode_attention_python(
        query, kv_cache, layer_idx, block_table, seq_lens,
        num_queries_per_kv, max_seq_len,
    )


def _decode_attention_python(
    query: torch.Tensor,
    kv_cache: PagedKVCache,
    layer_idx: int,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    num_queries_per_kv: int,
    max_seq_len: int,
) -> torch.Tensor:
    """Pure-PyTorch decode attention (fallback)."""
    num_heads = query.shape[1]

    # Gather K/V from paged cache (max_seq_len precomputed in C++ — no GPU sync)
    k, v = kv_cache.read_decode(layer_idx, block_table, seq_lens, max_seq_len)

    # Expand KV for GQA
    k = _repeat_kv(k, num_queries_per_kv)
    v = _repeat_kv(v, num_queries_per_kv)

    # Reshape for SDPA: [batch, num_heads, seq_len, head_dim]
    q = query.unsqueeze(2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)

    # Build attention mask from seq_lens
    actual_max = k.shape[2]
    mask = torch.arange(actual_max, device=query.device).unsqueeze(0) < seq_lens.unsqueeze(1)
    attn_mask = mask[:, None, None, :].expand(-1, num_heads, 1, -1)

    output = F.scaled_dot_product_attention(
        q, k, v,
        attn_mask=attn_mask.to(dtype=query.dtype).masked_fill(~attn_mask, float("-inf")),
    )

    return output.squeeze(2)


def paged_sink_attention_reference(
    query: torch.Tensor,            # [num_tokens, num_heads, head_dim], rows in batch order
    kv_cache: PagedKVCache,
    layer_idx: int,
    block_table: torch.Tensor,      # [num_reqs, max_blocks_per_seq]
    seq_lens: torch.Tensor,         # [num_reqs] full paged length, this step's tokens included
    query_start_loc: torch.Tensor,  # [num_reqs + 1]
    sink: torch.Tensor,             # [num_heads] learned logit per head
    window_left: int,               # -1 = full attention; else keys at pos - window_left .. pos
    scale: float,
) -> torch.Tensor:
    """gpt-oss attention on the CPU: the reference the FlashInfer sink runners are checked against.

    Every row, decode or prefill, reads its keys from the paged cache, so a chunked prefill
    and a prefix-cache hit see their whole context. A request's ``q_len`` query rows sit at
    absolute positions ``kv_len - q_len .. kv_len - 1`` (the end alignment FlashInfer's
    ``causal=True`` uses). A key is visible when it is at or before the query and, on a
    window layer, at most ``window_left`` positions back. The sink logit joins the softmax
    denominator and contributes no value row. This is HF's eager ``GptOssAttention``
    arithmetic in fp32. It runs one request at a time with host reads, so it is not a
    serving path and nothing on CUDA calls it.
    """
    k_all, v_all = kv_cache.read_decode(layer_idx, block_table, seq_lens)
    n_rep = query.shape[1] // k_all.shape[2]
    out = torch.empty_like(query)
    starts = query_start_loc.tolist()
    lens = seq_lens.tolist()
    sink_col = sink.float().view(-1, 1, 1)
    for r in range(block_table.shape[0]):
        qs, qe, kv_len = int(starts[r]), int(starts[r + 1]), int(lens[r])
        n_q = qe - qs
        if n_q == 0:
            continue
        q = query[qs:qe].float().transpose(0, 1)                                    # [H, n_q, D]
        k = _repeat_kv(k_all[r:r + 1, :kv_len], n_rep)[0].float().transpose(0, 1)    # [H, L, D]
        v = _repeat_kv(v_all[r:r + 1, :kv_len], n_rep)[0].float().transpose(0, 1)
        logits = (q @ k.transpose(1, 2)) * scale                                    # [H, n_q, L]
        q_pos = torch.arange(kv_len - n_q, kv_len, device=query.device).unsqueeze(1)
        k_pos = torch.arange(kv_len, device=query.device).unsqueeze(0)
        visible = k_pos <= q_pos
        if window_left >= 0:
            visible &= (q_pos - k_pos) <= window_left
        logits = logits.masked_fill(~visible, float("-inf"))
        combined = torch.cat([logits, sink_col.expand(-1, n_q, 1)], dim=-1)
        probs = torch.softmax(combined, dim=-1)[..., :-1]
        out[qs:qe] = (probs @ v).transpose(0, 1).to(query.dtype)
    return out


def prefill_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_prefills: int,
    num_queries_per_kv: int,
    is_causal: bool = True,
    sink: torch.Tensor | None = None,
) -> torch.Tensor:
    """Prefill attention for variable-length sequences (CSR-packed).

    Default is causal (decoder prefill). Pass ``is_causal=False`` for
    bidirectional encoders (BERT / RoBERTa embedders).

    ``sink``: gpt-oss's per-head sink logit. Plan G3b (prefill sink) is not
    built — neither FlashAttention varlen nor SDPA below carries a sink —
    so this raises rather than silently computing prefill without it.
    """
    if sink is not None:
        raise NotImplementedError(
            "prefill_attention: sink needs the prefill sink correction, which is "
            "not built. Neither flash_attn_varlen_func nor SDPA applies it.")
    if num_prefills == 0:
        return torch.empty_like(query)

    # Use flash_attn_varlen_func if available — handles variable-length sequences
    # in a single fused kernel call (no Python loop over sequences)
    if _flash_attn_available and query.is_cuda and query.dtype in (torch.float16, torch.bfloat16):
        return _prefill_flash(query, key, value, query_start_loc, num_prefills, num_queries_per_kv, is_causal)

    return _prefill_sdpa(query, key, value, query_start_loc, num_prefills, num_queries_per_kv, is_causal)


def _prefill_flash(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_prefills: int,
    num_queries_per_kv: int,
    is_causal: bool = True,
) -> torch.Tensor:
    """Prefill using FlashAttention varlen — single kernel for all sequences."""
    from flash_attn import flash_attn_varlen_func
    # flash_attn_varlen_func expects:
    #   q: [total_tokens, num_heads, head_dim]
    #   k: [total_tokens, num_kv_heads, head_dim]
    #   v: [total_tokens, num_kv_heads, head_dim]
    #   cu_seqlens_q/k: [batch+1] cumulative sequence lengths (int32, on same device)
    cu_seqlens = query_start_loc.to(dtype=torch.int32, device=query.device)
    max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())

    output = flash_attn_varlen_func(
        query, key, value,
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_k=cu_seqlens,
        max_seqlen_q=max_seqlen,
        max_seqlen_k=max_seqlen,
        causal=is_causal,
    )
    return output


def _prefill_sdpa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_prefills: int,
    num_queries_per_kv: int,
    is_causal: bool = True,
) -> torch.Tensor:
    """Prefill using PyTorch SDPA — loops over sequences."""
    # Move offsets to CPU once to avoid per-sequence GPU syncs
    if query_start_loc.is_cuda:
        qsl_cpu = query_start_loc.cpu().numpy()
    else:
        qsl_cpu = query_start_loc.numpy()

    outputs = []

    for i in range(num_prefills):
        start = int(qsl_cpu[i])
        end = int(qsl_cpu[i + 1])

        q = query[start:end]
        k = key[start:end]
        v = value[start:end]

        k = _repeat_kv(k, num_queries_per_kv)
        v = _repeat_kv(v, num_queries_per_kv)

        q = q.transpose(0, 1).unsqueeze(0)
        k = k.transpose(0, 1).unsqueeze(0)
        v = v.transpose(0, 1).unsqueeze(0)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        outputs.append(out.squeeze(0).transpose(0, 1))

    return torch.cat(outputs, dim=0)


def _tnd_reshape_and_cache_mla_available() -> bool:
    """Returns True if torch.ops.tnd_paged.reshape_and_cache_mla is loaded."""
    try:
        return _cops.available("reshape_and_cache_mla")
    except Exception:
        return False


def write_mla_kv_cache(
    layer_idx: int,
    mla_cache: "tnd.kv_cache.MLAPagedKVCache",  # type: ignore[name-defined]
    latent: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Write MLA latent KV tokens to paged cache. Uses CUDA kernel when available.

    Args:
        layer_idx: Transformer layer index.
        mla_cache: MLAPagedKVCache instance.
        latent: [num_tokens, kv_lora_rank + qk_rope_head_dim] — packed latent vector.
        slot_mapping: [num_tokens] — flat slot index (block_id * block_size + offset).
                      Slots < 0 are skipped (embed/prefill pad sentinel).
    """
    if _tnd_reshape_and_cache_mla_available() and latent.is_cuda:
        slot_i32 = slot_mapping if slot_mapping.dtype == torch.int32 else slot_mapping.to(torch.int32)
        _cops.reshape_and_cache_mla(
            latent,
            mla_cache.latent_cache(layer_idx),
            slot_i32,
        )
    else:
        mla_cache.write(layer_idx, slot_mapping, latent)
