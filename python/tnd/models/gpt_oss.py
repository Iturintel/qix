"""gpt-oss: `TndGptOssForCausalLM` and its mixture-of-experts block (MXFP4 experts, top-4 router,
clamped SwiGLU).

Step G1a of the gpt-oss MoE block work. The model reuses
`TndLlamaForCausalLM`'s embedding, YaRN rope, final norm and lm_head, and stacks
`GptOssDecoderLayer`: Llama's q/k/v projection (`LlamaAttention._project_qkv`) with a biased
`o_proj`, one learned sink logit per head, a 128-token window on the even layers (`layer_types`),
and :class:`GptOssMoE` as the FFN. On CUDA every row, decode and prefill, goes through FlashInfer's
sink wrapper, one runner per window class (G3b); on a CPU it goes through
`tnd.attention.paged_sink_attention_reference`. `model_loader.load_model` reads a gpt-oss
checkpoint as it ships (G1a step 7): `GptOssForCausalLM` is registered, the quant gate reads
`mxfp4` for this architecture only, and `GptOssMxFp4Residency` takes the six expert tensors of each
layer. Nothing of it has run on a GPU yet.

The MoE block, in detail:

What the block does, in order:

1. **Route.** `router` is a biased linear. Top-4 of the RAW logits, then softmax over those 4 only.
   That order matters: `DeepseekMoE._route` softmaxes over all experts and then takes the top-k,
   which gives different weights.
2. **Permute.** The grouped GEMM wants rows sorted by expert, so the `T x 4` (token, expert) pairs
   are sorted once and `offsets[E + 1]` says where each expert's rows begin. Counting uses
   `scatter_add_`, not `bincount`, because `bincount` can synchronise with the host and the
   kernel's whole point is that `offsets` never leaves the device.
3. **GEMM1, bias, SwiGLU.** `gate * sigmoid(1.702 * gate) * (up + 1)`, with `gate` clamped above at
   `swiglu_limit` and `up` clamped to +-`swiglu_limit`. gpt-oss's `(up + 1)` and `alpha = 1.702` are
   what `V4StackedExperts` does NOT do: it hardcodes `alpha = 1.0` and no `+ 1`.
4. **GEMM2, bias, router weight, unpermute.** Each token sums its own rows, fetched through the
   inverse of the sort. On CUDA, steps 3 and 4 around the GEMMs are one Triton launch each
   (`tnd/kernels/gpt_oss_moe_fused.py`); a CPU without Triton runs the same arithmetic as torch ops
   and scatters with `index_add_`.

**Weight layout.** The experts stay packed, 4 bits per weight. gpt-oss-120b is about 61 GB packed
and about 229 GB as bf16, so dequantizing at load would not fit one H100 and would make the
`moe-hopper` profile's 60.77 GiB estimate wrong. The packed stacks are therefore plain attributes,
never `Parameter`s or buffers, so `model.to(dtype)` cannot widen a 4-bit payload — the rule
`Int4ExpertResidency` and `V4StackedExperts` already follow.

Shapes, as the kernel defines them (`python/tnd/kernels/moe_gemm.py`):

    gate_up  blocks [E, 2I, K/32, 16] or [E, 2I, K/2] uint8, K = hidden_size
             scales [E, 2I, K/32] uint8 E8M0, bias [E, 2I]
    down     blocks [E, H, I/32, 16] or [E, H, I/2] uint8, K = intermediate_size
             scales [E, H, I/32] uint8 E8M0, bias [E, H]

For gpt-oss-120b that is E = 128, K = I = H = 2880, so gate_up is `[128, 5760, 1440]` and down is
`[128, 2880, 1440]` — the two shapes `tests/test_moe_gemm_sm90_gpu.py` already measures.

Those are the checkpoint's shapes. What the module STORES is the kernel's: N and K padded to 128,
the scales in fold blocks, and the weight bytes re-ordered into the kernel's 32-bit word layout
(:func:`interleave_mxfp4_for_sm90`). The vendored collective decodes each word with a
bit-interleaved converter, so the checkpoint's plain nibbles read as unrelated weights (cosine
about 0 against the oracle in the CPU emulation). Without this order gpt-oss-120b on an H100
(a benchmark run on 2026-11-21) repeated one token for every probe; that the order fixes the run is
not yet measured on a GPU. `tests/test_moe_gemm_sm90.py::emulate_w4a16` decodes the stored stack the
way the kernel does.

**NOT verified against a real checkpoint.** The tensor names and the 4-D `[..., K/32, 16]` block
form are read from the gpt-oss model card and the Hugging Face integration, not from a checkpoint
on disk. `load_expert_stack` accepts the flat 3-D form too and refuses anything else, so a wrong
guess fails loudly at load instead of producing garbage. The nibble order and the E8M0 convention
ARE verified, against this repo's own primitives: `unpack_e2m1` reads the low nibble first and
`e8m0_to_scale` maps byte 0 to 0.0 (`python/tnd/models/deepseek_v4_quant.py`).
"""

from __future__ import annotations

import contextlib
import logging
import os
import sys
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn as nn

from tnd.attention import paged_sink_attention_reference, write_kv_cache
from tnd.kernels import gpt_oss_moe_fused as moe_fused
from tnd.kernels import moe_gemm
from tnd.kv_cache import PagedKVCache
from tnd.kv_spec import WINDOW_RING_SWITCH, window_ring_cache_spec, window_ring_layout
from tnd.models.llama import (LlamaAttention, LlamaDecoderLayer, RMSNorm, TndLlamaForCausalLM,
                              _tp_geometry)

logger = logging.getLogger(__name__)

# gpt-oss's SwiGLU uses a fixed 1.702 inside the sigmoid, not the 1.0 of plain SiLU.
SWIGLU_ALPHA = 1.702
# One E8M0 scale per 32 values along the reduction axis. MXFP4's group, and the kernel's.
SCALE_GROUP = moe_gemm.SCALE_GROUP

_ENGAGED: set[str] = set()

# The weight word order lives with the kernel (tnd.kernels.moe_gemm); these names stay for callers.
interleave_mxfp4_for_sm90 = moe_gemm.interleave_mxfp4_for_sm90
deinterleave_mxfp4_for_sm90 = moe_gemm.deinterleave_mxfp4_for_sm90


DECODE_GRAPH_SWITCH = "TND_GPT_OSS_DECODE_GRAPH"


def decode_graph_enabled() -> bool:
    """Whether gpt-oss's decode steps capture and replay CUDA graphs. On by default, with or
    without the window ring; `TND_GPT_OSS_DECODE_GRAPH=0` runs every decode step eager, as an
    A/B override. This is the one place the switch is read.

    Why on: (1x H100) replayed 0 of 24,705 decode steps, each 29.3-30.4 ms of
    model time, and lost to vLLM, which captures its decode, by 1.3-13.2 % in
    tokens per minute. The window ring's per-step arrays now live in persistent device buffers
    (:class:`GraphRingBuffers`), so a replay reads the step's ring rows. UNMEASURED on a GPU:
    capture, replay speed and replay-equals-eager tokens wait for one `gptoss-auto-h100` run
    (Hopper gpt-oss / Qwen3-MoE work, step W3).
    """
    return os.environ.get(DECODE_GRAPH_SWITCH, "") != "0"


DECODE_ATTN_SWITCH = "TND_GPT_OSS_DECODE_ATTN"
DECODE_ATTN_CHOICES = ("decode", "sink-prefill")
# The probe's shapes: (rows, context tokens). Each row reads its own pages, and every shape's KV
# (67 MB and 134 MB of bf16 at 8 KV heads x 64 dims) is past an H100's 50 MB L2. UNMEASURED: that
# these two shapes rank the paths as the serving batch would.
DECODE_ATTN_PROBE_SHAPES = ((8, 4096), (32, 2048))
# Largest |decode - sink-prefill| the probe accepts, in the bf16 output. UNMEASURED.
DECODE_ATTN_MAX_ABS_DIFF = 2e-2


def decode_attn_override() -> str | None:
    """``TND_GPT_OSS_DECODE_ATTN``: ``decode`` or ``sink-prefill`` forces that path (an A/B
    override, reported as one); unset leaves the choice to the start-up probe
    (`TndGptOssForCausalLM.choose_decode_attention`). This is the one place the switch is read."""
    v = os.environ.get(DECODE_ATTN_SWITCH, "").strip().lower()
    return v if v in DECODE_ATTN_CHOICES else None


SINK_SPLIT_SWITCH = "TND_GPT_OSS_SINK_SPLIT"


def sink_split_enabled() -> bool:
    """Whether a mixed step splits its decode rows off the full-layer sink prefill call onto the
    decode runner (`_SinkRunnerPair.prepare`). On by default; ``TND_GPT_OSS_SINK_SPLIT=0`` runs
    the step's prompt and decode rows in one prefill call, as an A/B override. The split stays
    exact either way; only the call shape changes.

    Why the switch exists (gpt-oss full-attention prefill on Hopper): with the split on, the c64 serving screen's host launch of a prompt
    step rose 68 -> 106 ms while its GPU time stayed at 111 ms, so the step became host-bound. Two
    causes are unseparated: host work in the split that grows with the decode-row count, and the
    node (a different, CPU-throttled node than the baseline's). One node running both arms of this
    switch on one DEB separates them. This is the one place the switch is read.
    """
    return os.environ.get(SINK_SPLIT_SWITCH, "") != "0"


def pick_decode_attention(prefill_ms: float, decode_ms: float, max_abs_diff: float,
                          finite: bool, tol: float = DECODE_ATTN_MAX_ABS_DIFF) -> tuple[str, str]:
    """``(choice, reason)`` from the start-up probe's numbers. The decode path (FlashInfer's decode
    kernel plus the exact sink correction) is taken only when its output agrees with the sink
    prefill wrapper's and it is faster; anything else keeps the sink prefill wrapper.

    Why the probe exists (Hopper gpt-oss work, step W9c): a run
    on 2026-11-23 (1x H100) measured full-layer decode attention on the sink prefill wrapper at
    20.6 ms per step for 12 rows at 17k context, 9.1x its bandwidth floor."""
    if not finite:
        return "sink-prefill", "the decode path gave a non-finite output"
    if max_abs_diff > tol:
        return "sink-prefill", (f"the decode path differs by {max_abs_diff:.3g} > {tol:g} from the "
                                f"sink prefill wrapper")
    if decode_ms >= prefill_ms:
        return "sink-prefill", (f"the decode path is not faster ({decode_ms:.3f} vs "
                                f"{prefill_ms:.3f} ms)")
    return "decode", (f"{decode_ms:.3f} vs {prefill_ms:.3f} ms ({prefill_ms / decode_ms:.2f}x), "
                      f"max |diff| {max_abs_diff:.3g}")


def _host_plan(seq_lens_cpu, qo_indptr_cpu, host: bool) -> dict:
    """The host-length keywords of a runner's ``prepare``: none without host lengths;
    ``seq_lens_cpu`` alone for a decode runner (``qo_indptr_cpu`` None); both for a prefill
    runner. With them a runner plans from the host and never reads the device back
    (`FlashInferDecodeRunner.prepare`, `FlashInferPrefillRunner.prepare`, D1 of
    the Hopper step-path work)."""
    if not host:
        return {}
    kw = {"seq_lens_cpu": np.ascontiguousarray(seq_lens_cpu, dtype=np.int32)}
    if qo_indptr_cpu is not None:
        kw["qo_indptr_cpu"] = np.ascontiguousarray(qo_indptr_cpu, dtype=np.int32)
    return kw


class _SinkRunnerPair:
    """An eager window class's two runners: the sink prefill runner for rows that carry a prompt,
    and the sink decode runner (`FlashInferSinkDecodeRunner`) for decode-only rows.
    ``prepare(..., decode_only=)`` picks one for the step; ``run_only`` runs the one picked."""

    def __init__(self, prefill, decode):
        self.prefill, self.decode = prefill, decode
        self._active = prefill
        self._split = 0
        self._workspace = prefill._workspace

    def prepare(self, block_table, seq_lens, qo_indptr, scale=None, decode_only: bool = False,
                num_decodes: int = 0, seq_lens_cpu=None, qo_indptr_cpu=None):
        """``num_decodes`` > 0 on a step with prompt rows: a mixed step. Its first
        ``num_decodes`` rows (one token each, as the batch assembler orders them) plan on the
        decode runner, the rest on the prefill runner, and `run_only` runs both.

        Why: FlashInfer 0.6.18's sm90 paged prefill packs no GQA heads (`scheduler.cuh:1072`),
        so one decode row in the prefill call is one 192-row tile per q head walking the row's
        whole context; 14 decode rows add 896 work items to a 1,024-row prompt's 384 (gpt-oss
        full-attention prefill on Hopper).
        vLLM's FlashInfer backend splits the same way, and FlashInfer PR #2079 measured two
        calls 8-18 % faster than one mixed call. Exact: each row reads only its own KV.

        ``seq_lens_cpu`` + ``qo_indptr_cpu``: the same lengths on the host (give both or
        neither). Each runner then plans without reading the device back (`_host_plan`).

        ``TND_GPT_OSS_SINK_SPLIT=0`` keeps the pre-change shape: the whole mixed step plans and
        runs as one sink prefill call, while decode-only steps still use the decode runner
        (`sink_split_enabled`)."""
        nd = int(num_decodes)
        rows = int(block_table.shape[0])
        host = seq_lens_cpu is not None and qo_indptr_cpu is not None
        if decode_only or nd <= 0 or nd >= rows or not sink_split_enabled():
            self._split = 0
            if decode_only:
                self._active = self.decode
                return self.decode.prepare(block_table, seq_lens, qo_indptr, scale=scale,
                                           **_host_plan(seq_lens_cpu, None, host))
            self._active = self.prefill
            return self.prefill.prepare(block_table, seq_lens, qo_indptr, scale=scale,
                                        **_host_plan(seq_lens_cpu, qo_indptr_cpu, host))
        if host and int(np.asarray(qo_indptr_cpu)[nd]) != nd:
            # The split sends the first `nd` rows to the decode kernel, which reads one query
            # token per row. Query offsets rise by at least one per row, so offset[nd] == nd
            # says each of those rows holds exactly one token.
            raise RuntimeError(
                f"gpt-oss mixed step: the first {nd} rows are not one token each "
                f"(query offset {int(np.asarray(qo_indptr_cpu)[nd])} at row {nd}); the decode "
                "rows must lead the batch")
        self._split = nd
        self.decode.prepare(block_table[:nd], seq_lens[:nd], qo_indptr[:nd + 1], scale=scale,
                            **_host_plan(seq_lens_cpu[:nd] if host else None, None, host))
        rest = qo_indptr[nd:] - qo_indptr[nd]
        rest_cpu = (np.asarray(qo_indptr_cpu)[nd:] - np.asarray(qo_indptr_cpu)[nd]) if host else None
        return self.prefill.prepare(block_table[nd:], seq_lens[nd:], rest, scale=scale,
                                    **_host_plan(seq_lens_cpu[nd:] if host else None, rest_cpu,
                                                 host))

    def run_only(self, query, kv_cache, layer_idx, sink=None):
        nd = self._split
        if not nd:
            return self._active.run_only(query, kv_cache, layer_idx, sink=sink)
        # One concatenation: an empty output filled by two slice copies cost one more launch
        # per full layer.
        return torch.cat((
            self.decode.run_only(query[:nd].contiguous(), kv_cache, layer_idx, sink=sink),
            self.prefill.run_only(query[nd:].contiguous(), kv_cache, layer_idx, sink=sink)))


def _engage_once(name: str, what: str = "LIVE - first invocation") -> None:
    """One `[TND-ENGAGE][py]` line per path per process, the convention the benchmark greps
    (`TND-ENGAGE.*LIVE`) to prove a path ran; same format as `flashinfer_attention._engage`."""
    if name in _ENGAGED:
        return
    _ENGAGED.add(name)
    print(f"[TND-ENGAGE][py] {name} {what}", file=sys.stderr, flush=True)


def flatten_mxfp4_blocks(blocks: torch.Tensor) -> torch.Tensor:
    """`[E, N, K/32, 16]` or `[E, N, K/2]` uint8 -> `[E, N, K/2]` uint8, contiguous.

    The checkpoint stores one 16-byte group per 32 values, which is the same bytes in the same
    order as a flat `K/2`; only the shape differs. Any other rank or dtype is refused, because a
    silently-reshaped weight is scaled by the wrong exponents rather than failing.
    """
    if blocks.dtype != torch.uint8:
        raise ValueError(f"expected uint8 mxfp4 blocks, got {blocks.dtype}")
    if blocks.dim() == 4:
        if blocks.shape[3] * 2 != SCALE_GROUP:
            raise ValueError(
                f"expected {SCALE_GROUP // 2} bytes per scale group, got {blocks.shape[3]}; "
                f"blocks {tuple(blocks.shape)}")
        blocks = blocks.reshape(blocks.shape[0], blocks.shape[1], -1)
    elif blocks.dim() != 3:
        raise ValueError(
            f"expected [E, N, K/32, 16] or [E, N, K/2] mxfp4 blocks, got {tuple(blocks.shape)}")
    return blocks.contiguous()


def deinterleave_gate_up(t: torch.Tensor) -> torch.Tensor:
    """Split an interleaved gate/up axis into halves: even rows first, then odd rows.

    gpt-oss stores one `gate_up` tensor whose output rows alternate gate, up, gate, up — the
    reference reads them as `[..., ::2]` and `[..., 1::2]`. Doing that split once at load means the
    GEMM's output is `[rows, 2I]` with gate in `[:, :I]` and up in `[:, I:]`, so the step itself
    does no gather. `t` is indexed on dimension 1 and may carry any trailing dimensions, so the
    same call serves blocks `[E, 2I, K/2]`, scales `[E, 2I, K/32]` and bias `[E, 2I]`.

    This is a permutation inside one tensor. Nothing downstream can detect it from the shapes, so
    reversing it would silently swap every gate with its up.
    """
    n = t.shape[1]
    if n % 2:
        raise ValueError(f"an interleaved gate/up axis must be even, got {n}")
    order = torch.cat([torch.arange(0, n, 2, device=t.device),
                       torch.arange(1, n, 2, device=t.device)])
    return t.index_select(1, order).contiguous()


def load_expert_stack(blocks: torch.Tensor, scales: torch.Tensor, bias: torch.Tensor,
                      *, interleaved_gate_up: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Turn one checkpoint expert stack into what the kernel reads. Runs once, at load.

    Returns `(packed [E, Np, Kp/2], scales [E, Np/64, Kp/128, 256], bias [E, N])`: N and K padded
    to multiples of 128 and the scales in the kernel's fold-block order
    (:func:`tnd.kernels.moe_gemm.prepare_mxfp4_for_sm90`), and the weight bytes in the kernel's
    word order (:func:`interleave_mxfp4_for_sm90`). The scales stay raw E8M0 bytes: the
    vendored collective reads the exponent itself, so nothing converts here. Only the kernel's
    order is kept, and :func:`grouped_experts` undoes a copy of both when it falls through to the
    torch oracle. The bias keeps the real N.
    """
    packed = flatten_mxfp4_blocks(blocks)
    if scales.dtype != torch.uint8:
        raise ValueError(f"expected uint8 E8M0 scales, got {scales.dtype}")
    if scales.dim() != 3:
        raise ValueError(f"expected [E, N, K/32] scales, got {tuple(scales.shape)}")
    if packed.shape[:2] != scales.shape[:2]:
        raise ValueError(
            f"blocks {tuple(packed.shape)} and scales {tuple(scales.shape)} disagree on [E, N]")
    if packed.shape[2] * 2 != scales.shape[2] * SCALE_GROUP:
        raise ValueError(
            f"blocks say K = {packed.shape[2] * 2} and scales say K = "
            f"{scales.shape[2] * SCALE_GROUP}")
    if bias.shape != packed.shape[:2]:
        raise ValueError(f"expected [E, N] bias, got {tuple(bias.shape)}")
    if interleaved_gate_up:
        packed = deinterleave_gate_up(packed)
        scales = deinterleave_gate_up(scales)
        bias = deinterleave_gate_up(bias)
    packed, folded = moe_gemm.prepare_mxfp4_for_sm90(packed, scales)   # kernel word order
    return packed, folded, bias.contiguous()


def load_expert_stack_on(device: torch.device | str, blocks: torch.Tensor, scales: torch.Tensor,
                         bias: torch.Tensor, *, interleaved_gate_up: bool
                         ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """:func:`load_expert_stack` run on `device`, one expert at a time. Same bytes, other place.

    Every step of the repack (de-interleave, pad, scale fold, word interleave) acts inside one
    expert, so expert `e` of the result depends on expert `e` of the input only. This function
    copies one expert's checkpoint bytes to `device`, repacks them there, and writes them into
    the finished stacks. The results equal ``load_expert_stack(...)`` moved to `device`, byte for
    byte: every step is an integer gather, copy or table lookup, and the bias is only reordered.

    Why it exists: on the host the repack held gpt-oss-120b's weight load at 304-341 s on one
    H100, against vLLM's 15 s on the same checkpoint (`server_tnd.log`
    lines 106-121; GPU idle at 0.5 % through the load). vLLM repacks its MXFP4 experts on the
    GPU after loading them there (`Mxfp4MoEMethod.process_weights_after_loading`).

    Why one expert at a time, and the finished stacks allocated first: a whole-stack repack on
    the GPU makes ~1 GB transients between persistent allocations, which fragmented the caching
    allocator (12.29 GiB held;:meth:`GptOssMxFp4Residency.fill`). Here the
    finished stacks are allocated before any transient, and each transient is one expert's size,
    so the allocator reuses one small block for all of them.
    """
    device = torch.device(device)
    e = blocks.shape[0]
    if scales.shape[0] != e or bias.shape[0] != e:
        raise ValueError(f"blocks, scales and bias disagree on E: {blocks.shape[0]}, "
                         f"{scales.shape[0]}, {bias.shape[0]}")
    if e == 0:
        raise ValueError("an expert stack with no experts")
    if blocks.dim() not in (3, 4):
        raise ValueError(
            f"expected [E, N, K/32, 16] or [E, N, K/2] mxfp4 blocks, got {tuple(blocks.shape)}")
    n = blocks.shape[1]
    k = 2 * (blocks.shape[2] * blocks.shape[3] if blocks.dim() == 4 else blocks.shape[2])
    np_, kp = moe_gemm.pad128(n), moe_gemm.pad128(k)
    # The finished stacks first, in the shapes `prepare_mxfp4_for_sm90` returns.
    out_packed = torch.empty(e, np_, kp // 2, dtype=torch.uint8, device=device)
    out_folded = torch.empty(e, np_ // moe_gemm.FOLD_ROWS, kp // moe_gemm.FOLD_K,
                             moe_gemm.FOLD_ROWS * (moe_gemm.FOLD_K // SCALE_GROUP),
                             dtype=torch.uint8, device=device)
    out_bias = torch.empty(tuple(bias.shape), dtype=bias.dtype, device=device)
    outs = (out_packed, out_folded, out_bias)
    for i in range(e):
        part = load_expert_stack(blocks[i:i + 1].to(device), scales[i:i + 1].to(device),
                                 bias[i:i + 1].to(device), interleaved_gate_up=interleaved_gate_up)
        for out, p in zip(outs, part):
            if tuple(p.shape[1:]) != tuple(out.shape[1:]) or p.dtype != out.dtype:
                raise RuntimeError(
                    f"expert {i} repacked to {p.dtype} {tuple(p.shape)}; the stack was allocated "
                    f"as {out.dtype} {tuple(out.shape)}")
            out[i:i + 1].copy_(p)
        del part
    return outs


def route_top_k(logits: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """gpt-oss's router: top-k of the raw logits, then softmax over those k only.

    Returns `(weights [T, k] float32, expert_ids [T, k] int64)`. Softmaxing over every expert first
    and then taking the top-k gives smaller weights that do not sum to 1, which is what
    `DeepseekMoE._route` does for its own models and what this must not do.
    """
    weights, expert_ids = torch.topk(logits, top_k, dim=-1)
    return torch.softmax(weights.float(), dim=-1), expert_ids


def clamped_swiglu(gate_up: torch.Tensor, limit: float) -> torch.Tensor:
    """gpt-oss's gated activation on a `[rows, 2I]` input whose halves are gate then up.

    `gate * sigmoid(SWIGLU_ALPHA * gate) * (up + 1)`, with `gate` clamped above at `limit` and `up`
    clamped to `[-limit, limit]`. The clamp on `gate` is one-sided in the reference: a lower clamp
    would change the activation's left tail. This is the torch path (a CPU without Triton, and the
    tests' reference); CUDA runs the same formula fused with the bias add, in
    `gpt_oss_moe_fused.bias_clamped_swiglu`.
    """
    half = gate_up.shape[-1] // 2
    gate = gate_up[..., :half].clamp(max=limit)
    up = gate_up[..., half:].clamp(min=-limit, max=limit)
    return gate * torch.sigmoid(gate * SWIGLU_ALPHA) * (up + 1.0)


def kernel_available(device: torch.device) -> bool:
    """True when the sm_90 grouped MXFP4 GEMM can run on `device`.

    The op is built only when CMake had `-DTND_ENABLE_FP8_GEMM=ON` (which turns on
    `TND_ENABLE_FP8_SM90` when 90 is in the arch list), and its own `TORCH_CHECK` demands compute
    capability 9 exactly, so an sm_100 card is not a fallback.
    """
    if device.type != "cuda":
        return False
    return moe_gemm.available() and torch.cuda.get_device_capability(device)[0] == 9


def grouped_experts(x_sorted: torch.Tensor, packed: torch.Tensor, scales_sm90: torch.Tensor,
                    offsets: torch.Tensor, n: int, *, allow_oracle: bool) -> torch.Tensor:
    """One grouped expert GEMM: the sm_90 kernel, or the torch oracle on a CPU.

    `allow_oracle` is for tests and reference runs, on a CPU or a GPU. Without it, a GPU without the
    kernel raises instead of falling through: the oracle dequantizes whole experts, so it would turn a missing
    kernel into a run that is right and unusably slow rather than a loud failure.
    """
    if kernel_available(x_sorted.device):
        _engage_once("gpt_oss experts moe_grouped_gemm_w4a16_sm90")
        return moe_gemm.grouped_gemm_w4a16_sm90(x_sorted, packed, scales_sm90, offsets, n)
    if not allow_oracle:
        if x_sorted.is_cuda:
            major, minor = torch.cuda.get_device_capability(x_sorted.device)
            if major != 9:
                raise RuntimeError(
                    "gpt-oss experts need torch.ops.tnd_paged.moe_grouped_gemm_w4a16_sm90, which runs "
                    f"on compute capability 9 (H100 / H200) only; this GPU is sm_{major}{minor}.")
            raise RuntimeError(
                "gpt-oss experts need torch.ops.tnd_paged.moe_grouped_gemm_w4a16_sm90, which this "
                "build does not have. The 0.1.0 wheel lacks it: upgrade the wheel. From source, it "
                "is compiled only with -DTND_ENABLE_FP8_GEMM=ON (off by default; it turns on "
                "TND_ENABLE_FP8_SM90 when 90 is in the CUDA arch list): "
                "CMAKE_ARGS=-DTND_ENABLE_FP8_GEMM=ON pip install --no-build-isolation .")
        raise RuntimeError("the torch expert oracle is for tests; pass allow_oracle=True")
    return oracle_experts(x_sorted, packed, scales_sm90, offsets, n)


def oracle_experts(x_sorted: torch.Tensor, packed: torch.Tensor, scales_sm90: torch.Tensor,
                   offsets: torch.Tensor, n: int) -> torch.Tensor:
    """The torch oracle for one grouped expert GEMM, on any device. Tests and parity runs only.

    The oracle reads plain `[E, N, K/2]` bytes and `[E, N, K/32]` scales; the stored stacks are in
    the kernel's word order and fold blocks, padded, so both are undone on a copy first.
    """
    k_pad = packed.shape[2] * 2
    x_pad = torch.nn.functional.pad(x_sorted, (0, k_pad - x_sorted.shape[1]))
    out = moe_gemm.reference_grouped_mxfp4(
        x_pad, moe_gemm.deinterleave_mxfp4_for_sm90(packed),
        moe_gemm.unfold_mxfp4_scales_for_sm90(scales_sm90), offsets)
    return out[:, :n]


class GptOssMxFp4Experts(nn.Module):
    """gpt-oss's 128 MXFP4 experts, routed, permuted and run as two grouped GEMMs.

    The packed stacks are set by :meth:`load`, as plain attributes rather than parameters or
    buffers. Before that call the module has no weights and :meth:`forward` refuses.
    """

    def __init__(self, num_experts: int, hidden_size: int, intermediate_size: int,
                 swiglu_limit: float = 7.0):
        super().__init__()
        self.num_experts = int(num_experts)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.swiglu_limit = float(swiglu_limit)
        self.gate_up_blocks: torch.Tensor | None = None
        self.gate_up_scales: torch.Tensor | None = None
        self.gate_up_bias: torch.Tensor | None = None
        self.down_blocks: torch.Tensor | None = None
        self.down_scales: torch.Tensor | None = None
        self.down_bias: torch.Tensor | None = None

    def load(self, *, gate_up_blocks: torch.Tensor, gate_up_scales: torch.Tensor,
             gate_up_bias: torch.Tensor, down_blocks: torch.Tensor,
             down_scales: torch.Tensor, down_bias: torch.Tensor,
             device: torch.device | str | None = None) -> None:
        """Install one checkpoint's expert stacks, de-interleaving gate/up and relaying the scales.

        `device` None: repack where the tensors are, whole stacks at once. A device: repack there,
        one expert at a time (:func:`load_expert_stack_on`); the result is the same bytes."""
        if device is None:
            self.gate_up_blocks, self.gate_up_scales, self.gate_up_bias = load_expert_stack(
                gate_up_blocks, gate_up_scales, gate_up_bias, interleaved_gate_up=True)
            self.down_blocks, self.down_scales, self.down_bias = load_expert_stack(
                down_blocks, down_scales, down_bias, interleaved_gate_up=False)
        else:
            self.gate_up_blocks, self.gate_up_scales, self.gate_up_bias = load_expert_stack_on(
                device, gate_up_blocks, gate_up_scales, gate_up_bias, interleaved_gate_up=True)
            self.down_blocks, self.down_scales, self.down_bias = load_expert_stack_on(
                device, down_blocks, down_scales, down_bias, interleaved_gate_up=False)
        # The stacks come back padded to the kernel's 128 granularity; the biases keep the real N.
        e, two_i = self.gate_up_bias.shape
        if e != self.num_experts or two_i != 2 * self.intermediate_size:
            raise ValueError(
                f"gate_up is [{e}, {two_i}, ...]; this block was built for "
                f"[{self.num_experts}, {2 * self.intermediate_size}, ...]")
        if tuple(self.down_bias.shape) != (self.num_experts, self.hidden_size):
            raise ValueError(
                f"down is {tuple(self.down_bias.shape)}; expected "
                f"[{self.num_experts}, {self.hidden_size}]")
        if self.down_blocks.shape[2] * 2 != moe_gemm.pad128(self.intermediate_size):
            raise ValueError(
                f"down's K is {self.down_blocks.shape[2] * 2} padded; expected "
                f"{moe_gemm.pad128(self.intermediate_size)} for intermediate_size "
                f"{self.intermediate_size}")

    def move_to(self, device: torch.device | str) -> None:
        """Move the six installed stacks to `device`. A no-op for a stack already there.

        The stacks are plain attributes, not parameters or buffers (so `model.to(dtype)` cannot
        widen a 4-bit payload), which also means `module.to(device)` never moves them.
        """
        for name in ("gate_up_blocks", "gate_up_scales", "gate_up_bias",
                     "down_blocks", "down_scales", "down_bias"):
            t = getattr(self, name)
            if t is None:
                raise RuntimeError(f"{name} is not loaded; call load() before move_to()")
            setattr(self, name, t.to(device))

    def row_offsets(self, flat_expert: torch.Tensor) -> torch.Tensor:
        """`offsets[E + 1]` int64 on the device: expert `e` owns rows `offsets[e] .. offsets[e+1]`.

        `scatter_add_` keeps this free of a host synchronisation, which `torch.bincount` does not
        guarantee. The kernel reads `offsets` on the device for the same reason.
        """
        counts = torch.zeros(self.num_experts, dtype=torch.int64, device=flat_expert.device)
        counts.scatter_add_(0, flat_expert.reshape(-1).long(),
                            torch.ones(flat_expert.numel(), dtype=torch.int64,
                                       device=flat_expert.device))
        offsets = torch.zeros(self.num_experts + 1, dtype=torch.int64, device=flat_expert.device)
        offsets[1:] = counts.cumsum(0)
        return offsets

    def forward(self, x: torch.Tensor, expert_ids: torch.Tensor, router_weights: torch.Tensor,
                *, allow_oracle: bool = False) -> torch.Tensor:
        """`x [T, H]`, `expert_ids [T, k]`, `router_weights [T, k]` -> `[T, H]` in `x`'s dtype."""
        if self.gate_up_blocks is None:
            raise RuntimeError("GptOssMxFp4Experts.load has not been called; there are no weights")
        if x.dim() != 2 or x.shape[1] != self.hidden_size:
            raise ValueError(f"expected [T, {self.hidden_size}] activations, got {tuple(x.shape)}")
        if expert_ids.shape != router_weights.shape:
            raise ValueError(
                f"expert_ids {tuple(expert_ids.shape)} and router_weights "
                f"{tuple(router_weights.shape)} must match")

        tokens, top_k = expert_ids.shape
        flat_expert = expert_ids.reshape(-1)
        fused = moe_fused.fused_ok(x)
        if fused:
            # The sort, the row-to-token map, the offsets and the gather of `x` in four Triton
            # launches (tnd/kernels/gpt_oss_moe_fused.py `route_permute`), the same values as the
            # torch ops below.
            _engage_once("gpt_oss experts route_permute")
            x_sorted, order, token_of_row, offsets = moe_fused.route_permute(
                x, flat_expert, top_k, self.num_experts)
        else:
            # Stable, so two rows of one expert keep their token order and the oracle can be
            # compared row by row.
            order = torch.argsort(flat_expert, stable=True)
            token_of_row = torch.div(order, top_k, rounding_mode="floor")
            offsets = self.row_offsets(flat_expert)
            x_sorted = x.index_select(0, token_of_row)
        gate_up = grouped_experts(x_sorted, self.gate_up_blocks, self.gate_up_scales,
                                  offsets, 2 * self.intermediate_size, allow_oracle=allow_oracle)
        if fused:
            # One launch after each GEMM (tnd/kernels/gpt_oss_moe_fused.py): bias + clamped SwiGLU,
            # then bias + router weight + the per-token sum, gathered through the inverse of
            # `order`. They replace the torch ops below, which a CPU without Triton keeps.
            _engage_once("gpt_oss experts fused epilogues (bias_clamped_swiglu, bias_scale_gather)")
            hidden, pair_to_row = moe_fused.bias_clamped_swiglu(
                gate_up, self.gate_up_bias, order, flat_expert, SWIGLU_ALPHA, self.swiglu_limit,
                x.dtype)
            out_rows = grouped_experts(hidden, self.down_blocks, self.down_scales, offsets,
                                       self.hidden_size, allow_oracle=allow_oracle)
            return moe_fused.bias_scale_gather(
                out_rows, self.down_bias, pair_to_row, flat_expert, router_weights.reshape(-1),
                top_k, x.dtype)

        sorted_expert = flat_expert.index_select(0, order)
        gate_up = gate_up + self.gate_up_bias.index_select(0, sorted_expert).to(gate_up.dtype)
        hidden = clamped_swiglu(gate_up, self.swiglu_limit)

        out_rows = grouped_experts(hidden.to(x.dtype).contiguous(), self.down_blocks,
                                   self.down_scales, offsets, self.hidden_size,
                                   allow_oracle=allow_oracle)
        out_rows = out_rows + self.down_bias.index_select(0, sorted_expert).to(out_rows.dtype)
        scale = router_weights.reshape(-1).index_select(0, order).to(torch.float32)
        out_rows = out_rows.to(torch.float32) * scale.unsqueeze(1)

        out = torch.zeros(tokens, self.hidden_size, dtype=torch.float32, device=x.device)
        out.index_add_(0, token_of_row, out_rows)
        return out.to(x.dtype)


class GptOssMoE(nn.Module):
    """gpt-oss's FFN: a biased router linear in front of :class:`GptOssMxFp4Experts`."""

    def __init__(self, config, *, cpu_oracle: bool = False):
        """`cpu_oracle`: on a CPU, run the torch expert oracle without each call opting in.
        Only `GptOssDecoderLayer` sets it (the model's CPU reference run); a bare block still
        refuses the oracle unless the call passes `allow_oracle=True`."""
        super().__init__()
        self.cpu_oracle = bool(cpu_oracle)
        self.num_experts = int(getattr(config, "num_local_experts", None)
                               or getattr(config, "num_experts"))
        self.top_k = int(getattr(config, "num_experts_per_tok", 4))
        hidden = int(config.hidden_size)
        self.router = nn.Linear(hidden, self.num_experts, bias=True)
        self.experts = GptOssMxFp4Experts(
            num_experts=self.num_experts, hidden_size=hidden,
            intermediate_size=int(config.intermediate_size),
            swiglu_limit=float(getattr(config, "swiglu_limit", 7.0)))

    def route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`(weights [T, k] fp32, expert_ids [T, k] int64)`. On CUDA one Triton launch, G1b's
        `gate_select(raw_softmax=True)` (top-k of the raw logits, softmax over those k); on a CPU
        the same arithmetic in torch (:func:`route_top_k`)."""
        logits = self.router(x).float()
        if not logits.is_cuda:
            return route_top_k(logits, self.top_k)
        from tnd.kernels.v4_decode_fused import gate_select
        _engage_once("gpt_oss router gate_select(raw_softmax)")
        return gate_select(logits, None, self.top_k, 1.0, raw_softmax=True)

    def forward(self, x: torch.Tensor, *, allow_oracle: bool | None = None) -> torch.Tensor:
        """`allow_oracle=None` takes the block's `cpu_oracle` on a CPU; CUDA always needs the kernel."""
        if allow_oracle is None:
            allow_oracle = self.cpu_oracle and not x.is_cuda
        weights, expert_ids = self.route(x)
        return self.experts(x, expert_ids, weights, allow_oracle=allow_oracle)


# One layer's six expert tensors, as gpt-oss names them, relative to the MoE module. The router's
# own `mlp.router.{weight,bias}` are ordinary Parameters and travel the loader's normal 1:1 path;
# only these six need a transform, so only these six come here.
EXPERT_SUFFIXES: dict[str, str] = {
    "gate_up_blocks": "experts.gate_up_proj_blocks",
    "gate_up_scales": "experts.gate_up_proj_scales",
    "gate_up_bias": "experts.gate_up_proj_bias",
    "down_blocks": "experts.down_proj_blocks",
    "down_scales": "experts.down_proj_scales",
    "down_bias": "experts.down_proj_bias",
}


class GptOssMxFp4Residency:
    """Fills every :class:`GptOssMoE`'s packed stacks from a checkpoint's own tensors.

    The same job `Int4ExpertResidency` (`python/tnd/kernels/int4_moe_quant.py`) and
    `Fp8ExpertResidency` do for their formats, and the same surface: the loader asks
    :meth:`wanted_keys` which checkpoint tensors to hand over instead of treating as dense, calls
    :meth:`fill` once per tensor, and calls :meth:`finalize` at the end.

    **A layer loads as soon as its six tensors have arrived**, and its raw tensors are dropped
    there. Holding all 36 layers until the end would keep a second copy of 61 GB of experts alive,
    which is the whole reason the weights are packed.

    gpt-oss names its expert tensors `model.layers.N.mlp.experts.gate_up_proj_blocks` and so on,
    which is neither the `.weight_packed` / `.weight_scale` of compressed-tensors nor the
    `_scale_inv` / `.scale` of block-FP8. The key is derived from the module's own name, with the
    `model.` prefix the loader's `_HF_TO_TND_PREFIX` table strips, so no layer number is parsed.

    `model_loader._gpt_oss_mxfp4_residency` builds it for an mxfp4 checkpoint, and both safetensors
    walks hand it every key :meth:`slot_for` claims (G1a step 7).
    """

    def __init__(self, model: nn.Module, device: torch.device | str = "cpu"):
        self.device = torch.device(device)
        if self.device.type == "cuda" and torch.cuda.get_device_capability(self.device)[0] != 9:
            # Refused here, before any expert byte is read: the only kernel that runs these
            # packed stacks is the sm_90 grouped GEMM, and every forward would raise.
            major, minor = torch.cuda.get_device_capability(self.device)
            raise RuntimeError(
                f"gpt-oss's MXFP4 experts run on the sm_90 grouped GEMM only (H100 / H200); this "
                f"GPU is sm_{major}{minor}. No Blackwell or Ampere expert path is built yet.")
        # TND module name -> the module. A `layers.3.mlp` module owns `model.layers.3.mlp.*`.
        self.modules_by_prefix: dict[str, GptOssMoE] = {
            f"model.{name}.": m for name, m in model.named_modules() if isinstance(m, GptOssMoE)
        }
        if not self.modules_by_prefix:
            raise ValueError("this model holds no GptOssMoE module; nothing for this residency to fill")
        self._key_to_slot: dict[str, tuple[str, str]] = {}
        for prefix in self.modules_by_prefix:
            for role, suffix in EXPERT_SUFFIXES.items():
                self._key_to_slot[prefix + suffix] = (prefix, role)
        self._stash: dict[str, dict[str, torch.Tensor]] = {p: {} for p in self.modules_by_prefix}
        self.loaded: set[str] = set()

    def wanted_keys(self) -> frozenset[str]:
        """Every checkpoint key this residency consumes. The loader must not also treat these as dense."""
        return frozenset(self._key_to_slot)

    def slot_for(self, hf_key: str) -> tuple[str, str] | None:
        """`(module prefix, role)` for a key this residency owns, else None.

        None means "not mine", never "drop it": the loader's own accounting decides what an
        unclaimed key is, exactly as it does for the other residencies.
        """
        return self._key_to_slot.get(hf_key)

    def fill(self, hf_key: str, tensor: torch.Tensor) -> bool:
        """Take one checkpoint tensor. Returns True when it completed its layer, which then loads.

        Refuses a key it does not own and a key handed over twice: a silent overwrite would load
        half of one shard's weights and half of another's.
        """
        slot = self.slot_for(hf_key)
        if slot is None:
            raise KeyError(f"{hf_key} is not a gpt-oss expert tensor; "
                           f"a layer holds {sorted(EXPERT_SUFFIXES.values())}")
        prefix, role = slot
        if prefix in self.loaded:
            raise RuntimeError(f"{prefix} was already loaded; {hf_key} arrived after its layer closed")
        if role in self._stash[prefix]:
            raise RuntimeError(f"{hf_key} was handed over twice")
        # Held on the HOST until the layer is complete. The repack (de-interleave, then pad to 128
        # and fold the scales) makes two full copies of every stack. Done on the GPU a whole stack
        # at a time, those copies were ~1 GB transients per layer, freed between persistent
        # allocations, and 36 layers of that fragmented the caching allocator: a benchmark run on
        # 2026-11-21 (1x H100, gpt-oss-120b) ended load with 63.31 GiB allocated and 75.60 GiB
        # reserved; 12.29 GiB stayed unusable and the KV pool fell to its 512-block floor.
        # Done on the host, the repack held the weight load at 304-341 s.
        # So on a GPU each layer now repacks there one expert at a time, into stacks allocated
        # before any transient (`load_expert_stack_on`), and the layer's transients are released
        # before the next layer allocates anything.
        self._stash[prefix][role] = tensor if tensor.device.type == "cpu" else tensor.cpu()
        if len(self._stash[prefix]) < len(EXPERT_SUFFIXES):
            return False
        stacks = self._stash.pop(prefix)
        self._stash[prefix] = {}
        experts = self.modules_by_prefix[prefix].experts
        on_gpu = self.device.type == "cuda"
        experts.load(**stacks, device=self.device if on_gpu else None)
        del stacks
        if on_gpu:
            # The per-expert transients are all free now; return their segments, so no later
            # persistent tensor is placed inside one and pins it.
            torch.cuda.empty_cache()
        experts.move_to(self.device)           # a no-op for stacks already on the device
        self.loaded.add(prefix)
        return True

    def finalize(self) -> None:
        """Fail on any layer the checkpoint did not complete, naming the keys that never arrived."""
        missing = {}
        for prefix in self.modules_by_prefix:
            if prefix in self.loaded:
                continue
            have = set(self._stash.get(prefix, {}))
            missing[prefix] = sorted(prefix + EXPERT_SUFFIXES[r]
                                     for r in EXPERT_SUFFIXES if r not in have)
        if not missing and self.device.type == "cuda":
            allocated = torch.cuda.memory_allocated(self.device)
            reserved = torch.cuda.memory_reserved(self.device)
            logger.info(  # the 12.29 GiB
                "gpt-oss MXFP4 experts: %d layers resident; allocator holds %.2f GiB allocated, "
                "%.2f GiB reserved (%.2f GiB freed but held; one run held 12.29 GiB "
                "with a whole-stack GPU repack)", len(self.loaded), allocated / 2**30,
                reserved / 2**30, (reserved - allocated) / 2**30)
        if missing:
            lines = "\n".join(f"  {p}: {len(k)} missing, first {k[0]}" for p, k in missing.items())
            raise RuntimeError(
                f"{len(missing)} of {len(self.modules_by_prefix)} gpt-oss MoE layers never got their "
                f"expert tensors:\n{lines}\n"
                f"  A partly-loaded expert stack would compute with uninitialised weights, so this "
                f"fails rather than serving it.")


# ------------------------------------------------------------------------------------- the model

def window_left_of(config, layer_idx: int) -> int:
    """FlashInfer's `window_left` for one layer: `sliding_window - 1` on a window layer (HF's
    window of 128 keeps the query and the 127 keys before it), -1 on a full layer. The layer kind
    comes from `config.layer_types`; a config without it gets gpt-oss's own default, window on the
    even layers."""
    types = getattr(config, "layer_types", None)
    kind = types[layer_idx] if types else (
        "sliding_attention" if layer_idx % 2 == 0 else "full_attention")
    if kind == "sliding_attention":
        return int(config.sliding_window) - 1
    if kind == "full_attention":
        return -1
    raise ValueError(f"layer {layer_idx}: unknown gpt-oss layer type {kind!r}")


def _validate_spec_verify_ring(
    kv_cache,
    query_start_loc: torch.Tensor,
    spec_verify_mask: torch.Tensor | None,
    num_verify: int,
    num_decodes: int,
    num_prefills: int,
    *,
    host_rows=None,
    host_verify_mask=None,
) -> None:
    """Validate a speculative-verify step for gpt-oss.

    Without a window ring, every layer writes to the full block pool and attends
    the full causal prefix + sliding window directly. With a window ring, writing
    a verify row of ``1 + k`` tokens advances the ring by up to ``1 + k``
    positions; to guarantee rejected drafts never overwrite live sliding-window
    KV needed on rollback, the ring must be sized with
    ``max_step_tokens >= 1 + K_max`` (``R = ceil((W + S - 2) / B) + 1``).
    """
    if spec_verify_mask is None:
        return
    num_reqs = int(num_decodes) + int(num_prefills)
    if host_verify_mask is not None:
        if len(host_verify_mask) != int(spec_verify_mask.shape[0]):
            raise ValueError(
                f"gpt-oss: host verify mask has {len(host_verify_mask)} rows, "
                f"forward got {int(spec_verify_mask.shape[0])}"
            )
        mask = [bool(v) for v in host_verify_mask]
    else:
        if spec_verify_mask.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "gpt-oss speculative verify cannot run inside CUDA graph capture "
                "without host_verify_mask (refusing spec_verify_mask.tolist() sync)"
            )
        mask = [bool(v) for v in spec_verify_mask.tolist()]
    n_verify_rows = sum(1 for v in mask[:num_reqs] if v)
    eff_verify = int(num_verify) if int(num_verify) > 0 else n_verify_rows
    if int(num_verify) > 0 and n_verify_rows != int(num_verify):
        raise RuntimeError(
            f"gpt-oss speculative verify row mismatch: spec_verify_mask marks "
            f"{n_verify_rows} rows in [0:{num_reqs}] but num_verify={num_verify}"
        )
    if eff_verify == 0:
        return
    if int(num_prefills) <= 0:
        raise RuntimeError(
            "gpt-oss speculative verify requires verify rows in the prefill segment "
            f"(num_verify={eff_verify}, num_prefills={num_prefills})"
        )
    if any(mask[i] for i in range(int(num_decodes))):
        raise RuntimeError(
            "gpt-oss speculative verify cannot place verify rows inside the 1-token "
            "decode segment; move verify rows into the prefill segment"
        )
    ring = getattr(kv_cache, "window_ring", None)
    if ring is None:
        return
    step = getattr(kv_cache, "_gpt_oss_ring_step", None)
    qsl = None
    if step is not None and isinstance(step.host, dict) and step.host.get("qsl") is not None:
        cand = step.host["qsl"]
        if len(cand) == num_reqs + 1:
            qsl = cand
    if qsl is None and host_rows is not None:
        cand = host_rows[0]
        if len(cand) != num_reqs + 1:
            raise ValueError(
                f"gpt-oss: host rows have {len(cand) - 1} rows, forward got {num_reqs}"
            )
        qsl = cand
    if qsl is None:
        if query_start_loc.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "gpt-oss speculative verify cannot run inside CUDA graph capture "
                "without host_rows (refusing query_start_loc.tolist() sync)"
            )
        qsl = query_start_loc.tolist()
    max_verify_tokens = max(
        int(qsl[i + 1]) - int(qsl[i])
        for i in range(int(num_decodes), num_reqs)
        if mask[i]
    )
    step_tokens = int(ring.layout.step_tokens)
    required_blocks = (
        -(-(int(ring.layout.window) + max_verify_tokens - 2) // int(ring.block_size)) + 1
    )
    if step_tokens < max_verify_tokens or int(ring.ring_blocks) < required_blocks:
        raise RuntimeError(
            f"gpt-oss speculative verify requires window ring "
            f"max_step_tokens >= {max_verify_tokens} (1 + K_max) and "
            f"ring_blocks >= {required_blocks}, got step_tokens={step_tokens}, "
            f"ring_blocks={ring.ring_blocks} (W={ring.layout.window}, B={ring.block_size}). "
            f"Call configure_spec_window_ring(K_max) before building WindowRingKV."
        )


class GptOssAttention(LlamaAttention):
    """Llama's q/k/v projection and RoPE, then sink + window attention over the paged cache.

    Differences from `LlamaAttention`: `o_proj` has a bias, `sinks` is one learned logit per head
    (`self_attn.sinks` in the checkpoint), and `window_left` is fixed per layer. Every row of the
    step, decode or prefill, is attended by one call, because the sink wrapper is a paged-prefill
    wrapper and a decode row is a one-token query to it.
    """

    def __init__(self, config, layer_idx: int):
        super().__init__(config, layer_idx)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=True)
        self.sinks = nn.Parameter(torch.zeros(self.num_heads))
        self.window_left = window_left_of(config, layer_idx)
        self.scaling = self.head_dim ** -0.5
        # The layer's index inside its class's cache when the KV cache has a window
        # ring (`WindowRingLayout.kv_index`); `TndGptOssForCausalLM.__init__` sets it.
        self.kv_index = layer_idx

    def forward(self, hidden_states, positions, kv_cache, slot_mapping, block_table, seq_lens,
                query_start_loc, num_decodes, num_prefills, rotary, max_seq_len=0,
                spec_verify_mask=None, num_verify=0, verify_split_plan=None):
        if spec_verify_mask is not None and not getattr(kv_cache, "_gpt_oss_verify_checked", False):
            _validate_spec_verify_ring(
                kv_cache, query_start_loc, spec_verify_mask, num_verify,
                num_decodes, num_prefills,
            )
        num_tokens = hidden_states.shape[0]
        q, k, v = self._project_qkv(hidden_states, positions, rotary)
        ring = getattr(kv_cache, "window_ring", None)
        if ring is not None:
            out = self._ring_attention(q, k, v, kv_cache, ring, slot_mapping, block_table,
                                       seq_lens, query_start_loc)
            return self.o_proj(out.reshape(num_tokens, -1))
        write_kv_cache(self.layer_idx, kv_cache, k, v, slot_mapping)
        runners = getattr(kv_cache, "_gpt_oss_sink_runners", None)
        if runners is not None:
            out = runners[self.window_left].run_only(
                q.contiguous(), kv_cache, self.layer_idx, sink=self.sinks.float())
        elif q.is_cuda:
            raise RuntimeError(
                "gpt-oss attention on CUDA needs the FlashInfer sink runners that "
                "TndGptOssForCausalLM.prepare_step plans; none is attached to this kv_cache")
        else:
            out = paged_sink_attention_reference(
                q, kv_cache, self.layer_idx, block_table, seq_lens, query_start_loc,
                self.sinks, self.window_left, self.scaling)
        return self.o_proj(out.reshape(num_tokens, -1))

    def _ring_attention(self, q, k, v, kv_cache, ring, slot_mapping, block_table, seq_lens,
                        query_start_loc):
        """Attention when the KV cache has a window ring (`tnd.kv_cache.WindowRingKV`).

        A full layer writes and reads the block pool, which holds the full layers only, at
        its `kv_index`. A window layer keeps its KV in its request's ring:

        - Decode rows (the first ``decode_tokens`` tokens, one per row) write their token
          into the ring with ``window_slot_mapping`` and read the ring through
          ``window_block_table`` / ``window_seq_lens``.
        - Prefill rows cannot read their own window from the ring: a chunk longer than the
          ring overwrites its own early tokens. Each one reads a step-local copy instead:
          the ring's tokens from the start of the block holding ``c - W + 1`` up to ``c``
          (``c`` = tokens before the chunk), then the chunk's own K and V. After the
          attention the chunk is written into the ring (slot -1 for a token the ring no
          longer holds), so the ring is exact for the next step.

        After a prefix hit the request starts ``refill_blocks`` before the hit end with an
        empty ring: the "ring's tokens before the chunk" are an earlier owner's values. Only
        queries in the refill span's first windows read them, and the engine backs off far
        enough that no kept output depends on them (`BlockManager::enable_window_ring`,
        "How far back"). A full layer writes nothing in the refill span (slot -1).
        """
        step = getattr(kv_cache, "_gpt_oss_ring_step", None)
        if step is None:
            raise RuntimeError(
                "gpt-oss: the KV cache has a window ring but no step was bound "
                "(TndGptOssForCausalLM.bind_window_ring runs before every forward)")
        runners = getattr(kv_cache, "_gpt_oss_sink_runners", None)
        sink = self.sinks.float()
        idx = self.kv_index
        if self.window_left < 0:
            # After a prefix hit the engine re-runs the hit's last blocks to refill the
            # ring; their slots are -1 here, so the full layer reads the cached KV of
            # those positions and never rewrites a shared block.
            _write_set_slots(idx, kv_cache, k, v, slot_mapping)
            if runners is not None:
                return runners[self.window_left].run_only(q.contiguous(), kv_cache, idx,
                                                          sink=sink)
            if q.is_cuda:
                raise RuntimeError("gpt-oss attention on CUDA needs the FlashInfer sink runners")
            return paged_sink_attention_reference(
                q, kv_cache, idx, block_table, seq_lens, query_start_loc, self.sinks,
                self.window_left, self.scaling)
        wc = ring.cache
        nd = step.decode_tokens
        out = torch.empty_like(q)
        if nd:
            _write_set_slots(idx, wc, k[:nd], v[:nd], step.window_slots[:nd])
            if runners is not None:
                out[:nd] = runners[self.window_left].run_only(q[:nd].contiguous(), wc, idx,
                                                              sink=sink)
            elif q.is_cuda:
                raise RuntimeError("gpt-oss attention on CUDA needs the FlashInfer sink runners")
            else:
                out[:nd] = paged_sink_attention_reference(
                    q[:nd], wc, idx, step.decode_table, step.decode_seq_lens,
                    step.decode_qsl, self.sinks, self.window_left, self.scaling)
        if step.prefill_tokens:
            t = step.transient
            prior_k = wc.cache[idx, 0][step.src_block, :, step.src_offset, :]
            prior_v = wc.cache[idx, 1][step.src_block, :, step.src_offset, :]
            write_kv_cache(0, t, torch.cat([prior_k, k[nd:]]), torch.cat([prior_v, v[nd:]]),
                           step.dst_slots)
            if runners is not None:
                out[nd:] = kv_cache._gpt_oss_window_prefill_runner.run_only(
                    q[nd:].contiguous(), t, 0, sink=sink)
            elif q.is_cuda:
                raise RuntimeError("gpt-oss attention on CUDA needs the FlashInfer sink runners")
            else:
                out[nd:] = paged_sink_attention_reference(
                    q[nd:], t, 0, step.prefill_table, step.prefill_seq_lens,
                    step.prefill_qsl, self.sinks, self.window_left, self.scaling)
            _write_set_slots(idx, wc, k[nd:], v[nd:], step.window_slots[nd:])
        return out


def _write_set_slots(layer_idx: int, cache, k, v, slots) -> None:
    """`write_kv_cache`, skipping slot -1: in the ring pool, a chunk token the ring no
    longer holds; in the block pool, a token of a prefix hit's refill span, whose
    full-layer KV is already in a cached block (`BlockManager::window_ring_refill_end`).
    The CUDA op skips a negative slot itself; the CPU fallback (`PagedKVCache.write`)
    would write it into the last block, so it is masked here."""
    if k.is_cuda:
        write_kv_cache(layer_idx, cache, k, v, slots)
        return
    keep = slots >= 0
    if bool(keep.any()):
        write_kv_cache(layer_idx, cache, k[keep], v[keep], slots[keep])


def window_ring_rows(rings, ring_blocks: int, block_size: int, window: int,
                     num_computed, num_new):
    """``(window_block_table [n, R], window_seq_lens [n], window_slot_mapping [T])`` int32
    for rows whose requests hold rings ``rings``: the arrays `BatchAssembler::assemble`
    builds with `BlockManager::write_window_ring_row`, in numpy, for a batch the engine
    did not assemble (the startup memory probe, CPU tests). Same rule, line by line:

    - the step holds positions ``[c, L)``, ``L = c + n``; the ring keeps logical blocks
      ``hold_first .. last`` after it, ``last = (L - 1) // B``,
      ``hold_first = max(0, last - R + 1)``;
    - the row sees blocks from ``vis_first = max((max(0, c - W + 1)) // B, hold_first)``;
    - a token in block ``k < hold_first`` gets slot -1, else
      ``(r * R + k % R) * B + p % B``.
    """
    rings = np.asarray(rings, dtype=np.int64)
    c_all = np.asarray(num_computed, dtype=np.int64)
    n_all = np.asarray(num_new, dtype=np.int64)
    R, B, W = int(ring_blocks), int(block_size), int(window)
    rows = len(rings)
    table = np.zeros((rows, R), dtype=np.int32)
    lens = np.zeros(rows, dtype=np.int32)
    slots = []
    for i in range(rows):
        r, c, n = int(rings[i]), int(c_all[i]), int(n_all[i])
        L = c + n
        if L <= 0:
            slots.append(np.full(max(0, n), -1, dtype=np.int64))
            continue
        last = (L - 1) // B
        hold_first = max(0, last - R + 1)
        vis_first = max(max(0, c - W + 1) // B, hold_first)
        ks = np.arange(vis_first, last + 1)
        table[i, :len(ks)] = r * R + ks % R
        p = np.arange(c, L)
        kb = p // B
        slots.append(np.where(kb < hold_first, -1, (r * R + kb % R) * B + p % B))
        lens[i] = L - vis_first * B
    flat = np.concatenate(slots) if slots else np.zeros(0, dtype=np.int64)
    return table, lens, flat.astype(np.int32)


@dataclass
class WindowRingStep:
    """One step's window-ring inputs on the device (`TndGptOssForCausalLM.bind_window_ring`).

    Decode rows: ``decode_table`` / ``decode_seq_lens`` / ``decode_qsl`` read the ring.
    Prefill rows: ``transient`` is a one-layer paged cache of ``prefill_table`` blocks that
    holds, per row, the ring's tokens before the chunk (gathered from ``src_block`` /
    ``src_offset``) and then the chunk; ``dst_slots`` lists where both land.
    ``window_slots``: each token's ring slot (`window_slot_mapping`)."""
    num_reqs: int
    num_tokens: int
    decode_tokens: int
    prefill_tokens: int
    window_slots: torch.Tensor
    decode_table: torch.Tensor | None = None
    decode_seq_lens: torch.Tensor | None = None
    decode_qsl: torch.Tensor | None = None
    prefill_table: torch.Tensor | None = None
    prefill_seq_lens: torch.Tensor | None = None
    prefill_qsl: torch.Tensor | None = None
    src_block: torch.Tensor | None = None
    src_offset: torch.Tensor | None = None
    dst_slots: torch.Tensor | None = None
    transient: PagedKVCache | None = None
    # The step's lengths on the host, for the sink runners' host plan (`prepare_step`):
    # ``seq_lens`` / ``qsl`` (every row, the block pool), ``decode_seq_lens`` (the ring),
    # ``prefill_seq_lens`` / ``prefill_qsl`` (the step-local copy). None on a graph step.
    host: dict | None = None


@dataclass
class GraphRingBuffers:
    """The window ring's decode inputs at fixed device addresses, for a captured decode graph.

    An eager step's :class:`WindowRingStep` holds fresh tensors every step, so a graph that
    captured them would read last step's freed memory on replay. These four buffers are
    allocated once per KV cache (`TndGptOssForCausalLM.graph_ring_step`), sized for the graph
    runner's largest bucket, and rewritten before each capture and replay:

    - ``slots [max_rows]``: each row's ring slot for its new token (-1 = write nothing);
    - ``table [max_rows, R]``: each row's ring blocks;
    - ``lens [max_rows]``: tokens each row reads from its ring;
    - ``qsl [max_rows + 1]``: 0, 1, 2, ...: one query token per decode row, never rewritten.

    A row past the live rows (bucket padding) is the capture's seed row: slot -1, ring block
    0, length 1. It writes nothing and its output is never read."""
    slots: torch.Tensor
    table: torch.Tensor
    lens: torch.Tensor
    qsl: torch.Tensor

    @classmethod
    def allocate(cls, max_rows: int, ring_blocks: int, device) -> "GraphRingBuffers":
        i32 = dict(dtype=torch.int32, device=device)
        return cls(slots=torch.full((max_rows,), -1, **i32),
                   table=torch.zeros((max_rows, ring_blocks), **i32),
                   lens=torch.ones(max_rows, **i32),
                   qsl=torch.arange(max_rows + 1, **i32))

    @property
    def max_rows(self) -> int:
        return int(self.slots.shape[0])

    def fill(self, rows: int, step: WindowRingStep | None = None,
             first: int = 0, live: int = 0) -> WindowRingStep:
        """Write one graph step's ring rows and return the step that reads them.

        ``step`` is the step `bind_window_ring` bound for the whole batch; rows ``[first,
        first + live)`` of it fill buffer rows ``[0, live)`` (a split replay runs a slice of
        the batch per bucket). Rows ``[live, rows)`` get the seed values. ``step=None`` seeds
        all ``rows``: a capture, or a replay of dummy rows, writes no ring slot. Device copies
        on the current stream only: no host sync, so it runs right before a replay."""
        if rows > self.max_rows:
            raise ValueError(f"graph ring buffers hold {self.max_rows} rows; asked for {rows}")
        if step is None:
            live = 0
        else:
            if step.prefill_tokens or step.decode_tokens != step.num_reqs:
                raise RuntimeError(
                    f"a decode graph replays decode rows only; the bound ring step has "
                    f"{step.num_reqs} rows, {step.decode_tokens} of them decode")
            if live <= 0 or live > rows or first < 0 or first + live > step.num_reqs:
                raise ValueError(f"graph ring rows [{first}, {first + live}) do not fit the "
                                 f"bound step of {step.num_reqs} rows in a bucket of {rows}")
            if step.decode_table.shape[1] != self.table.shape[1]:
                raise RuntimeError(f"window ring: the step's ring is {step.decode_table.shape[1]} "
                                   f"blocks, the graph buffers' is {self.table.shape[1]}")
            hi = first + live
            self.slots[:live].copy_(step.window_slots[first:hi])
            self.table[:live].copy_(step.decode_table[first:hi])
            self.lens[:live].copy_(step.decode_seq_lens[first:hi])
        if live < rows:
            self.slots[live:rows].fill_(-1)
            self.table[live:rows].zero_()
            self.lens[live:rows].fill_(1)
        return WindowRingStep(
            num_reqs=rows, num_tokens=rows, decode_tokens=rows, prefill_tokens=0,
            window_slots=self.slots[:rows], decode_table=self.table[:rows],
            decode_seq_lens=self.lens[:rows], decode_qsl=self.qsl[:rows + 1])


def _prefill_transient_layout(rings, num_computed, num_new, ring_blocks: int, block_size: int,
                              window: int):
    """Host arrays of the prefill rows' step-local copy (`WindowRingStep.transient`).

    Row ``i`` reads positions ``[s_i, L_i)``, ``s_i`` = the start of the block holding
    ``max(0, c_i - W + 1)``. It owns ``ceil((L_i - s_i) / B)`` blocks of the copy, from
    ``base_i``, filled in position order: first the ``m_i = c_i - s_i`` tokens the ring
    holds (``src`` slots), then the chunk's ``n_i`` tokens. Returns ``(table [P, max
    blocks], seq_lens [P], qsl [P + 1], src [M], dst [M + N], blocks)``, int64.

    Raises when the ring no longer holds ``[s_i, c_i)``. The ring bound
    (`BlockManager::enable_window_ring`, R = ceil((W + S - 2) / B) + 1) keeps it, so this
    is a check that the engine and this pool agree on R, W and B."""
    R, B, W = int(ring_blocks), int(block_size), int(window)
    c = np.asarray(num_computed, dtype=np.int64)
    n = np.asarray(num_new, dtype=np.int64)
    r = np.asarray(rings, dtype=np.int64)
    start = (np.maximum(0, c - W + 1) // B) * B
    held_from = np.where(c > 0, np.maximum(0, (c - 1) // B - R + 1) * B, 0)
    if (start < held_from).any():
        bad = int(np.argmax(start < held_from))
        raise RuntimeError(
            f"window ring: a prefill row needs its window from position {int(start[bad])}, "
            f"but its ring holds positions from {int(held_from[bad])} (R={R}, W={W}, B={B})")
    m = c - start
    span = m + n
    nb = -(-span // B)
    base = np.cumsum(nb) - nb
    P = len(c)
    width = int(nb.max()) if P else 0
    cols = np.arange(max(1, width), dtype=np.int64)
    table = np.where(cols[None, :] < nb[:, None], base[:, None] + cols[None, :], 0)
    qsl = np.zeros(P + 1, dtype=np.int64)
    qsl[1:] = np.cumsum(n)
    M = int(m.sum())
    off = np.arange(M) - np.repeat(np.cumsum(m) - m, m)
    p = np.repeat(start, m) + off
    src = (np.repeat(r * R, m) + (p // B) % R) * B + p % B
    dst_prior = np.repeat(base * B, m) + off
    N = int(n.sum())
    off_c = np.arange(N) - np.repeat(np.cumsum(n) - n, n)
    dst_chunk = np.repeat(base * B + m, n) + off_c
    return table, span, qsl, src, np.concatenate([dst_prior, dst_chunk]), int(nb.sum())


class GptOssDecoderLayer(LlamaDecoderLayer):
    """`LlamaDecoderLayer`'s residual threading around :class:`GptOssAttention` and :class:`GptOssMoE`."""

    def __init__(self, config, layer_idx: int):
        nn.Module.__init__(self)
        self.self_attn = GptOssAttention(config, layer_idx)
        self.mlp = GptOssMoE(config, cpu_oracle=True)
        eps = getattr(config, "rms_norm_eps", 1e-5)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=eps)


class TndGptOssForCausalLM(TndLlamaForCausalLM):
    """gpt-oss-20b / gpt-oss-120b on one GPU.

    NOT built yet, and refused rather than run wrong: tensor parallelism (the sinks and the expert
    stacks are not sharded). Speculative-decoding verify rows run in the prefill segment through
    the sink paged-prefill / window-ring attention; with a window ring active, the ring must be
    sized with ``max_step_tokens >= 1 + K_max`` (`configure_spec_window_ring`) so
    rejected drafts never overwrite live sliding-window KV.

    Attention planning. The sink runners are planned once per step, before the first layer, by
    :meth:`prepare_step`. An eager step's `forward` calls it. A decode graph's runner
    (`CUDAGraphRunner`) calls it before each capture and replay, inside :meth:`graph_attention`,
    and `forward` then skips its own plan, because a plan is host work a graph cannot hold.

    Decode CUDA graphs are on unless `TND_GPT_OSS_DECODE_GRAPH=0` (:func:`decode_graph_enabled`):
    `supports_cuda_graph` is set from it in `__init__`. With the window ring, a captured decode
    step reads its ring rows from :class:`GraphRingBuffers`, which :meth:`graph_ring_step` fills
    before each capture and replay; only pure decode steps replay, every step with a prompt row
    runs eager. Replay equal to eager is shown on a CPU (`tests/test_gpt_oss_model.py`); on a GPU
    it is UNMEASURED.

    Window KV ring (see the block manager's window ring). A config with
    window and full layers (`tnd.kv_spec.window_ring_layout`) sets ``window_ring``. The runner
    then builds the block pool for the full layers only and a `tnd.kv_cache.WindowRingKV` pool
    of ``max_num_seqs x R`` blocks for the window layers, and the engine hands each request a
    ring (`GenerationModelRunner.enable_window_ring`). Every step binds the ring's arrays
    first (:meth:`bind_window_ring`); `GptOssAttention._ring_attention` says how each row
    reads and writes. Prefix caching stays on: a hit starts with an empty ring, so the engine starts the request
    `WindowRingLayout.refill_blocks` blocks before the hit end and re-runs them; the window
    layers write the ring, the full layers read the cached blocks and write nothing there
    (slot -1, `BlockManager::window_ring_refill_end`).
    A cache without ``window_ring`` (the CPU tests' plain cache) runs the path before it.
    """

    _decoder_layer_cls = GptOssDecoderLayer
    # The class default; `__init__` sets the instance's value from `decode_graph_enabled()`.
    supports_cuda_graph = False
    # gpt-oss's layers run only the sink runners `prepare_step` plans, never the engine's standard
    # FlashInfer decode runner. `GenerationModelRunner` reads this and skips planning that runner
    # (`model_runner.standard_flashinfer_active`): a plan builds a CSR over every page of every
    # decode row (2,375 pages for a 38,000-token row) and calls FlashInfer's plan(), for a runner
    # no layer reads. The runner object stays on kv_cache: the sink runners share its workspace.
    plans_own_attention = True

    def __init__(self, config):
        if _tp_geometry(config) is not None:
            raise RuntimeError("gpt-oss under tensor parallelism is not built: its sinks and expert "
                               "stacks are not sharded. Serve it on one GPU (TND_TP_WORLD_SIZE unset).")
        super().__init__(config)
        # The window ring: decided from
        # config.json alone, so the runner's cache, the engine and every pool sizer agree.
        # The runner builds `tnd.kv_cache.WindowRingKV` beside the block pool when it is set.
        self.window_ring = window_ring_layout(config)
        spec_k_cfg = int(getattr(config, "num_spec_tokens", 0) or 0)
        if spec_k_cfg > 0:
            self.configure_spec_window_ring(spec_k_cfg)
        by_config = window_ring_layout(config, switch=False)
        if by_config is not None:
            # One line at start that names the window layers' KV path (the A/B reads it).
            if self.window_ring is not None:
                logger.info("gpt-oss window KV path: ring -- %d window layers keep their last "
                            "%d tokens per request, the block pool holds the %d full layers "
                            "(the default; %s=0 runs the full-KV path for an A/B)",
                            len(by_config.window_layers), by_config.window,
                            len(by_config.full_layers), WINDOW_RING_SWITCH)
            else:
                logger.info("gpt-oss window KV path: full KV, ring OFF -- %s=0 (an A/B override, "
                            "not an auto-config choice): all %d layers keep every token in the "
                            "block pool, so a token costs %d layers of KV, not %d",
                            WINDOW_RING_SWITCH, by_config.num_layers, by_config.num_layers,
                            len(by_config.full_layers))
        for i, layer in enumerate(self.layers):
            layer.self_attn.kv_index = (self.window_ring.kv_index(i)
                                        if self.window_ring is not None else i)
        graphs = decode_graph_enabled()
        if not graphs:
            logger.info("gpt-oss decode path: EAGER -- %s=0 (an A/B override, not an "
                        "auto-config choice); unset, pure decode steps replay CUDA graphs",
                        DECODE_GRAPH_SWITCH)
        self.supports_cuda_graph = graphs
        self.scaling = self.head_dim ** -0.5
        self.window_lefts = sorted({layer.self_attn.window_left for layer in self.layers})
        moe = self.layers[0].mlp
        n_window = sum(1 for layer in self.layers if layer.self_attn.window_left >= 0)
        _engage_once(
            "gpt_oss model",
            f"INIT: {self.num_layers} layers ({n_window} window "
            f"{max(self.window_lefts) + 1 if n_window else 0}, {self.num_layers - n_window} full), "
            f"{moe.num_experts} experts top-{moe.top_k}, heads {self.num_heads}:{self.num_kv_heads} "
            f"x {self.head_dim}, window KV ring {'on' if self.window_ring else 'off'}")

    def configure_spec_window_ring(self, max_spec_tokens: int):
        """Size the window ring for speculative verify rows of up to ``1 + max_spec_tokens``
        tokens, before ``WindowRingKV`` and the C++ engine ring are allocated.

        Returns the updated ``WindowRingLayout`` (or ``None`` when the ring is off).
        """
        k_max = int(max_spec_tokens)
        if k_max < 0:
            raise ValueError(f"max_spec_tokens must be >= 0, got {max_spec_tokens!r}")
        if self.window_ring is not None and k_max > 0:
            step_tokens = max(int(self.window_ring.step_tokens), 1 + k_max)
            self.window_ring = replace(self.window_ring, step_tokens=step_tokens)
        return self.window_ring

    def _resolve_verify_split_plan(self, *args, **kwargs):
        """gpt-oss attends every row through its own sink runners or window ring."""
        return None

    def kv_cache_spec(self, block_size: int, *, dtype, kv_dtype=None, num_kv_heads=None,
                      head_dim=None, num_layers=None, **_unused):
        """With the window ring: keys and values of the full layers in the block pool, the
        window layers' in the ring pool (`tnd.kv_spec.window_ring_cache_spec`). Without
        it: Llama's dense spec."""
        if self.window_ring is None:
            return super().kv_cache_spec(block_size, dtype=dtype, kv_dtype=kv_dtype,
                                         num_kv_heads=num_kv_heads, head_dim=head_dim,
                                         num_layers=num_layers)
        return window_ring_cache_spec(
            self.window_ring, num_kv_heads=num_kv_heads or self.num_kv_heads,
            head_dim=head_dim or self.head_dim, dtype=dtype, kv_dtype=kv_dtype)

    def bind_window_ring(self, kv_cache, *, query_start_loc, seq_lens, num_decodes: int,
                         window_block_table=None, window_seq_lens=None,
                         window_slot_mapping=None, rings=None) -> None:
        """Turn one step's window-ring arrays into device inputs (`WindowRingStep`), once,
        before the forward, and keep them on ``kv_cache``. A no-op without a ring.

        The arrays are host arrays (numpy): the engine's ``window_block_table``,
        ``window_seq_lens``, ``window_slot_mapping``. Without them ``rings`` names each
        row's ring and `window_ring_rows` builds the same arrays (the startup memory
        probe; CPU tests). Rows ``[0, num_decodes)`` are decode rows of one token each,
        as the batch assembler orders them. One packed host-to-device copy per step, from
        pinned memory on CUDA."""
        ring = getattr(kv_cache, "window_ring", None)
        if ring is None:
            return
        R, B, W = ring.ring_blocks, ring.block_size, ring.layout.window
        qsl = np.asarray(query_start_loc, dtype=np.int64)
        n = len(qsl) - 1
        T = int(qsl[-1])
        nnew = qsl[1:] - qsl[:-1]
        ctx = np.asarray(seq_lens, dtype=np.int64)[:n] - nnew
        if window_block_table is None:
            if rings is None:
                raise ValueError("bind_window_ring: give the engine's window arrays or rings")
            wbt, wsl, wsm = window_ring_rows(rings, R, B, W, ctx, nnew)
        else:
            wbt = np.asarray(window_block_table)[:n]
            wsl = np.asarray(window_seq_lens)[:n]
            wsm = np.asarray(window_slot_mapping)[:T]
            if wbt.shape[1] != R:
                raise RuntimeError(f"window ring: the engine's ring is {wbt.shape[1]} blocks, "
                                   f"the window pool's is {R}")
        if n and int(wbt.max(initial=0)) >= ring.max_seqs * R:
            raise RuntimeError(f"window ring: block {int(wbt.max())} is past the window pool "
                               f"({ring.max_seqs} rings x {R} blocks)")
        nd = int(num_decodes)
        parts = {"window_slots": wsm.reshape(-1)}
        if nd:
            parts["decode_table"] = wbt[:nd]
            parts["decode_seq_lens"] = wsl[:nd]
            parts["decode_qsl"] = np.arange(nd + 1)
        blocks = 0
        if n > nd:
            # a row's ring: every entry of its table row lies in [r * R, r * R + R)
            p_rings = wbt[nd:, 0].astype(np.int64) // R
            table, span, pqsl, src, dst, blocks = _prefill_transient_layout(
                p_rings, ctx[nd:], nnew[nd:], R, B, W)
            parts.update(prefill_table=table, prefill_seq_lens=span, prefill_qsl=pqsl,
                         src_block=src // B, src_offset=src % B, dst_slots=dst)
        flat = np.concatenate([np.asarray(a, dtype=np.int32).reshape(-1)
                               for a in parts.values()])
        dev = ring.cache.cache.device
        host = torch.from_numpy(flat)
        if dev.type == "cuda":
            pinned = torch.empty(host.shape, dtype=torch.int32, pin_memory=True)
            pinned.copy_(host)
            dflat = pinned.to(dev, non_blocking=True)
        else:
            dflat = host
        views, at = {}, 0
        for name, a in parts.items():
            a = np.asarray(a)
            views[name] = dflat[at:at + a.size].view(a.shape)
            at += a.size
        for name in ("src_block", "src_offset"):
            if name in views:
                views[name] = views[name].long()
        # Release the last step's copy first: allocating this one while it is still held would put
        # two copies on the device, and a forward that raised would leave its copy there for the retry.
        kv_cache._gpt_oss_ring_step = None
        transient = None
        if blocks:
            # Reuse the last step's copy when it holds enough blocks and not more than twice what
            # this step needs: the step writes every slot it reads (`dst_slots` covers each row's
            # [s_i, L_i)), so neither a fresh allocation nor its zero fill is needed. Outside that
            # range it is released first, so two copies never sit on the device together.
            prev = getattr(kv_cache, "_gpt_oss_transient", None)
            if prev is not None and blocks <= prev.num_blocks <= 2 * blocks:
                transient = prev
            else:
                kv_cache._gpt_oss_transient = None
                prev = None
                transient = PagedKVCache(
                    num_layers=1, num_kv_heads=ring.cache.num_kv_heads,
                    head_dim=ring.cache.head_dim, num_blocks=blocks, block_size=B,
                    dtype=ring.cache.dtype, device=dev)
                kv_cache._gpt_oss_transient = transient
        host = {"seq_lens": np.asarray(seq_lens, dtype=np.int32)[:n], "qsl": qsl.astype(np.int32)}
        for name in ("decode_seq_lens", "prefill_seq_lens", "prefill_qsl"):
            if name in parts:
                host[name] = np.asarray(parts[name], dtype=np.int32)
        kv_cache._gpt_oss_ring_step = WindowRingStep(
            num_reqs=n, num_tokens=T, decode_tokens=nd, prefill_tokens=T - nd,
            transient=transient, host=host, **views)

    def attach_tp_group(self, group) -> None:
        raise RuntimeError("gpt-oss under tensor parallelism is not built (see the class docstring)")

    def _sink_runners(self, kv_cache) -> dict:
        """One FlashInfer sink runner per window class, built on the first CUDA forward and kept on
        `kv_cache`. They share the engine's decode workspace when one is attached (gpt-oss never
        runs that decode runner) and each other's otherwise; the layers run them one at a time."""
        runners = getattr(kv_cache, "_gpt_oss_sink_runners", None)
        if runners is not None:
            return runners
        # Eager mode: the sizes are unused (an eager wrapper takes each step's CSR as it comes).
        runners = self._new_sink_runners(kv_cache, max_num_seqs=1, max_blocks_per_seq=1,
                                         graph=False)
        ring = getattr(kv_cache, "window_ring", None)
        if ring is not None:
            # With the window ring a window layer runs two plans a step: its decode rows
            # on the ring (the window class's runner above) and its prefill rows on the
            # step-local copy (`WindowRingStep.transient`), so it gets a second runner.
            from tnd.flashinfer_attention import FlashInferPrefillRunner
            wl = ring.layout.window - 1
            first = next(iter(runners.values()))
            kv_cache._gpt_oss_window_prefill_runner = FlashInferPrefillRunner(
                max_num_seqs=1, max_blocks_per_seq=1, page_size=int(kv_cache.block_size),
                num_qo_heads=self.num_heads, num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim, dtype=self.embed_tokens.weight.dtype,
                device=str(self.embed_tokens.weight.device), enable_cuda_graph=False,
                shared_workspace=first._workspace, sink_window_left=wl)
        logger.info("gpt-oss sink runners ready: window_left %s, page %d, head_dim %d%s; decode "
                    "rows on %s (%s); mixed steps: %s", list(runners), int(kv_cache.block_size),
                    self.head_dim,
                    ", window ring: window prefill rows on their own runner"
                    if ring is not None else "",
                    "FlashInfer decode + sink correction" if self._decode_kernel_chosen()
                    else "the sink prefill wrapper", self._decode_attn_reason,
                    "decode rows split off the prefill call" if sink_split_enabled()
                    else f"one sink prefill call ({SINK_SPLIT_SWITCH}=0)")
        kv_cache._gpt_oss_sink_runners = runners
        return runners

    def _new_sink_runners(self, kv_cache, *, max_num_seqs: int, max_blocks_per_seq: int,
                          graph: bool) -> dict:
        """One `FlashInferPrefillRunner` per window class, sink variant. They share one float
        workspace: the engine's decode runner's when one is attached, else the eager sink runners',
        else the first runner allocates it. Every runner on it runs on the same stream, one at a
        time (`GenerationModelRunner` turns the dual-stream overlap off for this model)."""
        from tnd.flashinfer_attention import (FLASHINFER_SUPPORTED, FlashInferPrefillRunner,
                                              FlashInferSinkDecodeRunner, flashinfer_available)
        page = int(kv_cache.block_size)
        if not flashinfer_available() or (self.head_dim, page) not in FLASHINFER_SUPPORTED:
            raise RuntimeError(
                f"gpt-oss on CUDA needs FlashInfer's sink wrapper for head_dim {self.head_dim} and "
                f"page size {page} (supported: {sorted(FLASHINFER_SUPPORTED)}); there is no other "
                f"sink attention on CUDA")
        from tnd import flashinfer_toolchain
        flashinfer_toolchain.require_kernels()  # a no-op once the decode attach ran it
        workspace = getattr(getattr(kv_cache, "_flashinfer_runner", None), "_workspace", None)
        if workspace is None:
            eager = getattr(kv_cache, "_gpt_oss_sink_runners", None)
            if eager:
                workspace = next(iter(eager.values()))._workspace
        decode_kernel = self._decode_kernel_chosen()
        runners = {}
        for window_left in self.window_lefts:
            shape = dict(
                max_num_seqs=max_num_seqs, max_blocks_per_seq=max_blocks_per_seq, page_size=page,
                num_qo_heads=self.num_heads, num_kv_heads=self.num_kv_heads, head_dim=self.head_dim,
                dtype=self.embed_tokens.weight.dtype, device=str(self.embed_tokens.weight.device),
                enable_cuda_graph=graph, sink_window_left=window_left)
            if graph and decode_kernel:
                # A graph step is decode rows only, so it needs the decode runner alone.
                runner = FlashInferSinkDecodeRunner(shared_workspace=workspace, **shape)
            else:
                runner = FlashInferPrefillRunner(shared_workspace=workspace, **shape)
                if decode_kernel:
                    runner = _SinkRunnerPair(runner, FlashInferSinkDecodeRunner(
                        shared_workspace=runner._workspace, **shape))
            workspace = runner._workspace
            runners[window_left] = runner
        return runners

    def _graph_sink_runners(self, kv_cache, max_num_seqs: int, max_blocks_per_seq: int) -> dict:
        """The graph-mode sink runners, one per window class, built once and kept on `kv_cache`.

        `max_num_seqs` and `max_blocks_per_seq` are the decode graph runner's own: its largest
        bucket and the engine's block-table width. One pair serves every bucket. In FlashInfer's
        graph mode (v0.6.13 `BatchPrefillWithPagedKVCacheWrapper.plan`) the batch size is fixed by
        the buffers (`max_num_seqs` rows; the runner pads unused rows with zero query tokens), and
        the first plan latches the total query tokens every later plan must not exceed. The plan
        info a captured run() bakes in depends on those two numbers only: work-list offsets in
        the int workspace and, on sm_90 (FA3), `same_schedule_for_all_heads`
        (`PrefillSM90Plan`, include/flashinfer/attention/scheduler.cuh). So each bucket's graph
        replays against the latest plan of the same wrapper.

        The sizing plan below is that first plan: `max_num_seqs` rows of one query token over one
        page, the largest decode step any bucket replays. Built only when the switch is on
        (`decode_graph_enabled`); the decode graph runner exists only then.
        """
        runners = getattr(kv_cache, "_gpt_oss_graph_sink_runners", None)
        if runners is not None:
            first = next(iter(runners.values()))
            if (first.max_num_seqs, first.max_blocks_per_seq) != (max_num_seqs, max_blocks_per_seq):
                # Graphs already captured hold these runners' buffer addresses; a rebuild would
                # leave them reading freed memory, so a size change is refused, not followed.
                raise ValueError(
                    f"gpt-oss graph sink runners were built for {first.max_num_seqs} rows x "
                    f"{first.max_blocks_per_seq} blocks; asked for {max_num_seqs} x "
                    f"{max_blocks_per_seq} on the same kv_cache")
            return runners
        if not decode_graph_enabled():
            raise RuntimeError(f"gpt-oss graph sink runners are not built with "
                               f"{DECODE_GRAPH_SWITCH}=0 (decode graphs switched off)")
        runners = self._new_sink_runners(kv_cache, max_num_seqs=max_num_seqs,
                                         max_blocks_per_seq=max_blocks_per_seq, graph=True)
        dev = self.embed_tokens.weight.device
        bt = torch.zeros((max_num_seqs, 1), dtype=torch.int32, device=dev)
        sl = torch.ones(max_num_seqs, dtype=torch.int32, device=dev)
        qo = torch.arange(max_num_seqs + 1, dtype=torch.int32, device=dev)
        for runner in runners.values():
            runner.prepare(bt, sl, qo, scale=self.scaling)
        logger.info("gpt-oss graph sink runners ready: window_left %s, %d rows x %d blocks",
                    list(runners), max_num_seqs, max_blocks_per_seq)
        kv_cache._gpt_oss_graph_sink_runners = runners
        return runners

    @contextlib.contextmanager
    def graph_attention(self, kv_cache, max_num_seqs: int, max_blocks_per_seq: int, *,
                        rows: int | None = None, live: tuple[int, int] | None = None):
        """Mount the graph-mode sink runners on `kv_cache` for one captured or replayed decode step.

        Inside the block `kv_cache._gpt_oss_sink_runners` is the graph-mode pair, so
        :meth:`prepare_step` plans them and the layers run them, and the step is marked planned,
        so :meth:`forward` does not plan inside a graph. On exit the eager pair and the unplanned
        mark come back, also on an exception: an eager retry of a failed replay plans its own step.

        With the window ring, ``rows`` (the bucket) and ``live`` go to :meth:`graph_ring_step`,
        which mounts the ring rows from the persistent buffers for the same block.
        """
        ring = getattr(kv_cache, "window_ring", None)
        if ring is not None and ring.ring_blocks > max_blocks_per_seq:
            # The graph runners' index buffers hold max_num_seqs x max_blocks_per_seq pages.
            raise ValueError(f"window ring of {ring.ring_blocks} blocks is wider than the graph "
                             f"sink runners' {max_blocks_per_seq} blocks per row")
        graph = self._graph_sink_runners(kv_cache, max_num_seqs, max_blocks_per_seq)
        ring_ctx = (self.graph_ring_step(kv_cache, max_num_seqs, rows=rows, live=live)
                    if ring is not None else contextlib.nullcontext())
        with ring_ctx:
            eager = getattr(kv_cache, "_gpt_oss_sink_runners", None)
            kv_cache._gpt_oss_sink_runners = graph
            kv_cache._gpt_oss_step_planned = True
            try:
                yield graph
            finally:
                kv_cache._gpt_oss_sink_runners = eager
                kv_cache._gpt_oss_step_planned = False

    @contextlib.contextmanager
    def graph_ring_step(self, kv_cache, max_rows: int, *, rows: int | None,
                        live: tuple[int, int] | None = None):
        """Mount one decode graph step's window-ring rows on `kv_cache`, read from the
        persistent :class:`GraphRingBuffers`, for the capture or replay inside the block.

        ``rows``: the bucket the graph runs. ``live = (first, n)``: rows ``[first, first + n)``
        of the step :meth:`bind_window_ring` bound are this replay's real rows; ``None`` seeds
        every row (a capture, or a replay of dummy rows). The buffers are built once per KV
        cache, for ``max_rows`` rows (the graph runner's largest bucket); a different size is
        refused, because captured graphs hold their addresses.

        Inside the block `kv_cache._gpt_oss_ring_step` is the graph step, so the layers write and
        read the ring through the buffers. On exit the bound eager step comes back, also on an
        exception: an eager retry of a failed replay reads the step the runner bound.

        Works on a CPU too: a decode forward inside the block is the graph's computation,
        from the same buffers (`tests/test_gpt_oss_model.py`)."""
        ring = kv_cache.window_ring
        if rows is None:
            raise ValueError("graph_ring_step needs the bucket (rows) the graph runs")
        bufs = getattr(kv_cache, "_gpt_oss_graph_ring", None)
        if bufs is None:
            bufs = GraphRingBuffers.allocate(int(max_rows), ring.ring_blocks,
                                             ring.cache.cache.device)
            kv_cache._gpt_oss_graph_ring = bufs
        elif bufs.max_rows != int(max_rows):
            raise ValueError(f"gpt-oss graph ring buffers were built for {bufs.max_rows} rows; "
                             f"asked for {max_rows} on the same kv_cache")
        eager = getattr(kv_cache, "_gpt_oss_ring_step", None)
        if live is None:
            step = bufs.fill(int(rows))
        else:
            step = bufs.fill(int(rows), eager, first=int(live[0]), live=int(live[1]))
        kv_cache._gpt_oss_ring_step = step
        try:
            yield step
        finally:
            kv_cache._gpt_oss_ring_step = eager

    def report_decode_graphs(self, requested, captured, reason: str | None = None) -> None:
        """One start line naming gpt-oss's decode path, after the runner's graph warmup (or
        when the runner made no graph runner, with ``reason``)."""
        ring = "on" if self.window_ring is not None else "off"
        if captured:
            missing = [b for b in requested if b not in captured]
            logger.info("gpt-oss decode path: CUDA graphs -- buckets %s captured%s, window ring "
                        "%s (ring rows in persistent buffers, written before each replay); "
                        "steps with a prompt row run eager; %s=0 runs every step eager for an A/B",
                        list(captured),
                        (f", not recorded {reason}" if reason else f", {missing} not recorded")
                        if missing else "",
                        ring, DECODE_GRAPH_SWITCH)
        else:
            logger.warning("gpt-oss decode path: EAGER although decode graphs are on -- %s; "
                           "window ring %s", reason or "no bucket captured", ring)

    def prepare_step(self, kv_cache, block_table, seq_lens, query_start_loc,
                     decode_only: bool = False, num_decodes: int = 0) -> None:
        """Plan every sink runner mounted on `kv_cache` for this step's rows. Host work (CSR build
        and FlashInfer's plan()), so it runs outside any captured graph: `forward` calls it on an
        eager step, `CUDAGraphRunner` before each capture and replay.

        ``decode_only``: the step has no prompt row. An eager runner pair (`_SinkRunnerPair`, built
        when the decode path is chosen, `choose_decode_attention`) then plans its decode runner; otherwise its
        prefill runner. The window ring's decode rows are decode rows on any step.

        ``num_decodes``: decode rows at the front of a mixed step. A pair then plans those rows on
        its decode runner and the prompt rows on its prefill runner (`_SinkRunnerPair.prepare`):
        every class without the ring, the full class with it."""
        from tnd.flashinfer_attention import FlashInferSinkDecodeRunner
        bt = block_table.to(torch.int32)
        sl = seq_lens.to(torch.int32)
        qo = query_start_loc.to(torch.int32)
        runners = self._sink_runners(kv_cache)

        def plan(runner, table, lens, qsl, decode, nd=0, lens_cpu=None, qsl_cpu=None):
            host = lens_cpu is not None and qsl_cpu is not None
            if isinstance(runner, _SinkRunnerPair):
                runner.prepare(table, lens, qsl, scale=self.scaling, decode_only=decode,
                               num_decodes=nd, seq_lens_cpu=lens_cpu, qo_indptr_cpu=qsl_cpu)
            elif isinstance(runner, FlashInferSinkDecodeRunner):
                # a graph-mode decode runner alone (`_new_sink_runners`): it takes no qo lengths
                runner.prepare(table, lens, qsl, scale=self.scaling,
                               **_host_plan(lens_cpu, None, host))
            else:
                runner.prepare(table, lens, qsl, scale=self.scaling,
                               **_host_plan(lens_cpu, qsl_cpu, host))

        if getattr(kv_cache, "window_ring", None) is None:
            for runner in runners.values():
                plan(runner, bt, sl, qo, decode_only, num_decodes)
            return
        # Window ring: the full class plans every row on the block pool (decode rows split off in
        # a mixed step); the window class plans its decode rows on the ring and its prefill rows
        # on the step's copy.
        # An eager step's host lengths (`bind_window_ring`) plan every runner without a device
        # read; a graph step (`GraphRingBuffers.fill`) has none and plans as before.
        step = kv_cache._gpt_oss_ring_step
        h = step.host or {}
        for window_left, runner in runners.items():
            if window_left < 0:
                plan(runner, bt, sl, qo, decode_only, step.decode_tokens,
                     h.get("seq_lens"), h.get("qsl"))
            elif step.decode_tokens:
                dl = h.get("decode_seq_lens")
                plan(runner, step.decode_table, step.decode_seq_lens, step.decode_qsl, True,
                     lens_cpu=dl, qsl_cpu=None if dl is None else np.arange(len(dl) + 1))
        if step.prefill_tokens:
            pl, pq = h.get("prefill_seq_lens"), h.get("prefill_qsl")
            kv_cache._gpt_oss_window_prefill_runner.prepare(
                step.prefill_table, step.prefill_seq_lens, step.prefill_qsl, scale=self.scaling,
                **_host_plan(pl, pq, pl is not None and pq is not None))

    def _decode_kernel_chosen(self) -> bool:
        """Whether decode rows run the sink decode runner: the override when one is set, else the
        start-up probe's choice; the sink prefill wrapper until the probe ran."""
        forced = decode_attn_override()
        if forced is not None:
            return forced == "decode"
        return getattr(self, "_decode_attn", None) == "decode"

    @property
    def _decode_attn_reason(self) -> str:
        if decode_attn_override() is not None:
            return f"{DECODE_ATTN_SWITCH}={decode_attn_override()} (an override)"
        return getattr(self, "_decode_attn_why", "not probed yet")

    def choose_decode_attention(self, device, page: int) -> str:
        """Auto-config: time both decode-attention paths on this GPU and keep the faster one whose
        output agrees (`pick_decode_attention`). Synthetic pages, never the serving pool; kept in
        the start-up cache (`tnd.startup_cache`), keyed on the GPU, the software and this code.
        Logs one ``auto-config: gpt-oss decode attention = ...`` line."""
        forced = decode_attn_override()
        if forced is not None:
            self._decode_attn, self._decode_attn_why = forced, f"{DECODE_ATTN_SWITCH}={forced}"
            logger.info("auto-config: gpt-oss decode attention = %s -- override %s=%s, not probed",
                        forced, DECODE_ATTN_SWITCH, forced)
            return forced
        from tnd import startup_cache as sc
        from tnd.flashinfer_attention import __file__ as fa_file
        dtype = self.embed_tokens.weight.dtype
        inputs = {"heads": self.num_heads, "kv_heads": self.num_kv_heads,
                  "head_dim": self.head_dim, "dtype": str(dtype),
                  "page": int(page), "shapes": [list(x) for x in DECODE_ATTN_PROBE_SHAPES],
                  "tol": DECODE_ATTN_MAX_ABS_DIFF}
        out = sc.measured("gpt_oss_decode_attention", inputs,
                          lambda: self._probe_decode_attention(device, int(page)),
                          code=(__file__, fa_file), device=device,
                          describe=f"{self.num_heads}:{self.num_kv_heads} heads")
        choice, why = pick_decode_attention(out["prefill_ms"], out["decode_ms"],
                                            out["max_abs_diff"], out["finite"])
        self._decode_attn, self._decode_attn_why = choice, why
        logger.info("auto-config: gpt-oss decode attention = %s -- %s (summed over %s rows x "
                    "context, page %d)", choice, why, list(DECODE_ATTN_PROBE_SHAPES), int(page))
        return choice

    def _probe_decode_attention(self, device, page: int) -> dict:
        """`choose_decode_attention`'s measurement: both paths on the same synthetic pages, query
        and sink, at each probe shape. Returns the summed device ms per path, the largest output
        difference and whether the decode path's output is finite."""
        from tnd.flashinfer_attention import FlashInferPrefillRunner, FlashInferSinkDecodeRunner
        from tnd.gpu_timing import gpu_ms
        dtype = self.embed_tokens.weight.dtype
        g = torch.Generator(device=device).manual_seed(0)
        total = {"prefill_ms": 0.0, "decode_ms": 0.0, "max_abs_diff": 0.0, "finite": True}
        for rows, ctx in DECODE_ATTN_PROBE_SHAPES:
            per_row = -(-ctx // page)
            cache = PagedKVCache(num_layers=1, num_kv_heads=self.num_kv_heads,
                                 head_dim=self.head_dim, num_blocks=rows * per_row,
                                 block_size=page, dtype=dtype, device=device)
            cache.cache.normal_(0.0, 1.0, generator=g)
            bt = torch.arange(rows * per_row, dtype=torch.int32, device=device).view(rows, per_row)
            sl = torch.full((rows,), ctx, dtype=torch.int32, device=device)
            qo = torch.arange(rows + 1, dtype=torch.int32, device=device)
            q = torch.randn((rows, self.num_heads, self.head_dim), generator=g, device=device).to(dtype)
            sink = torch.randn(self.num_heads, generator=g, device=device)
            shape = dict(max_num_seqs=rows, max_blocks_per_seq=per_row, page_size=page,
                         num_qo_heads=self.num_heads, num_kv_heads=self.num_kv_heads,
                         head_dim=self.head_dim, dtype=dtype, device=str(device),
                         enable_cuda_graph=False, sink_window_left=-1)
            pre = FlashInferPrefillRunner(**shape)
            dec = FlashInferSinkDecodeRunner(shared_workspace=pre._workspace, **shape)
            pre.prepare(bt, sl, qo, scale=self.scaling)
            dec.prepare(bt, sl, qo, scale=self.scaling)
            with torch.inference_mode():
                a = pre.run_only(q, cache, 0, sink=sink)
                b = dec.run_only(q, cache, 0, sink=sink)
                diff = (a.float() - b.float()).abs()
                total["finite"] = total["finite"] and bool(torch.isfinite(b).all())
                total["max_abs_diff"] = max(total["max_abs_diff"], float(diff.max()))
                total["prefill_ms"] += gpu_ms(lambda: pre.run_only(q, cache, 0, sink=sink)).ms
                total["decode_ms"] += gpu_ms(lambda: dec.run_only(q, cache, 0, sink=sink)).ms
            del cache, pre, dec, a, b
        torch.cuda.empty_cache()
        return total

    def prepare_kv_cache(self, kv_cache) -> None:
        """Build the sink runners on the serving pool and run each once, so their buffers and kernel
        state are on the GPU before the KV pool grows into the free memory.

        The runner calls this right after it builds the sized pool (`_measure_memory`). Without it
        the runners were built on the first request: (1x H100) left 0.26 GiB
        free after growth, the first request's runners took 0.11 GiB of it for good (0.05 GiB in
        torch, 0.06 GiB outside), and its 512-token prompt step and the 448-token retry ran out of
        memory. The dummy step reads one page and writes nothing to the pool."""
        dev = self.embed_tokens.weight.device
        if dev.type != "cuda":
            return
        if getattr(self, "_decode_attn", None) is None:
            # before the serving pool's runners are built: they follow the choice
            self.choose_decode_attention(dev, int(kv_cache.block_size))
        runners = self._sink_runners(kv_cache)
        ring = getattr(kv_cache, "window_ring", None)
        # (runner, the cache it reads, a layer index of that cache)
        work = []
        for window_left, runner in runners.items():
            layer = next(i for i, ly in enumerate(self.layers)
                         if ly.self_attn.window_left == window_left)
            if ring is None:
                work.append((runner, kv_cache, layer))
            else:
                cache = kv_cache if window_left < 0 else ring.cache
                work.append((runner, cache, self.layers[layer].self_attn.kv_index))
        if ring is not None:
            # the window prefill rows' runner reads a step-local copy; one block stands in
            copy = PagedKVCache(num_layers=1, num_kv_heads=self.num_kv_heads,
                                head_dim=self.head_dim, num_blocks=1,
                                block_size=int(kv_cache.block_size),
                                dtype=ring.cache.dtype, device=dev)
            work.append((kv_cache._gpt_oss_window_prefill_runner, copy, 0))
        bt = torch.zeros((1, 1), dtype=torch.int32, device=dev)
        sl = torch.ones(1, dtype=torch.int32, device=dev)
        qo = torch.tensor([0, 1], dtype=torch.int32, device=dev)
        q = torch.zeros((1, self.num_heads, self.head_dim), dtype=self.embed_tokens.weight.dtype,
                        device=dev)
        sink = torch.zeros(self.num_heads, dtype=torch.float32, device=dev)
        with torch.inference_mode():
            for runner, cache, layer in work:
                for decode in ((False, True) if isinstance(runner, _SinkRunnerPair) else (False,)):
                    if decode:
                        runner.prepare(bt, sl, qo, scale=self.scaling, decode_only=True)
                    else:
                        runner.prepare(bt, sl, qo, scale=self.scaling)
                    runner.run_only(q, cache, layer, sink=sink)
        torch.cuda.synchronize(dev)

    def forward(self, token_ids, positions, kv_cache, slot_mapping, block_table, seq_lens,
                query_start_loc, num_decodes, num_prefills, max_seq_len=0, **kwargs):
        # A step the caller already planned (`graph_attention` is active: a decode graph capture
        # or replay) must not plan again, because a plan inside a captured graph is host work
        # that never replays.
        if getattr(kv_cache, "window_ring", None) is not None:
            step = getattr(kv_cache, "_gpt_oss_ring_step", None)
            if (step is None or step.num_tokens != int(token_ids.shape[0])
                    or step.num_reqs != int(block_table.shape[0])):
                raise RuntimeError(
                    "gpt-oss: the KV cache has a window ring and no ring step was bound for "
                    "this batch (bind_window_ring runs once before each forward; "
                    f"bound {None if step is None else (step.num_reqs, step.num_tokens)}, "
                    f"batch {(int(block_table.shape[0]), int(token_ids.shape[0]))})")
        spec_verify_mask = kwargs.get("spec_verify_mask")
        num_verify = kwargs.get("num_verify", 0)
        verify_checked = False
        if spec_verify_mask is not None:
            capturing = positions.is_cuda and torch.cuda.is_current_stream_capturing()
            host_rows = None if capturing else self._host_rows
            host_verify_mask = None if capturing else self._host_verify_mask
            if capturing and host_verify_mask is None:
                raise RuntimeError(
                    "gpt-oss speculative verify cannot run inside CUDA graph capture "
                    "without host_verify_mask (refusing spec_verify_mask.tolist() sync)"
                )
            _validate_spec_verify_ring(
                kv_cache, query_start_loc, spec_verify_mask, num_verify,
                num_decodes, num_prefills,
                host_rows=host_rows,
                host_verify_mask=host_verify_mask,
            )
            verify_checked = True
        if token_ids.is_cuda and not getattr(kv_cache, "_gpt_oss_step_planned", False):
            # `num_prefills` is the batch's host count; a tensor (no caller passes one) keeps the
            # prefill runner rather than read it back from the device.
            decode_only = (not isinstance(num_prefills, torch.Tensor)) and int(num_prefills) == 0
            # A device-tensor count keeps one call over every row rather than read it back.
            nd = 0 if isinstance(num_decodes, torch.Tensor) else int(num_decodes)
            self.prepare_step(kv_cache, block_table, seq_lens, query_start_loc,
                              decode_only=decode_only, num_decodes=nd)
        if not verify_checked:
            return super().forward(token_ids, positions, kv_cache, slot_mapping, block_table,
                                   seq_lens, query_start_loc, num_decodes, num_prefills,
                                   max_seq_len, **kwargs)
        prev_checked = getattr(kv_cache, "_gpt_oss_verify_checked", False)
        kv_cache._gpt_oss_verify_checked = True
        try:
            return super().forward(token_ids, positions, kv_cache, slot_mapping, block_table,
                                   seq_lens, query_start_loc, num_decodes, num_prefills,
                                   max_seq_len, **kwargs)
        finally:
            kv_cache._gpt_oss_verify_checked = prev_checked
