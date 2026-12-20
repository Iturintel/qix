"""Llama-family model implementation with native paged attention.

Supports: Llama 2/3, CodeLlama, Mistral, Qwen2, Qwen3 (shared architecture; Qwen3 adds an
RMSNorm over head_dim on every q and k head, before RoPE).
"""

from __future__ import annotations

import math
import logging
import os
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

from tnd.attention import decode_attention, prefill_attention, write_kv_cache
from tnd.config import tp_shard_dims, tp_wiring_requested
from tnd.kernels.rmsnorm import add_rmsnorm, rmsnorm
from tnd.kv_cache import PagedKVCache
from tnd.rotary_embedding import RotaryEmbedding, get_rope, resolve_rope_theta

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from tnd.config import TpShard


_TRITON_AVAILABLE: bool | None = None


def _tp_geometry(config: PretrainedConfig) -> TpShard | None:
    """This rank's dense-shard geometry, or ``None`` when TP was not requested.

    TP Phase 0 (dense tensor parallelism): env
    *presence* is the trigger, so ``TND_TP_WORLD_SIZE=1`` builds a world=1
    shard (identical dims, same code path, degenerate collectives) while an
    absent env returns ``None`` and every module below constructs exactly as
    it did pre-TP. ``tp_shard_dims`` aborts loudly on a world that does not
    divide the heads / KV heads / intermediate — a partial shard never runs.
    """
    return tp_shard_dims(config) if tp_wiring_requested() else None


def _qkv_fusion_enabled() -> bool:
    """Fused QKV projection is the default; opt OUT with TND_DISABLE_QKV_FUSION=1.

    The fused path concatenates q/k/v projection weights (and biases) along the
    output dim into ONE Linear `[hidden -> (num_heads + 2*num_kv_heads)*head_dim]`,
    so the attention block issues a single GEMM per layer instead of three. The
    math is identical (same weights, same bias, same per-projection slices), so
    output is bit-exact vs three separate GEMMs up to the GEMM's own non-fused
    accumulation order (cuBLAS picks a different tiling for the wider GEMM —
    differences, if any, are at fp16 ULP level, the same tolerance the already-
    fused gate_up_proj MLP carries).
    """
    return os.environ.get("TND_DISABLE_QKV_FUSION", "0") != "1"


def _try_triton():
    """True only if a Triton kernel can actually COMPILE on this box.

    IMPORTING A ``@triton.jit`` FUNCTION COMPILES NOTHING. Triton is lazy: the
    first *call* triggers codegen. So the old body -- an import in a try/except
    -- proved the package was installed and nothing else, and returned True on
    hosts where every compile raises.

    What that cost, measured on a B200/sm_100 CUDA-13 node (2026-08-23): the
    gate said yes, ``fused_rmsnorm``'s first compile raised inside the JIT, the
    exception crossed the forward bridge, and tnd_serve died with 0/200 requests
    served -- while the torch fallback sat unreachable in the very next ``else``
    branch. A recoverable degradation became a dead engine.

    Same defect the repo already recorded for FlashInfer: "flashinfer_available()
    proved the import resolved and nothing proved the kernel ran."

    So compile one real kernel on a 1x8 tensor. It costs one JIT compile per
    process, cached thereafter, and it is the only thing that distinguishes
    "Triton is installed" from "Triton works here".

    ``TND_DISABLE_TRITON=1`` forces the torch path without probing -- an escape
    hatch for a box where the probe itself is the problem.
    """
    global _TRITON_AVAILABLE
    if _TRITON_AVAILABLE is not None:
        return _TRITON_AVAILABLE
    if os.environ.get("TND_DISABLE_TRITON", "0") == "1":
        _TRITON_AVAILABLE = False
        return False
    try:
        import torch as _torch

        from tnd.kernels.triton_kernels import silu_and_mul  # noqa: F401

        if not _torch.cuda.is_available():
            # No device to compile for. Not a failure -- just not the Triton path.
            _TRITON_AVAILABLE = False
            return False
        # The probe: a real compile, not an import. Deliberately tiny, and
        # deliberately silu_and_mul -- the Triton kernel the MLP calls first.
        # (RMSNorm is a CUDA op now, csrc/norm/rmsnorm.cu, and needs no Triton.)
        _probe = _torch.zeros(1, 8, device="cuda", dtype=_torch.float32)
        silu_and_mul(_probe, _probe)
        _TRITON_AVAILABLE = True
    except Exception as exc:  # compile, driver, or import -- all mean "use torch"
        logger.warning(
            "Triton kernels unavailable (%s: %s); using the torch fallback for "
            "SiLU-mul. This is a slower path, not a wrong one.",
            type(exc).__name__, exc,
        )
        _TRITON_AVAILABLE = False
    return _TRITON_AVAILABLE


_FUSED_QKV_ROPE: bool | None = None


def _try_fused_qkv_rope(qkv, num_heads, num_kv_heads, head_dim, rotary, positions):
    """Fused split+RoPE+v-contiguous, or None to use the eager path.

    Opt-in (``TND_FUSED_ROPE=1``) and latching: any failure disables it for the
    process rather than re-raising per layer per step. Only applies to the
    plain NeoX rotary — a scaling variant is fine (the kernel just reads
    whatever cos/sin cache the variant built) but a rotary without the cached
    buffers is not.
    """
    global _FUSED_QKV_ROPE
    if _FUSED_QKV_ROPE is None:
        import os
        if os.environ.get("TND_FUSED_ROPE", "0") != "1":
            _FUSED_QKV_ROPE = False
        else:
            try:
                import triton  # noqa: F401

                from tnd.kernels.triton_kernels import (  # noqa: F401
                    fused_qkv_rope_split,
                )
                _FUSED_QKV_ROPE = True
            except Exception:
                _FUSED_QKV_ROPE = False
    if not _FUSED_QKV_ROPE or not qkv.is_cuda:
        return None
    cos = getattr(rotary, "cos_cached", None)
    sin = getattr(rotary, "sin_cached", None)
    if cos is None or sin is None:
        return None
    try:
        from tnd.kernels.triton_kernels import fused_qkv_rope_split
        return fused_qkv_rope_split(
            qkv, num_heads, num_kv_heads, head_dim,
            cos.to(qkv.device) if cos.device != qkv.device else cos,
            sin.to(qkv.device) if sin.device != qkv.device else sin,
            positions,
        )
    except Exception:
        _FUSED_QKV_ROPE = False
        return None


_FUSED_QKV_NORM_ROPE: bool | None = None


def _try_fused_qkv_norm_rope(attn, qkv, rotary, positions):
    """Qwen3's split + q/k RMSNorm + RoPE + v copy as one Triton launch, or None.

    Default ON for CUDA tensors when a Triton compile works on this box
    (``_try_triton``). It replaces 23 launches per layer with 1 (see
    ``fused_qkv_norm_rope_split``). UNMEASURED: the expected effect is a smaller
    fixed per-step cost of the decode graph (planner ``F``, 9.0 ms on Qwen3-30B-A3B,
    1x H200, a benchmark run on 2026-11-22); the next run's planner line is the gate.
    ``TND_QKNORM_ROPE_FUSE=0`` is an A/B override that forces the eager path.

    Returns None (eager path) on CPU, for a rotary without cached cos/sin, for a
    shape or dtype the kernel does not cover, and for the rest of the process
    after any kernel failure.
    """
    global _FUSED_QKV_NORM_ROPE
    if _FUSED_QKV_NORM_ROPE is False or not qkv.is_cuda:
        return None
    if _FUSED_QKV_NORM_ROPE is None:
        _FUSED_QKV_NORM_ROPE = (
            os.environ.get("TND_QKNORM_ROPE_FUSE", "1") != "0" and _try_triton()
        )
        if not _FUSED_QKV_NORM_ROPE:
            return None
    cos = getattr(rotary, "cos_cached", None)
    sin = getattr(rotary, "sin_cached", None)
    if cos is None or sin is None or cos.device != qkv.device:
        return None
    try:
        from tnd.kernels.triton_kernels import fused_qkv_norm_rope_split
        return fused_qkv_norm_rope_split(
            qkv, attn.num_heads, attn.num_kv_heads, attn.head_dim,
            attn.q_norm.weight, attn.k_norm.weight, attn.q_norm.eps,
            cos, sin, positions,
        )
    except ValueError as exc:
        # A shape/dtype outside the kernel: eager for this call, keep trying others.
        logger.debug("fused q/k norm + RoPE not applicable: %s", exc)
        return None
    except Exception as exc:
        logger.warning(
            "fused q/k norm + RoPE failed (%s: %s); using the eager path for the rest "
            "of the process. This is a slower path, not a wrong one.",
            type(exc).__name__, exc,
        )
        _FUSED_QKV_NORM_ROPE = False
        return None


def _has_qk_norm(config) -> bool:
    """True for a model whose q and k heads are RMS-normalised before RoPE.

    Qwen3 dense (``qwen3``) and Qwen3-MoE (``qwen3_moe``, served by
    ``tnd.models.qwen3_moe``, whose layers reuse this attention) are the two such models.
    ``qk_norm`` lets a config ask for it by name.
    """
    return (str(getattr(config, "model_type", "") or "").lower() in ("qwen3", "qwen3_moe")
            or bool(getattr(config, "qk_norm", False)))


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None,
    ):
        """Standard RMSNorm when `residual is None`.
        With residual given (vLLM-style fusion), returns
        `(rmsnorm(x + residual), x + residual)` in one kernel — saves a pass
        over the hidden vector and an extra elementwise add. Both paths run the
        CUDA op `tnd_paged::rmsnorm` / `fused_add_rmsnorm` when the build has it
        and torch eager ops otherwise (`tnd/kernels/rmsnorm.py`)."""
        if residual is not None:
            return add_rmsnorm(x, residual, self.weight, self.eps)
        return rmsnorm(x, self.weight, self.eps)


# RotaryEmbedding moved to python/tnd/rotary_embedding.py (A5) so the
# rope_scaling-aware variants (llama3 / yarn / linear / dynamic) and the
# memoized get_rope() factory live in one place. Imported above; the
# no-scaling path is bit-identical to the old inline class.


class _VerifySplitPlan(NamedTuple):
    """Precomputed host-side split of a mixed verify/prompt prefill segment.

    Built once per forward in ``TndLlamaForCausalLM.forward`` (using the
    runner's host ``_host_rows`` and ``_host_verify_mask`` when present, so
    layers perform zero ``.tolist()`` D2H syncs) and reused by every layer's
    ``LlamaAttention._verify_split_prefill``.
    """

    prefill_tok_start: int
    prefill_tok_end: int
    num_prefill_tokens: int
    all_prefill_verify: bool
    verify_idx_t: torch.Tensor | None
    verify_dst_t: torch.Tensor | None
    prompt_idx_t: torch.Tensor | None
    prompt_dst_t: torch.Tensor | None
    prompt_qsl_t: torch.Tensor | None
    num_prompt_rows: int


def _upload_index_tensor(
    values: list[int],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    np_dtype = np.int32 if dtype == torch.int32 else np.int64
    arr = np.asarray(values, dtype=np_dtype)
    t = torch.from_numpy(arr)
    if device.type == "cuda":
        return t.pin_memory().to(device, non_blocking=True)
    return t.to(device)


def _build_verify_split_plan(
    query_start_loc: torch.Tensor,
    spec_verify_mask: torch.Tensor,
    num_decodes: int,
    num_prefills: int,
    num_verify: int,
    *,
    device: torch.device,
    layer_idx: int = 0,
    host_qsl=None,
    host_mask=None,
) -> _VerifySplitPlan:
    """Build the verify vs. prompt-prefill index plan once from host metadata.

    When ``host_qsl`` and ``host_mask`` are provided (via ``takes_host_rows``),
    neither ``query_start_loc`` nor ``spec_verify_mask`` is read back from the
    device. When absent (direct layer/model calls outside the runner), each
    missing array falls back to ``.tolist()`` once instead of once per layer.
    """
    num_reqs = num_decodes + num_prefills
    qsl = host_qsl if host_qsl is not None else query_start_loc.tolist()
    mask = host_mask if host_mask is not None else spec_verify_mask.tolist()
    prefill_tok_start = int(qsl[num_decodes])
    prefill_tok_end = int(qsl[num_reqs])
    num_prefill_tokens = prefill_tok_end - prefill_tok_start

    verify_tok_idx: list[int] = []
    prompt_rows: list[tuple[int, int]] = []
    n_verify_rows = 0
    for i in range(num_decodes, num_reqs):
        lo = int(qsl[i])
        hi = int(qsl[i + 1])
        if bool(mask[i]):
            verify_tok_idx.extend(range(lo, hi))
            n_verify_rows += 1
        else:
            prompt_rows.append((lo, hi))

    if n_verify_rows != num_verify:
        raise RuntimeError(
            f"verify-prefill row mismatch in layer {layer_idx}: "
            f"routed {n_verify_rows} verify rows but num_verify={num_verify} "
            f"(spec_verify_mask must mark exactly the prepared verify rows, "
            f"all within the prefill segment [{num_decodes}:{num_reqs}])."
        )

    n_verify_tokens = len(verify_tok_idx)
    all_prefill_verify = (
        not prompt_rows
        and n_verify_tokens == num_prefill_tokens
        and n_verify_tokens > 0
    )
    if all_prefill_verify:
        return _VerifySplitPlan(
            prefill_tok_start=prefill_tok_start,
            prefill_tok_end=prefill_tok_end,
            num_prefill_tokens=num_prefill_tokens,
            all_prefill_verify=True,
            verify_idx_t=None,
            verify_dst_t=None,
            prompt_idx_t=None,
            prompt_dst_t=None,
            prompt_qsl_t=None,
            num_prompt_rows=0,
        )

    verify_idx_t: torch.Tensor | None = None
    verify_dst_t: torch.Tensor | None = None
    if n_verify_tokens > 0:
        verify_idx_t = _upload_index_tensor(verify_tok_idx, torch.long, device)
        verify_dst_t = verify_idx_t - prefill_tok_start

    prompt_idx_t: torch.Tensor | None = None
    prompt_dst_t: torch.Tensor | None = None
    prompt_qsl_t: torch.Tensor | None = None
    if prompt_rows:
        prompt_tok_idx: list[int] = []
        prompt_qsl = [0]
        for lo, hi in prompt_rows:
            prompt_tok_idx.extend(range(lo, hi))
            prompt_qsl.append(prompt_qsl[-1] + (hi - lo))
        prompt_idx_t = _upload_index_tensor(prompt_tok_idx, torch.long, device)
        prompt_dst_t = prompt_idx_t - prefill_tok_start
        prompt_qsl_t = _upload_index_tensor(prompt_qsl, torch.int32, device)

    return _VerifySplitPlan(
        prefill_tok_start=prefill_tok_start,
        prefill_tok_end=prefill_tok_end,
        num_prefill_tokens=num_prefill_tokens,
        all_prefill_verify=False,
        verify_idx_t=verify_idx_t,
        verify_dst_t=verify_dst_t,
        prompt_idx_t=prompt_idx_t,
        prompt_dst_t=prompt_dst_t,
        prompt_qsl_t=prompt_qsl_t,
        num_prompt_rows=len(prompt_rows),
    )


class LlamaAttention(nn.Module):
    # TP Phase 0 collective seam. Class-level ``None`` so a model that never
    # had a group attached costs exactly one identity check per glue point and
    # nothing else; ``TndLlamaForCausalLM.attach_tp_group`` sets the instance
    # attributes (the group handle + the bound ``_tp_ops`` callable).
    _tp_group = None
    _tp_all_reduce = None

    def __init__(self, config: PretrainedConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        # TP: build on this rank's head slice so the meta-device construction
        # matches what ``model_loader.shard_tensor`` produces (Megatron column
        # shard of the fused qkv, row shard of o_proj). The attributes below
        # are what the forward's qkv split reads, so they carry the LOCAL
        # values and the split code stays unchanged. A world above the KV-head
        # count gives each rank one replicated KV head (`TpShard.kv_head_lo`):
        # its query heads all group with that head, so the attention is the
        # unsharded one restricted to this rank's heads.
        tp = _tp_geometry(config)
        if tp is not None:
            self.num_heads = tp.num_heads
            self.head_dim = tp.head_dim
            self.num_kv_heads = tp.num_kv_heads
        else:
            self.num_heads = config.num_attention_heads
            self.head_dim = getattr(
                config, "head_dim", self.hidden_size // self.num_heads,
            )
            self.num_kv_heads = getattr(
                config, "num_key_value_heads", self.num_heads,
            )
        self.num_queries_per_kv = self.num_heads // self.num_kv_heads

        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim

        # L2-A fused QKV: one Linear `[hidden -> q_size + 2*kv_size]` whose weight
        # is the row-concat [q_w; k_w; v_w] (and bias [q_b; k_b; v_b] when present),
        # built at load time by the model_loader (mirrors the gate_up_proj MLP
        # fusion). One GEMM per layer instead of three -> 2 fewer kernel launches
        # per layer and better SM occupancy from a single wider GEMM. The forward
        # splits the output back into q / k / v before RoPE. Opt OUT (three
        # separate q/k/v_proj GEMMs) with TND_DISABLE_QKV_FUSION=1.
        #
        # Bias follows the config the way Hugging Face builds these layers: a config
        # that says `attention_bias: false` (Llama, Qwen3, Qwen3-MoE) gets no bias,
        # so the QKV GEMM carries no zero bias-add. A config without the key
        # (Qwen2, Mistral) keeps bias=True: Qwen2 loads a real bias, and a
        # checkpoint without one leaves it zero, as before.
        qkv_bias = getattr(config, "attention_bias", None) is not False
        self.qkv_fused = _qkv_fusion_enabled()
        if tp is not None and tp.world > 1 and not self.qkv_fused:
            # model_loader.shard_tensor slices q/k/v by FUSION ROLE; the
            # unfused q_proj/k_proj/v_proj keys carry no role and would load
            # full-size into rank-local Linears. Abort rather than shard
            # partially (plan rule: no silent fallback).
            raise RuntimeError(
                "TND_DISABLE_QKV_FUSION=1 is incompatible with TP sharding "
                f"(TND_TP_WORLD_SIZE={tp.world}): the loader shards q/k/v by "
                "fusion role, so the unfused projections would load unsharded."
            )
        if self.qkv_fused:
            self.qkv_proj = nn.Linear(
                self.hidden_size, self.q_size + 2 * self.kv_size, bias=qkv_bias,
            )
        else:
            self.q_proj = nn.Linear(self.hidden_size, self.q_size, bias=qkv_bias)
            self.k_proj = nn.Linear(self.hidden_size, self.kv_size, bias=qkv_bias)
            self.v_proj = nn.Linear(self.hidden_size, self.kv_size, bias=qkv_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

        # Qwen3: a learned RMSNorm over head_dim on each q head and each k head, after the
        # projection and before RoPE. The weights are `self_attn.q_norm.weight` and
        # `self_attn.k_norm.weight` ([head_dim]); the loader maps them 1:1, and under TP
        # they are replicated (every rank holds whole heads). head_dim is explicit in the
        # config and is not hidden_size // num_heads for Qwen3 (hidden 1024, 16 heads,
        # head_dim 128 for the 0.6B).
        self.qk_norm = _has_qk_norm(config)
        if self.qk_norm:
            eps = getattr(config, "rms_norm_eps", 1e-6)
            self.q_norm = RMSNorm(self.head_dim, eps=eps)
            self.k_norm = RMSNorm(self.head_dim, eps=eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: PagedKVCache,
        slot_mapping: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        query_start_loc: torch.Tensor,
        num_decodes: int,
        num_prefills: int,
        rotary: RotaryEmbedding,
        max_seq_len: int = 0,
        spec_verify_mask: torch.Tensor | None = None,
        num_verify: int = 0,
        verify_split_plan: _VerifySplitPlan | None = None,
    ) -> torch.Tensor:
        """
        Args:
            hidden_states: [num_tokens, hidden_size]
            positions: [num_tokens] absolute positions.
            kv_cache: PagedKVCache instance.
            slot_mapping: [num_tokens] cache slot indices.
            block_table: [num_reqs, max_blocks_per_seq]
            seq_lens: [num_reqs]
            query_start_loc: [num_reqs + 1]
            num_decodes: Count of decode requests (first in batch).
            num_prefills: Count of prefill requests (after decodes).
            rotary: RotaryEmbedding module.
            spec_verify_mask: optional bool tensor [num_reqs] marking spec-decode
                VERIFY rows (#7 V3). A verify row is a prefill-classified row
                (num_sched == K+1) whose correct per-position conditioning is the
                paged-KV prefix, not the K+1 query window's own K/V. When set (and
                a prefill runner is attached and prepared), those rows route to
                ``kv_cache._flashinfer_prefill_runner.run_only`` (one paged-prefill
                forward, causal=True end-aligned to the prefix) while genuine
                prompt-prefill rows stay on ``prefill_attention``. ``None`` (every
                non-spec caller) -> the legacy path is byte-identical.
            num_verify: count of True entries in ``spec_verify_mask`` (passed so
                the routing avoids a redundant device reduction). Ignored when
                ``spec_verify_mask`` is None.
        """
        num_tokens = hidden_states.shape[0]
        q, k, v = self._project_qkv(hidden_states, positions, rotary)

        # Write K/V to paged cache (CUDA kernel when available, Python fallback otherwise)
        # — runs BEFORE attention, so for verify rows the paged cache already holds
        # [prefix ... + window[0..K]] by the time the paged-prefill runner reads it
        # (matches SGLang's set_kv_buffer-before-begin_forward timing).
        write_kv_cache(self.layer_idx, kv_cache, k, v, slot_mapping)

        # #7 V3: is this a verify step that should route prefill rows through the
        # paged-prefill runner? Only when the mask carries verify rows AND a
        # prepared prefill runner is attached. Otherwise the legacy path runs
        # unchanged (the prefill runner is prepared once per step in
        # model_runner; if it was not prepared this step we fall back to the
        # prefix-blind prefill_attention rather than asserting).
        prefill_runner = getattr(kv_cache, "_flashinfer_prefill_runner", None)
        use_verify_prefill = (
            spec_verify_mask is not None
            and num_verify > 0
            and prefill_runner is not None
            and getattr(prefill_runner, "_plan_valid", False)
        )

        # Split decode and prefill
        outputs = []

        if num_decodes > 0:
            # Decode: 1 token per request, first num_decodes entries
            q_decode = q[:num_decodes]  # [num_decodes, num_heads, head_dim]
            decode_block_table = block_table[:num_decodes]
            decode_seq_lens = seq_lens[:num_decodes]

            decode_out = decode_attention(
                q_decode, kv_cache, self.layer_idx,
                decode_block_table, decode_seq_lens,
                self.num_queries_per_kv, max_seq_len,
            )
            outputs.append(decode_out)  # [num_decodes, num_heads, head_dim]

        if num_prefills > 0 and use_verify_prefill:
            # Verify step: split the prefill segment into (a) genuine
            # prompt-prefill rows -> prefix-blind prefill_attention and (b) verify
            # rows -> paged-prefill runner (attends the confirmed paged prefix).
            # Stitch both per-token outputs back into batch-row order.
            prefill_out = self._verify_split_prefill(
                q, k, v, query_start_loc, num_decodes, num_prefills,
                spec_verify_mask, num_verify, prefill_runner, kv_cache,
                verify_split_plan=verify_split_plan,
            )
            outputs.append(prefill_out)
        elif num_prefills > 0:
            # Prefill: variable tokens per request
            prefill_start = num_decodes  # tokens after decode
            q_prefill = q[prefill_start:]
            k_prefill = k[prefill_start:]
            v_prefill = v[prefill_start:]

            # P1 (plan 2026-06-15): paged-prefill via FlashInfer when
            # TND_PREFILL_BACKEND=flashinfer is set AND the runner was prepared
            # this step by model_runner. K/V already in the paged cache from
            # `write_kv_cache` above (covers BOTH decode + prefill tokens); the
            # runner reads only the prefill rows' K/V by block_table + seq_lens
            # (sliced [num_decodes:] in model_runner.prepare()). Mixed batches
            # are supported (P1.1): decode rows already attended above via the
            # separate FlashInfer decode runner; this branch handles the prefill
            # rows. The two wrappers share workspace by FlashInfer's internal
            # per-wrapper partitioning (same pattern verify+decode already use).
            # Falls back to varlen prefill_attention when not prepared.
            use_paged_prefill = (
                prefill_runner is not None
                and getattr(prefill_runner, "_plan_valid", False)
                and spec_verify_mask is None
            )
            if use_paged_prefill:
                prefill_out = prefill_runner.run_only(
                    q_prefill.contiguous(), kv_cache, self.layer_idx,
                )
            else:
                # Adjust query_start_loc to be relative to prefill portion
                prefill_qsl = query_start_loc[num_decodes:] - query_start_loc[num_decodes]
                prefill_out = prefill_attention(
                    q_prefill, k_prefill, v_prefill,
                    prefill_qsl, num_prefills,
                    self.num_queries_per_kv,
                )
            outputs.append(prefill_out)

        # [num_tokens, num_heads, head_dim]. torch.cat of a single tensor still
        # launches a copy kernel; a decode-only (graphed) step has exactly one.
        attn_output = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)
        # If an attention path under-produces rows the reshape would fail with
        # a useless size-vs-shape error. Surface the actual mismatch instead.
        if attn_output.shape[0] != num_tokens:
            raise RuntimeError(
                f"attn_output row mismatch in layer {self.layer_idx}: "
                f"got {attn_output.shape[0]} rows, expected num_tokens={num_tokens} "
                f"(num_decodes={num_decodes}, num_prefills={num_prefills}, "
                f"decode_rows={outputs[0].shape[0] if num_decodes > 0 else 0}, "
                f"prefill_rows={outputs[-1].shape[0] if num_prefills > 0 else 0})"
            )
        out = self.o_proj(attn_output.reshape(num_tokens, -1))
        if self._tp_group is not None:
            # TP glue point 1: o_proj is row-parallel (its input is only this
            # rank's heads), so `out` is a partial sum over the head slice.
            out = self._tp_all_reduce(self._tp_group, out)
        return out

    def _project_qkv(self, hidden_states: torch.Tensor, positions: torch.Tensor,
                     rotary: RotaryEmbedding):
        """q/k/v projection, the optional Qwen3 q/k norm, then RoPE. Returns contiguous
        ``q [T, heads, D]``, ``k [T, kv_heads, D]``, ``v [T, kv_heads, D]``. Shared by
        every attention built on this class (gpt-oss's sink attention reuses it)."""
        num_tokens = hidden_states.shape[0]
        # Project Q, K, V.
        rope_done = False
        if self.qkv_fused:
            # One GEMM -> [num_tokens, q_size + 2*kv_size]; split into q/k/v.
            # The split halves are strided views over the fused row (stride(0) =
            # q_size + 2*kv_size, contiguous within each slice), which `.view`
            # reshapes without a copy. q and k are made fresh-contiguous by
            # RoPE's torch.cat below; v is forced contiguous explicitly (it does
            # not pass through RoPE). All ops here are static-shape, host-sync
            # free -> the decode path stays CUDA-graph capturable.
            qkv = self.qkv_proj(hidden_states)

            # Opt-in fused chain (TND_FUSED_ROPE=1): split + view + RoPE +
            # v-contiguous in ONE kernel, one read of the QKV row. Returns None
            # when disabled or unsupported, leaving the eager path below
            # byte-identical. See tnd/kernels/triton_kernels.py for why v1 of
            # this (RoPE alone, under-vectorised) regressed 5.5%.
            # With q/k norm (Qwen3) the norm sits between split and RoPE, so a
            # second kernel does split + norm + RoPE + v copy in one launch
            # (default on, CUDA only); it returns finished q/k/v.
            if self.qk_norm:
                fused = _try_fused_qkv_norm_rope(self, qkv, rotary, positions)
                if fused is not None:
                    return fused
            else:
                fused = _try_fused_qkv_rope(
                    qkv, self.num_heads, self.num_kv_heads, self.head_dim,
                    rotary, positions,
                )
            if fused is not None:
                q, k, v = fused
                rope_done = True
            else:
                q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
                q = q.view(num_tokens, self.num_heads, self.head_dim)
                k = k.view(num_tokens, self.num_kv_heads, self.head_dim)
                # v does NOT pass through RoPE (only q/k do), so it would remain
                # a strided slice view of the fused output. The
                # reshape_and_cache kernel reads its row stride correctly, but
                # the prefill path (flash_attn_varlen / SDPA) and any reshape
                # downstream expect a standard layout — make v contiguous once.
                # One small copy per layer; the win is fewer GEMM launches, not
                # avoiding this copy.
                v = v.reshape(
                    num_tokens, self.num_kv_heads, self.head_dim
                ).contiguous()
        else:
            q = self.q_proj(hidden_states).view(num_tokens, self.num_heads, self.head_dim)
            k = self.k_proj(hidden_states).view(num_tokens, self.num_kv_heads, self.head_dim)
            v = self.v_proj(hidden_states).view(num_tokens, self.num_kv_heads, self.head_dim)

        # Qwen3: normalise each head before RoPE. [tokens, heads, head_dim] is flattened
        # to rows of head_dim, so the existing row RMSNorm (the CUDA op on CUDA) serves it.
        if self.qk_norm:
            q = self.q_norm(q.reshape(-1, self.head_dim)).view(
                num_tokens, self.num_heads, self.head_dim)
            k = self.k_norm(k.reshape(-1, self.head_dim)).view(
                num_tokens, self.num_kv_heads, self.head_dim)

        # Apply RoPE (returns fresh contiguous q, k).
        if not rope_done:
            q, k = rotary(q, k, positions)
        return q, k, v

    def _verify_split_prefill(
        self,
        q: torch.Tensor,                  # [num_tokens, num_heads, head_dim]
        k: torch.Tensor,                  # [num_tokens, num_kv_heads, head_dim]
        v: torch.Tensor,                  # [num_tokens, num_kv_heads, head_dim]
        query_start_loc: torch.Tensor,    # [num_reqs + 1] absolute token offsets
        num_decodes: int,
        num_prefills: int,
        spec_verify_mask: torch.Tensor,   # [num_reqs] bool
        num_verify: int,
        prefill_runner,                   # FlashInferPrefillRunner (prepared)
        kv_cache: PagedKVCache,
        verify_split_plan: _VerifySplitPlan | None = None,
        host_qsl=None,
        host_mask=None,
    ) -> torch.Tensor:
        """Route the prefill segment's verify rows to the paged-prefill runner
        and its prompt-prefill rows to ``prefill_attention``; stitch the two
        per-token output streams back into the original prefill-segment order.

        Verify rows attend the confirmed paged-KV prefix (causal=True end-aligned
        to KV position prefix_len+i); prompt-prefill rows attend only their own
        query window (there is no prefix to attend for a fresh prompt). The
        prefill runner was prepared ONCE this step (model_runner) with the verify
        rows' packed qo_indptr/CSR in batch order — so here we pass the verify
        rows' query tokens packed contiguously in that SAME batch order.

        Returns ``[prefill_tokens, num_heads, head_dim]`` in prefill-segment
        token order so the caller's ``torch.cat`` reassembles the full batch.
        """
        # Pure-verify fast path (#7 verify-graph / v41): when there are no decode
        # rows and EVERY prefill row is a verify row (num_verify == num_prefills),
        # all `q` tokens are verify-query tokens already packed in batch order
        # matching the prepared qo_indptr — so the entire host-side split
        # collapses to ONE run_only over the whole q. This path has NO host syncs,
        # which is what makes the verify forward CUDA-graph capturable
        # (VerifyCUDAGraphRunner).
        if num_decodes == 0 and num_verify > 0 and num_verify == num_prefills:
            return prefill_runner.run_only(
                q.contiguous(), kv_cache, self.layer_idx,
            )

        plan = verify_split_plan
        if plan is None:
            plan = _build_verify_split_plan(
                query_start_loc, spec_verify_mask, num_decodes, num_prefills,
                num_verify, device=q.device, layer_idx=self.layer_idx,
                host_qsl=host_qsl, host_mask=host_mask,
            )

        # Decode + verify with no genuine prompt-prefill rows: the entire prefill
        # slice is verify tokens already packed contiguously in batch order.
        if plan.all_prefill_verify:
            verify_out = prefill_runner.run_only(
                q[plan.prefill_tok_start:plan.prefill_tok_end].contiguous(),
                kv_cache, self.layer_idx,
            )
            return verify_out.to(q.dtype)

        out = q.new_empty(
            (plan.num_prefill_tokens, self.num_heads, self.head_dim)
        )

        # (a) Verify rows -> paged-prefill runner (one run_only over all verify
        #     query tokens, packed in batch order).
        if plan.verify_idx_t is not None:
            q_verify = q.index_select(0, plan.verify_idx_t).contiguous()
            verify_out = prefill_runner.run_only(q_verify, kv_cache, self.layer_idx)
            out.index_copy_(0, plan.verify_dst_t, verify_out.to(out.dtype))

        # (b) Prompt-prefill rows -> prefix-blind prefill_attention.
        if plan.prompt_idx_t is not None:
            q_prompt = q.index_select(0, plan.prompt_idx_t)
            k_prompt = k.index_select(0, plan.prompt_idx_t)
            v_prompt = v.index_select(0, plan.prompt_idx_t)
            prompt_out = prefill_attention(
                q_prompt, k_prompt, v_prompt,
                plan.prompt_qsl_t, plan.num_prompt_rows,
                self.num_queries_per_kv,
            )
            out.index_copy_(0, plan.prompt_dst_t, prompt_out.to(out.dtype))

        return out


class LlamaMLP(nn.Module):
    """Fused gate+up MLP (vLLM/SGLang style).

    Single Linear of shape [hidden, 2 × intermediate] replaces two separate
    `gate_proj` and `up_proj` GEMMs — one launch per layer instead of two,
    and better SM utilisation since the GEMM is wider. The model loader
    (python/tnd/model_loader.py) concatenates the HuggingFace gate_proj and
    up_proj weights along dim=0 into `gate_up_proj.weight` at load time.
    """
    _tp_group = None
    _tp_all_reduce = None

    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        # TP: the rank-local intermediate. `intermediate_size` is what the
        # forward's gate/up split reads, so the paired column shard the loader
        # builds (gate rows ‖ up rows) lines up with the split unchanged.
        tp = _tp_geometry(config)
        self.intermediate_size = (
            tp.intermediate_size if tp is not None else config.intermediate_size
        )
        self.gate_up_proj = nn.Linear(
            self.hidden_size, 2 * self.intermediate_size, bias=False,
        )
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up = self.gate_up_proj(x)
        if x.is_cuda and _try_triton():
            # v25: read gate / up directly from the fused tensor inside the
            # kernel — no .contiguous() copies of strided split halves.
            from tnd.kernels.triton_kernels import silu_and_mul_split
            inter = silu_and_mul_split(gate_up, self.intermediate_size)
        else:
            gate, up = gate_up.split(self.intermediate_size, dim=-1)
            inter = self.act_fn(gate) * up
        out = self.down_proj(inter)
        if self._tp_group is not None:
            # TP glue point 2: down_proj is row-parallel over the local
            # intermediate slice — `out` is a partial sum.
            out = self._tp_all_reduce(self._tp_group, out)
        return out


class LlamaDecoderLayer(nn.Module):
    def __init__(self, config: PretrainedConfig, layer_idx: int):
        super().__init__()
        self.self_attn = LlamaAttention(config, layer_idx)
        self.mlp = LlamaMLP(config)
        rms_eps = getattr(config, "rms_norm_eps", 1e-6)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=rms_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=rms_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        positions: torch.Tensor,
        kv_cache: PagedKVCache,
        slot_mapping: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        query_start_loc: torch.Tensor,
        num_decodes: int,
        num_prefills: int,
        rotary: RotaryEmbedding,
        max_seq_len: int = 0,
        spec_verify_mask: torch.Tensor | None = None,
        num_verify: int = 0,
        verify_split_plan: _VerifySplitPlan | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """vLLM-style residual threading.

        First layer: `residual is None`; we do plain RMSNorm and emit
        residual = hidden_states (the post-attn output).
        Subsequent layers: residual is passed in, and each layernorm fuses
        `add` + `rmsnorm`. Final norm at the stack top consumes the residual.
        """
        # Self-attention block
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        attn_kw = (
            {"verify_split_plan": verify_split_plan}
            if verify_split_plan is not None else {}
        )
        hidden_states = self.self_attn(
            hidden_states, positions, kv_cache, slot_mapping,
            block_table, seq_lens, query_start_loc,
            num_decodes, num_prefills, rotary, max_seq_len,
            spec_verify_mask, num_verify,
            **attn_kw,
        )

        # MLP block
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)

        return hidden_states, residual


class TndLlamaForCausalLM(nn.Module):
    """Llama model with native paged attention for TND engine.

    Compatible with: Llama 2/3, CodeLlama, Mistral, Qwen2.
    """

    # A decode step may upload only the block-table columns it reads (`model_runner.narrow_bt_on`).
    # Read 2026-11-25: every reader of the table takes a row's own blocks only. The paged attention
    # kernels loop over the blocks of `seq_len` (`attention_kernels.cuh`, `fused_cache_decode.cu`);
    # FlashInfer's CSR keeps columns below `ceil(seq_len / page)` (`block_table_to_csr`, the fused op,
    # `gather_csr_indices`); the gpt-oss window ring reads its own `window_block_table`. Qwen3-MoE
    # and gpt-oss inherit this. UNMEASURED on a GPU.
    narrow_block_table_ok = True

    _tp_group = None
    _tp_all_reduce = None
    _tp_all_gather = None
    # `forward(sample_indices=...)` runs lm_head on those rows only. The model runner reads
    # this flag and passes the rows it samples, so a prompt chunk never builds [T, vocab].
    takes_sample_indices = True
    # The runner hands each eager forward host copies of `(query_start_loc, positions)`
    # (`_host_rows`) and the verify mask (`_host_verify_mask`) via `_hand_host_inputs`,
    # eliminating the 2*L blocking `.tolist()` D2H syncs on mixed speculative-verify steps.
    takes_host_rows = True
    _host_rows = None
    _host_verify_mask = None
    # The decoder layer this model stacks. A model that reuses this class's embedding,
    # rope, final norm and lm_head with a different block (gpt-oss) overrides it, so
    # the dense Llama layers are never built only to be replaced.
    _decoder_layer_cls = None

    def kv_cache_spec(self, block_size: int, *, dtype, kv_dtype=None, num_kv_heads=None,
                      head_dim=None, num_layers=None, **_unused):
        """This model's KV lanes (`tnd.kv_spec.family_default_spec`): keys and values of every layer in the model dtype (or the engine's fp8 under ``--kv-cache-dtype fp8_e4m3fn``). The
        runner passes this rank's KV heads and head width (tensor parallelism
        shards the heads)."""
        from tnd.kv_spec import family_default_spec
        return family_default_spec(
            self.config, num_layers=num_layers or self.num_layers,
            num_kv_heads=num_kv_heads or self.num_kv_heads,
            head_dim=head_dim or getattr(self, "head_dim", None)
            or getattr(self.config, "head_dim", self.hidden_size // self.config.num_attention_heads),
            dtype=dtype, kv_dtype=kv_dtype)

    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.config = config
        # The model's OUTPUT vocab width — always the checkpoint's real vocab,
        # never the TP-padded one (see `compute_logits`).
        self.vocab_size = config.vocab_size
        self.hidden_size = config.hidden_size
        self.num_layers = config.num_hidden_layers
        tp = _tp_geometry(config)
        self.tp = tp
        if tp is not None:
            self.num_heads = tp.num_heads
            self.head_dim = tp.head_dim
            self.num_kv_heads = tp.num_kv_heads
        else:
            self.num_heads = config.num_attention_heads
            self.head_dim = getattr(
                config, "head_dim", self.hidden_size // self.num_heads,
            )
            self.num_kv_heads = getattr(
                config, "num_key_value_heads", self.num_heads,
            )

        # Vocab-parallel embed/lm_head: this rank owns padded-vocab rows
        # [rank * vocab_size, (rank+1) * vocab_size). Tied checkpoints keep the
        # tie — one sharded parameter serves both ends.
        vocab_local = tp.vocab_size if tp is not None else self.vocab_size

        # Model layers
        self.embed_tokens = nn.Embedding(vocab_local, self.hidden_size)
        self.layers = nn.ModuleList([
            (self._decoder_layer_cls or LlamaDecoderLayer)(config, i) for i in range(self.num_layers)
        ])
        rms_eps = getattr(config, "rms_norm_eps", 1e-6)
        self.norm = RMSNorm(self.hidden_size, eps=rms_eps)
        self.lm_head = nn.Linear(self.hidden_size, vocab_local, bias=False)

        # Rotary embedding (shared across layers). A5: honour config.rope_scaling
        # — Llama-3.1/3.3 ship rope_scaling={"rope_type":"llama3",...} and were
        # previously built un-scaled (silent quality loss past ~8K tokens).
        # get_rope() fails open to base RoPE for models without scaling, so
        # TinyLlama / Llama-2 stay bit-identical.
        rope_theta = resolve_rope_theta(config)
        max_pos = getattr(config, "max_position_embeddings", 131072)
        rope_scaling = getattr(config, "rope_scaling", None)
        self.rotary = get_rope(self.head_dim, max_pos, rope_theta, rope_scaling)

    def attach_tp_group(self, group) -> None:
        """Attach this process's ``TpGroup`` so the forward's collectives fire.

        Mirrors ``attach_ep_dispatcher`` (``_ep_runner.py``): the runner owns
        the group's lifetime and calls this once after load, before any CUDA
        graph capture. Until it is called — and forever, when TP wiring was
        never requested — every glue point is one ``is None`` check and the
        model is byte-identical to pre-TP.
        """
        if self.tp is None:
            raise RuntimeError(
                "attach_tp_group on a model built without TP geometry: "
                "TND_TP_WORLD_SIZE was not set when this model was "
                "constructed, so its weights are unsharded and the "
                "collectives would sum full copies. Set the env before load."
            )
        # Imported here, not at module scope: `_tp_ops` binds `torch.ops.tnd_tp`
        # from the optional TND_ENABLE_TP build, and llama.py must import on
        # builds that do not have it.
        from tnd._tp_ops import all_gather, all_reduce_sum

        self._tp_group = group
        self._tp_all_reduce = all_reduce_sum
        self._tp_all_gather = all_gather
        for m in self.modules():
            if isinstance(m, (LlamaAttention, LlamaMLP)):
                m._tp_group = group
                m._tp_all_reduce = all_reduce_sum

    def _embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Vocab-parallel token embedding (Megatron standard) + its all-reduce.

        Rank r holds padded-vocab rows ``[lo, hi)``. Ids outside that window
        are shifted into range (they read a local row that is then multiplied
        by 0), so each rank contributes only its own rows and the sum across
        ranks reproduces the full-table lookup exactly. The mask and the shift
        are two fused elementwise device ops over ``[num_tokens]`` — no host
        sync, no per-token Python, so the decode path stays graph-capturable.

        Without TP geometry this is the plain lookup, byte-identical to pre-TP.
        """
        tp = self.tp
        if tp is None:
            return self.embed_tokens(token_ids)
        lo = tp.rank * tp.vocab_size
        mask = (token_ids >= lo) & (token_ids < lo + tp.vocab_size)
        hidden = self.embed_tokens(
            (token_ids - lo).clamp_(0, tp.vocab_size - 1)
        )
        hidden.mul_(mask.unsqueeze(-1))
        if self._tp_group is not None:
            # TP glue point 0 (once per step, not per layer).
            hidden = self._tp_all_reduce(self._tp_group, hidden)
        return hidden

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """``lm_head`` GEMM plus the TP vocab all-gather — glue point 3.

        The lm_head is column-parallel over the SAME row shard as the embedding
        (tied weights), so each rank produces ``[rows, vocab_padded/N]`` and the
        all-gather concatenates the shards in rank order: gathered column j is
        exactly padded-vocab row j.

        Pad columns (present only when ``V % N != 0``) are therefore the
        TRAILING ones: ``model_loader.shard_tensor`` appends the zero rows at
        the tail of the padded vocab before slicing, so narrowing to
        ``vocab_size`` (the checkpoint's real V) drops exactly the pad columns
        and leaves every real token id at its own index. That is why this
        **trims** rather than writing ``-inf``: the trim cannot misalign token
        ids under this shard layout, it hands the sampler the vocab width the
        config declares, and it avoids putting ``-inf`` where a downstream
        fp32 softmax or logit-processor could turn it into a NaN. ``-inf``
        masking would be required only for a per-rank (interleaved) padding
        layout, which the loader never produces.
        """
        logits = self.lm_head(hidden_states)
        if self._tp_group is not None:
            logits = self._tp_all_gather(self._tp_group, logits)
            if logits.shape[-1] != self.vocab_size:
                logits = logits[:, :self.vocab_size]
        return logits

    def _resolve_verify_split_plan(
        self,
        query_start_loc: torch.Tensor,
        spec_verify_mask: torch.Tensor | None,
        num_decodes: int,
        num_prefills: int,
        num_verify: int,
        kv_cache: PagedKVCache,
        positions: torch.Tensor,
        num_tokens: int,
    ) -> _VerifySplitPlan | None:
        """Build the per-step verify/prompt split plan once across all layers."""
        if (
            spec_verify_mask is None
            or num_verify <= 0
            or num_prefills <= 0
            or (num_decodes == 0 and num_verify == num_prefills)
        ):
            return None
        prefill_runner = getattr(kv_cache, "_flashinfer_prefill_runner", None)
        if prefill_runner is None or not getattr(prefill_runner, "_plan_valid", False):
            return None
        capturing = positions.is_cuda and torch.cuda.is_current_stream_capturing()
        host_qsl = None
        host_mask = None
        if not capturing:
            num_reqs = num_decodes + num_prefills
            if self._host_rows is not None:
                qsl_h, pos_h = self._host_rows[0], self._host_rows[1]
                if len(qsl_h) != num_reqs + 1 or len(pos_h) != num_tokens:
                    raise ValueError(
                        f"{type(self).__name__}: host rows describe another batch: "
                        f"{len(qsl_h) - 1} rows and {len(pos_h)} tokens, forward got "
                        f"{num_reqs} rows and {num_tokens} tokens"
                    )
                host_qsl = qsl_h
            if self._host_verify_mask is not None:
                if len(self._host_verify_mask) != int(spec_verify_mask.shape[0]):
                    raise ValueError(
                        f"{type(self).__name__}: host verify mask has "
                        f"{len(self._host_verify_mask)} rows, forward got "
                        f"{int(spec_verify_mask.shape[0])}"
                    )
                host_mask = self._host_verify_mask
        return _build_verify_split_plan(
            query_start_loc, spec_verify_mask, num_decodes, num_prefills,
            num_verify, device=positions.device, layer_idx=0,
            host_qsl=host_qsl, host_mask=host_mask,
        )

    @torch.inference_mode()
    def forward(
        self,
        token_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: PagedKVCache,
        slot_mapping: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        query_start_loc: torch.Tensor,
        num_decodes: int,
        num_prefills: int,
        max_seq_len: int = 0,
        *,
        return_hidden_states: bool = False,
        skip_lm_head: bool = False,
        spec_verify_mask: torch.Tensor | None = None,
        num_verify: int = 0,
        sample_indices: torch.Tensor | None = None,
    ):
        """Forward pass using TND batch metadata.

        Args:
            token_ids: [num_tokens] token IDs to process.
            positions: [num_tokens] absolute position indices.
            kv_cache: PagedKVCache with pre-allocated GPU tensors.
            slot_mapping: [num_tokens] where to write new K/V in cache.
            block_table: [num_reqs, max_blocks_per_seq] block IDs.
            seq_lens: [num_reqs] total sequence lengths.
            query_start_loc: [num_reqs + 1] CSR offsets.
            num_decodes: Number of decode requests.
            num_prefills: Number of prefill requests.
            return_hidden_states: also return the post-norm hidden states
                alongside logits — used by mixed generate+embed batches.
            skip_lm_head: skip the ``lm_head`` GEMM entirely. Returns
                ``(None, hidden_states)`` and is only valid when every row
                in the batch is an EMBED request.
            spec_verify_mask: optional [num_reqs] bool tensor marking
                spec-decode verify rows (#7 V3). Threaded into every layer's
                attention so verify (prefill-classified) rows route to the
                paged-prefill runner instead of the prefix-blind
                ``prefill_attention``. ``None`` -> legacy path, byte-identical.
            num_verify: count of True entries in ``spec_verify_mask``.
            sample_indices: optional [n] flat row indices to run ``lm_head``
                on. ``None`` -> logits for ALL tokens, and the caller slices
                afterwards. When given, the returned logits have ``n`` rows
                already, in the order of ``sample_indices`` -- the caller must
                NOT re-index them. The model runner passes it on every eager
                step: one row per request, plus every row of a speculative
                verify request. That keeps the ``lm_head`` GEMM, its
                [rows, vocab] output and, under TP, the vocab all-gather to the
                sampled rows instead of the whole prompt chunk (gpt-oss-120b,
                vocab 201,088, 512-row chunk: 196 MiB of bf16 logits, 511 rows
                unread). ``hidden_states`` (when returned) stays full-width.
                The narrower lm_head GEMM tiles differently, so the sampled
                rows match the full-width ones to fp ULP, not bitwise.

        Returns:
            By default: ``logits`` of shape ``[num_tokens, vocab_size]``
            (``[num_reqs, vocab_size]`` when ``sample_indices`` is given).
            With ``return_hidden_states=True``: ``(logits, hidden_states)``.
            With ``skip_lm_head=True``: ``(None, hidden_states)``.
        """
        if self.tp is not None and self.tp.world > 1 and self._tp_group is None:
            # The weights are sharded; without collectives every glue point
            # would silently return a partial sum. Fail loud (plan rule 5).
            raise RuntimeError(
                f"TP-sharded model (TND_TP_WORLD_SIZE={self.tp.world}, rank="
                f"{self.tp.rank}) ran without a TpGroup attached. Call "
                "attach_tp_group(...) after load and before capture."
            )
        hidden_states = self._embed(token_ids)
        residual: torch.Tensor | None = None
        verify_plan = self._resolve_verify_split_plan(
            query_start_loc, spec_verify_mask, num_decodes, num_prefills,
            num_verify, kv_cache, positions, int(token_ids.shape[0]),
        )
        layer_kw = (
            {"verify_split_plan": verify_plan} if verify_plan is not None else {}
        )

        for layer in self.layers:
            hidden_states, residual = layer(
                hidden_states, residual,
                positions, kv_cache, slot_mapping,
                block_table, seq_lens, query_start_loc,
                num_decodes, num_prefills, self.rotary, max_seq_len,
                spec_verify_mask, num_verify,
                **layer_kw,
            )

        # Final norm consumes the residual (one fused add+norm at the stack top).
        hidden_states, _ = self.norm(hidden_states, residual)
        if skip_lm_head:
            return None, hidden_states
        logits = self.compute_logits(
            hidden_states if sample_indices is None
            else hidden_states.index_select(0, sample_indices)
        )
        if return_hidden_states:
            return logits, hidden_states
        return logits
