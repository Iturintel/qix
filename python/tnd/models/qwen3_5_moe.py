"""Qwen3.5-MoE / Qwen3.6-MoE (``qwen3_5_moe``): a hybrid of linear and full attention, on one GPU.

Plan: ````.

What the checkpoint is (``Qwen/Qwen3.6-35B-A3B``, config.json read 2026-12-08):

- ``Qwen3_5MoeForConditionalGeneration``: a text tower under ``model.language_model.``, a
  vision tower under ``model.visual.`` (333 tensors) and one multi-token-prediction layer under
  ``mtp.``. This module serves the text tower; the other two are dropped with a count.
- 40 decoder layers. ``layer_types`` repeats three ``linear_attention`` layers then one
  ``full_attention`` layer, so 30 layers are linear and 10 are full.
- A **linear attention layer** is a Gated DeltaNet: one projection to q, k, v (16 key heads of
  128, 32 value heads of 128), a causal depthwise conv of width 4 over them, then the gated
  delta rule. Its memory of the past is a fixed state per request, not a KV cache: the conv
  state (the last 3 inputs, 8,192 channels) and the recurrent state (32 x 128 x 128 fp32).
- A **full attention layer** is grouped-query attention (16 query heads, 2 KV heads, head_dim
  256) with three changes from Qwen3: q_proj also emits a per-head output gate, and the output
  is multiplied by ``sigmoid(gate)`` before ``o_proj``; RoPE turns only the first 64 of the 256
  dims (``partial_rotary_factor`` 0.25); the q/k norms are zero-centred (below).
- Every layer's MLP is a mixture of experts: 256 routed experts of width 512, 8 per token,
  float32 softmax and renormalised top-k (DeepSeek-V2-Lite's routing), plus one shared expert
  of width 512 scaled by ``sigmoid(shared_expert_gate(x))``.
- Every RMSNorm except the gated one in the linear layers is **zero-centred**: the checkpoint
  stores ``w`` and the norm multiplies by ``1 + w``, in float32.

How the engine keeps the linear layers' state. The KV pool holds the 10 full layers only. The
30 linear layers keep their state in `LinearStateStore`, one row per request slot plus a trash
row, allocated once at start (`allocate_request_state`) so every memory measurement sees it.
The engine hands each admitted request a slot (``req_slots``, `set_request_slots`); before
each step the runner calls `bind_request_slots`, which records which slot owns which request's
first KV block. The forward finds each row's slot by its first block, so the lookup needs no
per-row tensor and survives the dual-stream split of a mixed step and the decode CUDA graph. A
row whose first position is 0 starts from a zero state, which is also how a slot is reset.

Not built, and refused rather than run wrong: tensor and expert parallelism, prefix caching
(a cache hit would start a request past position 0 with no state: `prefix_caching_refusal`),
speculative decoding, FP8 KV, the FP8 checkpoint (per-expert block-FP8 keys), the vision
tower and the MTP layer. The linear-attention kernels are torch operations (prefill: the
chunked algorithm per request; decode: one recurrent step, graph-capturable); fused kernels
are listed in the plan.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tnd.models.deepseek import DeepseekMoE, DeepseekV2MLP
from tnd.models.kimi_k25 import TextTowerUnwrap, _cfg_get, _cfg_set
from tnd.models.llama import (LlamaAttention, TndLlamaForCausalLM, _qkv_fusion_enabled,
                              _tp_geometry)
from tnd.rotary_embedding import RotaryEmbedding, resolve_rope_theta

WRAPPER_ARCH = "Qwen3_5MoeForConditionalGeneration"
# The text tower's own architecture. Hugging Face registers it for a text-only checkpoint
# (``model.layers.*`` keys); the wrapper is unwrapped to it.
TEXT_ARCH = "Qwen3_5MoeForCausalLM"
LINEAR, FULL = "linear_attention", "full_attention"
# Towers a text-only load drops with a count (`model_loader._classify_deliberate_skip`).
NON_TEXT_PREFIXES = ("model.visual.", "mtp.")
_CARRY_DOWN = ("_name_or_path", "tie_word_embeddings", "dtype", "torch_dtype")


# ----------------------------------------------------------------------------- config

def layer_kinds(config) -> list[str]:
    """``linear_attention`` / ``full_attention`` per layer, from ``layer_types`` or, when a
    config lacks it, from ``full_attention_interval`` (Hugging Face's default rule: every
    fourth layer is full)."""
    n = int(_cfg_get(config, "num_hidden_layers", 0) or 0)
    types = _cfg_get(config, "layer_types")
    if types:
        kinds = list(types)[:n]
    else:
        every = int(_cfg_get(config, "full_attention_interval", 4) or 4)
        kinds = [FULL if (i + 1) % every == 0 else LINEAR for i in range(n)]
    bad = sorted(set(kinds) - {LINEAR, FULL})
    if bad or len(kinds) != n:
        raise ValueError(f"Qwen3.5-MoE layer_types {bad or kinds!r} is not a list of {n} "
                         f"'{LINEAR}' / '{FULL}' entries")
    return kinds


def is_hybrid_config(config) -> bool:
    """True for a Qwen3.5/3.6-MoE text config (the one `TndQwen3_5MoeForCausalLM` serves)."""
    return (str(_cfg_get(config, "model_type", "") or "") in ("qwen3_5_moe_text", "qwen3_5_moe")
            and _cfg_get(config, "linear_num_value_heads") is not None)


def linear_state_bytes_per_request(config, conv_dtype_bytes: int = 2) -> int:
    """Bytes one request slot holds across every linear layer: the conv window
    (``conv_dim x kernel`` in the model dtype: the last ``kernel`` inputs, one more than the
    conv needs, so a retried step can recompute its output, `LinearStateStore`), the fp32
    recurrent state (``value_heads x key_dim x value_dim``) and the int32 position the layer
    last applied. Qwen3.6-35B-A3B: 30 x (8,192 x 4 x 2 + 32 x 128 x 128 x 4 + 4) =
    64,880,760 B (61.9 MiB)."""
    kinds = layer_kinds(config)
    n_lin = kinds.count(LINEAR)
    conv = _conv_dim(config) * int(config.linear_conv_kernel_dim) * int(conv_dtype_bytes)
    return n_lin * (conv + _ssm_bytes_per_layer(config) + 4)


def _conv_dim(config) -> int:
    """Channels of the linear layers' conv: q, k (key heads x key dim each) and v."""
    kd = int(config.linear_key_head_dim) * int(config.linear_num_key_heads)
    vd = int(config.linear_value_head_dim) * int(config.linear_num_value_heads)
    return 2 * kd + vd


def _ssm_bytes_per_layer(config) -> int:
    """One request's fp32 recurrent state in one linear layer (2 MiB on Qwen3.6)."""
    return (int(config.linear_num_value_heads) * int(config.linear_key_head_dim)
            * int(config.linear_value_head_dim) * 4)


def full_attention_layers(config) -> int:
    """How many layers keep KV in the block pool."""
    return layer_kinds(config).count(FULL)


def qwen3_5_moe_config_view(config) -> Any:
    """Give the text config the field names `DeepseekMoE` and the loader read, in place.

    Hugging Face's router (`Qwen3_5MoeTopKRouter`) always divides the top-k weights by their
    sum, so ``norm_topk_prob`` is set true whatever the config says."""
    if int(_cfg_get(config, "num_experts", 0) or 0) <= 0:
        raise ValueError("Qwen3.5-MoE config has no `num_experts`")
    qc = _cfg_get(config, "quantization_config")
    if qc is not None:
        raise NotImplementedError(
            f"Qwen3.5-MoE with quantization_config {_cfg_get(qc, 'quant_method')!r} is not "
            "built: the FP8 checkpoint stores each expert as its own block-FP8 tensors, and "
            "this class reads the bf16 checkpoint's stacked experts. Serve the bf16 "
            "checkpoint (Qwen/Qwen3.6-35B-A3B)")
    defaults = dict(n_routed_experts=int(config.num_experts), n_shared_experts=0,
                    scoring_func="softmax", topk_method="greedy", n_group=1,
                    routed_scaling_factor=1.0)
    for name, value in defaults.items():
        if getattr(config, name, None) is None:
            setattr(config, name, value)
    config.norm_topk_prob = True
    if getattr(config, "intermediate_size", None) is None:
        # `DeepseekMoE` reads it as the fallback of `moe_intermediate_size`; this model has no
        # dense MLP, so the expert width stands in.
        config.intermediate_size = int(config.moe_intermediate_size)
    if not getattr(config, "architectures", None):
        config.architectures = [TEXT_ARCH]
    layer_kinds(config)
    return config


def unwrap_text_config(config) -> TextTowerUnwrap:
    """The text tower of ``Qwen3_5MoeForConditionalGeneration`` (`models.WRAPPER_ARCHITECTURES`).

    The text tensors are ``model.language_model.*`` and ``lm_head.weight``; the loader maps the
    first to the plain layout (`model_loader._HF_TO_TND_PREFIX`), so no prefix is stripped.
    ``model.visual.*`` and ``mtp.*`` are dropped with a count. A quantization config is read
    from the wrapper or the text config, whichever states it."""
    text = _cfg_get(config, "text_config")
    if text is None:
        raise ValueError(f"{WRAPPER_ARCH} config has no text_config")
    for key in _CARRY_DOWN:
        if _cfg_get(text, key) is None and _cfg_get(config, key) is not None:
            _cfg_set(text, key, _cfg_get(config, key))
    qc = _cfg_get(config, "quantization_config")
    if qc is not None and _cfg_get(text, "quantization_config") is None:
        _cfg_set(text, "quantization_config", qc)
    _cfg_set(text, "architectures", [TEXT_ARCH])
    return TextTowerUnwrap(text, TEXT_ARCH, None, NON_TEXT_PREFIXES)


# ----------------------------------------------------------------------------- norms

class ZeroCenteredRMSNorm(nn.Module):
    """`Qwen3_5MoeRMSNorm`: ``rmsnorm(x) * (1 + w)`` in float32, cast back to x's dtype.

    With ``residual`` it is the fused form the decoder layers thread: returns
    ``(norm(x + residual), x + residual)``. The add is in x's dtype, as Hugging Face's
    ``residual + hidden_states``."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.eps = eps

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (out * (1.0 + self.weight.float())).to(x.dtype)

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None):
        if residual is None:
            return self._norm(x)
        x = x + residual
        return self._norm(x), x


class GatedRMSNorm(nn.Module):
    """`Qwen3_5MoeRMSNormGated`: ``w * rmsnorm(x)`` in x's dtype, times ``silu(gate)`` in
    float32, cast back. ``w`` is stored as is (initialised to ones, not zero-centred)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        out = self.weight * xf.to(dtype)
        return (out * F.silu(gate.float())).to(dtype)


# ----------------------------------------------------------------------------- state

class LinearStateStore:
    """Per-request state of every linear-attention layer, plus the slot each request owns.

    ``conv``: ``[layers, slots + 1, conv_dim, kernel]`` in the model dtype: the last
    ``kernel`` conv inputs, the newest last.
    ``ssm``: ``[layers, slots + 1, value_heads, key_dim, value_dim]`` fp32.
    ``applied``: ``[layers, slots + 1]`` int32, the last position each layer folded into the
    slot's state (-1: none).
    Row ``slots`` is the trash row: a dead row of a padded CUDA-graph bucket writes there.

    A step that runs out of memory part-way is run again by the serve loop
    (`SchedulerCore::undo_failed_rows`): a row with output tokens stays running and recomputes
    the same positions; a row still in its prompt goes back to the queue. The linear layers
    that ran before the failure have already written their state, so the retry must not fold
    the same tokens in twice. Two mechanisms, chosen by row kind

    * **Decode rows** (one token at position ``p``): each layer writes its conv window, its
      recurrent state and ``applied = p`` after its last allocation, so a failure leaves a
      layer either untouched or fully advanced. On the retry, a layer whose ``applied`` is
      already ``p`` keeps the stored state (its gate decay and write strength are set to 0:
      ``S * exp(0) + k (0 * ...)`` is ``S`` exactly) and reads its output from it; the conv
      keeps ``kernel`` inputs, so the stored window is the window of ``p``. No copy, no
      allocation beyond the step's own, and the same ops in and out of a CUDA graph (a graph
      replay allocates nothing and cannot run out of memory).
    * **Prompt rows that continue a state** (first position > 0: a later chunk): their slots
      are copied before the step's first forward (`save`; eager steps only, which already
      wait for the device) and copied back by `restore` on the failure path. A prompt row
      from position 0 needs nothing: it reads a zero state, so a rerun starts over.

    `begin_step` (the runner calls the model's `begin_served_step` first thing in every served step, before anything that
    can run out of memory) and `bind` end the previous step's saved copies, so a failure
    early in the next step cannot roll back a step that succeeded.

    ``owner[s]`` is the first KV block of the request that holds slot ``s`` (-1: none). The
    host keeps the authoritative copy (``owner_host``); `bind` changes it and copies it to the
    device only when it changed, so a decode-only step copies nothing. Two slots never name
    the same block: binding a block to a slot clears it from any other slot, because a
    finished request's first block can be the next request's first block."""

    def __init__(self, *, layers: int, slots: int, conv_dim: int, conv_k: int,
                 value_heads: int, key_dim: int, value_dim: int, conv_dtype, device):
        self.slots = int(slots)
        self.trash = int(slots)
        n = self.slots + 1
        self.conv = torch.zeros(layers, n, conv_dim, conv_k, dtype=conv_dtype, device=device)
        self.ssm = torch.zeros(layers, n, value_heads, key_dim, value_dim,
                               dtype=torch.float32, device=device)
        self.applied = torch.full((layers, n), -1, dtype=torch.int32, device=device)
        self.owner_host = np.full(self.slots, -1, dtype=np.int64)
        self.owner = torch.full((self.slots,), -1, dtype=torch.int64, device=device)
        self.binds_copied = 0
        # slot -> (conv, ssm, applied) as they were before this step (`save`, `restore`)
        self._saved: dict = {}

    def memory_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.conv, self.ssm, self.applied))

    def save(self, slots) -> None:
        """Copy the state of ``slots`` (host ints) as it is before this step, once per slot
        per step: a second forward of the same step (the split route's other half, or a
        timing repeat) keeps the first copy."""
        for s in slots:
            s = int(s)
            if s == self.trash or s in self._saved:
                continue
            self._saved[s] = (self.conv[:, s].clone(), self.ssm[:, s].clone(),
                              self.applied[:, s].clone())

    def begin_step(self) -> None:
        """A new step starts: the previous step succeeded, so its saved copies go."""
        self._saved = {}

    def restore(self) -> int:
        """Put back every slot `save` copied this step; returns how many. Failure path only.
        Waits for the device first: the failed step's kernels (on either stream of a split
        step) must not write after the copy."""
        if not self._saved:
            return 0
        if self.ssm.is_cuda:
            torch.cuda.synchronize(self.ssm.device)
        for s, (conv, ssm, applied) in self._saved.items():
            self.conv[:, s].copy_(conv)
            self.ssm[:, s].copy_(ssm)
            self.applied[:, s].copy_(applied)
        n = len(self._saved)
        self._saved = {}
        return n

    def bind(self, block_table, req_slots) -> None:
        """Record ``owner[req_slots[i]] = block_table[i, 0]`` for every row with a slot (-1 is
        a pad row). Host arrays, before the step's forward or graph replay. A new step
        starts here, so the previous step's saved copies are dropped."""
        self._saved = {}
        slots = np.asarray(req_slots).astype(np.int64).reshape(-1)
        rows = np.nonzero(slots >= 0)[0]
        if rows.size == 0:
            return
        slots = slots[rows]
        if int(slots.max()) >= self.slots:
            raise ValueError(
                f"Qwen3.5-MoE linear state: request slot {int(slots.max())} is outside the "
                f"{self.slots} slots allocated at start; the engine's max_num_seqs must not "
                f"exceed the runner's max batch size")
        first = np.asarray(block_table)[rows, 0].astype(np.int64)
        owner = self.owner_host
        # Clear every other slot that names one of these blocks, then bind. Not skipped when
        # this step's own slots already hold their blocks: the start-up probe and pricing
        # batches bind many slots to block 0, and a request that later gets block 0 on one of
        # them must not leave the others naming it too (the row would resolve to the lowest).
        new = owner.copy()
        new[np.isin(new, first)] = -1
        new[slots] = first
        if np.array_equal(new, owner):
            return
        self.owner_host = new
        host = torch.from_numpy(new.copy())
        if self.owner.is_cuda:
            host = host.pin_memory()
        self.owner.copy_(host, non_blocking=True)
        self.binds_copied += 1


class StepRows:
    """One forward's per-row facts every linear layer reads, computed once per step.

    Rows are the batch's requests, decodes first. ``read`` is each row's slot (the trash row
    when the row's first block has no owner), ``write`` the same with dead rows sent to the
    trash row (a dead row is a CUDA-graph pad row: ``slot_mapping < 0``), ``fresh`` is 1.0
    where the row continues a state (first position > 0) and 0.0 where it starts one.
    ``start_pos`` is each row's first position, ``end_pos`` each prefill row's last (what the
    layers record in ``LinearStateStore.applied``).
    ``prefill_bounds`` (host) are the token ranges of the prefill rows; reading them is the
    one host sync, and a decode-only step (the graphed one) has none. ``continuing`` (host)
    are the write slots of the live prefill rows that continue a state, the slots the model
    saves before the step (`LinearStateStore.save`)."""

    def __init__(self, store: LinearStateStore, positions, slot_mapping, block_table,
                 query_start_loc, num_decodes: int, num_prefills: int):
        nd, npf = int(num_decodes), int(num_prefills)
        r = nd + npf
        first = block_table[:r, 0].to(torch.int64)
        match = first[:, None] == store.owner[None, :]
        found = match.any(dim=1)
        idx = match.to(torch.int32).argmax(dim=1).to(torch.int64)
        trash = torch.full_like(idx, store.trash)
        read = torch.where(found, idx, trash)
        if npf > 0:
            qsl = query_start_loc[:r + 1].tolist()
            self.prefill_bounds = [(int(qsl[i]), int(qsl[i + 1])) for i in range(nd, r)]
            starts = torch.cat([torch.arange(nd, device=positions.device),
                                torch.tensor([a for a, _ in self.prefill_bounds],
                                             device=positions.device)])
        else:
            self.prefill_bounds = []
            starts = torch.arange(nd, device=positions.device)
        live = slot_mapping[starts] >= 0
        if npf > 0 or not positions.is_cuda:
            # Eager step that already synced (or a CPU step): a live row with no slot means
            # the runner never bound this request; its state would go to the trash row.
            lost = (live & ~found)
            if bool(lost.any()):
                raise RuntimeError(
                    "Qwen3.5-MoE: a live row has no request slot bound to its first KV block. "
                    "The runner must call bind_request_slots before every step "
                    "(GenerationModelRunner._bind_request_slots, needs_request_slots)")
        self.read = read
        self.write = torch.where(live, read, trash)
        self.start_pos = positions[starts]
        self.fresh = (self.start_pos > 0).to(torch.float32)
        self.num_decodes = nd
        self.continuing: list = []
        self.end_pos = None
        if npf > 0:
            self.end_pos = positions[torch.tensor([t1 - 1 for _, t1 in self.prefill_bounds],
                                                  device=positions.device)].to(torch.int32)
            w = self.write[nd:].tolist()
            self.continuing = [w[j] for j, p in enumerate(self.start_pos[nd:].tolist())
                               if p > 0 and w[j] != store.trash]


# ----------------------------------------------------------------------------- delta rule

def _l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


#: Tokens per chunk of `chunk_gated_delta_rule` (transformers' ``torch_chunk_gated_delta_rule``
#: default, kept so the port is line-for-line).
DELTA_CHUNK = 64


def chunk_gated_delta_rule(q, k, v, g, beta, initial_state, chunk_size: int = DELTA_CHUNK):
    """The gated delta rule over one sequence, chunk by chunk, in float32.

    Ported from Hugging Face transformers ``torch_chunk_gated_delta_rule``
    (``models/qwen3_5_moe/modeling_qwen3_5_moe.py``, Apache-2.0), for batch 1, with q/k
    already L2-normalised and repeated to the value heads, and ``q`` already scaled.

    ``q, k``: ``[L, H, Dk]``; ``v``: ``[L, H, Dv]``; ``g, beta``: ``[L, H]``;
    ``initial_state``: ``[H, Dk, Dv]`` fp32. Returns ``(out [L, H, Dv] fp32, state [H, Dk, Dv])``.
    """
    L = q.shape[0]
    q, k, v = (x.transpose(0, 1).float() for x in (q, k, v))     # [H, L, D]
    beta, g = beta.transpose(0, 1).float(), g.transpose(0, 1).float()
    pad = (chunk_size - L % chunk_size) % chunk_size
    q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
    beta, g = F.pad(beta, (0, pad)), F.pad(g, (0, pad))
    H, Lp = q.shape[0], q.shape[1]
    n = Lp // chunk_size
    v_beta = v * beta.unsqueeze(-1)
    k_beta = k * beta.unsqueeze(-1)
    q, k, k_beta, v_beta = (x.reshape(H, n, chunk_size, x.shape[-1])
                            for x in (q, k, k_beta, v_beta))
    g = g.reshape(H, n, chunk_size)
    upper = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device).triu(1)
    cum = g.cumsum(dim=-1)
    decay = (cum.unsqueeze(-1) - cum.unsqueeze(-2)).masked_fill(upper, float("-inf")).exp()
    ut = (k_beta @ k.transpose(-1, -2)) * decay
    intra = (q @ k.transpose(-1, -2)) * decay
    decayed_k_beta = k_beta * cum.exp().unsqueeze(-1)
    new_v = torch.linalg.solve_triangular(ut, v_beta, upper=False, unitriangular=True)
    k_cum = torch.linalg.solve_triangular(ut, decayed_k_beta, upper=False, unitriangular=True)
    state = initial_state.float()
    out = torch.empty_like(new_v)
    q = q * cum.exp().unsqueeze(-1)
    k = k * (cum[..., -1:] - cum).exp().unsqueeze(-1)
    chunk_decay = cum[..., -1].exp()[..., None, None]
    for i in range(n):
        v_new = new_v[:, i] - k_cum[:, i] @ state
        out[:, i] = q[:, i] @ state + intra[:, i] @ v_new
        state = state * chunk_decay[:, i] + k[:, i].transpose(-1, -2) @ v_new
    out = out.reshape(H, Lp, -1)[:, :L].transpose(0, 1)
    return out, state


# ----------------------------------------------------------------------------- layers

class Qwen35GatedDeltaNet(nn.Module):
    """`Qwen3_5MoeGatedDeltaNet` over TND's batch layout and `LinearStateStore`.

    Parameter names are Hugging Face's, so the loader maps every tensor 1:1."""

    def __init__(self, config, layer_idx: int, state_index: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.state_index = state_index
        self.hidden_size = config.hidden_size
        self.num_v_heads = int(config.linear_num_value_heads)
        self.num_k_heads = int(config.linear_num_key_heads)
        self.head_k_dim = int(config.linear_key_head_dim)
        self.head_v_dim = int(config.linear_value_head_dim)
        if self.num_v_heads % self.num_k_heads:
            raise ValueError("linear_num_value_heads must be a multiple of linear_num_key_heads")
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_kernel_size = int(config.linear_conv_kernel_dim)
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.conv1d = nn.Conv1d(self.conv_dim, self.conv_dim, kernel_size=self.conv_kernel_size,
                                groups=self.conv_dim, bias=False,
                                padding=self.conv_kernel_size - 1)
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads))
        self.norm = GatedRMSNorm(self.head_v_dim, eps=getattr(config, "rms_norm_eps", 1e-6))
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)
        self.in_proj_qkv = nn.Linear(self.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)

    def _qkv_heads(self, mixed: torch.Tensor):
        """Split the conv output into q, k ``[T, Hv, Dk]`` (L2-normalised, repeated to the value
        heads, q scaled by ``Dk ** -0.5``) and v ``[T, Hv, Dv]``, all float32."""
        T = mixed.shape[0]
        q, k, v = mixed.split([self.key_dim, self.key_dim, self.value_dim], dim=-1)
        rep = self.num_v_heads // self.num_k_heads
        q = q.reshape(T, self.num_k_heads, self.head_k_dim).float()
        k = k.reshape(T, self.num_k_heads, self.head_k_dim).float()
        if rep > 1:
            q = q.repeat_interleave(rep, dim=1)
            k = k.repeat_interleave(rep, dim=1)
        q = _l2norm(q) * (self.head_k_dim ** -0.5)
        k = _l2norm(k)
        v = v.reshape(T, self.num_v_heads, self.head_v_dim).float()
        return q, k, v

    def forward(self, hidden_states: torch.Tensor, store: LinearStateStore,
                rows: StepRows) -> torch.Tensor:
        T = hidden_states.shape[0]
        dtype = hidden_states.dtype
        li = self.state_index
        mixed_qkv = self.in_proj_qkv(hidden_states)                 # [T, C]
        z = self.in_proj_z(hidden_states)
        beta = self.in_proj_b(hidden_states).float().sigmoid()     # [T, Hv]
        g = -self.A_log.float().exp() * F.softplus(
            self.in_proj_a(hidden_states).float() + self.dt_bias.float())
        w = self.conv1d.weight[:, 0, :]                             # [C, K]
        conv_state, ssm_state = store.conv[li], store.ssm[li]
        applied = store.applied[li]
        core = torch.empty(T, self.num_v_heads, self.head_v_dim, dtype=torch.float32,
                           device=hidden_states.device)
        nd = rows.num_decodes
        # Every write to the store comes after the layer's last allocation (see
        # `LinearStateStore`): a forward that runs out of memory leaves this layer either
        # untouched or fully advanced, never half.
        if nd > 0:
            fresh = rows.fresh[:nd]
            pos = rows.start_pos[:nd].to(torch.int32)
            # This layer already folded position `pos` into the slot: a step that failed
            # after this layer ran, now run again. Keep the stored state; read the output.
            done = (applied.index_select(0, rows.read[:nd]) == pos) & (fresh > 0)
            stored = conv_state.index_select(0, rows.read[:nd]) * fresh[:, None, None].to(
                conv_state.dtype)                                    # [D, C, K]
            shifted = torch.cat([stored[:, :, 1:], mixed_qkv[:nd, :, None].to(conv_state.dtype)],
                                dim=-1)
            win = torch.where(done[:, None, None], stored, shifted)
            x = F.silu((win.to(w.dtype).float() * w.float()).sum(-1)).to(dtype)
            q, k, v = self._qkv_heads(x)
            g_d = torch.where(done[:, None], torch.zeros_like(g[:nd]), g[:nd])
            beta_d = torch.where(done[:, None], torch.zeros_like(beta[:nd]), beta[:nd])
            S = ssm_state.index_select(0, rows.read[:nd]) * fresh[:, None, None, None]
            S = S * g_d.exp()[..., None, None]
            kv_mem = (S * k[..., None]).sum(dim=-2)
            delta = (v - kv_mem) * beta_d[:, :, None]
            S = S + k[..., None] * delta[..., None, :]
            core[:nd] = (S * q[..., None]).sum(dim=-2)
            conv_state.index_copy_(0, rows.write[:nd], win)
            ssm_state.index_copy_(0, rows.write[:nd], S)
            applied.index_copy_(0, rows.write[:nd], pos)
        kc = self.conv_kernel_size - 1
        for j, (t0, t1) in enumerate(rows.prefill_bounds):
            r = nd + j
            slot_r, slot_w = rows.read[r:r + 1], rows.write[r:r + 1]
            keep = rows.fresh[r]
            prev = conv_state.index_select(0, slot_r)[0, :, 1:] * keep.to(conv_state.dtype)
            full = torch.cat([prev, mixed_qkv[t0:t1].t().to(conv_state.dtype)], dim=-1)
            last = full[None, :, -(kc + 1):].contiguous()
            x = F.conv1d(full[None].to(w.dtype), w[:, None, :], groups=self.conv_dim)[0]
            x = F.silu(x).to(dtype).t()                              # [L, C]
            q, k, v = self._qkv_heads(x)
            S0 = ssm_state.index_select(0, slot_r)[0] * keep
            out, S = chunk_gated_delta_rule(q, k, v, g[t0:t1], beta[t0:t1], S0)
            core[t0:t1] = out
            end = rows.end_pos[j:j + 1]
            conv_state.index_copy_(0, slot_w, last)
            ssm_state.index_copy_(0, slot_w, S[None])
            applied.index_copy_(0, slot_w, end)
        core = core.to(dtype).reshape(-1, self.head_v_dim)
        core = self.norm(core, z.reshape(-1, self.head_v_dim)).reshape(T, -1)
        return self.out_proj(core)


class _GatedOProj(nn.Linear):
    """``o_proj`` of a full-attention layer: ``o_proj(attn * sigmoid(gate))``. The gate comes
    from the same layer's q_proj in this forward (`Qwen35GatedAttention._project_qkv` sets
    ``_gate``); the weight keeps Hugging Face's key ``self_attn.o_proj.weight``."""

    _gate: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, self._gate = self._gate, None
        if gate is None:
            raise RuntimeError("Qwen3.5-MoE o_proj ran without its gate")
        return F.linear(x * torch.sigmoid(gate), self.weight)


class Qwen35GatedAttention(LlamaAttention):
    """`Qwen3_5MoeAttention` on `LlamaAttention`'s paged-KV forward.

    q_proj emits ``[heads, 2 * head_dim]``: per head the query then its output gate. The loader
    fuses q/k/v into ``qkv_proj`` (``[2 * q_size + 2 * kv_size, hidden]``). ``layer_idx`` here
    is the layer's index among the full-attention layers: it indexes the KV pool, which holds
    only those layers."""

    def __init__(self, config, layer_idx: int, kv_index: int):
        nn.Module.__init__(self)
        self.layer_idx = kv_index
        self.model_layer = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = int(config.num_attention_heads)
        self.head_dim = int(getattr(config, "head_dim", self.hidden_size // self.num_heads))
        self.num_kv_heads = int(getattr(config, "num_key_value_heads", self.num_heads))
        self.num_queries_per_kv = self.num_heads // self.num_kv_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.qkv_fused = True
        if not _qkv_fusion_enabled():
            # The loader would then map q/k/v_proj 1:1 to keys this module does not have and
            # leave qkv_proj zero-filled, with no error.
            raise RuntimeError("Qwen3.5-MoE needs the fused QKV load; unset "
                               "TND_DISABLE_QKV_FUSION")
        bias = bool(getattr(config, "attention_bias", False))
        if bias:
            raise NotImplementedError("Qwen3.5-MoE with attention_bias is not built")
        self.qkv_proj = nn.Linear(self.hidden_size, 2 * self.q_size + 2 * self.kv_size,
                                  bias=False)
        self.o_proj = _GatedOProj(self.q_size, self.hidden_size, bias=False)
        eps = getattr(config, "rms_norm_eps", 1e-6)
        self.q_norm = ZeroCenteredRMSNorm(self.head_dim, eps=eps)
        self.k_norm = ZeroCenteredRMSNorm(self.head_dim, eps=eps)
        self.qk_norm = False
        self.rotary_dim = rotary_dim_of(config)

    def _project_qkv(self, hidden_states, positions, rotary):
        T = hidden_states.shape[0]
        qkv = self.qkv_proj(hidden_states)
        qg, k, v = qkv.split([2 * self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, gate = qg.reshape(T, self.num_heads, 2 * self.head_dim).chunk(2, dim=-1)
        self.o_proj._gate = gate.reshape(T, self.q_size)
        q = self.q_norm(q.reshape(-1, self.head_dim)).view(T, self.num_heads, self.head_dim)
        k = self.k_norm(k.reshape(-1, self.head_dim)).view(T, self.num_kv_heads, self.head_dim)
        rd = self.rotary_dim
        q_rot, k_rot = rotary(q[..., :rd].contiguous(), k[..., :rd].contiguous(), positions)
        q = torch.cat([q_rot, q[..., rd:]], dim=-1)
        k = torch.cat([k_rot, k[..., rd:]], dim=-1)
        v = v.reshape(T, self.num_kv_heads, self.head_dim).contiguous()
        return q, k, v


class _StackedExperts(nn.Module):
    """The bf16 checkpoint's experts as stored: ``gate_up_proj [E, 2I, H]`` (gate rows then up
    rows) and ``down_proj [E, H, I]``. That is the layout `fused_experts` reads as ``w1`` /
    ``w2``, so stacking copies nothing."""

    def __init__(self, num_experts: int, inter: int, hidden: int):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.empty(num_experts, 2 * inter, hidden))
        self.down_proj = nn.Parameter(torch.empty(num_experts, hidden, inter))


class Qwen35SparseMoeBlock(DeepseekMoE):
    """`Qwen3_5MoeSparseMoeBlock`: DeepSeek-V2-Lite routing over 256 stacked experts, plus a
    shared expert scaled by ``sigmoid(shared_expert_gate(x))``."""

    def __init__(self, config, layer_idx: int):
        super().__init__(config, layer_idx)
        if self.ep_world > 1:
            raise RuntimeError("Qwen3.5-MoE under expert parallelism is not built; serve it on "
                               "one GPU")
        self.experts = _StackedExperts(self.n_routed, self.moe_inter, self.hidden_size)
        self.shared_expert = DeepseekV2MLP(
            config, intermediate_size=int(config.shared_expert_intermediate_size))
        self.shared_expert_gate = nn.Linear(self.hidden_size, 1, bias=False)

    def process_weights_after_loading(self, free_experts: bool = False) -> None:
        if self._stacked:
            return
        if not bool(self.experts.gate_up_proj.any()) or not bool(self.experts.down_proj.any()):
            # The loader fills a parameter it has no tensor for with zeros. A checkpoint that
            # stores each expert separately (`mlp.experts.N.gate_proj.weight`: the FP8 release
            # and transformers' re-saved layout) maps to no parameter here.
            raise RuntimeError(
                "Qwen3.5-MoE: the routed experts were not loaded (all zero). This class reads "
                "the stacked layout `mlp.experts.gate_up_proj [E, 2I, H]` / "
                "`mlp.experts.down_proj [E, H, I]` of the released bf16 checkpoint")
        self.register_buffer("w1", self.experts.gate_up_proj.data, persistent=False)
        self.register_buffer("w2", self.experts.down_proj.data, persistent=False)
        self._stacked = True
        if free_experts:
            self.experts = None

    def _forward_naive(self, x, topk_w, topk_idx) -> torch.Tensor:
        w1 = self.w1 if self._stacked else self.experts.gate_up_proj
        w2 = self.w2 if self._stacked else self.experts.down_proj
        out = torch.zeros_like(x)
        inter = self.moe_inter
        for e in torch.unique(topk_idx).tolist():
            rows, slot = torch.where(topk_idx == e)
            gate, up = F.linear(x[rows], w1[e]).split(inter, dim=-1)
            h = F.linear(F.silu(gate) * up, w2[e])
            out.index_add_(0, rows, h * topk_w[rows, slot, None])
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = super().forward(x)
        shared = self.shared_expert(x)
        return out + torch.sigmoid(self.shared_expert_gate(x)) * shared


class Qwen35DecoderLayer(nn.Module):
    """One layer: linear or full attention, then the MoE, each behind a zero-centred norm."""

    def __init__(self, config, layer_idx: int):
        super().__init__()
        kinds = layer_kinds(config)
        self.kind = kinds[layer_idx]
        if self.kind == FULL:
            self.self_attn = Qwen35GatedAttention(config, layer_idx,
                                                  kv_index=kinds[:layer_idx].count(FULL))
        else:
            self.linear_attn = Qwen35GatedDeltaNet(config, layer_idx,
                                                   state_index=kinds[:layer_idx].count(LINEAR))
        self.mlp = Qwen35SparseMoeBlock(config, layer_idx)
        eps = getattr(config, "rms_norm_eps", 1e-6)
        self.input_layernorm = ZeroCenteredRMSNorm(config.hidden_size, eps=eps)
        self.post_attention_layernorm = ZeroCenteredRMSNorm(config.hidden_size, eps=eps)

    def forward(self, hidden_states, residual, positions, kv_cache, slot_mapping, block_table,
                seq_lens, query_start_loc, num_decodes, num_prefills, rotary, max_seq_len,
                store, rows):
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        if self.kind == FULL:
            hidden_states = self.self_attn(hidden_states, positions, kv_cache, slot_mapping,
                                           block_table, seq_lens, query_start_loc,
                                           num_decodes, num_prefills, rotary, max_seq_len)
        else:
            hidden_states = self.linear_attn(hidden_states, store, rows)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        return self.mlp(hidden_states), residual


def rotary_dim_of(config) -> int:
    """Dims RoPE turns: ``head_dim * partial_rotary_factor`` (64 of 256 on Qwen3.6)."""
    head_dim = int(getattr(config, "head_dim", config.hidden_size // config.num_attention_heads))
    rp = getattr(config, "rope_parameters", None) or {}
    factor = rp.get("partial_rotary_factor") if isinstance(rp, dict) else None
    factor = factor if factor is not None else getattr(config, "partial_rotary_factor", 1.0)
    return int(head_dim * float(factor or 1.0))


def _check_rope(config) -> None:
    """Text-only positions make the three mRoPE sections turn by the same position, which is
    plain 1-D RoPE; anything but the default rope type is not built."""
    rp = getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None) or {}
    rope_type = rp.get("rope_type", rp.get("type", "default")) if isinstance(rp, dict) else "default"
    if rope_type not in ("default", "mrope"):
        raise NotImplementedError(f"Qwen3.5-MoE rope_type {rope_type!r} is not built")


# ----------------------------------------------------------------------------- model

class TndQwen3_5MoeForCausalLM(TndLlamaForCausalLM):
    """The Qwen3.5/3.6-MoE text tower on one GPU (see the module docstring).

    Embedding, final norm placement, lm_head, ``compute_logits`` and ``sample_indices`` are
    `TndLlamaForCausalLM`'s. The KV pool holds the full-attention layers only
    (``kv_pool_layers``); the linear layers' state lives in `LinearStateStore`."""

    #: The engine must hand out request slots (`GenerationModelRunner.needs_request_slots`).
    keeps_request_state = True
    #: Why prefix caching is off for this model (serve.py and llm.py read it).
    prefix_caching_refusal = (
        "the linear-attention layers keep a per-request state that a prefix-cache hit cannot "
        "restore: a request starting past position 0 would run from a zero state")

    def __init__(self, config):
        nn.Module.__init__(self)
        qwen3_5_moe_config_view(config)
        _check_rope(config)
        if _tp_geometry(config) is not None:
            raise RuntimeError("Qwen3.5-MoE under tensor parallelism is not built; serve it on "
                               "one GPU")
        self.config = config
        self.vocab_size = config.vocab_size
        self.hidden_size = config.hidden_size
        self.num_layers = config.num_hidden_layers
        self.tp = None
        self.num_heads = int(config.num_attention_heads)
        self.head_dim = int(getattr(config, "head_dim", self.hidden_size // self.num_heads))
        self.num_kv_heads = int(getattr(config, "num_key_value_heads", self.num_heads))
        self.kinds = layer_kinds(config)
        self.kv_pool_layers = self.kinds.count(FULL)
        self.num_linear_layers = self.kinds.count(LINEAR)
        self.embed_tokens = nn.Embedding(self.vocab_size, self.hidden_size)
        self.layers = nn.ModuleList([Qwen35DecoderLayer(config, i)
                                     for i in range(self.num_layers)])
        self.norm = ZeroCenteredRMSNorm(self.hidden_size, eps=getattr(config, "rms_norm_eps", 1e-6))
        self.lm_head = nn.Linear(self.hidden_size, self.vocab_size, bias=False)
        self.rotary = RotaryEmbedding(rotary_dim_of(config),
                                      int(getattr(config, "max_position_embeddings", 131072)),
                                      resolve_rope_theta(config))
        self._state: LinearStateStore | None = None

    def attach_tp_group(self, group) -> None:
        raise RuntimeError("Qwen3.5-MoE under tensor parallelism is not built")

    def kv_cache_spec(self, block_size: int, *, dtype, kv_dtype=None, num_kv_heads=None,
                      head_dim=None, num_layers=None, **_unused):
        """Keys and values of the full-attention layers in the block pool, and the linear
        layers' conv and recurrent state per request (`hybrid_linear_cache_spec`). FP8 KV is
        refused here, at runner start."""
        if kv_dtype is not None and kv_dtype not in (torch.float16, torch.bfloat16,
                                                     torch.float32):
            raise ValueError(
                "--kv-cache-dtype fp8_e4m3fn does not serve Qwen3.5/3.6-MoE: the pool holds the "
                "full-attention layers only and no parity test covers their calibrated fp8 "
                "scales. Serve it with --kv-cache-dtype auto.")
        return hybrid_linear_cache_spec(self.config, num_kv_heads=num_kv_heads or self.num_kv_heads,
                                        head_dim=head_dim or self.head_dim, dtype=dtype,
                                        kv_dtype=kv_dtype)

    def allocate_request_state(self, slots: int, device) -> LinearStateStore:
        """Allocate the linear layers' state for ``slots`` request slots (the runner's max
        batch size), once, before the KV pool is sized, so the sizing sees it as used."""
        cfg = self.config
        dtype = self.embed_tokens.weight.dtype
        if dtype not in (torch.float16, torch.bfloat16, torch.float32):
            dtype = torch.bfloat16
        # The start-up memory probe runs a two-prompt step whose rows take slots 0 and 1
        # (`req_indices`), so a one-row server still needs two.
        slots = max(int(slots), 2)
        need = slots * linear_state_bytes_per_request(cfg, torch.empty((), dtype=dtype).element_size())
        if str(device).startswith("cuda") and torch.cuda.is_available():
            free, _total = torch.cuda.mem_get_info(torch.device(device))
            if need > free:
                raise RuntimeError(
                    f"Qwen3.5-MoE: the linear-attention state for {slots} request slots needs "
                    f"{need / 2**30:.1f} GiB ({linear_state_bytes_per_request(cfg) / 2**20:.1f} "
                    f"MiB a slot) and the GPU has {free / 2**30:.1f} GiB free after the weights. "
                    "Lower --max-num-seqs, or let auto-config choose it (it prices the state per "
                    "row)")
        kd = int(cfg.linear_key_head_dim) * int(cfg.linear_num_key_heads)
        vd = int(cfg.linear_value_head_dim) * int(cfg.linear_num_value_heads)
        self._state = LinearStateStore(
            layers=self.num_linear_layers, slots=slots, conv_dim=2 * kd + vd,
            conv_k=int(cfg.linear_conv_kernel_dim), value_heads=int(cfg.linear_num_value_heads),
            key_dim=int(cfg.linear_key_head_dim), value_dim=int(cfg.linear_value_head_dim),
            conv_dtype=dtype, device=device)
        return self._state

    def step_transient_bytes(self, decode_rows: int, prefill_lens=(),
                             continuing_prefills: int = 0) -> int:
        """`step_transient_bytes` for this model's dtype and MoE tile (the start-up
        mixed-route pricer's budget)."""
        dtype = self.embed_tokens.weight.dtype
        T = int(decode_rows) + sum(int(x) for x in prefill_lens)
        cfg = self.config
        block_m = 1
        if self.embed_tokens.weight.is_cuda:
            from tnd.kernels.fused_moe_triton import get_default_config
            block_m = int(get_default_config(
                max(1, T), int(cfg.num_experts), int(cfg.moe_intermediate_size),
                int(cfg.hidden_size), int(cfg.num_experts_per_tok))["BLOCK_SIZE_M"])
        return step_transient_bytes(
            cfg, decode_rows=decode_rows, prefill_lens=prefill_lens,
            continuing_prefills=continuing_prefills,
            dtype_bytes=torch.empty((), dtype=dtype).element_size(),
            moe_block_m=block_m)["total"]

    def bind_request_slots(self, block_table, req_slots, starts=None, lens=None,
                           moved=None) -> None:
        """`GenerationModelRunner._bind_request_slots`: record each row's slot by its first
        KV block. ``starts`` / ``lens`` are not needed: a row starting at position 0 is reset
        in the forward."""
        if self._state is None:
            raise RuntimeError("Qwen3.5-MoE: bind_request_slots before allocate_request_state")
        self._state.bind(block_table, req_slots)

    def begin_served_step(self) -> None:
        """`GenerationModelRunner.forward` / `forward_launch` call this before anything in the
        step can allocate: the previous step's saved slots are no longer needed."""
        if self._state is not None:
            self._state.begin_step()

    def recover_after_oom(self) -> None:
        """`GenerationModelRunner.recover_after_oom`: a forward ran out of memory part-way.
        Put back the saved state of the prompt rows that continued one (decode rows need
        nothing: a layer that already ran keeps its state on the retry, `LinearStateStore`)."""
        if self._state is not None:
            with torch.inference_mode():
                self._state.restore()

    @torch.inference_mode()
    def forward(self, token_ids, positions, kv_cache, slot_mapping, block_table, seq_lens,
                query_start_loc, num_decodes, num_prefills, max_seq_len=0, *,
                return_hidden_states=False, skip_lm_head=False, spec_verify_mask=None,
                num_verify=0, sample_indices=None):
        if spec_verify_mask is not None:
            raise RuntimeError("Qwen3.5-MoE has no speculative-decoding verify path: the "
                               "linear layers cannot roll back rejected drafts")
        store = self._state
        if store is None:
            raise RuntimeError("Qwen3.5-MoE: allocate_request_state was not called")
        rows = StepRows(store, positions, slot_mapping, block_table, query_start_loc,
                        int(num_decodes), int(num_prefills))
        if rows.continuing:
            store.save(rows.continuing)
        hidden_states = self.embed_tokens(token_ids)
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(hidden_states, residual, positions, kv_cache,
                                            slot_mapping, block_table, seq_lens,
                                            query_start_loc, num_decodes, num_prefills,
                                            self.rotary, max_seq_len, store, rows)
        hidden_states, _ = self.norm(hidden_states, residual)
        if skip_lm_head:
            return None, hidden_states
        logits = self.compute_logits(
            hidden_states if sample_indices is None
            else hidden_states.index_select(0, sample_indices))
        if return_hidden_states:
            return logits, hidden_states
        return logits


def hybrid_linear_cache_spec(config, *, num_kv_heads: int, head_dim: int, dtype, kv_dtype=None):
    """The cache spec (`tnd.kv_spec.CacheSpec`): keys and values of the full-attention layers
    in the block pool (``blocks``), and the linear layers' conv state (model dtype) and
    recurrent state (fp32) per request (``requests``: 0 bytes per block). So
    `bytes_per_block`, the number every pool sizer divides by, counts the full layers only."""
    from tnd.kv_spec import FP32, CacheSpec, LaneSpec, dense_cache_spec
    kinds = layer_kinds(config)
    base = dense_cache_spec(num_layers=kinds.count(FULL), num_kv_heads=num_kv_heads,
                            head_dim=head_dim, dtype=dtype, kv_dtype=kv_dtype)
    conv_w = _conv_dim(config) * int(config.linear_conv_kernel_dim)
    ssm_w = (int(config.linear_num_value_heads) * int(config.linear_key_head_dim)
             * int(config.linear_value_head_dim))
    n_lin = kinds.count(LINEAR)
    state = (LaneSpec("linear_conv_state", n_lin, conv_w, space="requests", ratio=0,
                      fixed_entries=1, dtype=dtype),
             LaneSpec("linear_recurrent_state", n_lin, ssm_w, format=FP32, space="requests",
                      ratio=0, fixed_entries=1))
    return CacheSpec("dense", base.lanes + state)


def step_transient_bytes(config, *, decode_rows: int, prefill_lens=(),
                         continuing_prefills: int = 0, sampled_rows: int | None = None,
                         dtype_bytes: int = 2, moe_block_m: int = 1) -> dict:
    """Device bytes one eager forward of this model allocates on top of what is resident
    (weights, KV pool, `LinearStateStore`), counted from the code of this module, an upper
    bound by construction: every tensor a phase creates is counted live at once, and each
    phase's peak is the largest of its parts. the start-up mixed-route pricer
    (`GenerationModelRunner.price_mixed_routes`) reads it so that it never runs a step that
    cannot fit beside the grown KV pool.

    ``decode_rows``: one-token rows; ``prefill_lens``: the prompt rows' token counts;
    ``continuing_prefills``: prompt rows from a position > 0, whose slot state the model
    copies before the step (`LinearStateStore.save`); ``sampled_rows``: rows whose logits are
    computed (default: every row); ``moe_block_m``: the grouped GEMM's row tile
    (`fused_moe_triton.get_default_config`; 1 = the CPU path, which pads nothing).

    Returns the parts and ``total`` = saved + stream + the largest of (linear layer, full
    layer, MoE, logits): the layers run one after another, so their transients do not add.

    * ``stream``: the hidden states, the residual and the normed copy, ``3 T H`` in the model
      dtype.
    * ``linear`` (a Gated DeltaNet layer): its projections and fp32 output for every token,
      plus three phases that stay live together, because a phase's Python locals are freed
      only when the layer returns (and a prompt row's locals only when the next row
      rebinds them, so the two largest prompt rows count). Decode rows gather each row's conv window and fp32
      recurrent state out of the store; ``3 x rows x (Hv x Dk x Dv x 4)`` is the state's
      working set (the gathered state, the decayed state, the outer-product update), 2 MiB a
      row on Qwen3.6, so 113 decode rows hold 678 MiB per layer. The largest prompt row
      runs `chunk_gated_delta_rule`: about 12 fp32 ``[Hv, L, Dk]`` tensors and 4
      ``[Hv, L, chunk]`` decay tensors. The gated norm holds 5 fp32 ``[T, Hv x Dv]``.
    * ``full`` (a gated attention layer): the fused q/gate/k/v projection, fp32 q/k norms,
      the RoPE halves and the output, plus ``heads x L^2`` fp32 scores of the largest prompt
      row (the SDPA math path; FlashAttention needs none, so this over-counts there).
    * ``moe`` (every layer, 256 experts top-8 on Qwen3.6): the router logits ``T x E`` and
      their fp32 softmax, the aligner's padded index buffers ``(T k + E (block_m - 1))``, the
      grouped GEMM's three caches ``T k (2I + I + H)`` (the first is skipped when GEMM1 and
      SiLU are fused; counted anyway), the reduced output, and the shared expert.
    * ``logits``: ``sampled_rows x vocab`` in the model dtype and fp32.
    * ``saved``: ``continuing_prefills x`` the state of one slot (`linear_state_bytes_per_request`).
    """
    db, f = int(dtype_bytes), 4
    H = int(config.hidden_size)
    C, K = _conv_dim(config), int(config.linear_conv_kernel_dim)
    Hv, Dk = int(config.linear_num_value_heads), int(config.linear_key_head_dim)
    Dv = int(config.linear_value_head_dim)
    Vd = Hv * Dv
    Hq = int(config.num_attention_heads)
    hd = int(getattr(config, "head_dim", H // Hq))
    Hkv = int(getattr(config, "num_key_value_heads", Hq))
    E, k = int(config.num_experts), int(config.num_experts_per_tok)
    inter, ish = int(config.moe_intermediate_size), int(config.shared_expert_intermediate_size)
    vocab = int(config.vocab_size)
    lens = [int(x) for x in prefill_lens]
    D = int(decode_rows)
    T = D + sum(lens)
    L = max(lens, default=0)
    rows = D + len(lens)
    sampled = rows if sampled_rows is None else int(sampled_rows)
    state = Hv * Dk * Dv * f

    stream = 3 * T * H * db
    proj = T * (C + Vd) * db + 2 * T * Hv * f + T * Vd * f
    decode = D * (4 * C * K * db + 2 * C * K * f + C * (f + db) + 8 * Hv * Dk * f + 3 * state)
    def one_row(n):
        n_p = -(-n // DELTA_CHUNK) * DELTA_CHUNK
        return (3 * C * (K + n) * db + 2 * C * n * db + 4 * n * Hv * Dk * f
                + 4 * n * Hv * Dv * f + 6 * Hv * n_p * (Dk + Dv) * f
                + 4 * Hv * n_p * DELTA_CHUNK * f + 2 * state)
    two = sorted(lens, reverse=True)[:2]
    prefill = sum(one_row(n) for n in two)
    norm = 5 * T * Vd * f
    linear = proj + decode + prefill + norm
    full = (T * (2 * Hq + 2 * Hkv) * hd * db + 2 * T * (Hq + Hkv) * hd * f
            + 2 * T * (Hq + Hkv) * hd * db + 2 * T * Hq * hd * db + Hq * L * L * f)
    moe = (T * E * (db + 2 * f) + T * k * 12 + 2 * (T * k + E * (max(1, int(moe_block_m)) - 1)) * 4
           + T * k * (2 * inter + inter + H) * db + T * H * db + T * (3 * ish + 3 * H) * db)
    logits = sampled * vocab * (db + f)
    saved = int(continuing_prefills) * linear_state_bytes_per_request(config, db)
    total = saved + stream + max(linear, full, moe, logits)
    return dict(stream=stream, linear=linear, linear_decode=decode, linear_prefill=prefill,
                full=full, moe=moe, logits=logits, saved=saved, total=total)


def state_budget_line(config, rows: int) -> str:
    """One log line: what the linear state costs at ``rows`` request slots."""
    per = linear_state_bytes_per_request(config)
    return (f"linear-attention state: {layer_kinds(config).count(LINEAR)} layers, "
            f"{per / 2**20:.1f} MiB per request slot, {rows} slots = "
            f"{rows * per / 2**30:.2f} GiB (held outside the KV block pool)")


__all__ = [
    "WRAPPER_ARCH", "TEXT_ARCH", "layer_kinds", "is_hybrid_config", "unwrap_text_config",
    "linear_state_bytes_per_request", "full_attention_layers", "TndQwen3_5MoeForCausalLM",
    "LinearStateStore", "chunk_gated_delta_rule", "state_budget_line", "hybrid_linear_cache_spec",
    "step_transient_bytes",
]
