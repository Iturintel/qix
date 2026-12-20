"""Qwen3-MoE (Qwen3-30B-A3B, Qwen3-235B-A22B) on parts the tree already has.

Plan: the 2026-11-15 Hopper gpt-oss / Qwen3-MoE plan, §4 G8 (steps G8a-1 to G8a-3).

A Qwen3-MoE layer is Qwen3's dense attention (grouped queries, an RMSNorm over `head_dim` on every
q and k head before RoPE, no bias) followed by a sparse expert block:

- the router is one `[hidden, num_experts]` Linear; the scores are a float32 softmax over all
  experts; the top `num_experts_per_tok` are kept and, when `norm_topk_prob` is true, divided by
  their sum (Hugging Face `Qwen3MoeSparseMoeBlock`);
- each expert is a gated SiLU MLP of width `moe_intermediate_size`;
- there is no shared expert.

That is DeepSeek-V2-Lite's routing (`scoring_func="softmax"`, `topk_method="greedy"`) with zero
shared experts, so the expert block is `DeepseekMoE` unchanged. On CUDA it runs the
graph-capturable Triton grouped GEMM (`tnd.kernels.fused_moe_triton.fused_experts`); on a CPU the
per-expert loop. The checkpoint keys (`mlp.gate.weight`, `mlp.experts.N.{gate,up,down}_proj.weight`)
are the ones `model_loader` already maps for DeepSeek, including the expert-parallel shard.

What this module adds is the config view (`qwen3_moe_config_view`), the per-layer sparse rule
(`is_sparse_layer`), the decoder layer and the model class.

Not built, and refused rather than run wrong. At construction: tensor parallelism, Qwen3's
sliding-window option, shared experts (Qwen2-MoE), and FP8 checkpoints whose block is not
128 x 128. On speculative verify: an unprepared or absent paged-prefill runner, FP8 KV cache,
or verify rows outside the prefill segment (`Qwen3MoeDecoderLayer.forward`).
"""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn as nn

from tnd.models.deepseek import DeepseekMoE
from tnd.models.llama import (
    LlamaAttention,
    LlamaDecoderLayer,
    LlamaMLP,
    RMSNorm,
    TndLlamaForCausalLM,
    _tp_geometry,
)


def _quant_field(qc: Any, name: str):
    if qc is None:
        return None
    if isinstance(qc, dict):
        return qc.get(name)
    return getattr(qc, name, None)


def qwen3_moe_config_view(config) -> Any:
    """Give a Qwen3-MoE config the field names `DeepseekMoE` and the loader read.

    Sets, in place and only when absent: `n_routed_experts = num_experts`, `n_shared_experts = 0`,
    `scoring_func = "softmax"`, `topk_method = "greedy"`, `n_group = 1`,
    `routed_scaling_factor = 1.0`. `norm_topk_prob` stays as the checkpoint wrote it (Hugging
    Face's default is false). In place, because `model_loader` reads `config.n_routed_experts`
    from the same object to cut the expert-parallel shard after the model is built.

    Refuses what this class does not build: a sliding window, a shared expert, and an FP8 block
    other than 128 x 128.
    """
    num_experts = int(getattr(config, "num_experts", 0) or 0)
    if num_experts <= 0:
        raise ValueError("Qwen3-MoE config has no `num_experts`; it is not a mixture-of-experts "
                         "checkpoint")
    if bool(getattr(config, "use_sliding_window", False)):
        raise NotImplementedError("Qwen3-MoE with `use_sliding_window: true` is not built; every "
                                  "released Qwen3-MoE checkpoint sets it false")
    if int(getattr(config, "shared_expert_intermediate_size", 0) or 0) > 0:
        raise NotImplementedError("a shared expert (`shared_expert_intermediate_size` > 0) is "
                                  "Qwen2-MoE, not Qwen3-MoE, and is not built")
    qc = getattr(config, "quantization_config", None)
    if str(_quant_field(qc, "quant_method") or "").lower() == "fp8":
        block = _quant_field(qc, "weight_block_size")
        if block is None or [int(b) for b in block] != [128, 128]:
            raise NotImplementedError(
                f"Qwen3-MoE FP8 with weight_block_size={block!r} is not built; the loader reads "
                "128 x 128 blocks (Qwen3-235B-A22B-FP8, Qwen3-30B-A3B-FP8)")
    defaults = dict(n_routed_experts=num_experts, n_shared_experts=0, scoring_func="softmax",
                    topk_method="greedy", n_group=1, routed_scaling_factor=1.0)
    for name, value in defaults.items():
        if getattr(config, name, None) is None:
            setattr(config, name, value)
    if int(config.n_routed_experts) != num_experts:
        raise ValueError(f"n_routed_experts={config.n_routed_experts} disagrees with "
                         f"num_experts={num_experts}")
    return config


def is_sparse_layer(config, layer_idx: int) -> bool:
    """Hugging Face's rule (`Qwen3MoeDecoderLayer.__init__`): a layer is sparse when it is not in
    `mlp_only_layers`, the model has experts, and `(layer_idx + 1) % decoder_sparse_step == 0`."""
    mlp_only = set(int(i) for i in (getattr(config, "mlp_only_layers", None) or ()))
    step = int(getattr(config, "decoder_sparse_step", 1) or 1)
    num_experts = int(getattr(config, "num_experts", 0) or 0)
    return layer_idx not in mlp_only and num_experts > 0 and (layer_idx + 1) % step == 0


class Qwen3MoeDecoderLayer(LlamaDecoderLayer):
    """`LlamaDecoderLayer`'s residual threading around Qwen3 attention and either `DeepseekMoE`
    (sparse layers) or `LlamaMLP` (the layers `is_sparse_layer` leaves dense)."""

    def __init__(self, config, layer_idx: int):
        nn.Module.__init__(self)
        self.self_attn = LlamaAttention(config, layer_idx)
        self.is_sparse = is_sparse_layer(config, layer_idx)
        self.mlp = DeepseekMoE(config, layer_idx) if self.is_sparse else LlamaMLP(config)
        eps = getattr(config, "rms_norm_eps", 1e-6)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=eps)

    def forward(self, hidden_states, residual, positions, kv_cache, slot_mapping, block_table,
                seq_lens, query_start_loc, num_decodes, num_prefills, rotary, max_seq_len=0,
                spec_verify_mask=None, num_verify=0, verify_split_plan=None):
        if spec_verify_mask is not None:
            if int(num_verify) <= 0:
                raise RuntimeError(
                    "Qwen3-MoE speculative verify received spec_verify_mask with "
                    f"num_verify={num_verify}; pass num_verify > 0 or spec_verify_mask=None"
                )
            if int(num_prefills) <= 0:
                raise RuntimeError(
                    "Qwen3-MoE speculative verify requires verify rows in the prefill segment "
                    f"(num_verify={num_verify}, num_prefills={num_prefills})"
                )
            if getattr(kv_cache, "dtype", None) is torch.float8_e4m3fn:
                raise RuntimeError(
                    "Qwen3-MoE speculative verify does not support fp8_e4m3fn KV cache"
                )
            prefill_runner = getattr(kv_cache, "_flashinfer_prefill_runner", None)
            if prefill_runner is None or not getattr(prefill_runner, "_plan_valid", False):
                raise RuntimeError(
                    "Qwen3-MoE speculative verify requires a prepared paged-prefill runner on "
                    "kv_cache (_flashinfer_prefill_runner._plan_valid); refusing prefix-blind "
                    "fallback"
                )
        return super().forward(hidden_states, residual, positions, kv_cache, slot_mapping,
                               block_table, seq_lens, query_start_loc, num_decodes, num_prefills,
                               rotary, max_seq_len, spec_verify_mask, num_verify,
                               verify_split_plan=verify_split_plan)


class TndQwen3MoeForCausalLM(TndLlamaForCausalLM):
    """Qwen3-MoE on one GPU, or one expert-parallel group (`TND_EP_WORLD_SIZE`, set by auto-config).

    Embedding, RoPE, final norm, lm_head, KV spec and decode CUDA graphs are
    `TndLlamaForCausalLM`'s. Tensor parallelism is refused: the planner never picks it for this
    model (`csrc/serve_auto/profiles/moe-hopper.json`), and the q/k norm and expert stacks have
    no tested shard.
    """

    _decoder_layer_cls = Qwen3MoeDecoderLayer

    def __init__(self, config):
        qwen3_moe_config_view(config)
        if _tp_geometry(config) is not None:
            raise RuntimeError("Qwen3-MoE under tensor parallelism is not built; serve it on one "
                               "GPU, as replicas, or as one expert-parallel group")
        super().__init__(config)

    def attach_tp_group(self, group) -> None:
        raise RuntimeError("Qwen3-MoE under tensor parallelism is not built (see the class docstring)")

    def forward(self, token_ids, positions, kv_cache, slot_mapping, *args, **kwargs):
        """`TndLlamaForCausalLM.forward`, with `slot_mapping` cast to int32 once per step.

        `write_kv_cache` takes int32 slots. The decode CUDA graph hands the model its int64
        mirror (`cuda_graph.py` `_long_slot_mapping`), so every layer cast it again: 48 copy
        kernels per Qwen3-30B-A3B step inside the graph, now 1. The values are the ones each
        layer cast before, so the KV writes are identical. `TND_SLOT_I32_ONCE=0` is the
        GPU A/B arm that restores the per-layer cast."""
        if (_slot_i32_once() and slot_mapping.is_cuda
                and slot_mapping.dtype != torch.int32):
            slot_mapping = slot_mapping.to(torch.int32)
        return super().forward(token_ids, positions, kv_cache, slot_mapping, *args, **kwargs)


def _slot_i32_once() -> bool:
    """On unless `TND_SLOT_I32_ONCE=0` (the A/B override; read per call, it is one dict
    lookup outside the graph)."""
    return os.environ.get("TND_SLOT_I32_ONCE", "1") != "0"
