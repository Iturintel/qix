"""Model registry for TND inference engine."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch.nn as nn

# Architecture name → (module_path, class_name)
_MODEL_REGISTRY: dict[str, tuple[str, str]] = {
    "LlamaForCausalLM": ("tnd.models.llama", "TndLlamaForCausalLM"),
    "MistralForCausalLM": ("tnd.models.llama", "TndLlamaForCausalLM"),
    "CodeLlamaForCausalLM": ("tnd.models.llama", "TndLlamaForCausalLM"),
    "Qwen2ForCausalLM": ("tnd.models.llama", "TndLlamaForCausalLM"),
    # Qwen3 dense: the Llama class plus an RMSNorm over head_dim on q and k (H4).
    "Qwen3ForCausalLM": ("tnd.models.llama", "TndLlamaForCausalLM"),
    # Qwen3-MoE (30B-A3B, 235B-A22B): Qwen3 attention + DeepseekMoE's softmax top-k expert block
    # (Hopper gpt-oss / Qwen3-MoE plan, step G8a).
    "Qwen3MoeForCausalLM": ("tnd.models.qwen3_moe", "TndQwen3MoeForCausalLM"),
    # Qwen3.5-MoE / Qwen3.6-MoE (Qwen3.6-35B-A3B): Gated DeltaNet linear-attention layers
    # interleaved 3:1 with gated full-attention layers, 256 experts plus a gated shared expert.
    # The text tower; the multimodal wrapper below unwraps to it
    #.
    "Qwen3_5MoeForCausalLM": ("tnd.models.qwen3_x_moe", "TndQwen3XMoeForCausalLM"),
    "Qwen3_5MoeForConditionalGeneration": ("tnd.models.qwen3_x_moe", "TndQwen3XMoeForCausalLM"),
    # DeepSeek-V2 / V2-Lite / V3 / R1 — Multi-head Latent Attention (MLA).
    "DeepseekV2ForCausalLM": ("tnd.models.deepseek", "TndDeepseekV2ForCausalLM"),
    "DeepseekV3ForCausalLM": ("tnd.models.deepseek", "TndDeepseekV2ForCausalLM"),
    # DeepSeek-V4 (V4-Flash / V4-Pro) — NOT an MLA variant. Compressed Sparse
    # Attention + Heavily Compressed Attention + lightning indexer + mHC
    # hyper-connections, with per-layer compress_ratios. Servable single-GPU
    # since 2026-09-09 (__new__ builds a real V4ForCausalLM); a checkpoint
    # whose config still asks for an unbuilt capability gets an itemised
    # account of what is missing instead of a bare "unsupported architecture".
    "DeepseekV4ForCausalLM": ("tnd.models.deepseek_v4", "TndDeepseekV4ForCausalLM"),
    # DeepSeek-V4.1 (V4.1-Flash) — a new architecture, not V4 with new weights:
    # compressed KV computed by a few source layers and shared by the rest, a
    # two-level indexer, Engram lookup tables. Registered so the refusal lists
    # what is missing; listed in REFUSING_ARCHITECTURES until it is built.
    "DeepseekV41ForCausalLM": ("tnd.models.deepseek_v41", "TndDeepseekV41ForCausalLM"),
    # GLM-5.2 (glm_moe_dsa) — DeepSeek-V3.2-family MLA + sigmoid/noaux_tc MoE.
    # The DSA indexer and MTP layer have no target modules; the loader skips
    # them with an explicit count and attention runs full over the MLA cache.
    "GlmMoeDsaForCausalLM": ("tnd.models.deepseek", "TndDeepseekV2ForCausalLM"),
    # GLM-Edge (glm, chatglm-arch) — Llama-family-compatible dense model:
    # GQA 6/24, standard RMSNorm + SwiGLU MLP, rope_theta=10000, head_dim=128,
    # partial_rotary_factor=1.0, attention_bias=False. Same forward contract as
    # Qwen2 (also mapped to TndLlamaForCausalLM).
    "GlmForCausalLM": ("tnd.models.llama", "TndLlamaForCausalLM"),
    # gpt-oss-20b / gpt-oss-120b: the Llama attention block with a learned sink per head and a
    # 128-token window on the even layers, and 32 / 128 MXFP4 experts on the sm_90 grouped GEMM
    # (gpt-oss MoE block, step G1a). H100 / H200 only.
    "GptOssForCausalLM": ("tnd.models.gpt_oss", "TndGptOssForCausalLM"),
    # BERT-family encoders for embedding workloads (BGE, all-MiniLM, gte-base,
    # snowflake-arctic, etc.). RoBERTa shares the BERT architecture in HF.
    "BertModel": ("tnd.models.bert", "TndBertModel"),
    "BertForMaskedLM": ("tnd.models.bert", "TndBertModel"),
    "RobertaModel": ("tnd.models.bert", "TndBertModel"),
    "XLMRobertaModel": ("tnd.models.bert", "TndBertModel"),
    # Kimi-K2.5 / K2.7 (kimi_k25) — a multimodal WRAPPER, not a transformer.
    # Its text tower is a DeepseekV3 we already serve, nested under
    # `language_model.` beside vision_tower/mm_projector, with routed experts
    # in compressed-tensors pack-quantized int4. TndKimiK25ForCausalLM.__new__
    # returns the text tower; see WRAPPER_ARCHITECTURES below and
    # tnd/models/kimi_k25.py.
    "KimiK25ForConditionalGeneration": (
        "tnd.models.kimi_k25", "TndKimiK25ForCausalLM",
    ),
}

# Architectures that are a CONTAINER around a text tower rather than a
# transformer of their own. The value resolves to a callable
# `unwrap(config) -> TextTowerUnwrap`, giving the loader the sub-config to
# build from, the tensor prefix to strip, and the towers to drop.
#
# The loader must unwrap EARLY, before get_model_class: a dozen consumers (TP
# geometry, EP expert shard, dtype resolution, KV-cache sizing, weight tying)
# read the config object and not the model, so unwrapping inside the model
# class alone would leave all of them reading the wrapper's empty top level.
_WRAPPER_ARCHITECTURES: dict[str, tuple[str, str]] = {
    "KimiK25ForConditionalGeneration": (
        "tnd.models.kimi_k25", "unwrap_text_config",
    ),
    # Qwen3.5/3.6-MoE: text tower under `model.language_model.`, vision tower and MTP layer
    # dropped with a count.
    "Qwen3_5MoeForConditionalGeneration": (
        "tnd.models.qwen3_x_moe", "unwrap_text_config",
    ),
}

WRAPPER_ARCHITECTURES = frozenset(_WRAPPER_ARCHITECTURES)

# Architectures that are REGISTERED but whose class refuses at construction.
# They are in the registry so a checkout of that checkpoint gets an accurate,
# itemised account of what is missing instead of a bare "unsupported
# architecture" — but nothing may advertise them as servable. Anything deriving
# a "TND can run this" set from _MODEL_REGISTRY must subtract this one.
#
# DeepseekV4ForCausalLM graduated OUT of this set on 2026-09-09:
# TndDeepseekV4ForCausalLM.__new__ constructs a real V4ForCausalLM for a
# verified checkpoint and raises only on hard-missing capabilities (a
# per-checkpoint refusal, not an architecture-wide one), so V4 is servable
# single-GPU and belongs in SUPPORTED_ARCHITECTURES.
#
# KimiK25ForConditionalGeneration joined it on 2026-09-22 and graduated OUT on
# 2026-09-23: the wrapper is unwrapped by WRAPPER_ARCHITECTURES and the
# compressed-tensors pack-quantized int4 experts are read by
# tnd.quant.compressed_tensors into tnd.kernels.int4_moe_quant. Its remaining
# refusals are per-CHECKPOINT (an unimplemented text tower, an asymmetric or
# non-pack-quantized expert format) and are raised by unwrap_text_config, not
# by membership here.
#
# DeepseekV41ForCausalLM joined it on 2026-10-11: V4.1-Flash is recognised
# and refused with the list of what is missing
# (tnd.models.deepseek_v41.missing_capabilities), until the V4.1-Flash model
# port lands.
REFUSING_ARCHITECTURES = frozenset({"DeepseekV41ForCausalLM"})

# Architectures whose every forward step runs Triton kernels, with no torch path
# for most of them (the V4 index, compress, mHC and MoE kernels have no twin:
# python/tnd/kernels/v4_*.py). On a GPU whose bundled Triton ptxas cannot target
# it and no other ptxas is usable (tnd/triton_toolchain.py), these refuse before
# the weights load instead of dying at the first forward. Other architectures
# either do not need Triton on that GPU or fall back to torch (models/llama.py
# _try_triton); that list is UNMEASURED on sm_103 beyond the V4 family.
TRITON_REQUIRED_ARCHITECTURES = frozenset({"DeepseekV4ForCausalLM", "DeepseekV41ForCausalLM"})

SUPPORTED_ARCHITECTURES = [
    a for a in _MODEL_REGISTRY if a not in REFUSING_ARCHITECTURES
]

# Every architecture the registry can resolve, servable or refusing. Use this
# only when you mean "has an entry", never when you mean "can be served".
REGISTERED_ARCHITECTURES = list(_MODEL_REGISTRY.keys())


def get_model_class(architecture: str) -> type[nn.Module]:
    """Get the TND model class for a HuggingFace architecture name."""
    if architecture not in _MODEL_REGISTRY:
        raise ValueError(
            f"Unsupported architecture: {architecture}. "
            f"Supported: {SUPPORTED_ARCHITECTURES}"
        )
    from tnd import triton_toolchain
    # Logs the ptxas line if logging was not set up when `import tnd` decided it.
    triton_toolchain.report()
    # One line: whether torch's run-time compiler (NVRTC) can target this GPU
    # (tnd/nvrtc_toolchain.py). A log line only; it refuses nothing.
    from tnd import nvrtc_toolchain
    nvrtc_toolchain.report()
    # One line: the CUDA runtime, cuBLASLt and driver this process runs on, and the
    # nvcc that built the core library (tnd/cuda_runtime_report.py). Refuses nothing.
    from tnd import cuda_runtime_report
    cuda_runtime_report.report()
    if architecture in ("DeepseekV4ForCausalLM", "DeepseekV41ForCausalLM"):
        from tnd import flashinfer_toolchain
        # V4's default route loads FlashInfer modules. With no nvcc, refuse a start
        # that would have to compile them, and make a single missing kernel fail by
        # name at first use (tnd.flashinfer_toolchain.startup_check). Other models
        # run the check where they attach a FlashInfer runner (model_runner_base).
        flashinfer_toolchain.require_kernels()
        # One line per FlashInfer module V4's default route loads: does this GPU
        # have a kernel image in it (tnd.flashinfer_toolchain).
        flashinfer_toolchain.report()
    if architecture in TRITON_REQUIRED_ARCHITECTURES:
        triton_toolchain.require_for(architecture)
    # Every model samples with Triton kernels (tnd/kernels/argmax_rows.py): refuse when the host
    # cannot build Triton's C launcher, instead of dying on the first request.
    triton_toolchain.require_launcher()
    # A refusing entry resolves to a class that raises with the details; that is
    # the point of registering it, so do not short-circuit here.
    module_path, class_name = _MODEL_REGISTRY[architecture]
    import importlib
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


def get_text_tower_unwrap(architecture: str):
    """Unwrap callable for a wrapper architecture, or None for a plain one.

    Returning None is the common case and means "this config is already the
    text config". Callers must not treat None as an error.
    """
    entry = _WRAPPER_ARCHITECTURES.get(architecture)
    if entry is None:
        return None
    module_path, fn_name = entry
    import importlib
    module = importlib.import_module(module_path)
    return getattr(module, fn_name)
