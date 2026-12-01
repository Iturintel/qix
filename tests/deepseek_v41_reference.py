"""Load the vendored DeepSeek-V4.1 reference model (``tests/reference/deepseek_v41``)
as a CPU oracle, and build a small configuration of it.

Not a test module (no ``test_`` prefix). Tests import ``load_reference`` and
``tiny_reference``.

The reference's ``model.py`` imports its siblings by bare name (``from kernel
import ...``, ``from engram import ...``). The loader puts those four modules in
``sys.modules`` only while ``model.py`` executes, then restores whatever was
there. So a later ``import kernel`` anywhere else is unaffected.
"""
from __future__ import annotations

import functools
import importlib.util
import os
import sys
import types

_HERE = os.path.dirname(os.path.abspath(__file__))
REF_DIR = os.path.join(_HERE, "reference", "deepseek_v41")
_SIBLINGS = ("kernel", "engram", "image_processor", "vision")

sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))


def _exec(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@functools.lru_cache(maxsize=1)
def load_reference() -> types.ModuleType:
    """The reference ``model`` module, with its ``engram`` module as ``.engram_mod``."""
    saved = {n: sys.modules.get(n) for n in _SIBLINGS}
    try:
        sib = {}
        for n in _SIBLINGS:
            sib[n] = _exec(n, os.path.join(REF_DIR, n + ".py"))
            sys.modules[n] = sib[n]
        model = _exec("tnd_reference_deepseek_v41_model", os.path.join(REF_DIR, "model.py"))
    finally:
        for n, m in saved.items():
            if m is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = m
    model.engram_mod = sib["engram"]
    return model


# A small V4.1 with every role the real one has: a window-only layer, a ratio-2
# KV source that also indexes, a ratio-2 reader, a ratio-1 KV source that also
# picks candidate blocks, a ratio-1 reader, a ratio-1 index source that picks
# inside the candidates, one Engram layer, one DSpark stage.
TINY = dict(
    max_batch_size=2, max_seq_len=256, dtype="bf16", expert_dtype=None, temperature=0,
    vocab_size=512, dim=128, moe_inter_dim=128, n_layers=6, n_mtp_layers=1,
    n_heads=4, n_routed_experts=8, n_shared_experts=1, n_activated_experts=2,
    score_func="sqrtsoftplus", route_scale=1.5, swiglu_limit=10.0,
    q_lora_rank=64, head_dim=64, rope_head_dim=16, o_groups=2, o_lora_rank=32,
    window_size=8, compress_ratios=(0, 2, 2, 1, 1, 1, 0),
    kv_source_layers=(1, 3), index_source_layers=(1, 3, 5),
    compress_rope_theta=160000.0, original_seq_len=64, rope_theta=10000.0,
    rope_factor=4, beta_fast=32, beta_slow=1,
    index_n_heads=4, index_head_dim=32, index_topk=4,
    candidate_source_layer=3, candidate_topk_blocks=2, candidate_block_size=2,
    hc_mult=4, hc_sinkhorn_iters=20, hc_eps=1e-6,
    engram_layer_ids=(1,), engram_num_embeddings=(420,), engram_max_ngram_size=3,
    engram_vocab_size=100, engram_n_heads=2, engram_head_dim=32, engram_pad_id=2,
    engram_compressed_vocab_size=512,
    vision_n_layers=0,
    dspark_block_size=3, dspark_noise_token_id=7, dspark_target_layer_ids=(4, 5),
    dspark_markov_rank=16, dspark_n_routed_experts=4, dspark_n_activated_experts=2,
)

# ModelArgs name -> config.json (Hugging Face) name, for building the same
# configuration through tnd.models.deepseek_v41.V41Config.
_HF_NAMES = {
    "dim": "hidden_size", "moe_inter_dim": "moe_intermediate_size",
    "n_layers": "num_hidden_layers", "n_mtp_layers": "num_nextn_predict_layers",
    "n_heads": "num_attention_heads", "n_activated_experts": "num_experts_per_tok",
    "score_func": "scoring_func", "route_scale": "routed_scaling_factor",
    "rope_head_dim": "qk_rope_head_dim", "norm_eps": "rms_norm_eps",
    "window_size": "sliding_window", "kv_source_layers": "kv_source_layer_ids",
    "index_source_layers": "index_source_layer_ids",
    "candidate_source_layer": "candidate_source_layer_id",
    "engram_pad_id": "engram_pad_token_id",
    "dspark_n_activated_experts": "dspark_num_experts_per_tok",
}


def tiny_hf_config(**over) -> dict:
    """``TINY`` as a ``config.json`` dict, for ``V41Config.from_dict``."""
    args = {**TINY, **over}
    text = {}
    for k, v in args.items():
        if k in ("max_batch_size", "max_seq_len", "dtype", "expert_dtype", "vision_n_layers",
                 "original_seq_len", "rope_factor", "beta_fast", "beta_slow", "temperature"):
            continue
        text[_HF_NAMES.get(k, k)] = list(v) if isinstance(v, tuple) else v
    text["num_key_value_heads"] = 1
    text["rms_norm_eps"] = 1e-20
    text["rope_scaling"] = {"type": "yarn", "factor": args["rope_factor"],
                            "beta_fast": args["beta_fast"], "beta_slow": args["beta_slow"],
                            "original_max_position_embeddings": args["original_seq_len"]}
    return {"model_type": "deepseek_v41", "architectures": ["DeepseekV41ForCausalLM"],
            "text_config": text}


def tiny_reference(seed: int = 0, **over):
    """A reference ``Transformer`` built from ``TINY`` with seeded bf16 weights.

    Returns ``(model_module, args, transformer)``. Engram's token map is the
    identity (raw ids are their own compressed ids), so no tokenizer is needed.
    Torch's default dtype is bf16 only while the model is built.
    """
    import torch

    model = load_reference()
    args = model.ModelArgs(**{**TINY, **over})
    eng = model.engram_mod
    real_map = eng.build_compressed_token_map
    eng.build_compressed_token_map = lambda _tok: (list(range(args.vocab_size)), args.vocab_size)
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        torch.manual_seed(seed)
        tr = model.Transformer(args)
    finally:
        torch.set_default_dtype(prev)
        eng.build_compressed_token_map = real_map
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in tr.named_parameters():
            if p.dtype == torch.float8_e8m0fnu:
                p.copy_(torch.ones(p.shape).to(p.dtype))
            elif name.endswith("norm.weight"):
                p.fill_(1.0)
            elif p.dtype == torch.float8_e4m3fn:
                p.copy_((torch.randn(p.shape, generator=g) * 0.5).to(p.dtype))
            else:
                p.copy_((torch.randn(p.shape, generator=g) * 0.05).to(p.dtype))
    return model, args, tr
