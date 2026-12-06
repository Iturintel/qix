"""DeepSeek-V4.1 (``DeepseekV41ForCausalLM``): its config, what each layer does,
and a precise refusal until TND can serve it.

V4.1-Flash is not V4-Flash with new weights. In V4-Flash every compressed layer
computes its own compressed KV. In V4.1 only a few "source" layers compute it and
the layers after them read the same cache; the indexer is shared the same way and
gains a first level that picks whole blocks; two layers add an n-gram lookup table
(Engram). The roles are fixed by the config, and ``layer_roles`` works them out.

Everything here reads ``config.json`` as a plain dict. Nothing needs torch or a
transformers release that knows ``deepseek_v41`` (5.18 does not), so the refusal
fires before any weight is downloaded.

Field semantics are taken from the code shipped with the checkpoint
(``inference/model.py`` and ``inference/engram.py`` in
``deepseek-ai/DeepSeek-V4.1-Flash``). ``ModelArgs`` there uses its own field names
(``dim``, ``kv_source_layers``); ``config.json`` uses the Hugging Face names
(``hidden_size``, ``kv_source_layer_ids``). ``V41Config`` keeps the reference names
so the model code can be compared with the reference line by line.

Part of the V4.1-Flash model port.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Mapping

__all__ = [
    "ARCHITECTURE",
    "MODEL_TYPE",
    "LayerRole",
    "TndDeepseekV41ForCausalLM",
    "V41Config",
    "is_deepseek_v4",
    "is_deepseek_v41",
    "layer_roles",
    "missing_capabilities",
    "refuse_deepseek_v41",
    "refuse_deepseek_v41_dir",
]

MODEL_TYPE = "deepseek_v41"
ARCHITECTURE = "DeepseekV41ForCausalLM"
PLAN = ""  # the port's plan; this repository's own builds name it in the refusal
# TND_V41_SERVE=1 serves V4.1 through tnd.models.deepseek_v41_serve instead of
# refusing it (V4.1 serving, Phase B).
SERVE_ENV = "TND_V41_SERVE"


def serve_enabled(env: Mapping[str, str] | None = None) -> bool:
    """True when ``TND_V41_SERVE=1``. Off by default: V4.1 is refused."""
    return (os.environ if env is None else env).get(SERVE_ENV, "0") == "1"


def _archs(architectures: Any) -> list[str]:
    return [str(a) for a in (architectures or [])]


def is_deepseek_v41(model_type: str | None, architectures: Any = None) -> bool:
    """True when ``model_type`` or ``architectures`` names DeepSeek-V4.1."""
    mt = str(model_type or "").lower()
    return mt in (MODEL_TYPE, MODEL_TYPE + "_text") or ARCHITECTURE in _archs(architectures)


def is_deepseek_v4(model_type: str | None, architectures: Any = None) -> bool:
    """True for DeepSeek-V4 (V4-Flash, V4-Pro), False for V4.1.

    The checks this replaces were ``model_type.startswith("deepseek_v4")`` and
    ``"V4" in architecture``. Both also match ``deepseek_v41`` and
    ``DeepseekV41ForCausalLM``, so a V4.1 config would get V4's indexer policy and
    V4's 128-token block size. V4.1 has neither V4's ratios nor its layer layout.
    """
    if is_deepseek_v41(model_type, architectures):
        return False
    mt = str(model_type or "").lower()
    return mt.startswith("deepseek_v4") or any("V4" in a for a in _archs(architectures))


# Hugging Face name in config.json -> reference ModelArgs name.
_RENAMES = {
    "hidden_size": "dim",
    "moe_intermediate_size": "moe_inter_dim",
    "num_hidden_layers": "n_layers",
    "num_nextn_predict_layers": "n_mtp_layers",
    "num_attention_heads": "n_heads",
    "num_experts_per_tok": "n_activated_experts",
    "scoring_func": "score_func",
    "routed_scaling_factor": "route_scale",
    "qk_rope_head_dim": "rope_head_dim",
    "rms_norm_eps": "norm_eps",
    "sliding_window": "window_size",
    "kv_source_layer_ids": "kv_source_layers",
    "index_source_layer_ids": "index_source_layers",
    "candidate_source_layer_id": "candidate_source_layer",
    "engram_pad_token_id": "engram_pad_id",
    "dspark_num_experts_per_tok": "dspark_n_activated_experts",
}

_INT_FIELDS = (
    "vocab_size", "dim", "moe_inter_dim", "n_layers", "n_mtp_layers", "n_heads",
    "n_routed_experts", "n_shared_experts", "n_activated_experts", "q_lora_rank",
    "head_dim", "rope_head_dim", "o_groups", "o_lora_rank", "window_size",
    "index_n_heads", "index_head_dim", "index_topk", "candidate_source_layer",
    "candidate_topk_blocks", "candidate_block_size", "hc_mult", "hc_sinkhorn_iters",
    "engram_max_ngram_size", "engram_vocab_size", "engram_n_heads", "engram_head_dim",
    "engram_pad_id", "engram_compressed_vocab_size", "dspark_block_size",
    "dspark_noise_token_id", "dspark_markov_rank", "dspark_n_routed_experts",
    "dspark_n_activated_experts", "num_key_value_heads",
)
_FLOAT_FIELDS = ("route_scale", "swiglu_limit", "norm_eps", "rope_theta",
                 "compress_rope_theta", "hc_eps")
_TUPLE_FIELDS = ("compress_ratios", "kv_source_layers", "index_source_layers",
                 "engram_layer_ids", "engram_num_embeddings", "dspark_target_layer_ids")
_STR_FIELDS = ("score_func",)
# Fields every V4.1 config must carry: without them a layer's role is unknowable.
_REQUIRED = ("dim", "n_layers", "n_heads", "head_dim", "compress_ratios",
             "kv_source_layers", "index_source_layers", "n_routed_experts",
             "n_activated_experts", "window_size")


@dataclass(frozen=True)
class V41Config:
    """``config.json`` of a V4.1 checkpoint, in the reference's field names."""

    vocab_size: int
    dim: int
    moe_inter_dim: int
    n_layers: int
    n_mtp_layers: int
    n_heads: int
    num_key_value_heads: int
    n_routed_experts: int
    n_shared_experts: int
    n_activated_experts: int
    score_func: str
    route_scale: float
    swiglu_limit: float
    q_lora_rank: int
    head_dim: int
    rope_head_dim: int
    norm_eps: float
    o_groups: int
    o_lora_rank: int
    window_size: int
    compress_ratios: tuple[int, ...]
    kv_source_layers: tuple[int, ...]
    index_source_layers: tuple[int, ...]
    compress_rope_theta: float
    rope_theta: float
    original_seq_len: int
    rope_factor: float
    beta_fast: int
    beta_slow: int
    index_n_heads: int
    index_head_dim: int
    index_topk: int
    candidate_source_layer: int
    candidate_topk_blocks: int
    candidate_block_size: int
    hc_mult: int
    hc_sinkhorn_iters: int
    hc_eps: float
    engram_layer_ids: tuple[int, ...]
    engram_num_embeddings: tuple[int, ...]
    engram_max_ngram_size: int
    engram_vocab_size: int
    engram_n_heads: int
    engram_head_dim: int
    engram_pad_id: int
    engram_compressed_vocab_size: int
    dspark_block_size: int
    dspark_noise_token_id: int
    dspark_target_layer_ids: tuple[int, ...]
    dspark_markov_rank: int
    dspark_n_routed_experts: int
    dspark_n_activated_experts: int
    weight_block_size: tuple[int, ...]
    scale_fmt: str
    expert_dtype: str
    has_vision: bool

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "V41Config":
        """Parse a ``config.json`` dict: the top level, or its ``text_config``.

        Raises ``ValueError`` naming every required field that is absent.
        """
        if not isinstance(raw, Mapping):
            raise ValueError(f"a V4.1 config must be a JSON object, got {type(raw).__name__}")
        text = raw.get("text_config")
        src: Mapping[str, Any] = text if isinstance(text, Mapping) else raw
        vals: dict[str, Any] = {}
        for k, v in src.items():
            vals[_RENAMES.get(k, k)] = v
        rope = src.get("rope_scaling") or {}
        if not isinstance(rope, Mapping):
            rope = {}
        vals["original_seq_len"] = rope.get("original_max_position_embeddings", 0) or 0
        vals["rope_factor"] = rope.get("factor", 1) or 1
        vals["beta_fast"] = rope.get("beta_fast", 32)
        vals["beta_slow"] = rope.get("beta_slow", 1)
        q = raw.get("quantization_config") or src.get("quantization_config") or {}
        if not isinstance(q, Mapping):
            q = {}

        absent = [f for f in _REQUIRED if vals.get(f) in (None, [], ())]
        if absent:
            raise ValueError(
                "DeepSeek-V4.1 config is missing " + ", ".join(absent) + ". These "
                "fields decide what each layer computes; the config cannot be served "
                "or even described without them.")

        def num(name, conv, default=0):
            v = vals.get(name, default)
            if v is None:
                v = default
            try:
                return conv(v)
            except (TypeError, ValueError):
                raise ValueError(f"DeepSeek-V4.1 config field {name}={v!r} is not a "
                                 f"{conv.__name__}") from None

        def ints(name):
            v = vals.get(name) or ()
            if not isinstance(v, (list, tuple)):
                raise ValueError(f"DeepSeek-V4.1 config field {name}={v!r} is not a list")
            return tuple(num_item(name, x) for x in v)

        def num_item(name, x):
            if isinstance(x, bool) or not isinstance(x, int):
                raise ValueError(f"DeepSeek-V4.1 config field {name} holds {x!r}, "
                                 f"not an integer")
            return x

        kw: dict[str, Any] = {}
        for f in _INT_FIELDS:
            kw[f] = num(f, int, -1 if f == "candidate_source_layer" else 0)
        for f in _FLOAT_FIELDS:
            kw[f] = num(f, float, 0.0)
        for f in _TUPLE_FIELDS:
            kw[f] = ints(f)
        for f in _STR_FIELDS:
            kw[f] = str(vals.get(f) or "")
        for f in ("original_seq_len", "beta_fast", "beta_slow"):
            kw[f] = num(f, int, 0)
        kw["rope_factor"] = num("rope_factor", float, 1.0)
        wbs = q.get("weight_block_size") or ()
        kw["weight_block_size"] = tuple(int(x) for x in wbs) if isinstance(wbs, (list, tuple)) else ()
        kw["scale_fmt"] = str(q.get("scale_fmt") or "")
        kw["expert_dtype"] = str(q.get("expert_dtype") or "")
        kw["has_vision"] = isinstance(raw.get("vision_config"), Mapping) and bool(raw.get("vision_config"))
        return cls(**kw)


@dataclass(frozen=True)
class LayerRole:
    """What one layer computes and what it reads, as the reference decides it.

    ``kv_from`` and ``topk_from`` name the layer whose compressed cache and whose
    index selection this layer uses; a source names itself. Both are None for a
    window-only layer (ratio 0).
    """

    layer: int
    ratio: int
    is_draft: bool
    kv_from: int | None
    topk_from: int | None
    index_keys_from: int | None
    candidate_source: bool
    uses_candidates: bool
    engram: bool
    dspark_target: bool

    @property
    def kv_source(self) -> bool:
        return self.kv_from == self.layer

    @property
    def index_source(self) -> bool:
        return self.topk_from == self.layer


def layer_roles(cfg: V41Config) -> tuple[LayerRole, ...]:
    """One ``LayerRole`` per entry of ``compress_ratios`` (backbone, then drafts).

    The reference passes the compressed KV, the index keys and the selection
    down the stack in single slots (``SharedAttentionRuntime``): each source
    overwrites its slot, and every later layer reads the last value written. So
    a reader's source is the last source at or before it. Raises ``ValueError``
    for a config whose roles the reference could not run: a reader with no
    source before it, a reader whose ratio differs from its source's, or a
    candidate layer that does not run an indexer.
    """
    ratios = cfg.compress_ratios
    n_total = cfg.n_layers + cfg.n_mtp_layers
    if len(ratios) != n_total:
        raise ValueError(
            f"compress_ratios has {len(ratios)} entries; the reference expects one "
            f"per layer, n_layers + n_mtp_layers = {cfg.n_layers} + {cfg.n_mtp_layers} "
            f"= {n_total}")
    if any(r < 0 for r in ratios):
        raise ValueError(f"compress_ratios holds a negative ratio: {list(ratios)}")
    for name, ids in (("kv_source_layers", cfg.kv_source_layers),
                      ("index_source_layers", cfg.index_source_layers)):
        bad = [i for i in ids if not 0 <= i < cfg.n_layers or ratios[i] == 0]
        if bad:
            raise ValueError(f"{name} names {bad}, which are not compressed backbone layers")
    cand = cfg.candidate_source_layer
    if cand >= 0 and cand not in cfg.index_source_layers:
        raise ValueError(
            f"candidate_source_layer {cand} does not run an indexer, so the blocks it "
            f"should pick are never computed")

    kv_src = set(cfg.kv_source_layers)
    idx_src = set(cfg.index_source_layers)
    roles: list[LayerRole] = []
    last_kv = last_topk = last_keys = None
    for layer, ratio in enumerate(ratios):
        is_draft = layer >= cfg.n_layers
        if is_draft and ratio != 0:
            raise ValueError(
                f"draft stage {layer - cfg.n_layers} (layer {layer}) has ratio {ratio}; "
                f"the reference's DSparkAttention asserts ratio 0")
        kv_from = topk_from = keys_from = None
        if ratio:
            if layer in kv_src:
                last_kv = layer
            if last_kv is None:
                raise ValueError(f"layer {layer} reads compressed KV but no KV source "
                                 f"comes at or before it")
            if ratios[last_kv] != ratio:
                raise ValueError(
                    f"layer {layer} (ratio {ratio}) would read the compressed KV of "
                    f"layer {last_kv} (ratio {ratios[last_kv]})")
            kv_from = last_kv
            if layer in idx_src:
                # Only a layer that is both a KV source and an index source
                # computes index keys (reference Indexer.owns_k). The ratio
                # checks below force the first layer of every run of one ratio
                # to be both, so last_keys is always set, at this ratio.
                if layer in kv_src:
                    last_keys = layer
                keys_from = last_keys
                last_topk = layer
            if last_topk is None:
                raise ValueError(f"layer {layer} reuses an index selection but no index "
                                 f"source comes at or before it")
            if ratios[last_topk] != ratio:
                raise ValueError(
                    f"layer {layer} (ratio {ratio}) would reuse the selection of layer "
                    f"{last_topk} (ratio {ratios[last_topk]})")
            topk_from = last_topk
        roles.append(LayerRole(
            layer=layer,
            ratio=ratio,
            is_draft=is_draft,
            kv_from=kv_from,
            topk_from=topk_from,
            index_keys_from=keys_from,
            candidate_source=layer == cand,
            uses_candidates=keys_from is not None and 0 <= cand < layer,
            engram=layer in cfg.engram_layer_ids,
            dspark_target=layer in cfg.dspark_target_layer_ids,
        ))
    return tuple(roles)


def _fp4_bytes(values: int, scale_group: int) -> int:
    """Bytes of ``values`` FP4 numbers plus one 1-byte scale per ``scale_group``."""
    return values // 2 + values // scale_group


def kv_bytes_per_token(cfg: V41Config) -> float:
    """Bytes of compressed KV and index keys per token of history.

    Compressed KV is FP4 with one E4M3 scale per 16 values; index keys are FP4
    with one E8M0 scale per 32 (reference ``_compress_kv`` and ``Indexer``). Each
    source is charged once; readers hold nothing. The sliding window is per
    request, not per token, and is not included.
    """
    roles = layer_roles(cfg)
    total = 0.0
    for r in roles:
        if r.kv_source:
            total += _fp4_bytes(cfg.head_dim, 16) / r.ratio
        if r.index_source and r.index_keys_from == r.layer:
            total += _fp4_bytes(cfg.index_head_dim, 32) / r.ratio
    return total


def missing_capabilities(cfg: V41Config) -> list[tuple[str, str]]:
    """What this config asks for that TND does not have yet, in build order.

    Each entry is (what, why). Rewritten 2026-11-25 against the live code: the loader, FP8 in
    32x32 blocks, compressed KV shared across layers, index selection at ratios 1 and 2,
    two-level selection, Engram (with its EP row exchange and host offload) and the head are
    built (`deepseek_v41_loader.py`, `deepseek_v41_layers.py`, `deepseek_v41_engram*.py`,
    `deepseek_v41_serve.py`). What is left changes speed and memory, not whether it serves.
    """
    out: list[tuple[str, str]] = [(
        "FP4 compressed KV (E4M3 scale per 16) and FP4 index keys (E8M0 scale per 32)",
        "values take the FP4 round trip, but compressed entries and index keys are stored "
        "bf16 (deepseek_v41_budget.py), about 4x the bytes the model card gives (890 B/token)")]
    if cfg.n_mtp_layers and cfg.dspark_block_size:
        out.append((
            f"DSpark drafting ({cfg.n_mtp_layers} stages, {cfg.dspark_block_size} "
            f"tokens per block)",
            "the mtp.* weights are skipped at load and a verify row is refused "
            "(deepseek_v41_serve.py); the reference engines' low-latency recipes use it"))
    return out


def format_refusal(cfg: V41Config) -> str:
    lines = [
        "DeepSeek-V4.1 (model_type 'deepseek_v41', DeepseekV41ForCausalLM) is served as "
        f"expert parallelism on B200 / B300 when {SERVE_ENV}=1: tnd-serve sets it "
        "(csrc/serve_auto/profiles/deepseek-v41-flash.json); a direct `python -m tnd.serve` "
        f"launch must set {SERVE_ENV}=1 itself. Missing, in build order:",
    ]
    for i, (what, why) in enumerate(missing_capabilities(cfg), 1):
        lines.append(f"  {i}. {what} -- {why}")
    if PLAN:
        lines.append(f"Plan: {PLAN}")
    return "\n".join(lines)


def is_v41_raw_config(raw: Any) -> bool:
    """Whether a ``config.json`` dict (top level or ``text_config``) names V4.1."""
    if not isinstance(raw, Mapping):
        return False
    text = raw.get("text_config") if isinstance(raw.get("text_config"), Mapping) else {}
    return (is_deepseek_v41(raw.get("model_type"), raw.get("architectures"))
            or is_deepseek_v41(text.get("model_type")))


def refuse_deepseek_v41(raw: Mapping[str, Any], model_ref: str = "") -> None:
    """Raise ``NotImplementedError`` with the work list if ``raw`` is a V4.1 config.

    A config that names V4.1 but cannot be parsed raises ``ValueError`` instead:
    that is a broken checkpoint, not a missing capability. Any other config
    returns None.
    """
    if not is_v41_raw_config(raw):
        return
    cfg = V41Config.from_dict(raw)
    if serve_enabled():
        return  # parsed above: a broken config still raises ValueError
    msg = format_refusal(cfg)
    if model_ref:
        msg = f"{model_ref}: {msg}"
    raise NotImplementedError(msg)


def refuse_deepseek_v41_dir(model_dir: str) -> None:
    """``refuse_deepseek_v41`` on ``<model_dir>/config.json``, if the file exists."""
    path = os.path.join(model_dir, "config.json")
    if not os.path.isfile(path):
        return
    with open(path, encoding="utf-8") as fh:
        try:
            raw = json.load(fh)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path} is not valid JSON: {e}") from None
    refuse_deepseek_v41(raw, model_dir)


class TndDeepseekV41ForCausalLM:
    """Registry entry for ``DeepseekV41ForCausalLM``: always refuses, with the list.

    Registered so that a caller that reaches ``get_model_class`` gets the work
    list rather than "Unsupported architecture". Listed in
    ``REFUSING_ARCHITECTURES``, so nothing advertises it as servable.
    """

    def __new__(cls, config: Any, **_kw):
        raw = config
        if not isinstance(raw, Mapping):
            to_dict = getattr(config, "to_dict", None)
            raw = to_dict() if callable(to_dict) else dict(vars(config))
        raw = dict(raw)
        raw.setdefault("architectures", [ARCHITECTURE])
        refuse_deepseek_v41(raw)
        # Reached only if the object names neither V4.1 model_type nor the
        # architecture; the registry routed it here by architecture, so say so.
        raise NotImplementedError(format_refusal(V41Config.from_dict(raw)))
