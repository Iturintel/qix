"""Load HuggingFace model weights into TND model implementations."""

from __future__ import annotations

import dataclasses
import gc
import logging
import os
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from tnd.models import get_model_class, get_text_tower_unwrap
from tnd.config import (
    TpShard,
    ep_expert_shard,
    expert_fp8_resident_env,
    expert_fp8_resident_for,
    moe_ep_hybrid,
    tp_shard_dims,
    tp_wiring_requested,
)
from tnd.kernels.fp8_moe_quant import FP8_MOE_BLOCK, Fp8ExpertResidency, _is_routed_moe
from tnd.kernels.int4_moe_quant import Int4ExpertResidency

if TYPE_CHECKING:
    from transformers import PretrainedConfig

logger = logging.getLogger(__name__)


def _set_parameter(model: nn.Module, key: str, tensor: torch.Tensor) -> None:
    """Set a parameter on a model by dotted key, handling meta-device tensors."""
    parts = key.split(".")
    module = model
    for part in parts[:-1]:
        module = getattr(module, part)
    setattr(module, parts[-1], nn.Parameter(tensor, requires_grad=False))


def _set_buffer(model: nn.Module, key: str, tensor: torch.Tensor) -> None:
    """Set a persistent buffer on a model by dotted key (in-place copy).

    Used for V4's ``tid2eid`` hash-routing table — an ``int32`` registered
    buffer, not a Parameter.  The buffer is pre-allocated by the model, so we
    copy the checkpoint tensor into it (casting only if dtypes differ, which
    for ``tid2eid`` they should not — both are ``int32``).
    """
    parts = key.split(".")
    module = model
    for part in parts[:-1]:
        module = getattr(module, part)
    buf = getattr(module, parts[-1])
    if buf.dtype != tensor.dtype:
        buf.copy_(tensor.to(buf.dtype))
    else:
        buf.copy_(tensor)


# Fusion group definitions: which roles concatenate, in what dim-0 order, into
# one fused tnd parameter. The fragments can arrive from the same shard or from
# different shards; the buffer emits as soon as every required role is present.
#   gate_up_proj.weight  <- [gate; up]          (v25 MLP fusion)
#   qkv_proj.weight      <- [q; k; v]           (L2-A attention fusion)
#   qkv_proj.bias        <- [q; k; v]           (only if the checkpoint has bias)
_FUSE_GROUPS: dict[str, tuple[str, ...]] = {
    "gate_up_proj.weight": ("gate", "up"),
    "qkv_proj.weight": ("q", "k", "v"),
    "qkv_proj.bias": ("q", "k", "v"),
}


def _fuse_roles_for(tnd_key: str) -> tuple[str, ...] | None:
    """Required concat roles (in order) for a fused tnd_key, or None."""
    for suffix, roles in _FUSE_GROUPS.items():
        if tnd_key.endswith(suffix):
            return roles
    return None


class _FuseBuffer:
    """Accumulates partial tensors for fused parameters (gate_up_proj, qkv_proj).

    Fragments are keyed by the fused tnd_key; once every required role for that
    key has arrived they are concatenated along dim=0 in the canonical order
    (`_FUSE_GROUPS`) and set on the model. The qkv fusion concatenates three
    fragments (q, k, v) and handles both `.weight` and `.bias` parameters.
    """
    def __init__(self) -> None:
        self._frags: dict[str, dict[str, torch.Tensor]] = {}

    def add(
        self, tnd_key: str, role: str, tensor: torch.Tensor,
        model: nn.Module, dtype: torch.dtype, device: str,
    ) -> bool:
        """Add a fragment. Returns True if the fused tensor was emitted."""
        roles = _fuse_roles_for(tnd_key)
        if roles is None:
            raise RuntimeError(
                f"_FuseBuffer.add called for non-fused key {tnd_key!r}"
            )
        slot = self._frags.setdefault(tnd_key, {})
        slot[role] = tensor.to(dtype=dtype)
        if all(r in slot for r in roles):
            fused = torch.cat([slot[r] for r in roles], dim=0)
            _set_parameter(model, tnd_key, fused.to(device))
            del self._frags[tnd_key]
            return True
        return False

    def assert_drained(self) -> None:
        if self._frags:
            keys = ", ".join(sorted(self._frags.keys()))
            raise RuntimeError(
                f"Loader fuse buffer left with unmerged fragments for: {keys}"
            )

# Weight name mappings: HuggingFace → TND
# Most Llama-family models use identical names, but we handle the prefix.
_HF_TO_TND_PREFIX = {
    "model.embed_tokens.": "embed_tokens.",
    "model.layers.": "layers.",
    "model.norm.": "norm.",
    "lm_head.": "lm_head.",
    # Qwen3.5/3.6 (`Qwen3_5MoeForConditionalGeneration`) nests the text tower under
    # `model.language_model.` beside `model.visual.`; its `lm_head.weight` stays at the top.
    "model.language_model.embed_tokens.": "embed_tokens.",
    "model.language_model.layers.": "layers.",
    "model.language_model.norm.": "norm.",
}

# BERT/RoBERTa-family weight remap. HF nests as `bert.embeddings.*`,
# `bert.encoder.layer.N.*`, `bert.pooler.*` (the pooler is intentionally
# dropped — we apply our own Pooler downstream). RoBERTa uses `roberta.*`
# instead of `bert.*`; both are handled by stripping either prefix.
_BERT_TND_PREFIXES = ("bert.", "roberta.")
_BERT_DROPPED_PREFIXES = (
    "pooler.",          # HF pooler — we use tnd.embedding.Pooler instead.
    "cls.",             # MLM head — not used for embeddings.
    "lm_head.",         # roberta MLM head
)


def _qkv_fusion_enabled() -> bool:
    """Fused QKV is the default; opt OUT with TND_DISABLE_QKV_FUSION=1.

    Must agree with `tnd.models.llama._qkv_fusion_enabled` so the loader maps
    q/k/v_proj into the same parameter shape the model built.
    """
    import os
    return os.environ.get("TND_DISABLE_QKV_FUSION", "0") != "1"


# ---------------------------------------------------------------------------
# DeepSeek-V4 checkpoint key remap (W5c).
#
# The V4 checkpoint is DeepSeek-NATIVE, not the transformers ``model.``
# convention.  Top-level keys are ``embed.weight``, ``head.weight``,
# ``norm.weight``, ``hc_head_*``.  Per-layer keys use ``layers.N.attn.*``
# (NOT ``self_attn``) and ``layers.N.ffn.*`` (NOT ``mlp``).  MoE expert
# weights are ``w1/w2/w3`` (NOT ``gate_proj/down_proj/up_proj``); the TND
# model fuses w1+w3 → ``gate_up_proj`` at load time via the existing
# _FuseBuffer, so ``w1`` carries the ``gate`` role and ``w3`` the ``up``
# role.  Quantized weights carry a ``.scale`` companion (ue8m0 format),
# not the HF ``_scale_inv`` suffix.
#
# The function returns ``(None, None)`` for any key that is NOT a V4
# checkpoint key, so every other architecture (V2/V3/GLM/Llama/BERT) falls
# through to the existing ``_remap_key`` logic unchanged.
# ---------------------------------------------------------------------------

def _is_v4_ckpt_key(hf_key: str) -> bool:
    """True iff ``hf_key`` uses DeepSeek-V4 native naming.

    V4 keys are recognised by their top-level or per-layer prefixes.  The
    check is structural, not config-dependent, so it works in the
    GPU-free remap test that has no config.
    """
    if hf_key in ("embed.weight", "head.weight", "norm.weight",
                  "hc_head_fn", "hc_head_base", "hc_head_scale"):
        return True
    if hf_key.startswith("layers.") and (
        ".attn." in hf_key or ".ffn." in hf_key
        or hf_key.endswith(".attn_norm.weight")
        or hf_key.endswith(".ffn_norm.weight")
        or ".hc_attn_" in hf_key or ".hc_ffn_" in hf_key
    ):
        return True
    if hf_key.startswith("mtp."):
        return True
    return False


def _v4_remap_key(
    hf_key: str, tnd_keys: frozenset[str] | None = None,
) -> tuple[str | None, str | None]:
    """Map a DeepSeek-V4 native checkpoint key to (tnd_key, fuse_role).

    Returns ``(None, None)`` for non-V4 keys so ``_remap_key`` falls through
    to the existing HF-style logic.  ``fuse_role`` is ``"gate"`` or ``"up"``
    for the fused expert/shared-expert ``gate_up_proj`` weights (w1→gate,
    w3→up) and ``"buffer"`` for the ``tid2eid`` hash-routing table.

    Scale companions (``.scale``) are never remapped here — the shard walk
    skips them (like ``_scale_inv``) and ``_materialize_weight`` pairs them
    with their ``.weight`` sibling.
    """
    if not _is_v4_ckpt_key(hf_key):
        return None, None

    # --- top-level ---
    if hf_key == "embed.weight":
        return "embed_tokens.weight", None
    if hf_key == "head.weight":
        return "lm_head.weight", None
    if hf_key in ("norm.weight", "hc_head_fn", "hc_head_base", "hc_head_scale"):
        return hf_key, None

    # --- MTP block (Phase 3 — deliberate skip) ---
    if hf_key.startswith("mtp."):
        return None, None

    # --- per-layer layers.N.* ---
    # Parse layer index.
    parts = hf_key.split(".")
    # parts[0] == "layers", parts[1] == layer_num, rest = suffix
    layer_num = parts[1]
    suffix = ".".join(parts[2:])

    # Attention norms and HC params: 1:1 mapping (TND uses same names).
    if suffix in ("attn_norm.weight", "ffn_norm.weight"):
        return f"layers.{layer_num}.{suffix}", None
    if suffix in ("hc_attn_fn", "hc_attn_base", "hc_attn_scale",
                   "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale"):
        return f"layers.{layer_num}.{suffix}", None

    # Attention sub-module: layers.N.attn.*
    if suffix.startswith("attn."):
        sub = suffix[len("attn."):]
        # Bare params (no .weight suffix in TND): attn_sink, compressor.ape,
        # compressor.norm (TND stores as bare nn.Parameter), q_norm, kv_norm.
        if sub == "attn_sink":
            return f"layers.{layer_num}.attn.attn_sink", None
        # q_norm.weight / kv_norm.weight -> bare Parameter (no .weight in TND)
        if sub == "q_norm.weight":
            return f"layers.{layer_num}.attn.q_norm", None
        if sub == "kv_norm.weight":
            return f"layers.{layer_num}.attn.kv_norm", None
        # compressor submodule
        if sub.startswith("compressor."):
            csub = sub[len("compressor."):]
            if csub == "ape":
                return f"layers.{layer_num}.attn.compressor.ape", None
            if csub == "norm.weight":
                # TND stores compressor.norm as bare nn.Parameter
                return f"layers.{layer_num}.attn.compressor.norm", None
            if csub in ("wkv.weight", "wgate.weight"):
                return f"layers.{layer_num}.attn.compressor.{csub}", None
        # indexer submodule — these are real nn.Parameters/Linears on the
        # W5a wrapper, so they flow through the normal parameter walk.
        if sub.startswith("indexer."):
            isub = sub[len("indexer."):]
            if isub == "wq_b.weight":
                return f"layers.{layer_num}.attn.indexer.wq_b.weight", None
            if isub == "weights_proj.weight":
                return f"layers.{layer_num}.attn.indexer.weights_proj.weight", None
            if isub.startswith("compressor."):
                icsub = isub[len("compressor."):]
                if icsub == "ape":
                    return f"layers.{layer_num}.attn.indexer.compressor.ape", None
                if icsub == "norm.weight":
                    return f"layers.{layer_num}.attn.indexer.compressor.norm", None
                if icsub in ("wkv.weight", "wgate.weight"):
                    return f"layers.{layer_num}.attn.indexer.compressor.{icsub}", None
        # Standard attention Linears: wq_a, wq_b, wkv, wo_a, wo_b
        if sub in ("wq_a.weight", "wq_b.weight", "wkv.weight",
                    "wo_a.weight", "wo_b.weight"):
            return f"layers.{layer_num}.attn.{sub}", None

    # MoE sub-module: layers.N.ffn.* -> layers.N.mlp.moe.*
    if suffix.startswith("ffn."):
        sub = suffix[len("ffn."):]
        # Gate: ffn.gate.weight -> mlp.moe.gate.weight
        #       ffn.gate.bias   -> mlp.moe.gate.e_score_correction_bias
        #       ffn.gate.tid2eid -> mlp.moe.tid2eid (buffer)
        if sub == "gate.weight":
            return f"layers.{layer_num}.mlp.moe.gate.weight", None
        if sub == "gate.bias":
            return f"layers.{layer_num}.mlp.moe.gate.e_score_correction_bias", None
        if sub == "gate.tid2eid":
            return f"layers.{layer_num}.mlp.moe.tid2eid", "buffer"
        # Experts: ffn.experts.E.w{1,2,3}.weight
        # w1 = gate_proj -> gate_up_proj (gate role)
        # w3 = up_proj   -> gate_up_proj (up role)
        # w2 = down_proj -> down_proj
        if sub.startswith("experts."):
            eparts = sub.split(".")
            # experts.E.wN.weight
            if len(eparts) >= 4 and eparts[2] in ("w1", "w2", "w3"):
                expert_idx = eparts[1]
                wname = eparts[2]
                if wname == "w1":
                    fused = f"layers.{layer_num}.mlp.moe.experts.{expert_idx}.gate_up_proj.weight"
                    return fused, "gate"
                if wname == "w3":
                    fused = f"layers.{layer_num}.mlp.moe.experts.{expert_idx}.gate_up_proj.weight"
                    return fused, "up"
                if wname == "w2":
                    return f"layers.{layer_num}.mlp.moe.experts.{expert_idx}.down_proj.weight", None
        # Shared experts: ffn.shared_experts.w{1,2,3}.weight
        if sub.startswith("shared_experts."):
            sparts = sub.split(".")
            if len(sparts) >= 2 and sparts[1] in ("w1", "w2", "w3"):
                wname = sparts[1]
                if wname == "w1":
                    fused = f"layers.{layer_num}.mlp.moe.shared_experts.gate_up_proj.weight"
                    return fused, "gate"
                if wname == "w3":
                    fused = f"layers.{layer_num}.mlp.moe.shared_experts.gate_up_proj.weight"
                    return fused, "up"
                if wname == "w2":
                    return f"layers.{layer_num}.mlp.moe.shared_experts.down_proj.weight", None

    # Unrecognized V4 key — return None so it falls through to the skip
    # classifier (which will catch MTP and log unknown keys).
    return None, None

def _remap_key(
    hf_key: str, tnd_keys: frozenset[str] | None = None,
    strip_prefix: str | None = None,
    drop_prefixes: tuple[str, ...] = (),
) -> tuple[str | None, str | None]:
    """Map a HuggingFace state_dict key to (tnd_key, fuse_role).

    ``tnd_keys`` is the set of parameter names the target model actually owns.
    It gates the qkv fusion: q/k/v_proj are only routed into ``qkv_proj`` when
    that fused parameter exists in the model. This keeps the mapping correct for
    architectures whose attention is NOT a plain fused QKV (DeepSeek MLA uses
    ``self_attn.q_proj`` + ``kv_a_proj_with_mqa``/``kv_b_proj`` and builds no
    ``qkv_proj`` — its q_proj must map 1:1, never get swept into a fused key).

    `fuse_role` is one of:
      - None  → 1:1 mapping; load the full tensor into `tnd_key`.
      - "gate"/"up"   → halves of a fused gate_up_proj weight (v25 MLP fusion).
      - "q"/"k"/"v"   → thirds of a fused qkv_proj weight/bias (L2-A attention
                        fusion). Active unless TND_DISABLE_QKV_FUSION=1.

    v25: gate_proj and up_proj are concatenated at load time into a single
    gate_up_proj.weight of shape [2*intermediate, hidden] so the runtime
    forward issues one GEMM per layer instead of two.

    L2-A: q_proj / k_proj / v_proj weights (and biases) are row-concatenated
    into qkv_proj.weight `[(num_heads+2*num_kv_heads)*head_dim, hidden]` (and
    qkv_proj.bias) so the attention block issues one GEMM per layer instead of
    three. The concat order is q;k;v, matching the forward split in
    """
    # WRAPPER CHECKPOINTS (Kimi-K2.5/K2.7). The language tower is nested under
    # `language_model.` beside towers this text-only load does not want. Strip
    # and drop FIRST, so everything below sees exactly the key layout a
    # non-wrapped checkpoint of the same architecture would have presented and
    # no arm of this function needs to know wrappers exist.
    #
    # Dropped keys return (None, None) like any unmapped key; the walk's
    # `_classify_deliberate_skip` is what turns them into a counted skip rather
    # than a silent one, and it is given the same `drop_prefixes`.
    for drop in drop_prefixes:
        if hf_key.startswith(drop):
            return None, None
    if strip_prefix is not None:
        if not hf_key.startswith(strip_prefix):
            # Not the text tower and not a tower we were told to drop: no
            # target. Refusing to guess here is what keeps an unexpected fourth
            # tower visible as an unfilled parameter instead of being mapped
            # onto the language model by accident.
            return None, None
        hf_key = hf_key[len(strip_prefix):]

    # DeepSeek-V4 native checkpoint keys are handled by a dedicated remap
    # that returns (None, None) for non-V4 keys, so every other architecture
    # falls through to the existing HF-style logic below unchanged.
    v4_tnd, v4_role = _v4_remap_key(hf_key, tnd_keys)
    if v4_tnd is not None or _is_v4_ckpt_key(hf_key):
        return v4_tnd, v4_role

    # BERT/RoBERTa: strip the `bert.` or `roberta.` prefix; HF nesting then
    # matches TND nesting (embeddings.*, encoder.layer.N.*).
    for bert_pref in _BERT_TND_PREFIXES:
        if hf_key.startswith(bert_pref):
            suffix = hf_key[len(bert_pref):]
            for drop in _BERT_DROPPED_PREFIXES:
                if suffix.startswith(drop):
                    return None, None
            return suffix, None
    # Bare BERT checkpoints sometimes ship without the `bert.` wrapper —
    # accept embeddings.* / encoder.layer.* directly.
    if hf_key.startswith("embeddings.") or hf_key.startswith("encoder.layer."):
        return hf_key, None

    for hf_prefix, tnd_prefix in _HF_TO_TND_PREFIX.items():
        if hf_key.startswith(hf_prefix):
            suffix = hf_key[len(hf_prefix):]
            # Map HF attention names → TND attention names
            suffix = suffix.replace("self_attn.", "self_attn.")
            # Fuse gate_proj + up_proj -> gate_up_proj. Matches the dense MLP
            # (`mlp.gate_proj`) AND DeepSeek MoE experts / shared experts
            # (`mlp.experts.N.gate_proj`, `mlp.shared_experts.gate_proj`) — each
            # fuses independently (the _FuseBuffer keys on the full tnd_key).
            # Safe for Llama/Qwen (only the dense mlp has gate_proj/up_proj); no
            # attention projection ends with gate_proj.weight / up_proj.weight.
            if suffix.endswith("gate_proj.weight"):
                fused = suffix[:-len("gate_proj.weight")] + "gate_up_proj.weight"
                return tnd_prefix + fused, "gate"
            if suffix.endswith("up_proj.weight"):
                fused = suffix[:-len("up_proj.weight")] + "gate_up_proj.weight"
                return tnd_prefix + fused, "up"
            # L2-A: fuse self_attn.{q,k,v}_proj.{weight,bias} -> qkv_proj. Only
            # the attention projections end with `self_attn.<x>_proj.<param>`;
            # gate/up_proj are caught above, o_proj is not q/k/v. Guard on the
            # `self_attn.` infix so an MLP `*_proj` can never be mis-routed.
            if _qkv_fusion_enabled() and "self_attn." in suffix:
                for role in ("q", "k", "v"):
                    for param in ("weight", "bias"):
                        tail = f"{role}_proj.{param}"
                        if suffix.endswith(tail):
                            fused = suffix[:-len(tail)] + f"qkv_proj.{param}"
                            fused_key = tnd_prefix + fused
                            # Only fuse when the model actually owns qkv_proj
                            # (Llama/Qwen/Mistral). MLA/other attentions keep
                            # their 1:1 q_proj mapping (fall through below).
                            if tnd_keys is None or fused_key in tnd_keys:
                                return fused_key, role
            return tnd_prefix + suffix, None
    return None, None


def _ep_local_expert_key(
    hf_key: str, world: int, rank: int, n_local: int,
) -> str | None:
    """EP Phase 0 expert-key sharding (``TND_EP_WORLD_SIZE`` > 1).

    HF keys ``...mlp.experts.N.<param>`` carry the GLOBAL routed-expert index
    N. With EP active the model built only this rank's local shard (``n_local``
    experts starting at ``rank * n_local``), so a key for a LOCAL expert is
    rewritten to its local index ``N - rank * n_local`` for the ``_remap_key``
    routing, and a NON-local key returns ``None`` — this rank skips it at load
    (its memory is never allocated). Non-expert keys (and world=1) pass
    through unchanged. The ORIGINAL hf_key must still be used for the shard /
    state-dict lookup — only routing sees the rewrite.
    """
    if world <= 1:
        return hf_key
    anchor = ".mlp.experts."
    i = hf_key.find(anchor)
    if i < 0:
        # DeepSeek-V4 native checkpoint uses ``ffn.experts.`` not ``mlp.experts.``.
        anchor = ".ffn.experts."
        i = hf_key.find(anchor)
    if i < 0:
        return hf_key
    j = i + len(anchor)
    k = hf_key.find(".", j)
    if k < 0 or not hf_key[j:k].isdigit():
        return hf_key
    local_idx = int(hf_key[j:k]) - rank * n_local
    if not 0 <= local_idx < n_local:
        return None
    return hf_key[:j] + str(local_idx) + hf_key[k:]


def _ep_expert_shard_for_loader(config: PretrainedConfig) -> tuple[int, int, int]:
    """EP shard ``(world, rank, n_local)`` for the load walks, deduced from env
    via ``tnd.config.ep_expert_shard`` (aborts loudly on E % N != 0 / bad rank).
    ``(1, 0, 0)`` for non-MoE models or when EP is off — the key walk then
    passes every key through unchanged."""
    n_routed = getattr(config, "n_routed_experts", None)
    if n_routed is None:
        return 1, 0, 0
    world, rank, n_local = ep_expert_shard(n_routed)
    if world > 1:
        logger.info(
            "EP expert sharding: world=%d rank=%d — loading local experts "
            "[%d, %d) of %d per MoE layer",
            world, rank, rank * n_local, (rank + 1) * n_local, n_routed,
        )
    return world, rank, n_local


# TP Phase 0 shard rules, keyed by what the parameter IS, never by its position
# in a fused tensor. `_FuseBuffer` concatenates AFTER this hook runs, so each
# q/k/v/gate/up fragment is sliced on its own rows — a contiguous row-range of
# an already-fused tensor would mix roles and is a correctness bug
# (tensor-parallel dense loading rule).
#
#   role/suffix            axis  width per rank
#   q                      rows  num_heads * head_dim           (column-parallel)
#   k, v                   rows  num_kv_heads * head_dim        (column-parallel)
#   gate, up               rows  intermediate_size              (column-parallel)
#   o_proj.weight          cols  num_heads * head_dim           (row-parallel)
#   down_proj.weight       cols  intermediate_size              (row-parallel)
#
# ...where "intermediate_size" means the DENSE MLP width. An MoE layer has two
# more: `.mlp.experts.*` are moe_intermediate_size wide and `.mlp.shared_experts.*`
# are moe_intermediate_size * n_shared_experts. See _moe_width — using the dense
# width for an expert is a refused load, not a wrong one, but it is still wrong.
#   embed_tokens / lm_head rows  vocab_padded / world           (vocab-parallel)
#
# Everything else — norms, rotary buffers, o_proj/down_proj bias — is replicated:
# its inputs are post-all-reduce and therefore bitwise-identical on every rank.
_TP_ROW_ROLES = frozenset({"q", "k", "v", "gate", "up"})
_TP_COL_SUFFIXES = ("o_proj.weight", "down_proj.weight")
_TP_VOCAB_SUFFIXES = ("embed_tokens.weight", "lm_head.weight")
# Row-parallel like `_TP_ROW_ROLES`, but keyed on the KEY rather than a fuse
# role: `kv_b_proj` is not part of any q/k/v fusion, so it never carries one.
_TP_MLA_ROW_SUFFIXES = ("kv_b_proj.weight", "q_b_proj.weight", "self_attn.q_proj.weight")
# Per-head row width for each MLA query/KV projection, as models/deepseek.py builds them:
#   kv_b_proj = Linear(kv_lora_rank, H * (P + V))
#   q_b_proj  = Linear(q_lora_rank,  H * (P + R))
#   q_proj    = Linear(hidden,       H * (P + R))   -- no q_lora_rank (DeepSeek-V2-Lite)
# A model with no `q_lora_rank` projects the query straight from the hidden state,
# with the same per-head layout as q_b_proj. MLA builds no fused qkv, so this
# q_proj carries no fuse role and only a key rule can slice it. Without one,
# DeepSeek-V2-Lite at TP=2 refused to load: "expected (1536, 2048), got
# (3072, 2048)" (2x RTX PRO 6000, 2026-12-16;). A non-MLA q_proj is
# fused into qkv_proj with role "q" and takes the role branch first.
# Shared P, different second term -- so one cannot be derived from the other,
# and a rule that covers only kv_b_proj leaves q_b_proj unsharded. GLM-5.2-FP8
# at TP=8: q_b_proj arrived (16384, 2048) against a (2048, 2048) parameter,
# 16384/2048 = 8 = exactly the world size.
_TP_MLA_ROW_PARTS = {
    "kv_b_proj.weight": ("qk_nope_head_dim", "v_head_dim"),
    "q_b_proj.weight": ("qk_nope_head_dim", "qk_rope_head_dim"),
    "self_attn.q_proj.weight": ("qk_nope_head_dim", "qk_rope_head_dim"),
}


def tp_shard_axis(tnd_key: str, fuse_role: str | None) -> int | None:
    """Which axis ``shard_tensor`` slices for this key: 0 rows, 1 cols, None none.

    EXISTS BECAUSE A BLOCK-FP8 WEIGHT IS TWO TENSORS. The e4m3 payload and its
    ``[N/128, K/128]`` fp32 grid must be sliced on the SAME axis, and only
    ``shard_tensor`` knew which that was -- it decides internally and returns
    just the payload. A caller holding the scale had no way to ask.

    Mirrors that dispatch rather than re-deriving it;
    ``test_dense_fp8_resident.py`` asserts the two agree by slicing a probe
    through ``shard_tensor`` and checking which dimension actually shrank.
    """
    if fuse_role in _TP_ROW_ROLES:
        return 0
    if tnd_key.endswith(_TP_MLA_ROW_SUFFIXES):
        return 0
    if tnd_key.endswith(_TP_COL_SUFFIXES):
        return 1
    if tnd_key.endswith(_TP_VOCAB_SUFFIXES):
        return 0
    return None


def _moe_width(tnd_key: str, tp: TpShard) -> int | None:
    """The rank-local expert width for an MoE key, or None for a dense one.

    THREE WIDTHS, NOT ONE. A MoE decoder layer carries a dense MLP
    (``intermediate_size``), routed experts (``moe_intermediate_size``) and a
    shared expert (``moe_intermediate_size * n_shared_experts``). On GLM-5.2 the
    first two differ by 6x -- 12288 vs 2048 -- so validating an expert against
    the dense width fails by construction:

        RuntimeError: TP shard of 'layers.77.mlp.experts.105.down_proj.weight':
          expected 12288 columns from the config geometry, checkpoint has 2048.

    models/deepseek.py already shards the modules by these widths
    (``local_moe_inter``, ``mlp.shared_experts.intermediate_size``); this is the
    loader half of the same contract, and it disagreed.
    """
    if ".mlp.shared_experts." in tnd_key:
        return tp.shared_expert_intermediate_size
    if ".mlp.experts." in tnd_key:
        return tp.moe_intermediate_size
    return None


def _tp_role_rows(role: str, tp: TpShard, moe_width: int | None = None) -> int:
    if role == "q":
        return tp.q_size
    if role in ("k", "v"):
        return tp.kv_size
    # gate, up -- expert gate/up are moe-wide, dense gate/up are intermediate-wide
    return moe_width if moe_width is not None else tp.intermediate_size


def shard_tensor(
    tnd_key: str,
    fuse_role: str | None,
    weight: torch.Tensor,
    tp: TpShard | None,
) -> torch.Tensor:
    """Slice one materialized host tensor down to this TP rank's shard.

    Runs between ``_materialize_weight`` and ``_FuseBuffer.add`` /
    ``_set_parameter`` in every load walk, so no full weight ever reaches the
    device (plan rule 1). ``tp is None`` or ``world == 1`` returns the tensor
    unchanged — the byte-identical pre-TP load.

    Aborts loudly when a tensor's real extent does not match the geometry
    deduced from the config (Law 1: a silently mis-sliced weight is a wrong
    model, not a degraded one).
    """
    if tp is None or tp.world == 1:
        return weight

    # TP+EP hybrid (default OFF): routed experts are index-sharded by EP and
    # shared experts stay replicated (full width), so no TP column/row slicing
    # is applied to MoE expert/shared-expert weights. Dense MLP weights still
    # shard normally (they contain neither `.mlp.experts.` nor
    # `.mlp.shared_experts.`).
    if moe_ep_hybrid() and (
        ".mlp.experts." in tnd_key or ".mlp.shared_experts." in tnd_key
    ):
        return weight

    world, rank = tp.world, tp.rank

    moe_width = _moe_width(tnd_key, tp)

    if fuse_role in ("k", "v") and tp.num_kv_heads_global is not None:
        # K and V rows go by KV head. Split (world divides the KV heads): this rank's
        # `num_kv_heads` heads from `rank * num_kv_heads`. Replicated (world > KV heads, audit
        # MC-2): one whole head, `rank * H_kv // world`, shared with world / H_kv ranks
        # (`TpShard.kv_head_lo`; vLLM's scheme). The bias, a k/v role too, follows the same rows.
        local = tp.kv_size
        expected = tp.num_kv_heads_global * tp.head_dim
        if weight.shape[0] != expected:
            raise RuntimeError(
                f"TP shard of {tnd_key!r} (role {fuse_role!r}): expected "
                f"{expected} rows ({tp.num_kv_heads_global} KV heads x head_dim "
                f"{tp.head_dim}) from the config geometry, checkpoint has "
                f"{weight.shape[0]}. Refusing to slice a tensor the model "
                "config does not describe."
            )
        lo = tp.kv_head_lo * tp.head_dim
        return weight[lo:lo + local]

    if fuse_role in _TP_ROW_ROLES:
        local = _tp_role_rows(fuse_role, tp, moe_width)
        expected = local * world
        if weight.shape[0] != expected:
            raise RuntimeError(
                f"TP shard of {tnd_key!r} (role {fuse_role!r}): expected "
                f"{expected} rows from the config geometry, checkpoint has "
                f"{weight.shape[0]}. Refusing to slice a tensor the model "
                "config does not describe."
            )
        return weight[rank * local:(rank + 1) * local]

    if tnd_key.endswith(_TP_MLA_ROW_SUFFIXES):
        # THE ONE ATTENTION WEIGHT WHOSE PER-HEAD WIDTH IS NEITHER `head_dim`
        # NOR `kv_size`. MLA's `kv_b_proj` is `nn.Linear(kv_lora_rank,
        # H * (P + V))` (models/deepseek.py), so its weight has `H * (P + V)`
        # ROWS -- the non-RoPE key width plus the value width, per head.
        #
        # It matched no rule here, so the loader passed the full checkpoint
        # tensor through while `DeepseekV2Model.shard_for_tp` had already
        # narrowed the module via `_shard_linear_out`. On GLM-5.2-FP8 at TP=8
        # that is a param of (3584, 512) receiving a tensor of (28672, 512):
        # 112 heads where the rank owns 14.
        _a, _b = _TP_MLA_ROW_PARTS[
            next(k for k in _TP_MLA_ROW_PARTS if tnd_key.endswith(k))
        ]
        _wa, _wb = getattr(tp, _a), getattr(tp, _b)
        if _wa is None or _wb is None:
            raise RuntimeError(
                f"TP shard of {tnd_key!r}: this is an MLA weight but the shard "
                f"geometry carries no {_a}/{_b}. "
                f"`_tp_shard_for_loader` sets them together with the head_dim "
                f"override; a config that reaches here without them is one "
                f"that branch did not recognise as MLA."
            )
        local = tp.num_heads * (_wa + _wb)
        expected = local * world
        if weight.shape[0] != expected:
            raise RuntimeError(
                f"TP shard of {tnd_key!r}: expected {expected} rows from the "
                f"config geometry ({tp.num_heads} local heads x world {world} "
                f"x ({_a} {_wa} + {_b} {_wb})), "
                f"checkpoint has {weight.shape[0]}. Refusing to slice a tensor "
                "the model config does not describe."
            )
        return weight[rank * local:(rank + 1) * local]

    if tnd_key.endswith(_TP_COL_SUFFIXES):
        local = (
            tp.q_size if tnd_key.endswith("o_proj.weight")
            else (moe_width if moe_width is not None else tp.intermediate_size)
        )
        expected = local * world
        if weight.shape[1] != expected:
            raise RuntimeError(
                f"TP shard of {tnd_key!r}: expected {expected} columns from "
                f"the config geometry, checkpoint has {weight.shape[1]}. "
                "Refusing to slice a tensor the model config does not describe."
            )
        return weight[:, rank * local:(rank + 1) * local]

    if tnd_key.endswith(_TP_VOCAB_SUFFIXES):
        if weight.shape[0] != tp.vocab_unpadded:
            raise RuntimeError(
                f"TP shard of {tnd_key!r}: expected {tp.vocab_unpadded} vocab "
                f"rows from the config, checkpoint has {weight.shape[0]}."
            )
        if tp.vocab_padded != tp.vocab_unpadded:
            # Pad rows are zero so they contribute nothing to the embedding
            # all-reduce, and they are appended at the TAIL of the padded vocab
            # so that after the rank-ordered logits all-gather the pad columns
            # are the trailing ones — `compute_logits` narrows them off, which
            # is exact and leaves every real token id at its own index.
            pad = torch.zeros(
                (tp.vocab_padded - tp.vocab_unpadded, *weight.shape[1:]),
                dtype=weight.dtype,
            )
            weight = torch.cat([weight, pad], dim=0)
        local = tp.vocab_size
        return weight[rank * local:(rank + 1) * local]

    return weight


def _diagnose_shape_mismatch(
    tnd_key: str,
    param_shape: tuple[int, ...],
    weight_shape: tuple[int, ...],
    tp: TpShard | None,
) -> str:
    """Explain a load-time shape mismatch in terms of what to actually fix.

    Since the 2026-07-29 ordering fix, ``shard_for_tp`` runs BEFORE
    ``_load_weights`` (see ``load_model``), so a mismatch here is no longer the
    old load-then-shard race. What remains is a **coverage disagreement**: the
    loader's TP rules (``shard_tensor`` via ``_TP_ROW_ROLES`` /
    ``_TP_COL_SUFFIXES`` / ``_TP_VOCAB_SUFFIXES``) and the model's
    ``shard_for_tp`` do not agree on whether this parameter is sharded.

    The two sides are distinguishable from the numbers alone: whichever shape is
    larger by exactly a factor of the TP world identifies who did NOT shard.
    Anything else is a genuine geometry disagreement, not a TP bug.
    """
    world = tp.world if tp is not None else 1

    if world <= 1:
        return (
            "TP is not active (world=1), so this is not a sharding problem: the "
            "model geometry disagrees with the checkpoint. Check the config "
            "(hidden/head dims, vocab size) and that this checkpoint variant is "
            "supported."
        )

    generic = (
        f"The shapes do not differ by a factor of the TP world ({world}), so "
        f"this is NOT a loader-vs-shard_for_tp coverage gap: the model geometry "
        f"disagrees with the checkpoint. Check the config values this parameter "
        f"is built from (hidden/head dims, num_heads, intermediate_size, vocab) "
        f"against the checkpoint, including any model-specific override such as "
        f"MLA's v_head_dim, and confirm this checkpoint variant is supported."
    )
    if len(param_shape) != len(weight_shape):
        return generic
    diffs = [i for i, (p, w) in enumerate(zip(param_shape, weight_shape)) if p != w]
    if len(diffs) != 1:
        return generic

    dim = diffs[0]
    p, w = param_shape[dim], weight_shape[dim]

    if p == w * world:
        # The checkpoint tensor came in sharded, the parameter did not.
        return (
            f"dim {dim} differs by exactly the TP world ({p} == {w} x {world}): "
            f"the LOADER sharded this checkpoint tensor but the MODEL did not "
            f"shard the parameter. `shard_tensor` sliced {tnd_key} while "
            f"`model.shard_for_tp()` left it full width. Fix `shard_for_tp` to "
            f"shard {tnd_key} -- and update its "
            f"CONSUMER in `forward()` in the same change: sharding a parameter "
            f"without updating its reader does not fail loudly, it reads out of "
            f"bounds or returns the wrong row (a vocab-parallel embedding, for "
            f"example, needs an offset+masked lookup)."
        )
    if w == p * world:
        # The parameter was sharded, the checkpoint tensor arrived full width.
        return (
            f"dim {dim} differs by exactly the TP world ({w} == {p} x {world}): "
            f"the MODEL sharded this parameter but the LOADER did not slice the "
            f"checkpoint tensor. Add {tnd_key}'s role/suffix to "
            f"`_TP_ROW_ROLES`, `_TP_COL_SUFFIXES` or `_TP_VOCAB_SUFFIXES` in "
            f"model_loader.py so `shard_tensor` slices it for this rank."
        )
    return generic


def _tp_shard_for_loader(config: PretrainedConfig) -> TpShard | None:
    """This rank's ``TpShard`` for the load walks, or ``None`` when TP is not
    wired (env absent) — the walks then pass every tensor through unchanged.

    ``TND_TP_WORLD_SIZE=1`` returns a world=1 shard rather than ``None``: the
    TP code path runs, and every ``shard_tensor`` call is an identity.

    DeepSeek/GLM MLA: the row-parallel ``o_proj`` input is ``H * v_head_dim``,
    not ``hidden_size`` (which is what the generic ``head_dim`` computes). The
    q/k/v role-based sharding is handled by the model-level ``shard_for_tp``
    hook, so adjusting ``head_dim`` here only affects ``o_proj`` and the
    downstream runner geometry.
    """
    if not tp_wiring_requested():
        return None
    tp = tp_shard_dims(config)
    # MLA attention: override the generic head_dim with v_head_dim so that
    # o_proj.weight is row-sharded by the value head dimension.
    if getattr(config, "v_head_dim", 0) > 0 and getattr(config, "kv_lora_rank", 0) > 0:
        # dataclasses.replace, NOT a hand-listed TpShard(...): the hand-listed
        # form silently dropped every field added after it was written, and this
        # is the branch GLM-5.2 takes (kv_lora_rank 512), so it dropped exactly
        # the MoE expert widths that the expert sharding needs.
        # `qk_nope_head_dim` / `v_head_dim` are carried ALONGSIDE the head_dim
        # override, not derived from it. `kv_b_proj` needs `P + V` per head,
        # and reading that back out of the overridden `head_dim` would make
        # this hack load-bearing for a second consumer -- which the comment
        # above explicitly says it is not.
        tp = dataclasses.replace(
            tp,
            head_dim=config.v_head_dim,
            qk_nope_head_dim=getattr(config, "qk_nope_head_dim", None),
            qk_rope_head_dim=getattr(config, "qk_rope_head_dim", None),
            v_head_dim=config.v_head_dim,
        )
    if tp.world > 1:
        logger.info(
            "TP dense sharding: world=%d rank=%d — heads %d, kv_heads %d, "
            "intermediate %d, vocab rows [%d, %d) of %d (padded %d)",
            tp.world, tp.rank, tp.num_heads, tp.num_kv_heads,
            tp.intermediate_size, tp.rank * tp.vocab_size,
            (tp.rank + 1) * tp.vocab_size, tp.vocab_unpadded, tp.vocab_padded,
        )
    return tp


def _require_transformers_floor(feature: str, minimum: str) -> None:
    """Raise a clear error when the installed transformers is older than the
    release that added ``feature`` (compared as versions, not strings)."""
    import transformers
    from packaging.version import Version

    found = transformers.__version__
    if Version(found) < Version(minimum):
        raise RuntimeError(
            f"Loading a {feature} model requires transformers >= {minimum} "
            f"(found {found}). Upgrade transformers first."
        )



# Checkpoint quantizations this loader can actually read. Block-FP8 is parsed by
# `_fp8_block_quant_config` (quant_method "fp8" + a 2-int weight_block_size);
# everything else is loaded as bf16/fp16. A checkpoint that declares any OTHER
# quantization is therefore not merely unoptimised -- its weights are a layout
# this code does not understand.
_SUPPORTED_CKPT_QUANT_METHODS = frozenset({"fp8"})

# A method this loader reads for one architecture only. mxfp4 goes into
# GptOssMxFp4Residency (python/tnd/models/gpt_oss.py), which exists for gpt-oss and
# nothing else. csrc/serve_auto/serving_profile.cpp applies the same rule and
# csrc/serve_auto/checkpoint_quant_cases.json holds the cases both are checked against.
_ARCH_CKPT_QUANT_METHODS: dict[str, frozenset[str]] = {
    "mxfp4": frozenset({"GptOssForCausalLM"}),
}

# compressed-tensors pack-quantized companions. Imported as literals so the
# planning passes below stay torch-free until a checkpoint actually needs
# the reader.
_CT_PACKED_SUFFIX = ".weight_packed"
_CT_SCALE_SUFFIX = ".weight_scale"
_CT_SHAPE_SUFFIX = ".weight_shape"


def _pack_quantized_config(config):
    """The parsed compressed-tensors pack-quantized config, or None.

    None is the common case and means "not this format" -- never "unquantized",
    which the pre-download gate has already ruled on.
    """
    from tnd.quant.compressed_tensors import parse_pack_quantized_config

    return parse_pack_quantized_config(
        getattr(config, "quantization_config", None)
    )


def _int4_logical_key(hf_key: str, active: bool) -> str | None:
    """Fold a pack-quantized triple down to the one key the remap knows.

    A quantized Linear has NO ``.weight`` in the checkpoint -- it has
    ``weight_packed`` plus ``weight_scale`` and ``weight_shape``. Routing on
    the packed tensor and synthesising the logical name lets one remap table
    serve both formats; the two companions are dequant inputs and are dropped
    here exactly as the fp8 ``_scale_inv`` siblings are.

    Returns the key to route, or None to skip this tensor entirely.
    """
    if not active:
        return hf_key
    if hf_key.endswith(_CT_SCALE_SUFFIX) or hf_key.endswith(_CT_SHAPE_SUFFIX):
        return None
    if hf_key.endswith(_CT_PACKED_SUFFIX):
        return hf_key[: -len(_CT_PACKED_SUFFIX)] + ".weight"
    return hf_key


def _checkpoint_quant_config(raw_config: dict) -> dict | None:
    """The quantization config, top level or nested under ``text_config``.

    A multimodal wrapper states it on the text tower: Kimi-K2.7-Code has no
    top-level ``quantization_config`` at all. Looking only at the top level
    concludes "unquantized" and lets 69,120 packed tensors reach the weight
    loop as if they were dense — the exact 17-minute failure the gate below
    exists to prevent, arriving through a different door.
    """
    qcfg = raw_config.get("quantization_config")
    if isinstance(qcfg, dict) and qcfg:
        return qcfg
    text = raw_config.get("text_config")
    if isinstance(text, dict):
        nested = text.get("quantization_config")
        if isinstance(nested, dict) and nested:
            return nested
    return None


def _reject_unsupported_checkpoint_quant(raw_config: dict, model_ref: str) -> None:
    """Fail on a checkpoint whose weight layout this loader cannot read.

    Reads the config dict only, so it runs before any weight download. Silence
    means an unquantized checkpoint, block-FP8, or compressed-tensors
    pack-quantized int4 — all of which load.
    """
    qcfg = _checkpoint_quant_config(raw_config)
    if not qcfg:
        return
    method = qcfg.get("quant_method")
    if method in _SUPPORTED_CKPT_QUANT_METHODS:
        return
    if set(raw_config.get("architectures") or ()) & _ARCH_CKPT_QUANT_METHODS.get(method, frozenset()):
        return

    # compressed-tensors pack-quantized int4, symmetric, group strategy: read
    # by tnd.quant.compressed_tensors into packed expert stacks. The parser is
    # the single authority on what is readable — this gate keeps no second
    # copy of the acceptance rule, so the two cannot drift apart and admit a
    # shape the loader then chokes on.
    if method == "compressed-tensors":
        from tnd.quant.compressed_tensors import parse_pack_quantized_config

        if parse_pack_quantized_config(qcfg) is not None:
            return

    # Name the width when the config states it: "4-bit" is the fact an operator
    # needs, and it is buried a couple of levels down in compressed-tensors and
    # modelopt configs alike.
    bits = None
    groups = qcfg.get("config_groups")
    if isinstance(groups, dict):
        for grp in groups.values():
            w = (grp or {}).get("weights") if isinstance(grp, dict) else None
            if isinstance(w, dict) and isinstance(w.get("num_bits"), int):
                bits = w["num_bits"]
                break
    if bits is None and isinstance(qcfg.get("bits"), int):
        bits = qcfg["bits"]          # awq / gptq spelling

    width = f"{bits}-bit weights" if bits else "an unrecognised weight layout"
    raise RuntimeError(
        f"{model_ref} declares quantization_config.quant_method="
        f"{method!r} with {width}, which tnd.serve cannot load.\n"
        f"  supported: unquantized bf16/fp16; block-FP8 (quant_method='fp8' "
        f"with a 2-int weight_block_size); compressed-tensors "
        f"'pack-quantized' int4, symmetric, group strategy; or mxfp4 for "
        f"GptOssForCausalLM (gpt-oss) only\n"
        f"  why this is fatal rather than slow: the weights are stored in a "
        f"layout this loader does not implement -- 4-bit checkpoints pack two "
        f"values per byte and carry separate scale tensors -- so loading would "
        f"either fail on tensor geometry deep in the weight loop or produce "
        f"garbage.\n"
        f"  pick an unquantized or block-FP8 checkpoint of the same model, or "
        f"serve this one through an engine that implements {method!r}."
    )


def load_model(
    model_name_or_path: str,
    dtype: str = "auto",
    device: str = "cuda",
    trust_remote_code: bool = False,
    revision: str | None = None,
    quantization: str | None = None,
) -> tuple[nn.Module, PretrainedConfig]:
    """Load a HuggingFace model into TND's paged attention implementation.

    Args:
        model_name_or_path: HuggingFace model ID or local path.
        dtype: "float16", "bfloat16", "float32", or "auto".
        device: Target device.
        trust_remote_code: Whether to trust remote code in HF configs.
        revision: Exact commit every Hugging Face read here uses. ``None``
            takes the repository default; a local directory ignores it.

    Returns:
        (model, config) tuple.
    """

    from transformers import AutoConfig, PretrainedConfig

    # transformers floor for GLM-5.2 (glm_moe_dsa), checked BEFORE AutoConfig:
    # the architecture was added in transformers 5.12, and on older releases
    # AutoConfig fails with an "unrecognized model type" error — raise the
    # clear version error instead. get_config_dict reads config.json without
    # needing the architecture registered.
    raw_config, _ = PretrainedConfig.get_config_dict(
        model_name_or_path, trust_remote_code=trust_remote_code,
        revision=revision,
    )
    if raw_config.get("model_type") == "glm_moe_dsa":
        _require_transformers_floor("glm_moe_dsa", "5.12")

    # DeepSeek-V4.1 is recognised and refused with the list of what is missing,
    # here, before AutoConfig: transformers 5.18 does not know `deepseek_v41`,
    # and its "unrecognized model type" names neither the model nor the gap.
    from tnd.models.deepseek_v41 import is_v41_raw_config, refuse_deepseek_v41
    refuse_deepseek_v41(raw_config, model_name_or_path)
    # Reached only with TND_V41_SERVE=1 (refuse_deepseek_v41 raises otherwise).
    # V4.1 has no transformers config class and loads through TND's own loader,
    # so it takes its own branch.
    if is_v41_raw_config(raw_config):
        from tnd.models.deepseek_v41_serve import load_v41_for_serving
        return load_v41_for_serving(model_name_or_path, raw_config, dtype=dtype,
                                    device=device, quantization=quantization)

    # REFUSE AN UNREADABLE CHECKPOINT BEFORE DOWNLOADING IT, not 17 minutes in.
    #
    # `_fp8_block_quant_config` returns None for any quantization_config it does
    # not recognise, and the loader then proceeds as if the checkpoint were
    # bf16 -- so a 4-bit checkpoint reaches the weight loop and dies on geometry
    # that names neither the format nor the cause. Measured on
    # nvidia/GLM-5.2-NVFP4 at TP=8 (one CI benchmark run): 57 files fetched over 17
    # minutes onto an 8-GPU node, then
    #
    #   RuntimeError: TP shard of 'layers.77.mlp.experts.105.down_proj.weight':
    #     expected 12288 columns from the config geometry, checkpoint has 1024.
    #
    # 1024 is not a sharding bug: NVFP4 packs two 4-bit values per byte, so a
    # moe_intermediate_size of 2048 is stored as 1024 (`gate_proj.weight` is
    # U8 [2048, 3072] for hidden_size 6144, with F8_E4M3 `weight_scale` and two
    # F32 global scales beside it). None of that layout is implemented here.
    #
    # This gate reads config.json only -- no weights -- so the refusal costs
    # seconds and names the gap instead of disguising it as a geometry error.
    _reject_unsupported_checkpoint_quant(raw_config, model_name_or_path)

    # Load config
    config = AutoConfig.from_pretrained(
        model_name_or_path, trust_remote_code=trust_remote_code,
        revision=revision,
    )

    # Determine architecture
    architectures = getattr(config, "architectures", [])
    if not architectures:
        raise ValueError(f"No architectures found in config for {model_name_or_path}")

    arch = architectures[0]

    # UNWRAP A CONTAINER ARCHITECTURE BEFORE ANYTHING READS THE CONFIG.
    #
    # Kimi-K2.5/K2.7 is `KimiK25ForConditionalGeneration`, a multimodal wrapper
    # whose language tower is a DeepseekV3 under `text_config`. Everything
    # downstream -- the model constructor, tp_shard_dims, the EP expert shard,
    # _resolve_dtype, tie_word_embeddings, and the KV-cache sizing the runner
    # does with the config this function RETURNS -- reads top-level attributes
    # that on a wrapper config are absent. Unwrapping inside the model class
    # alone would fix exactly one of them and leave the rest sizing a model
    # with no layers.
    #
    # `tensor_prefix` / `drop_prefixes` then travel to the weight walk, which
    # strips `language_model.` and drops the vision towers with a count.
    tensor_prefix: str | None = None
    drop_prefixes: tuple[str, ...] = ()
    unwrap = get_text_tower_unwrap(arch)
    if unwrap is not None:
        unwrapped = unwrap(config)
        logger.info(
            "%s is a wrapper; serving its %s text tower "
            "(stripping %r, dropping %s)",
            arch, unwrapped.architecture, unwrapped.prefix,
            "/".join(unwrapped.drop_prefixes) or "nothing",
        )
        config = unwrapped.config
        arch = unwrapped.architecture
        tensor_prefix = unwrapped.prefix
        drop_prefixes = unwrapped.drop_prefixes

    if arch == "GlmMoeDsaForCausalLM" or getattr(config, "model_type", None) == "glm_moe_dsa":
        _require_transformers_floor("glm_moe_dsa", "5.12")
    model_cls = get_model_class(arch)
    logger.info(f"Loading {arch} → {model_cls.__name__}")

    # Loud DSA fallback: the config declares a sparse-attention indexer, which
    # TND does not execute — say so once at load, never silently.
    if _dsa_indexer_policy(config) == "required":
        # DeepSeek-V4: the lightning indexer is part of the model and the V4
        # path runs it during prefill. The generic warning below would say the
        # opposite. What is still true for V4 is stated by the V4 gate itself
        # (models/deepseek_v4.py UNVERIFIED_APPROXIMATIONS).
        logger.info("DeepSeek-V4 lightning indexer: loaded and executed on the "
                    "CSA layers during prefill (index_topk=%s)",
                    getattr(config, "index_topk", None))
    elif (
        getattr(config, "index_topk", None) is not None
        or getattr(config, "indexer_types", None) is not None
    ):
        if os.environ.get("TND_ENABLE_DSA") == "1":
            logger.info("DSA sparse-attention enabled via TND_ENABLE_DSA=1 (index_topk=%s)", getattr(config, "index_topk", None))
        else:
            logger.warning(
                "Config declares a DSA sparse-attention indexer (index_topk=%s): "
                "TND does not execute the indexer — attention runs FULL over the "
                "paged MLA cache, an approximation of the trained DSA behavior.",
                getattr(config, "index_topk", None),
            )

    # Determine dtype
    torch_dtype = _resolve_dtype(dtype, config)

    # Create empty model on meta device, then load weights
    with torch.device("meta"):
        model = model_cls(config)

    # TP Phase 0 ORDERING (fixed 2026-07-29). shard_for_tp MUST run BEFORE
    # _load_weights. The loader's shard_tensor slices each checkpoint tensor for
    # the local rank as it streams shards, so if the model is still built at its
    # UNSHARDED shape at that point, every sharded tensor mismatches its
    # parameter and is dropped -- and the later shard_for_tp then resizes those
    # parameters with their RANDOM initialisation intact. Observed on
    # GLM-5.1-FP8 @ TP=8: every layer's o_proj.weight logged
    # "expected [6144, 16384], got [6144, 2048]" and was skipped, so the server
    # would have served random o_proj on every layer had it not OOM'd first.
    #
    # Sharding on meta is shape-only (no data movement), and shard_for_tp is
    # documented idempotent, so the post-load call below remains safe and still
    # covers the architecture-specific gaps before the quantization pass.
    tp = _tp_shard_for_loader(config)
    _tp_active = tp is not None and tp.world > 1 and hasattr(model, "shard_for_tp")
    if _tp_active:
        logger.info(
            f"TP: sharding model geometry for world={tp.world} rank={tp.rank} "
            f"BEFORE weight load (parameters must be sharded before assignment)"
        )
        model.shard_for_tp(tp)

    # Load weights from HuggingFace
    # DeepSeek-V4 stores its routed experts as SLICES of stacked packed
    # buffers, not as state_dict entries, so the generic key-driven walk
    # below fills nothing for them and leaves 137 GiB of experts at zero.
    # The server did exactly that and served empty completions --
    # 'Model loaded: 7,306,850,647 params, 13.61 GB' against 151 GiB.
    # A MoE with zeroed experts still runs, so nothing raises; the symptom
    # is a well-formed response containing nothing.
    from tnd.models.deepseek_v4_weights import (
        is_v4_model, load_v4_weights_for_model,
    )

    if is_v4_model(model):
        # Built on meta above; give it real storage before filling it.
        model.to_empty(device=device)
        # `to_empty` allocates UNINITIALISED memory for every buffer, and the
        # RoPE tables are derived from the config rather than loaded, so nothing
        # refills them. The values stay finite, so no check fires -- the model
        # just rotates every position by garbage and serves fluent nonsense.
        _stack = getattr(model, "stack", model)
        if hasattr(_stack, "rebuild_derived_buffers"):
            _stack.rebuild_derived_buffers()
        _rep = load_v4_weights_for_model(
            model, model_name_or_path, torch_dtype, device=device)
        logger.info('V4 weights loaded: %d tensors, 0 unfilled', _rep['filled'])
    else:
        _load_weights(
            model, model_name_or_path, torch_dtype, device, trust_remote_code, config,
            revision=revision,
            tensor_prefix=tensor_prefix, drop_prefixes=drop_prefixes,
        )

    # Handle weight tying (e.g., lm_head.weight = embed_tokens.weight for Qwen2)
    if getattr(config, "tie_word_embeddings", False):
        if hasattr(model, "lm_head") and hasattr(model, "embed_tokens"):
            logger.info("Tying word embeddings: lm_head.weight = embed_tokens.weight")
            model.lm_head.weight = model.embed_tokens.weight

    # Materialize any remaining meta tensors (parameters + buffers) on target device
    for name, tensor in list(model.named_parameters()):
        if tensor.device == torch.device("meta"):
            _set_parameter(model, name, torch.zeros(
                tensor.shape, dtype=torch_dtype, device=device))

    for name, buf in list(model.named_buffers()):
        if buf.device == torch.device("meta"):
            parts = name.rsplit(".", 1)
            parent = model.get_submodule(parts[0]) if len(parts) == 2 else model
            attr = parts[-1]
            parent.register_buffer(attr, torch.zeros(
                buf.shape, dtype=buf.dtype, device=device))

    # Rebuild RoPE caches on the correct device
    for module in model.modules():
        if hasattr(module, '_build_cache'):
            module._build_cache()
            for bname, buf in module.named_buffers(recurse=False):
                if buf.device != torch.device(device):
                    module.register_buffer(bname, buf.to(device))

    # A COMPLEX BUFFER MUST NOT BE CAST TO A REAL DTYPE.
    #
    # `nn.Module.to(dtype=...)` passes the dtype through for complex tensors
    # too, so bfloat16 silently DISCARDS THE IMAGINARY PART. torch says so and
    # keeps going:
    #
    #   UserWarning: Casting complex values to real discards the imaginary part
    #
    # DeepSeek-V4's RoPE tables are complex `freqs_cis`. Flattening them leaves
    # every rotation wrong while every shape, dtype and finite-value check still
    # passes -- so the model loads clean, serves fluently, and is factually
    # unreliable. Measured 2026-09-08 on a B300: 67,247 tensors, 0 unfilled, and
    # "The capital of France is the capital of the country of the United States
    # of America."
    #
    # Casting per tensor instead of module-wide. Complex buffers move device and
    # keep their dtype; real floating-point tensors convert as before; integer
    # tensors (block tables, expert ids, packed MXFP4 bytes) were never meant to
    # be touched by a dtype cast either.
    def _to_device_preserving_complex(t):
        if t.is_complex() or not t.is_floating_point():
            return t.to(device=device)
        return t.to(device=device, dtype=torch_dtype)

    model._apply(_to_device_preserving_complex)
    model.eval()

    # TP Phase 0: architecture-specific sharding for models that expose it.
    # The generic shard_tensor already handles dense rows/cols/vocab; the
    # model-level hook fills the architecture-specific gaps (e.g. MLA attention
    # heads for DeepSeek/GLM). The real TpGroup is created later by the runner;
    # here we pass only the deduced geometry so the model can resize/slice
    # before the optional quantization pass below.
    # NOTE: the primary call now happens BEFORE _load_weights (see above); this
    # repeat is the documented-idempotent pass that covers anything materialised
    # during load and keeps the pre-quantization contract unchanged.
    if _tp_active:
        model.shard_for_tp(tp)

    param_count = sum(p.numel() for p in model.parameters())
    mem_gb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 3)
    logger.info(f"Model loaded: {param_count:,} params, {mem_gb:.2f} GB ({torch_dtype})")

    # FP8 W8A8: swap the decoder-block projection Linears for the shared-core
    # (torch.ops.tnd_paged.fp8_w8a8_linear). Compute win needs SM89+/SM90
    # (built with -DTND_ENABLE_FP8_GEMM=ON); below that the core op dequant-falls
    # back. See specs/DESIGN_FP8_W8A8_WEIGHTS.md.
    if quantization == "fp8_e4m3fn":
        _convert_linears_to_fp8(model, torch_dtype)
    elif quantization == "int8_w8a8":
        _convert_linears_to_int8(model, torch_dtype)
    elif quantization == "w4a16":
        _convert_linears_to_w4a16(model, torch_dtype)

    return model, config


# Decoder-block projections quantized to FP8. lm_head + embeddings excluded
# (output/vocab projections stay full-precision; standard W8A8 practice).
_FP8_TARGET_SUFFIXES = (
    "qkv_proj", "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_up_proj", "gate_proj", "up_proj", "down_proj",
)


class _Fp8Linear(nn.Module):
    """Thin wrapper: holds per-channel FP8 weights + calls the shared C++/CUDA
    core op ``torch.ops.tnd_paged.fp8_w8a8_linear``. The quant + GEMM + SM
    gating all live in the core (csrc/quant/*.cu); this class is only the
    torch-module glue the native decoder forward needs."""

    def __init__(self, weight_fp8, weight_scale, bias):
        super().__init__()
        self.register_buffer("weight_fp8", weight_fp8, persistent=True)
        self.register_buffer("weight_scale", weight_scale, persistent=True)
        self.register_buffer("bias", bias, persistent=True)

    def forward(self, x):
        return torch.ops.tnd_paged.fp8_w8a8_linear(
            x, self.weight_fp8, self.weight_scale, self.bias)


class _Int8Linear(nn.Module):
    """Thin wrapper: holds per-channel INT8 weights + calls the shared C++/CUDA
    core op ``torch.ops.tnd_paged.int8_w8a8_linear``. The quant + GEMM + SM
    gating all live in the core (csrc/quant/*.cu); this class is only the
    torch-module glue the native decoder forward needs."""

    def __init__(self, weight_s8, weight_scale, bias):
        super().__init__()
        self.register_buffer("weight_s8", weight_s8, persistent=True)
        self.register_buffer("weight_scale", weight_scale, persistent=True)
        self.register_buffer("bias", bias, persistent=True)

    def forward(self, x):
        return torch.ops.tnd_paged.int8_w8a8_linear(
            x, self.weight_s8, self.weight_scale, self.bias)


class _W4A16Linear(nn.Module):
    """Thin wrapper: holds packed W4A16 weights + calls the shared C++/CUDA
    core op ``torch.ops.tnd_paged.w4a16_linear``.

    The Marlin fast path is only selected when the module was created with
    fp16 compute dtype; the current C++ ``marlin_w4a16_linear_torch`` falls
    back to the 0.01-0.07x reference ``w4a16_linear`` for any non-fp16 input,
    so automatically selecting Marlin for bf16 would silently regress the
    native engine. The reference op remains a safe (slow) explicit fallback.
    """

    def __init__(self, w_packed, scales, bias, compute_dtype=torch.float16,
                 weight_fp16=None):
        super().__init__()
        self.register_buffer("w_packed", w_packed, persistent=True)
        self.register_buffer("scales", scales, persistent=True)
        self.register_buffer("bias", bias, persistent=True)
        # Original fp16 weight, kept only as a fallback for the Marlin M>1
        # path: on low-N (down-proj) shapes the mma kernel is 0.43x, so the
        # C++ op prefers stock cuBLAS at::linear(x, weight_fp16, bias) when
        # this buffer is present. It is a runtime fallback, not a checkpoint
        # artifact, so persistent=False.
        self.register_buffer("weight_fp16", weight_fp16, persistent=False)
        # Cache the op choice once per module at init time so the hot
        # forward() path avoids repeated hasattr lookups. Prefer the Marlin
        # fast path only when the build enabled it AND the compute dtype is
        # fp16 (the only dtype Marlin's tensor-core path supports today).
        # Otherwise keep the reference W4 op; bf16/pre-SM80 must not silently
        # route through the 0.01-0.07x reference via Marlin's fallback.
        marlin_op = getattr(torch.ops.tnd_paged, "marlin_w4a16_linear", None)
        if marlin_op is not None and compute_dtype == torch.float16:
            self._gemm_op = marlin_op
            self._is_marlin = True
        else:
            self._gemm_op = torch.ops.tnd_paged.w4a16_linear
            self._is_marlin = False

    def forward(self, x):
        if self._is_marlin:
            # marlin_w4a16_linear(x, w_packed, scales, weight_fp16, bias, group_size)
            return self._gemm_op(x, self.w_packed, self.scales,
                                 self.weight_fp16, self.bias, 128)
        # reference w4a16_linear(x, w_packed, scales, bias, group_size)
        return self._gemm_op(x, self.w_packed, self.scales, self.bias, 128)


@torch.no_grad()
def _convert_linears_to_fp8(model: nn.Module, compute_dtype: torch.dtype) -> int:
    """In-place swap of decoder-block projection Linears -> _Fp8Linear, quantizing
    each weight via the core ``fp8_quantize_rows`` op. No-op (warns) if the lib
    was built without -DTND_ENABLE_FP8_GEMM (op absent). Returns count converted."""
    op = getattr(getattr(torch.ops, "tnd_paged", None), "fp8_quantize_rows", None)
    if op is None:
        logger.warning("quantization=fp8_e4m3fn requested but the core op "
                       "tnd_paged.fp8_quantize_rows is absent (build with "
                       "-DTND_ENABLE_FP8_GEMM=ON). Running full precision.")
        return 0
    converted = 0
    for _, parent in model.named_modules():
        for child_name, child in list(parent.named_children()):
            if not isinstance(child, nn.Linear) or not child_name.endswith(_FP8_TARGET_SUFFIXES):
                continue
            w_fp8, w_scale = op(child.weight.data)  # [out,in] e4m3, [out] fp32
            bias = child.bias.data.to(compute_dtype) if child.bias is not None else None
            setattr(parent, child_name, _Fp8Linear(w_fp8, w_scale, bias))
            converted += 1
    logger.info("FP8 W8A8: converted %d decoder projections to the core op", converted)
    return converted


@torch.no_grad()
def _convert_linears_to_int8(model: nn.Module, compute_dtype: torch.dtype) -> int:
    """In-place swap of decoder-block projection Linears -> _Int8Linear, quantizing
    each weight via the core ``int8_quantize_rows`` op. No-op (warns) if the lib
    was built without -DTND_ENABLE_INT8_GEMM (op absent). Returns count converted."""
    op = getattr(getattr(torch.ops, "tnd_paged", None), "int8_quantize_rows", None)
    if op is None:
        logger.warning("quantization=int8_w8a8 requested but the core op "
                       "tnd_paged.int8_quantize_rows is absent (build with "
                       "-DTND_ENABLE_INT8_GEMM=ON). Running full precision.")
        return 0
    converted = 0
    for _, parent in model.named_modules():
        for child_name, child in list(parent.named_children()):
            if not isinstance(child, nn.Linear) or not child_name.endswith(_FP8_TARGET_SUFFIXES):
                continue
            w_s8, w_scale = op(child.weight.data)  # [out,in] s8, [out] fp32
            bias = child.bias.data.to(compute_dtype) if child.bias is not None else None
            setattr(parent, child_name, _Int8Linear(w_s8, w_scale, bias))
            converted += 1
    logger.info("INT8 W8A8: converted %d decoder projections to the core op", converted)
    return converted


@torch.no_grad()
def _convert_linears_to_w4a16(model: nn.Module, compute_dtype: torch.dtype) -> int:
    """In-place swap of decoder-block projection Linears -> _W4A16Linear, quantizing
    each weight via the core ``w4a16_quantize`` op. No-op (warns) if the lib
    was built without -DTND_ENABLE_W4A16_GEMM (op absent). Returns count converted."""
    op = getattr(getattr(torch.ops, "tnd_paged", None), "w4a16_quantize", None)
    if op is None:
        logger.warning("quantization=w4a16 requested but the core op "
                       "tnd_paged.w4a16_quantize is absent (build with "
                       "-DTND_ENABLE_W4A16_GEMM=ON). Running full precision.")
        return 0
    converted = 0
    for _, parent in model.named_modules():
        for child_name, child in list(parent.named_children()):
            if not isinstance(child, nn.Linear) or not child_name.endswith(_FP8_TARGET_SUFFIXES):
                continue
            # Capture the original weight BEFORE quantization: the Marlin
            # M>1 fallback path needs it for stock cuBLAS on low-N shapes.
            weight_fp16 = child.weight.data.to(compute_dtype)
            # w4a16_quantize(Tensor w, int group_size=128)
            w_packed, scales = op(child.weight.data, 128)
            bias = child.bias.data.to(compute_dtype) if child.bias is not None else None
            setattr(parent, child_name, _W4A16Linear(w_packed, scales, bias, compute_dtype,
                                                     weight_fp16=weight_fp16))
            converted += 1
    logger.info("W4A16: converted %d decoder projections to the core op", converted)
    return converted


# Register fake/meta implementation of the custom op so it survives torch.compile tracing
try:
    from torch.library import register_fake
except ImportError:
    try:
        from torch.library import impl_abstract as register_fake
    except ImportError:
        register_fake = None

if register_fake is not None:
    try:
        @register_fake("tnd_paged::int8_w8a8_linear")
        def _fake_int8_w8a8_linear(x, w_s8, w_scale, bias=None):
            return x.new_empty(list(x.shape[:-1]) + [w_s8.shape[0]])
            
        @register_fake("tnd_paged::w4a16_linear")
        def _fake_w4a16_linear(x, w_packed, scales, bias=None, group_size=128):
            return x.new_empty(list(x.shape[:-1]) + [w_packed.shape[0]])
    except Exception:
        pass


_DTYPE_NAMES = {"float16": torch.float16, "half": torch.float16,
                "bfloat16": torch.bfloat16, "float32": torch.float32, "float": torch.float32}


def _resolve_dtype(dtype: str, config: PretrainedConfig) -> torch.dtype:
    if dtype == "auto":
        # transformers turns the checkpoint's "bfloat16" into a torch.dtype ONLY
        # when it can see torch (`is_torch_available`, an importlib.metadata
        # lookup). With torch's metadata broken -- two torch dist-infos after a
        # forced reinstall, 2026-09-24 -- the field stayed the STRING "bfloat16",
        # the old `isinstance(..., torch.dtype)` test failed, and DeepSeek-V4
        # served in float16: every fused V4 path gates on a bf16 stream, so the
        # server silently ran the torch prefill and mHC. A string resolves here;
        # only an absent or unknown field falls back, and says so.
        hf_dtype = getattr(config, "torch_dtype", None)
        if hf_dtype is None:
            hf_dtype = getattr(config, "dtype", None)
        if isinstance(hf_dtype, torch.dtype):
            return hf_dtype
        if isinstance(hf_dtype, str):
            name = hf_dtype.split(".")[-1].lower()
            if name in _DTYPE_NAMES:
                return _DTYPE_NAMES[name]
        # A quantized checkpoint declares no activation dtype, because the weights are
        # not in one: gpt-oss-120b's config states `quantization_config.quant_method =
        # "mxfp4"` and no `torch_dtype`. Falling back to float16 there is wrong twice
        # over -- its fused kernels gate on bf16, and bf16 is the dtype the packed
        # weights were quantized against. On 2026-11-21
        # died at its FIRST expert call with
        #     RuntimeError: moe_grouped_gemm_w4a16_sm90: x must be contiguous bf16 [R, Kx]
        # after 2 min 32 s of load, because this line chose float16
        # (`csrc/torch_bindings.cpp:1778` is the gate it hit). The comment above records
        # the same class of bug reaching DeepSeek-V4, where it degraded silently instead.
        # So read the checkpoint rather than guess: a declared quantization means bf16.
        quant = _quant_method_of(config)
        if quant:
            logger.warning("dtype=auto: the config declares no usable dtype (%r) and "
                           "quantization_config.quant_method=%r; using bfloat16, the dtype a "
                           "quantized checkpoint's activations are read in", hf_dtype, quant)
            return torch.bfloat16
        logger.warning("dtype=auto: the config declares no usable dtype (%r) and no "
                       "quantization; using float16", hf_dtype)
        return torch.float16
    return {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]


def _quant_method_of(config: PretrainedConfig) -> str | None:
    """``quantization_config.quant_method`` from the config object, top level or on the
    text tower, lowercased; ``None`` when the checkpoint declares none.

    The object form of what :func:`_checkpoint_quant_config` reads from raw JSON. A
    multimodal wrapper states it on the text tower only (Kimi-K2.7-Code), so both are
    checked, the same way and for the same reason.
    """
    for holder in (config, getattr(config, "text_config", None)):
        if holder is None:
            continue
        qcfg = getattr(holder, "quantization_config", None)
        if isinstance(qcfg, dict):
            method = qcfg.get("quant_method")
        else:
            method = getattr(qcfg, "quant_method", None)
        if isinstance(method, str) and method.strip():
            return method.strip().lower()
    return None


# ----------------------------------------------------------------------
# HF block FP8 dequant-on-load (e.g. zai-org/GLM-5.2-FP8).
#
# Checkpoints declare ``quantization_config = {quant_method: "fp8",
# weight_block_size: [Br, Bc], modules_to_not_convert: [...]}`` and store each
# converted Linear as ``<name>.weight`` (float8_e4m3fn) plus a sibling
# ``<name>.weight_scale_inv`` (fp32, [ceil(N/Br), ceil(K/Bc)]).
#
# NOTE: dequant-on-load is a VALIDATION path, not a serving optimization —
# every converted weight is materialized in the compute dtype, roughly
# doubling memory versus an FP8-resident GEMM. FP8-resident compute is a
# separate feature; this exists so FP8 official checkpoints can be loaded and
# validated at all.
# ----------------------------------------------------------------------
_FP8_SCALE_SUFFIX = "_scale_inv"  # "<name>.weight" -> "<name>.weight_scale_inv"

# DeepSeek-V4 uses a different scale naming and format.  The checkpoint stores
# each quantized weight as ``<name>.weight`` (float8_e4m3fn or fp4) plus a
# sibling ``<name>.scale`` (float8_e8m0fnu / "ue8m0", [ceil(N/Br), ceil(K/Bc)]).
# The quantization_config declares ``scale_fmt: "ue8m0"`` to distinguish this
# from the HF block-FP8 ``_scale_inv`` convention used by GLM-5.2-FP8.
_V4_SCALE_SUFFIX = ".scale"  # "<name>.weight" -> "<name>.scale"


def _is_v4_quant(config: "PretrainedConfig") -> bool:
    """True iff the checkpoint's quantization_config uses V4's ue8m0 scale format.

    V4 declares ``scale_fmt: "ue8m0"`` in its ``quantization_config``, which
    distinguishes it from the HF block-FP8 ``_scale_inv`` convention (GLM-5.2).
    A non-quantized V4 checkpoint (if one ever ships) returns False, and the
    loader treats it as plain bf16 — no scale companions to pair.
    """
    qcfg = getattr(config, "quantization_config", None)
    if not qcfg:
        return False
    if isinstance(qcfg, dict):
        return qcfg.get("scale_fmt") == "ue8m0"
    return getattr(qcfg, "scale_fmt", None) == "ue8m0"


# fuse-role sentinel in the sharded walk: the key goes to GptOssMxFp4Residency.
_GPT_OSS_MXFP4 = "gpt_oss_mxfp4"


def _gpt_oss_mxfp4_residency(model: nn.Module, device: str, config: "PretrainedConfig"):
    """`GptOssMxFp4Residency` for a gpt-oss model loading an mxfp4 checkpoint, else None.

    The residency claims the six expert tensors of every layer by their checkpoint names and
    loads them packed (`GptOssMxFp4Experts.load`); everything else (attention, sinks, router,
    norms, embeddings) takes the walk's ordinary 1:1 path. None for any other checkpoint, so the
    walks are byte-identical for every model before gpt-oss.
    """
    qcfg = getattr(config, "quantization_config", None)
    method = qcfg.get("quant_method") if isinstance(qcfg, dict) else getattr(qcfg, "quant_method", None)
    if method != "mxfp4":
        return None
    from tnd.models.gpt_oss import GptOssMxFp4Residency, TndGptOssForCausalLM
    if not isinstance(model, TndGptOssForCausalLM):
        raise RuntimeError(f"an mxfp4 checkpoint loads into TndGptOssForCausalLM only, not "
                           f"{type(model).__name__}")
    return GptOssMxFp4Residency(model, device)


def _scale_suffix_for(config: "PretrainedConfig") -> str | None:
    """The scale-companion suffix for this checkpoint, or None when unquantized.

    V4 (ue8m0): ``.scale``.  HF block-FP8 (GLM-5.2): ``_scale_inv``.
    A non-quantized checkpoint has no scale companions.
    """
    if _is_v4_quant(config):
        return _V4_SCALE_SUFFIX
    if _fp8_block_quant_config(config) is not None:
        return _FP8_SCALE_SUFFIX
    return None


class _Fp8BlockQuant:
    """Parsed view of an HF block-FP8 ``quantization_config``."""

    def __init__(
        self, block_size: tuple[int, int], modules_to_not_convert,
        fmt: str = "e4m3",
    ) -> None:
        self.block_rows, self.block_cols = block_size
        self.fmt = fmt
        # `quantization_config.scale_fmt` (DeepSeek-V4: "ue8m0"); None for HF block-FP8.
        self.scale_fmt: str | None = None
        # The load's `(on, reason)` for FP8-resident experts. Set once by the
        # loader, read by `_log_fp8_block_plan` so the log states the real decision.
        self.expert_residency: tuple[bool, str] | None = None
        self.modules_to_not_convert = tuple(modules_to_not_convert)

    def is_converted(self, hf_key: str) -> bool:
        """True when the checkpoint converted ``hf_key`` to FP8 — i.e. it is
        NOT covered by any ``modules_to_not_convert`` entry. Entries are module
        paths: entry ``a.b.c`` covers exactly ``a.b.c`` and ``a.b.c.<...>``
        (prefix-with-dot, so ``mlp.gate`` does not cover ``mlp.gate_proj``)."""
        return not any(
            hf_key == m or hf_key.startswith(m + ".")
            for m in self.modules_to_not_convert
        )


def _fp8_block_quant_config(config: PretrainedConfig) -> _Fp8BlockQuant | None:
    """Parse an HF block-FP8 quantization_config, or None when the checkpoint
    is not block-FP8 (the bf16/fp16 load path then stays byte-identical)."""
    qcfg = getattr(config, "quantization_config", None)
    if not qcfg:
        return None
    if isinstance(qcfg, dict):
        getter = qcfg.get
    else:  # tolerate a parsed QuantizationConfig object
        getter = lambda key, default=None: getattr(qcfg, key, default)
    if getter("quant_method") != "fp8":
        return None
    block = getter("weight_block_size")
    if not block:
        # Per-channel/per-tensor FP8 (no block grid) is a different layout.
        return None
    if (
        len(block) != 2
        or not all(isinstance(b, int) and b > 0 for b in block)
    ):
        raise RuntimeError(
            f"Unsupported fp8 weight_block_size {block!r}: expected two "
            "positive ints, e.g. [128, 128]."
        )
    fmt = getter("fmt", None) or "e4m3"
    if fmt not in ("e4m3", "e5m2"):
        raise RuntimeError(
            f"Unsupported fp8 fmt {fmt!r}: dequant-on-load supports e4m3/e5m2 "
            "block FP8 only."
        )
    parsed = _Fp8BlockQuant(
        (int(block[0]), int(block[1])),
        getter("modules_to_not_convert", None) or (),
        fmt,
    )
    # DeepSeek-V4 declares `scale_fmt: "ue8m0"` and names its scales `.scale`, not
    # `_scale_inv`; `Fp8ExpertResidency.fill` reads only `_scale_inv`, so the auto
    # residency rule (`expert_fp8_resident_for`) must see it and stay off.
    parsed.scale_fmt = getter("scale_fmt", None)
    return parsed


def _dequant_fp8_block(
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    block_rows: int,
    block_cols: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Reference block-unpack dequantization.

    ``weight`` [N, K] was quantized one fp32 inverse-scale per
    ``block_rows x block_cols`` tile; returns ``w[i, j] = weight[i, j] *
    scale_inv[i // Br, j // Bc]`` in ``out_dtype``. Edge tiles (N, K not
    multiples of the block) are handled by clipping the expanded scale back
    to [N, K]. The product is computed in fp32 (e4m3 values and fp32 scales
    are exact in fp32) and rounded once to ``out_dtype``.
    """
    if weight.dim() != 2 or scale_inv.dim() != 2:
        raise RuntimeError(
            "FP8 block dequant expects 2-D weight and scale, got "
            f"{weight.dim()}-D weight and {scale_inv.dim()}-D scale."
        )
    n, k = weight.shape
    expected = ((n + block_rows - 1) // block_rows, (k + block_cols - 1) // block_cols)
    if tuple(scale_inv.shape) != expected:
        raise RuntimeError(
            f"FP8 block scale shape mismatch for a [{n}, {k}] weight with "
            f"block [{block_rows}, {block_cols}]: expected scale shape "
            f"{expected}, got {tuple(scale_inv.shape)}."
        )
    scale_expanded = (
        scale_inv.to(torch.float32)
        .repeat_interleave(block_rows, dim=0)
        .repeat_interleave(block_cols, dim=1)[:n, :k]
    )
    return (weight.to(torch.float32) * scale_expanded).to(out_dtype)


# Weights that are READ AS TENSORS, not called as modules -- so they cannot be
# an e4m3 payload behind `blockfp8_linear`.
#
# MLA ABSORBS kv_b_proj: models/deepseek.py:786 does
#
#     W = self.kv_b_proj.weight.view(H, P + V, Lkv)
#
# then splits it into W_UK / W_UV and uses those directly in the attention math.
# The Linear's forward is never called on the decode path, so replacing the
# module changes nothing about how the weight is consumed -- it just hands
# `.view()` an 8-bit payload. Measured on 8xB300 (2026-08-25):
#
#     RuntimeError: expected scalar type BFloat16 but found Float8_e4m3fn
#
# This is a property of the model, not a gap in the kernel: absorption needs
# real values to reshape and matmul. Such weights keep dequantizing.
_DENSE_FP8_EXCLUDED_SUFFIXES = ("kv_b_proj.weight",)


def _dense_fp8_resident_active(fp8q, fuse_role, tnd_key: str) -> bool:
    """Cheap pre-check: is this key a candidate for the resident dense path?

    FUSED ROLES ARE EXCLUDED. `_FuseBuffer` concatenates materialized tensors
    into one gate_up/qkv buffer; fusing e4m3 payloads with their separate scale
    grids is a different problem and is not attempted here.
    """
    from tnd.config import dense_fp8_resident
    return (
        fp8q is not None
        and fuse_role is None
        and tnd_key.endswith(".weight")
        and not tnd_key.endswith(_DENSE_FP8_EXCLUDED_SUFFIXES)
        and dense_fp8_resident()
        and fp8q.is_converted(_hf_name_for_tnd_key(tnd_key))
    )


def _hf_name_for_tnd_key(tnd_key: str) -> str:
    """`is_converted` keys on module paths; strip the trailing parameter name."""
    return tnd_key[: -len(".weight")] if tnd_key.endswith(".weight") else tnd_key


def _install_blockfp8_linear(
    model, tnd_key: str, store, hf_key: str, where: str, fp8q, tp, device,
) -> bool:
    """Replace the `nn.Linear` at ``tnd_key`` with a ``BlockFP8Linear``.

    Returns False (and changes nothing) when this weight is not a bundle the
    kernel serves exactly -- a per-tensor FP8 scale, a missing sibling, a
    non-e4m3 payload, a module that is not a plain Linear. The caller then falls
    through to the dequantize path, so an unsupported case is SLOW, never wrong.
    """
    import torch.nn as nn

    from tnd.kernels.fp8_linear_module import (
        BlockFP8Linear, shard_scale_cols, shard_scale_rows,
    )
    # NO TRITON, NO RESIDENT PATH -- and that is a fall-through, not an error.
    # `fp8_linear_triton` imports triton at module scope, so on a host without
    # it this import raises. Letting that propagate would turn "this box cannot
    # run the fast kernel" into "this model cannot load", which is strictly
    # worse than the dequantize path it was meant to replace.
    try:
        from tnd.kernels.fp8_linear_triton import blockfp8_linear_eligible
    except Exception as exc:  # ImportError, and anything triton raises on import
        logger.debug(
            "dense fp8-resident: kernel unavailable (%s: %s); dequantizing",
            type(exc).__name__, exc,
        )
        return False

    payload = store.get(hf_key)
    scale = store.get(hf_key + _FP8_SCALE_SUFFIX)
    if scale is not None and getattr(scale, "dtype", None) in (
        torch.bfloat16, torch.float16,
    ):
        # Qwen3.6-35B-A3B-FP8 stores the block scale in bf16. The upcast is
        # exact; the eligibility check stays fp32-only so ue8m0 is rejected.
        scale = scale.to(torch.float32)
    ok, why = blockfp8_linear_eligible(payload, scale)
    if not ok:
        logger.debug("dense fp8-resident: %s not eligible (%s)", tnd_key, why)
        return False

    mod_path = _hf_name_for_tnd_key(tnd_key)
    parent, _, attr = mod_path.rpartition(".")
    try:
        parent_mod = model.get_submodule(parent) if parent else model
        target = getattr(parent_mod, attr)
    except (AttributeError, ValueError):
        return False
    if not isinstance(target, nn.Linear):
        return False

    axis = tp_shard_axis(tnd_key, None)
    world = getattr(tp, "world", 1) if tp is not None else 1
    if world > 1 and axis is not None:
        # The payload goes through the SAME rule the dequantized path uses, so
        # the two cannot disagree about extents; the grid follows on that axis.
        local = shard_tensor(tnd_key, None, payload, tp)
        if axis == 0:
            scale = shard_scale_rows(
                scale, local.shape[0], tp.rank, fp8q.block_rows)
        else:
            scale = shard_scale_cols(
                scale, local.shape[1], tp.rank, fp8q.block_cols)
        payload = local

    bias = getattr(target, "bias", None)
    new_mod = BlockFP8Linear(
        payload.to(device), scale.to(device),
        None if bias is None else bias.detach().to(device),
    )
    setattr(parent_mod, attr, new_mod)
    logger.debug(
        "dense fp8-resident: %s -> BlockFP8Linear %s", tnd_key,
        tuple(payload.shape),
    )
    return True


def _e8m0_to_f32(scale: torch.Tensor) -> torch.Tensor:
    """Convert a ue8m0 (float8_e8m0fnu) scale tensor to fp32.

    The ue8m0 format stores only an 8-bit exponent: the represented value is
    ``2**(raw_byte - 127)``. When PyTorch supports ``float8_e8m0fnu`` →
    ``float32`` casts natively, ``scale.float()`` does the right thing. On
    older torch (or CPU where the cast may be unavailable), we fall back to
    viewing the raw bytes and computing the exponent manually.
    """
    try:
        return scale.to(torch.float32)
    except (RuntimeError, TypeError):
        # Manual fallback: interpret raw uint8 as exponent-only.
        raw = scale.view(torch.uint8).to(torch.int32)
        return torch.pow(2.0, (raw - 127).to(torch.float32))


def _materialize_weight(
    store: dict[str, torch.Tensor],
    hf_key: str,
    where: str,
    fp8q: _Fp8BlockQuant | None,
    dtype: torch.dtype,
    scale_suffix: str | None = None,
) -> torch.Tensor:
    """Return the checkpoint tensor for ``hf_key`` in the compute dtype,
    dequantizing block-FP8 converted weights first (scales stay unfused —
    only the dequantized weight flows into the gate_up/qkv fusion buffers).

    ``store`` is the already-open shard/state dict; ``where`` names it for
    error messages. modules_to_not_convert entries are stored bf16 and load
    untouched. A converted key with no sibling scale fails loud.

    ``scale_suffix`` selects the scale-companion naming convention: V4 uses
    ``.scale`` (ue8m0), HF block-FP8 uses ``_scale_inv``. When None, the
    legacy ``_FP8_SCALE_SUFFIX`` is used (backward-compatible for existing
    callers that don't pass it).
    """
    tensor = store[hf_key]
    if fp8q is None or not fp8q.is_converted(hf_key):
        return tensor.to(dtype=dtype)
    suffix = scale_suffix if scale_suffix is not None else _FP8_SCALE_SUFFIX
    if suffix != _V4_SCALE_SUFFIX and tensor.dtype in (torch.bfloat16, torch.float16, torch.float32):
        # A weight the checkpoint converted is stored as FP8. One stored in bf16 / fp16 / fp32 was not
        # converted, whatever `modules_to_not_convert` says: the Qwen3 FP8 checkpoints list no such module,
        # yet keep embed_tokens, lm_head, the router and the norms in bf16 with no `_scale_inv`. Raising
        # here would stop their load at the first such tensor. An FP8 weight with no scale still raises below.
        return tensor.to(dtype=dtype)
    if suffix == _V4_SCALE_SUFFIX:
        # V4: <name>.weight -> <name>.scale (strip ".weight", append ".scale")
        scale_key = hf_key[:-len(".weight")] + _V4_SCALE_SUFFIX
    else:
        scale_key = hf_key + suffix
    scale = store.get(scale_key)
    if scale is None:
        raise RuntimeError(
            f"FP8 checkpoint: {hf_key!r} is a converted weight (not covered by "
            "quantization_config.modules_to_not_convert) but its sibling "
            f"{scale_key!r} is missing from {where}. Refusing to guess — the "
            "checkpoint is corrupt or uses an unsupported FP8 layout."
        )
    if suffix == _V4_SCALE_SUFFIX:
        # V4 uses ue8m0 (float8_e8m0fnu) scales, not fp32 scale_inv.
        # Convert e8m0 → fp32: each byte is an 8-bit exponent encoding
        # 2^(raw - 127). torch handles this via .float() on e8m0 tensors
        # when the dtype is supported; otherwise we do a manual bit-cast.
        scale_f32 = _e8m0_to_f32(scale)
        return _dequant_fp8_block(
            tensor, scale_f32, fp8q.block_rows, fp8q.block_cols, dtype,
        )
    return _dequant_fp8_block(
        tensor, scale, fp8q.block_rows, fp8q.block_cols, dtype,
    )


def _expert_fp8_residency_decision(model, fp8q) -> tuple[bool, str]:
    """Decide FP8-resident routed experts for THIS load, and say why.

    Starts from ``expert_fp8_resident_for(fp8q)`` (explicit env, else the
    native block-FP8 [128,128] e4m3 rule). When that is an AUTO "on", the model
    is checked before ``Fp8ExpertResidency`` can raise on it:

      * no routed ``DeepseekMoE`` module with an ``nn.ModuleList`` of experts
        (a dense FP8 model): residency would only warn and no-op, so stay off;
      * an expert dim (2*I, K, I) that does not tile the 128x128 grid, or
        inconsistent expert shapes: the auto rule falls back to the dequantized
        load. Since 2026-12-16 ``Fp8ExpertResidency`` zero-pads an off-block
        expert width (I, 704 -> 768 on DeepSeek-V2-Lite at TP=2;).
        Auto stays off there because the padded FP8 experts are slower than
        bf16 at the real width at both ends of the batch range. Measured
        2026-12-17 on one RTX PRO 6000 (E=64, top-6, K=2048; script in PR
        #1283): W8A16 took 59 us vs 19 us at 1 token, and 1.3-1.9x the bf16
        time at 1,024-4,096 tokens. The node throttled from heat, so treat the
        ratios as rough. An explicit flag
        gets the padding.

    An explicit ``TND_EXPERT_FP8_RESIDENT=1`` skips both checks and keeps the
    loud errors of ``Fp8ExpertResidency`` (the operator asked for it).
    """
    on, reason = expert_fp8_resident_for(fp8q)
    if not on or expert_fp8_resident_env() is not None:
        return on, reason
    moes = [(n, m) for n, m in model.named_modules() if _is_routed_moe(m)]
    if not moes:
        return False, "auto: no routed MoE module with per-expert Linears in this model"
    for name, mod in moes:
        ref = mod.experts[0]
        two_i, k = ref.gate_up_proj.weight.shape
        kd, i = ref.down_proj.weight.shape
        if any(d % FP8_MOE_BLOCK for d in (two_i, k, i)) or kd != k or two_i != 2 * i:
            return False, (
                f"auto: expert dims of {name!r} (w1 [{two_i}, {k}], w2 [{kd}, {i}]) "
                f"do not tile the {FP8_MOE_BLOCK}x{FP8_MOE_BLOCK} grid"
            )
    return True, reason


def _log_fp8_block_plan(fp8q) -> None:
    """Log what this load will ACTUALLY do with a block-FP8 checkpoint.

    The line once read "dequantizing converted weights on load -- validation
    path" unconditionally, before `expert_fp8_resident()` was consulted, and
    denied a resident GLM-5.2 load (8xB300, 2026-09-04). It now reports the
    loader's own expert decision, `fp8q.expert_residency` (an `(on, reason)`
    from `_expert_fp8_residency_decision`), else the config-only rule. Experts
    and dense linears are reported separately: their flags are independent."""
    from tnd.config import dense_fp8_resident

    decision = getattr(fp8q, "expert_residency", None)
    on, reason = decision if decision is not None else expert_fp8_resident_for(fp8q)
    experts = (f"FP8-resident (e4m3 payload + fp32 block scales; {reason})"
               if on
               else f"dequantized on load (validation path, ~2x memory; {reason})")
    dense = ("FP8-resident" if dense_fp8_resident()
             else "dequantized on load (~2x memory)")
    logger.info(
        "HF block FP8 checkpoint (block %dx%d): routed experts %s; dense linears %s",
        fp8q.block_rows, fp8q.block_cols, experts, dense,
    )


def _dsa_indexer_policy(config) -> str:
    """Is the sparse-attention indexer REQUIRED, OPTIONAL, or absent?

    The distinction is the whole point, and the loader used to have only one
    setting for both:

        if hasattr(model, "_load_dsa_indexer") and os.environ.get("TND_ENABLE_DSA") == "1":

    For GLM-5.2 (``glm_moe_dsa``) that is right. Its DSA indexer is unimplemented
    in TND, attention runs full over the MLA cache, and the checkpoint's indexer
    tensors are a deliberate skip -- so loading them is opt-in and skipping them
    changes nothing.

    For DeepSeek-V4 it is WRONG. CSA attends only the compressed blocks the
    lightning indexer selects, on every layer whose ``compress_ratios`` entry is
    4 -- 30 of V4-Pro's 61 layers. With ``TND_ENABLE_DSA`` unset the weights
    never load, ``indexer_w``/``indexer_b`` stay None, and attention selects
    against uninitialised state: fluent nonsense, no error. That is the exact
    failure class ``models/deepseek_v4.py`` exists to prevent, reintroduced one
    layer down.

    So the policy is read from the CONFIG, not from an environment variable:

      required -- the architecture's attention selects with the indexer. Load
                  unconditionally and FAIL if the tensors are absent, the way
                  ``shard_tensor`` refuses a shape mismatch rather than leaving a
                  randomly-initialised parameter behind.
      optional -- indexer tensors exist but attention does not consume them.
                  Keep the ``TND_ENABLE_DSA`` opt-in exactly as before.
      absent   -- no indexer in this architecture; skip.
    """
    from tnd.models.deepseek_v41 import is_deepseek_v4
    is_v4 = is_deepseek_v4(getattr(config, "model_type", None),
                           getattr(config, "architectures", None))

    # V4 selects with the indexer only if the config actually asks for selection.
    # A hypothetical V4 config with no index_topk, or with no ratio-4 layer, does
    # not need it -- same discipline as the capability gate, which reports a
    # field only when the checkpoint asks for the feature.
    if is_v4:
        topk = getattr(config, "index_topk", None)
        ratios = getattr(config, "compress_ratios", None)
        if not ratios:
            # DeepseekV4Config DROPS compress_ratios when it constructs itself
            # (models/deepseek_v4.py `_DROPPED_BY_CONFIG_CLASS`); read the file
            # back, or a real V4 load is classified "optional" and logs that
            # the indexer is not executed -- which is false for V4.
            try:
                from tnd.models.deepseek_v4 import compress_ratios_of
                ratios = compress_ratios_of(config) or []
            except Exception:                              # noqa: BLE001
                ratios = []
        selects = bool(topk) and any(int(r) == 4 for r in ratios)
        return "required" if selects else "optional"
    return "optional"


def _load_dsa_indexer_for(model, weights, config, where: str) -> int:
    """Apply ``_dsa_indexer_policy``. Returns the count loaded from ``weights``."""
    if not hasattr(model, "_load_dsa_indexer"):
        return 0
    policy = _dsa_indexer_policy(config)
    if policy == "optional" and os.environ.get("TND_ENABLE_DSA") != "1":
        return 0
    n = model._load_dsa_indexer(weights) or 0
    if policy == "required":
        logger.debug("DSA/CSA indexer: loaded %d tensor(s) from %s", n, where)
    return n


def _assert_dsa_indexer_loaded(model, config, loaded: int) -> None:
    """FAIL CLOSED when an architecture that SELECTS with the indexer got none.

    Same discipline as `shard_tensor`'s shape refusal: a missing indexer leaves
    `indexer_w`/`indexer_b` at None and attention selects against uninitialised
    state, which serves plausible wrong tokens. A crash is strictly better than
    a benchmark number from a model attending the wrong blocks.
    """
    if _dsa_indexer_policy(config) != "required":
        return
    if loaded > 0:
        logger.info("DSA/CSA indexer: %d tensor(s) loaded", loaded)
        return
    raise RuntimeError(
        "This architecture's attention SELECTS with the sparse-attention "
        "indexer (the config asks for index_topk with ratio-4 layers), but the "
        "checkpoint yielded ZERO indexer tensors "
        "(model.layers.N.self_attn.indexer.{weight,bias}). Loading would leave "
        "indexer_w/indexer_b at None and attention would select against "
        "uninitialised state -- fluent wrong output, no error. Refusing.\n"
        "  * If the checkpoint genuinely has no indexer, it is not the "
        "architecture its config declares.\n"
        "  * TND_ENABLE_DSA is NOT consulted here on purpose: it gates the "
        "OPTIONAL indexer (GLM-5.2, whose attention ignores it), and using it "
        "to gate a MANDATORY one is how this defect arose."
    )


# ---------------------------------------------------------------------------
# V4 lightning indexer checkpoint key remap (W4 → W5c).
#
# DeepSeek-V4 ships the indexer under ``attn.indexer.*`` (DeepSeek-native
# naming, no ``self_attn`` prefix) with specific sub-module names that
# differ from GLM-5.2's flat ``indexer.weight`` / ``indexer.bias``.
#
# W5a: the ``DeepseekV4Attention`` wrapper now carries REAL ``indexer.*``
# nn.Parameters / nn.Linears, so indexer tensors flow through the NORMAL
# parameter walk exactly once (via ``_v4_remap_key``).  There is NO
# ``_load_dsa_indexer`` double-load for V4 — ``TndDeepseekV4Model`` does
# not define that method.
#
# The suffix set is kept for ``_is_v4_indexer_key``, which prevents
# GLM-5.2-style ``indexer.weight`` / ``indexer.bias`` keys from being
# mis-classified as deliberate skips when they appear alongside V4 keys
# in a mixed checkpoint.  The V4 indexer's own keys are remapped by
# ``_v4_remap_key`` and never reach ``_classify_deliberate_skip``.
#
# Suffixes are the indexer-OWN compressor's weights, NOT the attention
# compressor's (which lives at ``attn.compressor.*`` and is handled by
# the V4 remap separately).  ``indexer.wq_b.scale`` is the FP8 scale
# companion for ``indexer.wq_b.weight``; it is skipped by the shard walk's
# V4 scale-suffix filter, not by this set.
# ---------------------------------------------------------------------------
_V4_INDEXER_KEY_SUFFIXES = frozenset({
    "indexer.wq_b.weight",
    "indexer.wq_b.scale",
    "indexer.weights_proj.weight",
    "indexer.compressor.wkv.weight",
    "indexer.compressor.wgate.weight",
    "indexer.compressor.ape",
    "indexer.compressor.norm.weight",
})


def _is_v4_indexer_key(hf_key: str) -> bool:
    """True iff ``hf_key`` is a V4 lightning-indexer checkpoint tensor.

    Matches ``layers.N.attn.indexer.{wq_b,weights_proj,compressor.wkv,
    compressor.wgate,compressor.ape,compressor.norm}``: the DeepSeek-native
    naming, the only form ``_v4_remap_key`` remaps (no ``model.`` prefix,
    ``attn`` not ``self_attn``). V4 indexer tensors load through the normal
    parameter walk, so they are never a deliberate skip.

    GLM-5.2 names its indexer ``model.layers.N.self_attn.indexer.*`` and shares
    two suffixes with V4 (``wq_b.weight``, ``weights_proj.weight``). Before the
    prefix check those two were taken for V4 keys and dropped without a count:
    the tiny GLM-5.2 checkpoint of
    ``test_model_loader_fp8.py::test_roundtrip_pow2_exact_sharded`` logged 6
    skipped indexer tensors where it holds 10.
    """
    if not (hf_key.startswith("layers.") and ".attn.indexer." in hf_key):
        return False
    return any(hf_key.endswith(suffix) for suffix in _V4_INDEXER_KEY_SUFFIXES)

def dropped_tensor_prefixes(config) -> tuple[str, ...]:
    """Checkpoint tensor-name prefixes a text-only load of ``config`` drops, or ``()``.

    ``load_model`` drops them with a count (`_classify_deliberate_skip`), so they never
    reach the GPU. Qwen3.5/3.6-MoE: ``model.visual.`` and ``mtp.``. A KV-pool estimate that
    counts a checkpoint's bytes from its file headers calls this to leave them out, and so
    reads the same weight bytes the loader allocates. ``config`` is the checkpoint's
    top-level config (the wrapper's, not its ``text_config``). A plain architecture, or a
    wrapper whose unwrap refuses this checkpoint, gives ``()``: an estimate never stops a
    start, and the loader raises the refusal itself."""
    import copy
    for arch in getattr(config, "architectures", None) or ():
        unwrap = get_text_tower_unwrap(arch)
        if unwrap is None:
            continue
        try:
            return tuple(unwrap(copy.deepcopy(config)).drop_prefixes)
        except Exception as e:  # noqa: BLE001 -- see the docstring
            logger.info("auto-config: no dropped-tensor list for %s (%s)", arch, e)
            return ()
    return ()


def _classify_deliberate_skip(
    hf_key: str, num_layers: int | None,
    drop_prefixes: tuple[str, ...] = (),
) -> str | None:
    """Classify checkpoint keys TND deliberately drops, or None.

    GLM-5.2 (glm_moe_dsa) ships two tensor families with no target module here:
    ``self_attn.indexer.*`` (the DSA sparse-attention indexer — not implemented)
    and ``model.layers.N.*`` with N >= ``num_hidden_layers`` (the MTP
    speculative-decoding layer). DeepSeek-V4 uses a native ``mtp.N.*`` prefix
    for the same MTP block. Any other unmapped key stays an ordinary silent
    skip, exactly as before.
    """
    # V4 lightning-indexer keys are remapped by _v4_remap_key to real
    # params on the W5a wrapper — they are never a deliberate skip.  This
    # check also prevents GLM-5.2 flat indexer.weight/bias from being
    # skipped when TND_ENABLE_DSA is set.
    # Wrapper towers a text-only load drops (Kimi's vision_tower/mm_projector).
    # Counted rather than silent: 335 unmapped tensors with no explanation is
    # indistinguishable from a remap that has quietly stopped matching.
    for drop in drop_prefixes:
        if hf_key.startswith(drop):
            return "wrapper_tower"
    if _is_v4_indexer_key(hf_key):
        return None
    if ".indexer." in hf_key and os.environ.get("TND_ENABLE_DSA") != "1":
        return "indexer"
    # DeepSeek-V4 native MTP: ``mtp.N.*`` (Phase 3 — deliberate skip).
    if hf_key.startswith("mtp."):
        return "mtp"
    if num_layers is not None:
        parts = hf_key.split(".")
        for i in range(len(parts) - 1):
            if parts[i] == "layers" and parts[i + 1].isdigit():
                if int(parts[i + 1]) >= num_layers:
                    return "mtp"
                break
    return None


def _log_deliberate_skips(skipped: dict[str, int]) -> None:
    """One closing line per deliberately-dropped tensor family — only when such
    tensors were seen, so loads of other models log exactly as before."""
    if skipped["indexer"]:
        logger.warning(
            "skipped %d DSA-indexer tensors (DSA not implemented)",
            skipped["indexer"],
        )
    if skipped["mtp"]:
        logger.warning(
            "skipped %d MTP-layer tensors (speculative decoding unbuilt)",
            skipped["mtp"],
        )
    if skipped.get("wrapper_tower"):
        logger.info(
            "skipped %d non-text tower tensors (text-only load)",
            skipped["wrapper_tower"],
        )


def _load_weights(
    model: nn.Module,
    model_name_or_path: str,
    dtype: torch.dtype,
    device: str,
    trust_remote_code: bool,
    config: PretrainedConfig,
    revision: str | None = None,
    tensor_prefix: str | None = None,
    drop_prefixes: tuple[str, ...] = (),
) -> None:
    """Load weights from HuggingFace safetensors/bin files into TND model."""
    from safetensors.torch import load_file
    import json
    import os

    model_path = _resolve_model_path(model_name_or_path, revision, trust_remote_code)

    # Try safetensors index first, then single file, then pytorch_model
    index_file = os.path.join(model_path, "model.safetensors.index.json")
    single_safetensors = os.path.join(model_path, "model.safetensors")

    if os.path.exists(index_file):
        _load_sharded_safetensors(
            model, model_path, index_file, dtype, device, config,
            tensor_prefix, drop_prefixes,
        )
    elif os.path.exists(single_safetensors):
        _load_single_safetensors(
            model, single_safetensors, dtype, device, config,
            tensor_prefix, drop_prefixes,
        )
    else:
        # Fallback: use HuggingFace's from_pretrained to get state_dict
        _load_via_hf(
            model, model_name_or_path, dtype, device, trust_remote_code, config,
            revision, tensor_prefix, drop_prefixes,
        )


# Files the weight loader reads from a checkpoint folder, before the shards.
# `_load_weights` reads `model.safetensors.index.json` (or one
# `model.safetensors`); config and generation json and the tokenizer files are
# what the rest of the engine reads from the same folder. A repo also carries
# README.md, LICENSE and .gitattributes, which nothing here reads: a cache
# fetched with `allow_patterns` lacks them, and huggingface_hub >= 1.x
# (`_snapshot_download.py:_raise_if_incomplete_snapshot`) refuses such a cache
# offline when asked for the whole repo.
_LOADER_META_PATTERNS = (
    "config.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "model.safetensors",
    "tokenizer*",
    "special_tokens_map.json",
    "vocab*",
    "merges*",
    "added_tokens.json",
    "chat_template*",
    "*.jinja",
    "*.model",
    "*.tiktoken",
)


def _hub_storage_folder(repo_id: str) -> str:
    """`<hub cache>/models--<org>--<name>`, the folder snapshot_download uses."""
    from huggingface_hub import constants
    return os.path.join(constants.HF_HUB_CACHE,
                        "models--" + repo_id.replace("/", "--"))


def _cached_snapshot_folder(repo_id: str, revision: str | None) -> str | None:
    """The cached snapshot folder for `revision`, read off disk with no hub call.

    `refs/<revision>` names the commit, or a commit hash names its folder
    directly; the same two rules as `csrc/serve_auto/model_config.cpp:
    cached_config_path`, so Python and C++ read the same folder. With no ref,
    no folder is guessed: a lone snapshot may be another revision. None when
    the cache has no folder for the revision or the folder has no config.json."""
    storage = _hub_storage_folder(repo_id)
    rev = revision or "main"
    snapshots = os.path.join(storage, "snapshots")
    commit = None
    ref = os.path.join(storage, "refs", rev)
    if os.path.isfile(ref):
        with open(ref) as fh:
            commit = fh.read().strip()
    elif os.path.isdir(os.path.join(snapshots, rev)):
        commit = rev
    if not commit:
        return None
    folder = os.path.join(snapshots, commit)
    if not os.path.isfile(os.path.join(folder, "config.json")):
        return None
    return folder


def _index_shards(folder: str) -> list[str] | None:
    """Shard file names `model.safetensors.index.json` names, or None without an index."""
    import json
    index = os.path.join(folder, "model.safetensors.index.json")
    if not os.path.isfile(index):
        return None
    with open(index) as fh:
        return sorted(set(json.load(fh)["weight_map"].values()))


def _missing_weights(folder: str) -> list[str]:
    """Weight files the loader needs that `folder` lacks (a broken blob link counts).

    With no safetensors index, the folder needs `model.safetensors`, or the
    `pytorch_model*.bin` files `_load_via_hf` reads."""
    shards = _index_shards(folder)
    if shards is None:
        if os.path.isfile(os.path.join(folder, "model.safetensors")):
            return []
        if any(n.startswith("pytorch_model") and n.endswith((".bin", ".bin.index.json"))
               for n in os.listdir(folder)):
            return []
        return ["model.safetensors"]
    return [s for s in shards if not os.path.isfile(os.path.join(folder, s))]


def _resolve_model_path(
    model_name_or_path: str,
    revision: str | None = None,
    trust_remote_code: bool = False,
) -> str:
    """Local folder holding the checkpoint, downloading only what the loader reads.

    A local directory is returned as given. A repo id goes through
    `snapshot_download` twice: once for `_LOADER_META_PATTERNS` (plus `*.py`
    with trust_remote_code), then for the exact shards the index names. When the
    hub is offline or a call fails, the cached snapshot folder for the revision
    is used if it holds config.json and every shard the index names; a folder
    that lacks a shard fails here, naming the shard."""
    if os.path.isdir(model_name_or_path):
        return model_name_or_path

    from huggingface_hub import snapshot_download
    patterns = list(_LOADER_META_PATTERNS)
    if trust_remote_code:
        patterns.append("*.py")
    try:
        folder = snapshot_download(model_name_or_path, revision=revision,
                                   allow_patterns=patterns)
        shards = _index_shards(folder)
        if shards:
            # The folder name is the commit hash: the shards come from the
            # same commit as the index, even if the branch moves in between.
            folder = snapshot_download(model_name_or_path,
                                       revision=os.path.basename(folder),
                                       allow_patterns=shards)
        return folder
    except Exception as exc:  # noqa: BLE001 -- the cache decides below
        folder = _cached_snapshot_folder(model_name_or_path, revision)
        if folder is None:
            raise
        missing = _missing_weights(folder)
        if missing:
            shown = ", ".join(missing[:3])
            if len(missing) > 3:
                shown += f", ... ({len(missing) - 3} more)"
            raise FileNotFoundError(
                f"{model_name_or_path!r}: the cached snapshot {folder} lacks "
                f"{len(missing)} weight shard(s) that model.safetensors.index.json "
                f"names ({shown}), and snapshot_download could not fetch them "
                f"({type(exc).__name__}: {exc})"
            ) from exc
        logger.warning(
            "model_loader: using cached snapshot %s for %s: snapshot_download "
            "raised %s and the folder holds config.json and every indexed shard",
            folder, model_name_or_path, type(exc).__name__)
        return folder


def _load_sharded_safetensors(
    model: nn.Module,
    model_path: str,
    index_file: str,
    dtype: torch.dtype,
    device: str,
    config: PretrainedConfig,
    tensor_prefix: str | None = None,
    drop_prefixes: tuple[str, ...] = (),
) -> None:
    """Load sharded safetensors files."""
    from safetensors.torch import load_file
    import json
    import os

    with open(index_file) as f:
        index = json.load(f)

    weight_map = index["weight_map"]
    tnd_state = dict(model.named_parameters())
    tnd_buffers = dict(model.named_buffers())
    tnd_keys = frozenset(tnd_state.keys()) | frozenset(tnd_buffers.keys())
    fuse_buf = _FuseBuffer()
    skipped: dict[str, int] = {"indexer": 0, "mtp": 0, "wrapper_tower": 0}
    num_layers = getattr(config, "num_hidden_layers", None)
    fp8q = _fp8_block_quant_config(config)
    v4_quant = _is_v4_quant(config)
    scale_suffix = _scale_suffix_for(config)
    # One decision per load (explicit env, else the native block-FP8 rule),
    # shared by the log line and the residency builder below.
    fp8_res_on, fp8_res_reason = _expert_fp8_residency_decision(model, fp8q)
    if fp8q is not None:
        fp8q.expert_residency = (fp8_res_on, fp8_res_reason)
        _log_fp8_block_plan(fp8q)

    # EP Phase 0: with TND_EP_WORLD_SIZE > 1 this rank loads only its local
    # expert slice; non-local mlp.experts.N.* keys are skipped below.
    ep_world, ep_rank_, ep_n_local = _ep_expert_shard_for_loader(config)
    # TP Phase 0: slice each fragment to this rank AFTER the EP expert
    # selection above and BEFORE any fusion concat / device copy
    # (plan rule 1 + the EP shard-then-quantize ordering, rule 9).
    tp = _tp_shard_for_loader(config)

    # FP8-resident MoE experts (auto for native block-FP8 [128,128]; TND_EXPERT_FP8_RESIDENT overrides): routed-expert fragments
    # land in the pre-allocated e4m3 SoA stacks (shard-then-quantize — the EP
    # rewrite above has already selected the local shard) instead of bf16
    # parameters. None when residency is off ⇒ the walk below is byte-identical.
    fp8_res = (
        Fp8ExpertResidency(model, device, fp8q, tp)
        if fp8_res_on else None
    )

    # int4-resident MoE experts. Not a flag: a pack-quantized checkpoint has
    # no other readable form, and dequantizing Kimi's experts to bf16 would be
    # 1.89 TiB against a 1.13-1.44 TiB node. None for every other checkpoint
    # ⇒ the walk below is byte-identical.
    int4q = _pack_quantized_config(config)
    int4_res = (
        Int4ExpertResidency(model, device, int4q, tp)
        if int4q is not None else None
    )
    # gpt-oss's packed MXFP4 experts (None for every other checkpoint).
    gptoss_res = _gpt_oss_mxfp4_residency(model, device, config)

    # shard_file -> [(hf_key, tnd_key, fuse_role)] — grouped so each shard is
    # opened once. The remap rewrite dropped this initialisation (and
    # fuse_buf's above); every sharded load then died with NameError at the
    # first setdefault.
    shard_to_keys: dict[str, list[tuple[str, str, str | None]]] = {}
    for hf_key, shard_file in weight_map.items():
        if gptoss_res is not None and gptoss_res.slot_for(hf_key) is not None:
            shard_to_keys.setdefault(shard_file, []).append((hf_key, hf_key, _GPT_OSS_MXFP4))
            continue
        # Scale-companion tensors are dequant inputs for their sibling
        # weight, never standalone parameters. V4 uses ``.scale``, HF
        # block-FP8 uses ``_scale_inv``.
        if scale_suffix is not None and hf_key.endswith(scale_suffix):
            continue
        if fp8q is not None and hf_key.endswith(_FP8_SCALE_SUFFIX):
            continue
        logical_key = _int4_logical_key(hf_key, int4_res is not None)
        if logical_key is None:
            continue  # pack-quantized scale/shape companion
        route_key = _ep_local_expert_key(
            logical_key, ep_world, ep_rank_, ep_n_local
        )
        if route_key is None:
            continue  # non-local expert — this EP rank never loads it
        tnd_key, fuse_role = _remap_key(
            route_key, tnd_keys, tensor_prefix, drop_prefixes
        )
        if tnd_key and (tnd_key in tnd_state or tnd_key in tnd_buffers):
            shard_to_keys.setdefault(shard_file, []).append(
                (logical_key, tnd_key, fuse_role)
            )
        else:
            category = _classify_deliberate_skip(
                hf_key, num_layers, drop_prefixes
            )
            if category is not None:
                skipped[category] += 1

    # Load one shard at a time
    # Accumulated across shards: indexer tensors can live in any of them,
    # so the verdict is only meaningful after the LAST one.
    _dsa_loaded = 0
    _indexer_params_loaded = 0  # V4 indexer params loaded via normal walk
    for shard_file, key_pairs in shard_to_keys.items():
        shard_path = os.path.join(model_path, shard_file)
        logger.info(f"Loading shard: {shard_file}")
        shard = load_file(shard_path, device="cpu")

        for hf_key, tnd_key, fuse_role in key_pairs:
            if fuse_role == _GPT_OSS_MXFP4:
                gptoss_res.fill(hf_key, shard[hf_key])
                continue
            # int4 first: `hf_key` here is the SYNTHESIZED logical `.weight`
            # name, which is deliberately not a key in the shard -- the real
            # tensors are its weight_packed/weight_scale siblings, which
            # `fill` resolves. Checking shard membership before this would
            # drop every routed expert.
            if int4_res is not None:
                slot = int4_res.slot_for(tnd_key, fuse_role)
                if slot is not None:
                    int4_res.fill(slot, shard, hf_key, shard_file)
                    continue
            if hf_key not in shard:
                continue
            if fp8_res is not None:
                slot = fp8_res.slot_for(tnd_key, fuse_role)
                if slot is not None:
                    fp8_res.fill(slot, shard, hf_key, shard_file, fp8q, dtype)
                    continue
            # FP8-RESIDENT DENSE LINEAR, BEFORE _materialize_weight DEQUANTIZES.
            #
            # `_materialize_weight` turns a block-FP8 weight into bf16, which is
            # why tnd_serve carried 176 GiB/GPU on GLM-5.2 where vllm carried 88.
            # `kernels/fp8_linear_triton` was written to consume the checkpoint's
            # own bundle and was wired to nothing. This is the wiring, for the
            # DENSE half; the experts go through Fp8ExpertResidency above.
            if _dense_fp8_resident_active(fp8q, fuse_role, tnd_key):
                if _install_blockfp8_linear(
                    model, tnd_key, shard, hf_key, shard_file, fp8q, tp, device
                ):
                    continue
            weight = _materialize_weight(shard, hf_key, shard_file, fp8q, dtype,
                                          scale_suffix=scale_suffix)
            weight = shard_tensor(tnd_key, fuse_role, weight, tp)
            # V4 tid2eid hash-routing table: load into the pre-allocated
            # persistent buffer (int32, not a Parameter).
            if fuse_role == "buffer":
                _set_buffer(model, tnd_key, weight.to(device))
                continue
            if fuse_role is not None:
                fuse_buf.add(tnd_key, fuse_role, weight, model, dtype, device)
                continue
            # Track indexer params loaded via the normal walk for V4
            # (the W5a wrapper carries real indexer.* params). These
            # count toward the DSA assertion so a V4 checkpoint with no
            # indexer tensors still fails closed.
            if v4_quant and ".attn.indexer." in tnd_key:
                _indexer_params_loaded += 1
            param = tnd_state[tnd_key]
            if weight.shape != param.shape:
                # FAIL CLOSED. This branch is only reachable when the model HAS
                # this parameter and the checkpoint HAS a tensor for it and they
                # disagree -- there is no benign case. Skipping the assignment
                # (the previous behaviour) leaves the parameter at its RANDOM
                # initialisation and lets the server come up and serve
                # benchmark numbers from a partially-random model. A crash is
                # strictly better than a plausible wrong number.
                #
                # HISTORY (do not restore): this message used to assert a
                # load-then-shard ordering race -- shard_tensor slicing the
                # checkpoint while shard_for_tp resized parameters only AFTER
                # load. That was real (GLM-5.1-FP8 @ TP=8 skipped every layer's
                # o_proj.weight, leaving random weights behind) and was FIXED on
                # 2026-07-29: load_model now calls shard_for_tp BEFORE
                # _load_weights (see the ORDERING note in load_model).
                #
                # Asserting that dead cause actively misdirected the next
                # investigation: DeepSeek-V2-Lite @ TP=2 hit this on
                # embed_tokens.weight while the log directly above it read
                # "sharding model geometry ... BEFORE weight load". The true
                # cause was a COVERAGE gap -- shard_for_tp sharded lm_head but
                # not embed_tokens, while the loader sliced both.
                #
                # So diagnose from the numbers instead of asserting a cause:
                # whichever side is larger by exactly the TP world identifies
                # who failed to shard. _diagnose_shape_mismatch does that and
                # names the specific fix.
                #
                # TND_ALLOW_SHAPE_MISMATCH=1 restores skip-and-warn for
                # deliberate debugging. It must never be set for a benchmark:
                # results from such a process are not attributable to the model.
                msg = (
                    f"Shape mismatch for {tnd_key}: "
                    f"expected {tuple(param.shape)}, got {tuple(weight.shape)}. "
                    f"Refusing to leave this parameter randomly initialised -- a "
                    f"crash is strictly better than a plausible wrong number. "
                    + _diagnose_shape_mismatch(
                        tnd_key, tuple(param.shape), tuple(weight.shape), tp,
                    )
                    + f" Set TND_ALLOW_SHAPE_MISMATCH=1 to downgrade to a "
                      f"warning for debugging ONLY -- never for a benchmark."
                )
                if os.environ.get("TND_ALLOW_SHAPE_MISMATCH") == "1":
                    logger.warning(msg)
                    continue
                raise RuntimeError(msg)
            _set_parameter(model, tnd_key, weight.to(device))

        _dsa_loaded += _load_dsa_indexer_for(model, shard, config, shard_file)

        del shard
        gc.collect()

    fuse_buf.assert_drained()
    if fp8_res is not None:
        fp8_res.finalize()
    if int4_res is not None:
        int4_res.finalize()
    if gptoss_res is not None:
        gptoss_res.finalize()
    _assert_dsa_indexer_loaded(model, config, _dsa_loaded + _indexer_params_loaded)
    _log_deliberate_skips(skipped)


def _load_single_safetensors(
    model: nn.Module,
    path: str,
    dtype: torch.dtype,
    device: str,
    config: PretrainedConfig,
    tensor_prefix: str | None = None,
    drop_prefixes: tuple[str, ...] = (),
) -> None:
    """Load a single safetensors file."""
    from safetensors.torch import load_file

    logger.info(f"Loading weights from {path}")
    state_dict = load_file(path, device="cpu")
    tnd_state = dict(model.named_parameters())
    tnd_buffers = dict(model.named_buffers())
    tnd_keys = frozenset(tnd_state.keys()) | frozenset(tnd_buffers.keys())
    fuse_buf = _FuseBuffer()
    skipped: dict[str, int] = {"indexer": 0, "mtp": 0, "wrapper_tower": 0}
    num_layers = getattr(config, "num_hidden_layers", None)
    fp8q = _fp8_block_quant_config(config)
    v4_quant = _is_v4_quant(config)
    scale_suffix = _scale_suffix_for(config)
    # One decision per load (explicit env, else the native block-FP8 rule),
    # shared by the log line and the residency builder below.
    fp8_res_on, fp8_res_reason = _expert_fp8_residency_decision(model, fp8q)
    if fp8q is not None:
        fp8q.expert_residency = (fp8_res_on, fp8_res_reason)
        _log_fp8_block_plan(fp8q)

    # EP Phase 0: same expert sharding as the sharded walk above.
    ep_world, ep_rank_, ep_n_local = _ep_expert_shard_for_loader(config)
    # TP Phase 0: slice each fragment to this rank AFTER the EP expert
    # selection above and BEFORE any fusion concat / device copy
    # (plan rule 1 + the EP shard-then-quantize ordering, rule 9).
    tp = _tp_shard_for_loader(config)

    # FP8-resident MoE experts: same seam and decision as the sharded walk
    # (None ⇒ byte-identical below).
    fp8_res = (
        Fp8ExpertResidency(model, device, fp8q, tp)
        if fp8_res_on else None
    )

    # int4-resident MoE experts. Not a flag: a pack-quantized checkpoint has
    # no other readable form, and dequantizing Kimi's experts to bf16 would be
    # 1.89 TiB against a 1.13-1.44 TiB node. None for every other checkpoint
    # ⇒ the walk below is byte-identical.
    int4q = _pack_quantized_config(config)
    int4_res = (
        Int4ExpertResidency(model, device, int4q, tp)
        if int4q is not None else None
    )

    gptoss_res = _gpt_oss_mxfp4_residency(model, device, config)

    _indexer_params_loaded = 0
    for hf_key in state_dict:
        if gptoss_res is not None and gptoss_res.slot_for(hf_key) is not None:
            gptoss_res.fill(hf_key, state_dict[hf_key])
            continue
        # Scale-companion tensors are dequant inputs, not parameters.
        if scale_suffix is not None and hf_key.endswith(scale_suffix):
            continue
        if fp8q is not None and hf_key.endswith(_FP8_SCALE_SUFFIX):
            continue
        logical_key = _int4_logical_key(hf_key, int4_res is not None)
        if logical_key is None:
            continue  # pack-quantized scale/shape companion
        route_key = _ep_local_expert_key(
            logical_key, ep_world, ep_rank_, ep_n_local
        )
        if route_key is None:
            continue  # non-local expert — this EP rank never loads it
        tnd_key, fuse_role = _remap_key(
            route_key, tnd_keys, tensor_prefix, drop_prefixes
        )
        if not tnd_key or (tnd_key not in tnd_state and tnd_key not in tnd_buffers):
            category = _classify_deliberate_skip(
                hf_key, num_layers, drop_prefixes
            )
            if category is not None:
                skipped[category] += 1
            continue
        if int4_res is not None:
            slot = int4_res.slot_for(tnd_key, fuse_role)
            if slot is not None:
                int4_res.fill(slot, state_dict, hf_key, path)
                continue
        if fp8_res is not None:
            slot = fp8_res.slot_for(tnd_key, fuse_role)
            if slot is not None:
                fp8_res.fill(slot, state_dict, hf_key, path, fp8q, dtype)
                continue
        weight = _materialize_weight(state_dict, hf_key, path, fp8q, dtype,
                                     scale_suffix=scale_suffix)
        weight = shard_tensor(tnd_key, fuse_role, weight, tp)
        if fuse_role == "buffer":
            _set_buffer(model, tnd_key, weight.to(device))
            continue
        if fuse_role is not None:
            fuse_buf.add(tnd_key, fuse_role, weight, model, dtype, device)
            continue
        if v4_quant and ".attn.indexer." in tnd_key:
            _indexer_params_loaded += 1
        param = tnd_state[tnd_key]
        if weight.shape == param.shape:
            _set_parameter(model, tnd_key, weight.to(device))

    _dsa_loaded = _load_dsa_indexer_for(model, state_dict, config, path)
    _assert_dsa_indexer_loaded(model, config, _dsa_loaded + _indexer_params_loaded)

    fuse_buf.assert_drained()
    if fp8_res is not None:
        fp8_res.finalize()
    if int4_res is not None:
        int4_res.finalize()
    if gptoss_res is not None:
        gptoss_res.finalize()
    _log_deliberate_skips(skipped)
    del state_dict
    gc.collect()


def _load_via_hf(
    model: nn.Module,
    model_name_or_path: str,
    dtype: torch.dtype,
    device: str,
    trust_remote_code: bool,
    config: PretrainedConfig,
    revision: str | None = None,
    tensor_prefix: str | None = None,
    drop_prefixes: tuple[str, ...] = (),
) -> None:
    """Fallback: load via HuggingFace AutoModelForCausalLM, extract state_dict."""
    from transformers import AutoModelForCausalLM

    if _gpt_oss_mxfp4_residency(model, device, config) is not None:
        # HF's from_pretrained dequantizes mxfp4 experts to bf16 (229 GB for gpt-oss-120b),
        # which this model's packed stacks cannot take. gpt-oss ships safetensors.
        raise RuntimeError(f"{model_name_or_path}: an mxfp4 gpt-oss checkpoint loads from its "
                           f"safetensors only (model.safetensors or its index); none was found")

    logger.info("Loading via HuggingFace AutoModelForCausalLM (fallback)")
    hf_model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=dtype,
        trust_remote_code=trust_remote_code,
        revision=revision,
        device_map="cpu",
    )

    hf_state = hf_model.state_dict()
    tnd_state = dict(model.named_parameters())
    tnd_buffers = dict(model.named_buffers())
    tnd_keys = frozenset(tnd_state.keys()) | frozenset(tnd_buffers.keys())
    fuse_buf = _FuseBuffer()
    skipped: dict[str, int] = {"indexer": 0, "mtp": 0, "wrapper_tower": 0}
    num_layers = getattr(config, "num_hidden_layers", None)
    v4_quant = _is_v4_quant(config)
    scale_suffix = _scale_suffix_for(config)

    loaded = 0
    _indexer_params_loaded = 0  # V4 indexer params loaded via normal walk
    # EP Phase 0: same expert sharding as the safetensors walks above.
    ep_world, ep_rank_, ep_n_local = _ep_expert_shard_for_loader(config)

    # FP8-resident MoE experts: same seam as the safetensors walks. This
    # fallback has no block config (``from_pretrained`` materializes dequantized
    # weights), so only an explicit TND_EXPERT_FP8_RESIDENT=1 turns residency
    # on here (quantize-at-load); the native-checkpoint auto rule needs fp8q.
    fp8_res = (
        Fp8ExpertResidency(model, device, None)
        if expert_fp8_resident_for(None)[0] else None
    )

    # A pack-quantized checkpoint CANNOT come through this door.
    # `from_pretrained` materializes dequantized weights, which for Kimi's
    # routed experts is 1.89 TiB against a 1.13-1.44 TiB node -- an OOM far
    # from its cause, or worse, a silent success on a small model that
    # establishes a path the big one cannot use. Refuse here instead.
    if _pack_quantized_config(config) is not None:
        raise RuntimeError(
            f"{model_name_or_path} is compressed-tensors pack-quantized, but "
            "no safetensors index or single-file checkpoint was found, so the "
            "loader fell back to transformers `from_pretrained`. That path "
            "materializes dequantized bf16 weights and cannot hold packed "
            "int4 experts resident. Remedy: fetch a checkpoint that ships "
            "model.safetensors(.index.json)."
        )
    int4_res = None
    # TP Phase 0: slice each fragment to this rank AFTER the EP expert
    # selection above and BEFORE any fusion concat / device copy
    # (plan rule 1 + the EP shard-then-quantize ordering, rule 9).
    tp = _tp_shard_for_loader(config)
    for hf_key, tensor in hf_state.items():
        route_key = _ep_local_expert_key(hf_key, ep_world, ep_rank_, ep_n_local)
        if route_key is None:
            continue  # non-local expert — this EP rank never loads it
        tnd_key, fuse_role = _remap_key(
            route_key, tnd_keys, tensor_prefix, drop_prefixes
        )
        if not tnd_key or (tnd_key not in tnd_state and tnd_key not in tnd_buffers):
            category = _classify_deliberate_skip(
                hf_key, num_layers, drop_prefixes
            )
            if category is not None:
                skipped[category] += 1
            continue
        # Same order as the two safetensors walks: the fp8 residency branch
        # consumes expert tensors from the RAW store and continues, so
        # shard_tensor only ever sees what remains. The two are disjoint today
        # — TP Phase 0 shards dense Linears (expert keys match no TP rule) and
        # expert sharding belongs to EP; TP x fp8-resident MoE is the Phase 2
        # composition and is not exercised here.
        if fp8_res is not None:
            slot = fp8_res.slot_for(tnd_key, fuse_role)
            if slot is not None:
                fp8_res.fill(
                    slot, hf_state, hf_key, model_name_or_path, None, dtype)
                continue
        tensor = shard_tensor(tnd_key, fuse_role, tensor, tp)
        if fuse_role == "buffer":
            _set_buffer(model, tnd_key, tensor.to(device))
            continue
        if fuse_role is not None:
            if fuse_buf.add(tnd_key, fuse_role, tensor, model, dtype, device):
                loaded += 1
            continue
        param = tnd_state[tnd_key]
        if tensor.shape == param.shape:
            _set_parameter(model, tnd_key, tensor.to(dtype=dtype, device=device))
            loaded += 1
            # Count indexer params ACTUALLY LOADED via the normal walk, same
            # as the two safetensors walks. Counting the model's indexer keys
            # instead (what the remap rewrite briefly did) satisfies the DSA
            # assertion even when nothing loaded — exactly the fail-open this
            # assertion exists to prevent: a per-architecture requirement is
            # only a requirement if EVERY path honours it.
            if v4_quant and ".attn.indexer." in tnd_key:
                _indexer_params_loaded += 1

    _dsa_loaded = _load_dsa_indexer_for(model, hf_state, config, "hf_state")
    _assert_dsa_indexer_loaded(model, config, _dsa_loaded + _indexer_params_loaded)

    fuse_buf.assert_drained()
    if fp8_res is not None:
        fp8_res.finalize()
    if int4_res is not None:
        int4_res.finalize()
    _log_deliberate_skips(skipped)
    logger.info(f"Loaded {loaded}/{len(tnd_state)} parameters")

    del hf_model, hf_state
    gc.collect()
