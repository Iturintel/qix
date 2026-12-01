"""2f: checkpoint-key -> module-path mapping for DeepSeek-V4.

WHY THIS IS A TABLE AND NOT A FEW REGEXES. The repo has been bitten three times
in two days by a parameter the model shards or renames with no matching loader
rule (see ``tests/test_model_loader_sharded_params_have_rules.py``): the full
checkpoint tensor meets a differently-named or differently-shaped parameter and
the load refuses -- after the node is paid for and the weights are downloaded.
The defence is to make coverage checkable statically, in both directions:

  * every checkpoint key either maps to a module path or has a stated reason to
    be skipped -- never a silent fall-through;
  * every module parameter is named by some checkpoint key -- an unfilled
    parameter keeps its random init and produces fluent nonsense.

Verified against the real key list of ``deepseek-ai/DeepSeek-V4-Flash``
(``model.safetensors.index.json``, 69,187 tensors, 46 shards, 148.6 GiB) without
downloading any weights.

THE MTP BLOCK. ``mtp.0.*`` is the multi-token-prediction head (1,575 tensors
on Flash: a window-only attention, a full 256-expert FFN, ``e_proj``/``h_proj``,
``enorm``/``hnorm``/``norm`` and its own ``hc_head_*``). It maps to
``mtp.<rest>`` when the stack was built with one (`V4LayerStack(n_mtp_layers=1)`,
`TND_V4_MTP=1`); otherwise it is skipped with a count. `mapping_report` takes
``with_mtp`` so the coverage check knows which of the two it is looking at.

THE DELIBERATE SKIP CLASS:

    ``*.scale``     block-FP8 scale grids. They are not separate parameters in
                    this module tree; they belong to the weight they scale and
                    are consumed by the quantised-load path, so they map to the
                    weight's own path rather than to a parameter of their own.

NAMING. Most of the tree is a prefix rename (``layers.`` -> ``blocks.``). The
exceptions are the places where this implementation flattened a one-parameter
RMSNorm submodule into a bare Parameter, and the two top-level renames
(``norm``/``head``). Those are listed explicitly rather than pattern-matched, so
a future rename breaks a test instead of silently dropping a tensor.
"""
from __future__ import annotations

import re

__all__ = ["SKIP_MTP", "SKIP_SCALE", "remap_v4_key", "skip_reason",
           "mapping_report"]

SKIP_MTP = "mtp"
SKIP_SCALE = "scale"

# Exact top-level renames.
_TOP = {
    "embed.weight": "embed.weight",
    "norm.weight": "final_norm_weight",
    "head.weight": "lm_head.weight",
    "hc_head_fn": "hc_head_fn",
    "hc_head_base": "hc_head_base",
    "hc_head_scale": "hc_head_scale",
}

# Per-layer suffix renames, applied after `layers.N.` -> `blocks.N.`. Only the
# entries whose names actually differ appear here; everything else is identity.
_SUFFIX = {
    "attn_norm.weight": "attn_norm_weight",
    "ffn_norm.weight": "ffn_norm_weight",
    "attn.q_norm.weight": "attn.q_norm_weight",
    "attn.kv_norm.weight": "attn.kv_norm_weight",
}
# The MTP block's own flattened RMSNorms, on top of `_SUFFIX`.
_MTP_SUFFIX = {
    "enorm.weight": "enorm_weight",
    "hnorm.weight": "hnorm_weight",
    "norm.weight": "norm_weight",
}

_LAYER_RE = re.compile(r"^layers\.(\d+)\.(.+)$")
_MTP_RE = re.compile(r"^mtp\.(\d+)\.(.+)$")


def skip_reason(key: str, with_mtp: bool = False) -> str | None:
    """Why this checkpoint key is deliberately not loaded, or None.

    ``with_mtp``: the stack carries the MTP block, so ``mtp.0.*`` LOADS.
    """
    if key.startswith("mtp.") and not with_mtp:
        return SKIP_MTP
    if key.endswith(".scale"):
        return SKIP_SCALE
    return None


def remap_v4_key(key: str, with_mtp: bool = False) -> str | None:
    """Checkpoint key -> module path, or None when deliberately skipped.

    Raises KeyError for a key that is neither mapped nor skippable, so an
    unrecognised tensor is a loud failure rather than a dropped weight.
    """
    if skip_reason(key, with_mtp) is not None:
        return None
    if key in _TOP:
        return _TOP[key]
    m = _LAYER_RE.match(key)
    if m:
        li, rest = m.group(1), m.group(2)
        rest = _SUFFIX.get(rest, rest)
        return f"blocks.{li}.{rest}"
    m = _MTP_RE.match(key)
    if m:
        mi, rest = m.group(1), m.group(2)
        if mi != "0":
            raise KeyError(
                f"V4 checkpoint key {key!r} names MTP block {mi}; the stack "
                f"carries one MTP block (`stack.mtp`). A second one needs its "
                f"own module and a rule here.")
        rest = _MTP_SUFFIX.get(rest, _SUFFIX.get(rest, rest))
        return f"mtp.{rest}"
    raise KeyError(
        f"unrecognised V4 checkpoint key {key!r}: it is not a known "
        f"top-level tensor, not `layers.N.*`, not `mtp.N.*`, and has no skip "
        f"reason. Add a rule or a skip -- do not let it fall through, because "
        f"a dropped tensor leaves a randomly-initialised parameter.")


def mapping_report(ckpt_keys, model_param_names, with_mtp: bool = False) -> dict:
    """Coverage in both directions.

    Returns a dict with:
      ``mapped``          checkpoint key -> module path
      ``skipped``         skip reason -> count
      ``unmapped``        checkpoint keys that raised (should be empty)
      ``missing_in_model`` mapped paths with no such parameter
      ``unfilled``        model parameters no checkpoint key names
    """
    model_params = set(model_param_names)
    mapped: dict[str, str] = {}
    skipped: dict[str, int] = {}
    unmapped: list[str] = []
    for k in ckpt_keys:
        r = skip_reason(k, with_mtp)
        if r is not None:
            skipped[r] = skipped.get(r, 0) + 1
            continue
        try:
            path = remap_v4_key(k, with_mtp)
        except KeyError:
            unmapped.append(k)
            continue
        if path is not None:
            mapped[k] = path
    targets = set(mapped.values())
    return {
        "mapped": mapped,
        "skipped": skipped,
        "unmapped": unmapped,
        "missing_in_model": sorted(targets - model_params),
        "unfilled": sorted(model_params - targets),
    }
