"""DeepSeek-V4.1 checkpoint keys: what each one loads into, or why it is skipped.

TND's V4.1 module tree mirrors the reference implementation's parameter names
(``inference/model.py``), and the checkpoint uses those same names. Checked on the
real ``model.safetensors.index.json`` (96,085 keys): every parameter of the
reference model, built on the real 43-layer layout, is a checkpoint key. The only
other keys are:

- ``<weight>.scale``: the block scales of an FP8 or FP4 ``<weight>``. The reference
  registers them as parameters only when it keeps weights quantised.
- ``vision.*``, ``aligner.*``, ``image_start`` / ``image_end`` / ``image_newline``:
  the vision tower. TND serves V4.1 text only, so these are skipped with a count.
- ``*.ffn.gate.bias_vl``: the routing bias the gate uses for tokens inside an image
  span. Text-only serving never reads it.

So the mapping is the identity, plus the two skips, plus one rule for scales. A
``.scale`` key loads by name when the module tree has a parameter of that name:
the Engram table's scales always do, because the table stays FP8, and so does
every FP8/FP4 weight's scale in a tree that keeps weights quantised. Otherwise
the scale is folded into its weight when the weight is dequantised at load.
``coverage`` checks both ways: no checkpoint key without a destination, no
parameter without a checkpoint key. Either one would leave a parameter at its
random initial value.

Part of the V4.1-Flash model port, Phase 1.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable

__all__ = ["LOAD", "SKIP", "SKIP_VISION", "SKIP_VL_BIAS", "classify_v41_key",
           "coverage", "scale_partner"]

LOAD, SKIP = "load", "skip"
SKIP_VISION = "vision tower (text-only serving)"
SKIP_VL_BIAS = "image-token routing bias (text-only serving)"

_VISION_PREFIXES = ("vision.", "aligner.")
_VISION_KEYS = frozenset({"image_start", "image_end", "image_newline"})


def classify_v41_key(key: str) -> tuple[str, str]:
    """``(LOAD, parameter name)`` or ``(SKIP, reason)``."""
    if key.startswith(_VISION_PREFIXES) or key in _VISION_KEYS:
        return SKIP, SKIP_VISION
    if key.endswith(".gate.bias_vl"):
        return SKIP, SKIP_VL_BIAS
    return LOAD, key


def scale_partner(key: str) -> str | None:
    """The ``.weight`` key a ``.scale`` key scales, or None for any other key."""
    return key[: -len(".scale")] + ".weight" if key.endswith(".scale") else None


def coverage(ckpt_keys: Iterable[str], param_names: Iterable[str]) -> dict:
    """Both directions of the mapping onto a module tree's parameter names.

    Returns a dict:
      ``loaded``    checkpoint keys that name a parameter
      ``folded``    ``.scale`` keys with no parameter of their own, whose weight
                    is a loaded parameter: applied to that weight at load
      ``skipped``   skip reason -> count
      ``unmapped``  keys with no destination (must be empty)
      ``unfilled``  parameters no key names (must be empty)
    """
    keys = list(ckpt_keys)
    params = set(param_names)
    key_set = set(keys)
    loaded, folded, unmapped = [], [], []
    skipped: Counter = Counter()
    for k in keys:
        kind, val = classify_v41_key(k)
        if kind == SKIP:
            skipped[val] += 1
            continue
        if val in params:
            loaded.append(k)
            continue
        w = scale_partner(k)
        if w is not None and w in key_set and w in params:
            folded.append(k)
        else:
            unmapped.append(k)
    unfilled = sorted(params - set(loaded))
    return {"loaded": loaded, "folded": folded, "skipped": dict(skipped),
            "unmapped": sorted(unmapped), "unfilled": unfilled}
