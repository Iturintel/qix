"""Read the sampling values a checkpoint ships in its ``generation_config.json``.

A request that names ``temperature`` must keep winning, so this module does not
resolve anything — it only turns a checkpoint directory into at most five
validated numbers. The launcher hands them to the C++ server as the *fallback*
used while the request body is parsed, which is the one moment "the client did
not send this field" is still knowable.

Two rules decide which values survive, and both are about provenance:

* Hugging Face has long serialized its own neutral defaults into checkpoints, so a
  file saying ``top_k: 50`` cannot be distinguished from a file that says nothing.
  A value equal to one of those neutral defaults is not treated as the author's
  choice. The set is pinned in :data:`HF_NEUTRAL_DEFAULTS` rather than read back
  from the installed library: transformers 5.x defines no constructor field
  defaults for these (its runtime defaults live elsewhere), so
  ``GenerationConfig.to_diff_dict()`` alone would let an inherited ``top_k: 50``
  through on 5.x and filter it on 4.x — the same checkpoint served two ways
  depending on which library happened to be installed. ``to_diff_dict()`` is used
  to load and normalise; it does not decide what counts as an override.
* ``do_sample`` is a mode, not a scalar. TND's only representation of greedy
  decoding is ``temperature == 0``, so an explicit ``do_sample: false`` maps to
  that and suppresses the file's ``top_p``/``top_k``/``min_p``, which HF would
  have ignored anyway. ``repetition_penalty`` survives, because HF applies it in
  greedy mode too.

The second rule needs the raw file: on transformers 4.x the constructor default
for ``do_sample`` is ``False``, so an explicit ``false`` is absent from
``to_diff_dict()``. The file is therefore read twice — raw for what the author
actually wrote, parsed for the values Hugging Face normalises out of legacy
fields.

Nothing here raises. A checkpoint's optional file must never make the checkpoint
unservable, so a bad value drops that one key with a warning and a broken file
yields ``UNREADABLE``.
"""

from __future__ import annotations

import json
import logging
import math
import os
from typing import Any, NamedTuple

logger = logging.getLogger(__name__)

GENERATION_CONFIG_FILENAME = "generation_config.json"

# The only keys read out of a checkpoint. Every one already exists in the
# server's ServerSamplingParams; frequency_penalty and presence_penalty are
# absent because HF does not serialize them.
GENERATION_CONFIG_KEYS = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repetition_penalty",
)

# The no-op values Hugging Face wrote into checkpoints as its own defaults (the
# transformers 4.x constructor defaults, still present in most published files).
# A checkpoint carrying one of these says nothing, so it overrides nothing.
# Pinned here, not read from the installed library, so that upgrading
# transformers cannot change what a checkpoint serves. `min_p` has no entry: its
# neutral value was `None`, which never survives validation anyway.
HF_NEUTRAL_DEFAULTS: dict[str, float | int] = {
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": 50,
    "repetition_penalty": 1.0,
}

# Loader outcomes. DISABLED is deliberately not here: `--generation-config off`
# never calls this module, so the launcher constructs that status itself.
ABSENT = "ABSENT"
NO_OVERRIDES = "NO_OVERRIDES"
APPLIED = "APPLIED"
UNREADABLE = "UNREADABLE"


class SamplingDefaults(NamedTuple):
    """What a checkpoint asks to be served with.

    ``values`` is empty for every status but ``APPLIED``. ``detail`` carries the
    path that was looked at, or the exception text when the file could not be
    read — the launcher logs it, this module does not.
    """

    status: str
    values: dict[str, float | int]
    detail: str


def _drop(key: str, value: Any, reason: str) -> None:
    logger.warning(
        "generation_config: ignoring %s=%r — %s", key, value, reason,
    )


def _is_real(value: Any) -> bool:
    """A JSON number that is not a bool and not NaN/inf.

    ``isinstance(True, int)`` is True in Python, so bools pass every numeric
    range check below unless they are rejected first. NaN fails every comparison
    silently and would otherwise reach the sampler.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value)


def _range_failure(key: str, value: Any) -> str | None:
    """The reason ``value`` is inadmissible for ``key``, or None if it is fine.

    The repository's existing sampling-range contract, key for key: the same
    ranges as ``transformers_tnd.decoder.mapping._validate_ranges`` — notably no
    upper bound on temperature. Pure: it decides nothing about what a caller
    should do with a bad value and logs nothing.
    """
    if key == "top_k":
        if isinstance(value, bool) or not isinstance(value, int):
            return "not an integer"
        if value != -1 and value < 1:
            return "must be -1 (off) or >= 1"
        return None

    if not _is_real(value):
        return "not a finite number"

    if key == "temperature":
        if value < 0.0:
            return "must be >= 0"
    elif key == "top_p":
        if not 0.0 < value <= 1.0:
            return "must be in (0, 1]"
    elif key == "min_p":
        if not 0.0 <= value <= 1.0:
            return "must be in [0, 1]"
    elif key == "repetition_penalty":
        if value <= 0.0:
            return "must be > 0"
    return None


def value_in_range(key: str, value: Any) -> bool:
    """Does ``value`` satisfy the sampling-range contract for ``key``?

    Public and side-effect-free, so a caller that must reject rather than drop —
    the profile registry — can share this one range table without inheriting the
    warning below, which speaks for checkpoint files only. An unknown key has no
    contract and passes.
    """
    return _range_failure(key, value) is None


def _validate(key: str, value: Any) -> bool:
    """Same contract, the checkpoint policy: a bad value is dropped, not fatal.

    There a caller typed the value and gets a ValueError; here a checkpoint file
    did, so the key is dropped and the server still starts.
    """
    reason = _range_failure(key, value)
    if reason is not None:
        _drop(key, value, reason)
        return False
    return True


def read_checkpoint_sampling_defaults(model_dir: str) -> SamplingDefaults:
    """Read ``<model_dir>/generation_config.json`` into validated sampling values.

    Takes a local directory — the launcher has already resolved a repo id to one.
    Never raises, never imports torch.
    """
    path = os.path.join(model_dir, GENERATION_CONFIG_FILENAME)
    if not os.path.isfile(path):
        # A directory we cannot enter reports "no such file" for everything
        # inside it, which is not the same statement as "the checkpoint ships
        # no generation_config.json".
        if os.path.isdir(model_dir) and not os.access(model_dir, os.R_OK | os.X_OK):
            return SamplingDefaults(
                UNREADABLE, {}, f"{model_dir}: directory is not readable",
            )
        return SamplingDefaults(ABSENT, {}, path)

    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception as exc:
        return SamplingDefaults(UNREADABLE, {}, f"{path}: {exc}")
    if not isinstance(raw, dict):
        return SamplingDefaults(UNREADABLE, {}, f"{path}: not a JSON object")

    try:
        from transformers import GenerationConfig

        diff = GenerationConfig.from_pretrained(model_dir).to_diff_dict()
    except Exception as exc:
        return SamplingDefaults(UNREADABLE, {}, f"{path}: {exc}")

    # The raw file decides what the author wrote; the parsed config supplies the
    # value, since Hugging Face normalises some legacy fields on the way in and
    # drops nulls. A key present raw but absent from the diff keeps its raw value
    # so that junk is reported rather than silently skipped.
    candidates: dict[str, Any] = {}
    for key in GENERATION_CONFIG_KEYS:
        if key in raw:
            candidates[key] = diff.get(key, raw[key])
        elif key in diff:
            candidates[key] = diff[key]

    values: dict[str, float | int] = {
        k: v for k, v in candidates.items()
        if _validate(k, v) and v != HF_NEUTRAL_DEFAULTS.get(k)
    }

    # do_sample decides the mode, and only an explicit boolean does. HF's own
    # default is False, which is why presence is read off the raw file.
    do_sample = raw.get("do_sample")
    if "do_sample" in raw and not isinstance(do_sample, bool):
        _drop("do_sample", do_sample, "not a boolean; mode left unchanged")
    elif do_sample is False:
        # Greedy. TND spells that temperature == 0; top_p/top_k/min_p have no
        # effect there and HF would have ignored them, so they do not travel.
        for key in ("top_p", "top_k", "min_p"):
            values.pop(key, None)
        values["temperature"] = 0.0

    if not values:
        return SamplingDefaults(NO_OVERRIDES, {}, path)
    return SamplingDefaults(APPLIED, values, path)


# ---------------------------------------------------------------------------
# End-of-sequence ids
#
# Three files can name the token that ends a sequence, and they disagree.
# Qwen2.5-1.5B-Instruct is the worked example: config.json says `151645`,
# generation_config.json says `[151645, 151643]`, tokenizer_config.json says
# `<|im_end|>`. Hugging Face and vLLM both read generation_config.json first.
# TND used to read config.json in the runner and the tokenizer in the launcher,
# and never read generation_config.json at all — so a checkpoint whose second
# stop id lives only in that file could not be stopped by it.
#
# The set is a UNION, not a precedence chain. An id that ends a sequence
# according to any of the three is an id the checkpoint's author expects to end
# a sequence, and the failure being fixed here is stopping too late. No
# checkpoint in the benchmark matrix is narrowed by this choice.


def _coerce_eos_ids(value: Any) -> list[int]:
    """Turn an ``eos_token_id`` field into a list of ids.

    HF writes it as a scalar or a list depending on the checkpoint. Anything
    that is not a non-negative integer is dropped — a float, a string, a null
    or a nested list says nothing about where the sequence ends.
    """
    if value is None:
        return []
    items = value if isinstance(value, (list, tuple)) else [value]
    out: list[int] = []
    for item in items:
        # bool is an int subclass; True would become id 1, which is a real
        # token on DeepSeek-V4. Reject it explicitly.
        if isinstance(item, bool) or not isinstance(item, int):
            continue
        if item >= 0:
            out.append(int(item))
    return out


def read_checkpoint_eos_ids(model_dir: str) -> list[int]:
    """Read ``eos_token_id`` out of ``<model_dir>/generation_config.json``.

    Returns ``[]`` for a missing, unreadable or silent file. Never raises, and
    never imports transformers — the raw JSON is the authority here, because
    ``GenerationConfig.to_diff_dict()`` hides an ``eos_token_id`` that matches
    the library's own default and we want what the author wrote.
    """
    path = os.path.join(model_dir, GENERATION_CONFIG_FILENAME)
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception:
        return []
    if not isinstance(raw, dict):
        return []
    return _coerce_eos_ids(raw.get("eos_token_id"))


class EosIds(NamedTuple):
    """The ids that end a sequence, and where each one came from.

    ``provenance`` maps a source name to the ids it contributed, so the
    launcher can log a line that says which file was actually believed.
    """

    ids: list[int]
    provenance: dict[str, list[int]]

    def describe(self) -> str:
        if not self.ids:
            return "none — no source named an eos_token_id"
        parts = [
            f"{src}={sorted(v)}" for src, v in self.provenance.items() if v
        ]
        return f"{sorted(self.ids)} (from {', '.join(parts)})"


def resolve_eos_token_ids(
    model_dir: str | None = None,
    config: Any = None,
    tokenizer: Any = None,
) -> EosIds:
    """Union the eos ids named by generation_config.json, config, and tokenizer.

    Every argument is optional: a caller holding only a config still gets the
    ids that config names, so no call site regresses when a model directory
    cannot be resolved to a local path. Never raises.
    """
    provenance: dict[str, list[int]] = {}

    if model_dir:
        provenance["generation_config.json"] = read_checkpoint_eos_ids(model_dir)
    if config is not None:
        provenance["config"] = _coerce_eos_ids(
            getattr(config, "eos_token_id", None)
        )
    if tokenizer is not None:
        provenance["tokenizer"] = _coerce_eos_ids(
            getattr(tokenizer, "eos_token_id", None)
        )

    seen: set[int] = set()
    ids: list[int] = []
    for contributed in provenance.values():
        for i in contributed:
            if i not in seen:
                seen.add(i)
                ids.append(i)
    return EosIds(ids, provenance)
