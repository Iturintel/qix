"""Kimi-K2.5 / K2.7 (``kimi_k25``) — a multimodal wrapper around a DeepSeek-V3.

``KimiK25ForConditionalGeneration`` is not a new transformer. The checkpoint
holds three towers, counted from ``model.safetensors.index.json`` of
``moonshotai/Kimi-K2.7-Code`` on 2026-09-23:

===================  =========  ===============================================
tensor prefix        count      what it is
===================  =========  ===============================================
``language_model.``  208,215    a plain ``DeepseekV3ForCausalLM`` (61 layers,
                                384 routed experts, MLA with
                                ``kv_lora_rank=512``) — an architecture TND
                                already serves
``vision_tower.``    329        image encoder, unused by a text benchmark
``mm_projector.``    6          vision→text adapter, likewise unused
===================  =========  ===============================================

So the architecture is free: strip the prefix, drop two towers, hand
``text_config`` to ``TndDeepseekV2ForCausalLM``. That is what
``unwrap_text_config`` below does.

The weight FORMAT is the part that is not free. Kimi-K2.7-Code ships its routed
expert weights as compressed-tensors ``pack-quantized`` int4 (``weight_packed``,
``group_size`` 32, symmetric, W4A16) and everything else — attention, shared
experts, the dense first layer, ``lm_head`` — as bf16. Those experts are 1.0147
trillion parameters: 472 GiB packed, **1.89 TiB if dequantized to bf16**, against
1.13 TiB on 8xH200 and 1.44 TiB on 8xB200. They are therefore never
dequantized; ``tnd.kernels.int4_moe_quant.Int4ExpertResidency`` loads them into
packed stacks and the MoE kernel decodes nibbles in-register.

WHY THIS MODULE STILL REFUSES SOMETIMES. Servable is a property of a
CHECKPOINT, not of an architecture. A Kimi-shaped config whose text tower is
something TND does not implement, or whose experts are asymmetric, or which has
no ``text_config`` at all, gets the same itemised account it always did rather
than a crash deep in the weight loop. ``kimi_k25_missing_capabilities`` is that
account; an empty list means "load it".

The module imports without torch on purpose: the registry test and the
benchmark harness's arch preflight both read it in a torch-free environment.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from transformers import PretrainedConfig

# Prefixes a text-only load drops rather than maps.
NON_TEXT_TOWERS = ("vision_tower", "mm_projector")

# The prefix every language-tower tensor carries in the released checkpoints.
TEXT_TOWER_PREFIX = "language_model."

# Attributes that live on the wrapper and may have no copy on ``text_config``,
# so unwrapping without carrying them down loses them. ``_name_or_path`` drives
# error text, ``tie_word_embeddings`` drives weight tying in load_model, and
# the dtype fields drive ``_resolve_dtype``. Kimi's own text_config states most
# of these, so this is a fallback, never an override.
_CARRY_DOWN = ("_name_or_path", "tie_word_embeddings", "dtype", "torch_dtype")


def _cfg_get(obj: Any, key: str, default: Any = None) -> Any:
    """Read ``key`` off a config that may be a dict or an object.

    ``PretrainedConfig`` sub-configs arrive as objects, but
    ``quantization_config`` stays a plain dict on most checkpoints, and
    ``AutoConfig`` is not always available where this runs.
    """
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _cfg_set(obj: Any, key: str, value: Any) -> None:
    """Write ``key`` on a config that may be a dict or an object."""
    if isinstance(obj, dict):
        obj[key] = value
    else:
        setattr(obj, key, value)


def is_kimi_k25_config(config: Any) -> bool:
    """True when this config is the multimodal wrapper, by architecture name."""
    archs = _cfg_get(config, "architectures") or []
    return "KimiK25ForConditionalGeneration" in list(archs)


def text_tower_architecture(config: Any) -> str | None:
    """The architecture name of the language tower, or None if unstated."""
    text = _cfg_get(config, "text_config")
    archs = list(_cfg_get(text, "architectures") or [])
    return archs[0] if archs else None


def quantization_config_of(config: Any) -> Any:
    """The quantization config, wherever this checkpoint keeps it.

    Kimi states it on ``text_config``, not at top level. A reader that only
    looks at the top level concludes "unquantized" and loads 69,120 packed
    tensors as if they were dense — which is the exact failure the pre-download
    gate in ``model_loader`` exists to prevent, so that gate has to look here.
    """
    text = _cfg_get(config, "text_config")
    return _cfg_get(text, "quantization_config") or _cfg_get(
        config, "quantization_config"
    )


class TextTowerUnwrap:
    """The language tower of a wrapper checkpoint, plus how to find its bytes.

    ``config`` is the sub-config to build and size the model from; ``prefix`` is
    stripped from every checkpoint tensor name; ``drop_prefixes`` name the
    towers skipped with a count rather than silently ignored.
    """

    __slots__ = ("config", "architecture", "prefix", "drop_prefixes")

    def __init__(
        self,
        config: Any,
        architecture: str,
        prefix: str,
        drop_prefixes: tuple[str, ...],
    ) -> None:
        self.config = config
        self.architecture = architecture
        self.prefix = prefix
        self.drop_prefixes = drop_prefixes

    def __repr__(self) -> str:  # pragma: no cover - diagnostic only
        return (
            f"TextTowerUnwrap(architecture={self.architecture!r}, "
            f"prefix={self.prefix!r}, drop_prefixes={self.drop_prefixes!r})"
        )


def unwrap_text_config(config: "PretrainedConfig") -> TextTowerUnwrap:
    """Return the language tower to build, or raise with what is missing.

    Raising rather than returning None: by the time this is called the registry
    has already said this is a wrapper architecture, so "no text tower" is a
    broken checkpoint, not a different code path.
    """
    gaps = kimi_k25_missing_capabilities(config)
    if gaps:
        raise NotImplementedError(format_missing(config, gaps))

    text = _cfg_get(config, "text_config")
    arch = text_tower_architecture(config)

    for key in _CARRY_DOWN:
        if _cfg_get(text, key, None) is None:
            value = _cfg_get(config, key, None)
            if value is not None:
                _cfg_set(text, key, value)

    return TextTowerUnwrap(
        config=text,
        architecture=arch,
        prefix=TEXT_TOWER_PREFIX,
        drop_prefixes=tuple(f"{t}." for t in NON_TEXT_TOWERS),
    )


def _quant_gap(quant: Any) -> str | None:
    """One line naming an unreadable quantization format, or None if readable.

    Delegates the yes/no to ``tnd.quant.compressed_tensors`` so the refusal and
    the loader can never disagree about what is supported. Imported lazily:
    that module needs torch and this one is read torch-free by the harness
    preflight, which is why there is a dict-reading fallback below.
    """
    method = _cfg_get(quant, "quant_method")
    if method is None:
        return None
    if method != "compressed-tensors":
        return (
            f"expert weights declare quant_method={method!r}; this wrapper "
            f"reads compressed-tensors pack-quantized int4"
        )

    try:
        from tnd.quant.compressed_tensors import parse_pack_quantized_config
    except Exception:
        parse_pack_quantized_config = None

    if parse_pack_quantized_config is not None:
        if parse_pack_quantized_config(quant) is not None:
            return None

    fmt = _cfg_get(quant, "format", "unknown")
    bits: Any = "unknown"
    group: Any = "unknown"
    symmetric: Any = "unknown"
    strategy: Any = "unknown"
    groups = _cfg_get(quant, "config_groups") or {}
    if isinstance(groups, dict):
        for spec in groups.values():
            weights = _cfg_get(spec, "weights")
            if weights is None:
                continue
            bits = _cfg_get(weights, "num_bits", bits)
            group = _cfg_get(weights, "group_size", group)
            symmetric = _cfg_get(weights, "symmetric", symmetric)
            strategy = _cfg_get(weights, "strategy", strategy)
            break

    # Torch-free fallback. Mirrors parse_pack_quantized_config's acceptance
    # test exactly; tests/test_deepseek_kimi_k25_servable.py asserts the two
    # agree on every variant so this copy cannot drift.
    if parse_pack_quantized_config is None:
        if (
            fmt == "pack-quantized"
            and bits == 4
            and symmetric is True
            and strategy == "group"
            and isinstance(group, int)
            and group > 0
            and group % 8 == 0
        ):
            return None

    return (
        f"expert weights are compressed-tensors `{fmt}` int{bits} "
        f"(group_size={group}, symmetric={symmetric}, strategy={strategy}); "
        f"this build reads only `pack-quantized` int4 with a symmetric group "
        f"strategy whose group is a whole number of packed words"
    )


def kimi_k25_missing_capabilities(config: "PretrainedConfig") -> list[str]:
    """Every reason TND cannot serve this Kimi checkpoint, one per entry.

    An empty list means the checkpoint loads. Returned in the order a reader
    should act on them: what the text tower is, then how its weights are
    quantized.
    """
    gaps: list[str] = []

    text = _cfg_get(config, "text_config")
    if text is None:
        gaps.append(
            "config has no `text_config`, so the language tower cannot be "
            "located and there is nothing to map onto a TND architecture"
        )
        return gaps

    text_arch = text_tower_architecture(config)
    if text_arch is None:
        gaps.append(
            "`text_config.architectures` is empty, so the language tower's "
            "architecture is unknown"
        )
    else:
        from tnd.models import SUPPORTED_ARCHITECTURES

        if text_arch not in SUPPORTED_ARCHITECTURES:
            gaps.append(
                f"text tower is `{text_arch}`, which TND does not implement"
            )

    quant_gap = _quant_gap(quantization_config_of(config))
    if quant_gap:
        gaps.append(quant_gap)

    return gaps


def format_missing(config: "PretrainedConfig", gaps: list[str]) -> str:
    """Render the gap list as the body of the refusal."""
    name = _cfg_get(config, "_name_or_path") or _cfg_get(
        config, "model_type", "kimi_k25"
    )
    lines = [
        f"TND cannot serve {name} "
        f"({type(config).__name__} / KimiK25ForConditionalGeneration). "
        f"{len(gaps)} gap(s):",
    ]
    lines += [f"  {i}. {g}" for i, g in enumerate(gaps, 1)]
    return "\n".join(lines)


class TndKimiK25ForCausalLM:
    """Builds the language tower. Never an instance of itself.

    ``__new__`` returns a ``TndDeepseekV2ForCausalLM`` over ``text_config`` —
    the same object the loader builds when it unwraps the config itself. Both
    paths exist because the loader must unwrap EARLY: a dozen consumers (TP
    geometry, KV sizing, dtype resolution, the EP expert shard) read the
    config, not the model. Direct construction from the registry must still
    work for anyone who calls ``get_model_class`` and instantiates the result.

    A checkpoint with a real gap raises here rather than returning a model that
    cannot be filled.
    """

    def __new__(cls, config: "PretrainedConfig", **kw: Any):
        unwrapped = unwrap_text_config(config)
        from tnd.models import get_model_class

        text_cls = get_model_class(unwrapped.architecture)
        return text_cls(unwrapped.config, **kw)
