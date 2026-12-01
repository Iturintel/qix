"""compressed-tensors ``pack-quantized`` int4: config parsing and nibble reading.

WHAT THE CHECKPOINT ACTUALLY STORES, read from the safetensors headers and the
weight-map of ``moonshotai/Kimi-K2.7-Code`` on 2026-09-23 (config.json plus a
range-read of one shard header; no weights downloaded):

    layers.N.mlp.experts.M.gate_proj.weight_packed   I32   [2048, 896]
    layers.N.mlp.experts.M.gate_proj.weight_scale    BF16  [2048, 224]
    layers.N.mlp.experts.M.gate_proj.weight_shape    I32   [2]  = [2048, 7168]
    layers.N.mlp.experts.M.down_proj.weight_packed   I32   [7168, 256]
    layers.N.mlp.experts.M.down_proj.weight_scale    BF16  [7168, 64]

The packing runs along the INPUT dim: ``896 * 8 == 7168`` values per row, and
``224 * 32 == 7168`` inputs per scale row, i.e. eight 4-bit values per int32 and
one scale per 32 inputs.

THREE THINGS THAT FAIL SILENTLY IF READ WRONG, which is why this module exists
rather than a few lines inlined in the loader:

  * **The stored nibble is biased, not two's complement.** Upstream
    ``pack_to_int32`` adds ``offset = 1 << (num_bits - 1)`` before packing, so a
    weight of 0 is stored as nibble 8 and -8 is stored as nibble 0. TND's own
    W4A16 container (``csrc/quant/w4a16_gemm.cu:143``,
    ``csrc/quant/marlin_w4a16_layout.h:21``) stores two's complement, where 0 is
    nibble 0. The two agree on the container and disagree on the encoding, so a
    straight byte copy loads a model that runs, produces fluent-looking tokens,
    and is wrong everywhere. See ``to_tnd_nibbles``.

  * **Only the routed experts are quantized.** ``quantization_config.ignore``
    exempts ``self_attn``, ``shared_experts``, the dense ``mlp.*_proj`` of the
    ``first_k_dense_replace`` layers, ``lm_head`` and both non-text towers.
    Counted against the index: 69,120 ``weight_packed`` tensors = 60 MoE layers
    x 384 experts x 3 projections. A reader that assumes "quantized checkpoint
    means every Linear is quantized" looks for scales that do not exist.

  * **`weight_shape` is the only non-inferential record of the logical width.**
    ``scale.shape[-1] * group_size`` happens to be exact for Kimi because 7168
    and 2048 both divide by 32, but it is a ceil-consistent upper bound in
    general and silently over-reads a checkpoint whose width is not a multiple
    of the group. This module reads ``weight_shape`` when present and only falls
    back to the scale product when it is absent, and says which it used.

Bit layout for ``num_bits == 4`` specifically. The upstream packer is written
for any width in [1, 8] and splits elements across int32 boundaries when the
width does not divide 32; 4 does divide 32, so every element is wholly inside
one word and the general path collapses to:

    element j of a row  ->  word  j // 8,  nibble  j % 8  (shift 4 * (j % 8))

``tests/test_compressed_tensors_pack_quantized.py`` pins this against a literal
transcription of the upstream algorithm rather than against this simplification,
so the shortcut cannot drift away from the format it is claiming to read.

Torch-only, no CUDA: the loader calls this on CPU tensors while streaming shards.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

__all__ = [
    "PackQuantizedConfig",
    "parse_pack_quantized_config",
    "NIBBLE_BIAS_XOR",
    "to_tnd_nibbles",
    "unpack_int4_from_int32",
    "logical_width",
    "dequantize_group_symmetric",
    "PACKED_SUFFIX",
    "SCALE_SUFFIX",
    "SHAPE_SUFFIX",
]

# The three tensors a pack-quantized Linear contributes in place of ``.weight``.
PACKED_SUFFIX = ".weight_packed"
SCALE_SUFFIX = ".weight_scale"
SHAPE_SUFFIX = ".weight_shape"

# XOR that converts every nibble of an int32 word between the biased encoding
# compressed-tensors writes (``q + 8``) and the two's complement TND's W4A16
# kernels read (``q & 0xF``). The two differ in exactly the high bit of each
# nibble: for q in [-8, 7], ``(q & 0xF) == ((q + 8) ^ 8)``. Applying it to a
# whole word at once is the same operation eight times over.
NIBBLE_BIAS_XOR = 0x88888888

# Values per int32 at 4 bits.
_PACK_FACTOR = 8
_NUM_BITS = 4


@dataclass(frozen=True)
class PackQuantizedConfig:
    """The subset of ``quantization_config`` this reader supports.

    ``ignore`` is carried because it is the only statement of which modules are
    NOT quantized, and the loader must not go looking for scales beside a
    ``self_attn`` weight that never had any.
    """

    num_bits: int
    group_size: int
    symmetric: bool
    strategy: str
    ignore: tuple[str, ...]

    @property
    def pack_factor(self) -> int:
        return 32 // self.num_bits


def _cfg_get(obj: Any, key: str, default: Any = None) -> Any:
    """Read ``key`` off a config that may be a dict or an object.

    ``quantization_config`` stays a plain dict on most checkpoints but arrives
    as a ``PretrainedConfig`` sub-object on some, and this runs in both places.
    """
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def parse_pack_quantized_config(quant_cfg: Any) -> PackQuantizedConfig | None:
    """Return the parsed config, or ``None`` if this is not a format we read.

    ``None`` means "not mine, let the caller's own refusal speak". It is NOT a
    claim that the checkpoint is unquantized, and callers must not treat it as
    permission to load the tensors raw.

    Deliberately narrow: only symmetric, group-strategy, 4-bit
    ``pack-quantized``. Asymmetric adds a packed zero-point tensor this reader
    does not unpack, and a non-group strategy changes the scale geometry. Both
    return ``None`` so the loader refuses with the width named rather than
    loading something subtly wrong.
    """
    if _cfg_get(quant_cfg, "quant_method") != "compressed-tensors":
        return None
    if _cfg_get(quant_cfg, "format") != "pack-quantized":
        return None

    groups = _cfg_get(quant_cfg, "config_groups") or {}
    if not isinstance(groups, dict):
        return None

    weights = None
    for spec in groups.values():
        candidate = _cfg_get(spec, "weights")
        if candidate is not None:
            weights = candidate
            break
    if weights is None:
        return None

    num_bits = _cfg_get(weights, "num_bits")
    group_size = _cfg_get(weights, "group_size")
    symmetric = _cfg_get(weights, "symmetric")
    strategy = _cfg_get(weights, "strategy")

    if num_bits != _NUM_BITS or strategy != "group" or symmetric is not True:
        return None
    if not isinstance(group_size, int) or group_size <= 0:
        return None
    # A group that is not a whole number of packed words would straddle int32
    # boundaries in the scale grid and is not a shape this reader handles.
    if group_size % _PACK_FACTOR != 0:
        return None

    ignore = _cfg_get(quant_cfg, "ignore") or ()
    if isinstance(ignore, str):
        ignore = (ignore,)

    return PackQuantizedConfig(
        num_bits=num_bits,
        group_size=group_size,
        symmetric=True,
        strategy="group",
        ignore=tuple(ignore),
    )


def to_tnd_nibbles(packed: torch.Tensor) -> torch.Tensor:
    """Biased nibbles -> two's complement, in place of value, not of container.

    The container is already what TND's W4A16 kernels want: ``[N, K/8]`` int32,
    eight values per word, low nibble first. Only the encoding differs. This is
    an involution -- applying it twice returns the input -- so it is also the
    function to use when writing a TND-packed tensor back out in upstream form.
    """
    if packed.dtype is not torch.int32:
        raise ValueError(
            f"pack-quantized payload must be int32, got {packed.dtype}"
        )
    # torch has no uint32; XOR with the bit pattern as a signed int32 is the
    # same operation on the same bits.
    return torch.bitwise_xor(packed, _xor_mask(packed.device))


def _xor_mask(device: torch.device) -> torch.Tensor:
    """``0x88888888`` as a signed int32 scalar tensor.

    Python's ``0x88888888`` is 2_290_649_224, which overflows int32; the same
    bits as a signed value are negative. Building it by construction rather
    than writing the negative literal keeps the intent readable.
    """
    return torch.tensor(
        NIBBLE_BIAS_XOR - (1 << 32), dtype=torch.int32, device=device
    )


def logical_width(
    packed: torch.Tensor,
    scale: torch.Tensor,
    group_size: int,
    weight_shape: torch.Tensor | None = None,
    packed_dim: int = 1,
) -> int:
    """The unpacked extent along ``packed_dim``, and how it was determined.

    Prefers ``weight_shape``, the checkpoint's own record. Falls back to
    ``scale.shape[-1] * group_size``, which is exact only when the width is a
    whole number of groups -- true for Kimi, not true in general -- and is
    otherwise an over-read. Raises rather than guessing when the two disagree.
    """
    packed_width = int(packed.shape[packed_dim]) * _PACK_FACTOR
    inferred = int(scale.shape[-1]) * group_size

    if weight_shape is not None:
        if weight_shape.numel() != 2:
            raise ValueError(
                f"weight_shape must hold 2 entries, got {weight_shape.numel()}"
            )
        declared = int(weight_shape.flatten()[packed_dim].item())
        if declared > packed_width:
            raise ValueError(
                f"weight_shape declares width {declared} but the packed tensor "
                f"only holds {packed_width} values along dim {packed_dim}"
            )
        if declared > inferred:
            raise ValueError(
                f"weight_shape declares width {declared} but the scale grid "
                f"covers only {inferred} ({scale.shape[-1]} groups of "
                f"{group_size})"
            )
        return declared

    if inferred > packed_width:
        raise ValueError(
            f"scale grid implies width {inferred} but the packed tensor holds "
            f"{packed_width} values along dim {packed_dim}"
        )
    return inferred


def unpack_int4_from_int32(
    packed: torch.Tensor,
    width: int,
    packed_dim: int = 1,
    biased: bool = True,
) -> torch.Tensor:
    """Unpack to signed int8 in [-8, 7]. ``width`` is the logical extent.

    ``biased=True`` reads the compressed-tensors encoding (nibble ``q + 8``);
    ``biased=False`` reads TND's two's complement. The default matches what
    comes off disk.

    Only ``packed_dim`` 0 or 1 on a 2-D tensor, plus a leading batch dim for
    stacked experts, are supported -- the shapes the loader actually produces.
    """
    if packed.dtype is not torch.int32:
        raise ValueError(
            f"pack-quantized payload must be int32, got {packed.dtype}"
        )
    if packed_dim not in (0, 1):
        raise ValueError(f"packed_dim must be 0 or 1, got {packed_dim}")
    if packed.ndim < 2:
        raise ValueError(f"expected at least 2 dims, got {packed.shape}")

    work = packed.transpose(-2, -1) if packed_dim == 0 else packed

    capacity = int(work.shape[-1]) * _PACK_FACTOR
    if not 0 < width <= capacity:
        raise ValueError(
            f"width {width} is outside the {capacity} values the packed "
            f"tensor holds along dim {packed_dim}"
        )

    # Element j sits in word j // 8 at shift 4 * (j % 8). Expanding the word
    # axis by 8 and shifting by a broadcast row of offsets does every element
    # at once; the mask drops the sign extension the arithmetic shift brings
    # down from the high bit.
    shifts = torch.arange(
        0, 32, _NUM_BITS, dtype=torch.int32, device=work.device
    )
    nibbles = (work.unsqueeze(-1) >> shifts) & 0xF
    flat = nibbles.reshape(*work.shape[:-1], capacity)[..., :width]

    out = flat - 8 if biased else torch.where(flat >= 8, flat - 16, flat)
    out = out.to(torch.int8)
    return out.transpose(-2, -1) if packed_dim == 0 else out


def dequantize_group_symmetric(
    q: torch.Tensor,
    scale: torch.Tensor,
    group_size: int,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """``w[o, i] = q[o, i] * scale[o, i // group_size]``, symmetric, no zero point.

    The scale grid's last axis indexes groups along the same dim the values were
    packed along. A tail group shorter than ``group_size`` is allowed so that a
    width that is not a whole number of groups still dequantizes; the grid must
    cover the width.
    """
    if q.shape[:-1] != scale.shape[:-1]:
        raise ValueError(
            f"q {tuple(q.shape)} and scale {tuple(scale.shape)} disagree "
            f"outside the grouped dim"
        )
    width = int(q.shape[-1])
    groups = int(scale.shape[-1])
    if groups * group_size < width:
        raise ValueError(
            f"scale grid covers {groups * group_size} values but q is {width} "
            f"wide"
        )

    # repeat_interleave then trim, rather than reshaping q into groups, so a
    # ragged tail group needs no padding.
    expanded = scale.repeat_interleave(group_size, dim=-1)[..., :width]
    return (q.to(torch.float32) * expanded.to(torch.float32)).to(dtype)
