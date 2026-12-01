"""Powers of two built from float bits, with no run-time compiler.

``torch.exp2`` on CUDA is a jiterator op in torch 2.8 for every float dtype
(``aten/src/ATen/native/cuda/UnarySpecialOpsKernel.cu``). Its first call per
dtype compiles the kernel at run time with NVRTC, for the GPU's exact arch. The
NVRTC that torch 2.8.0+cu128 pins (12.8.93) does not know ``sm_103`` (B300), so
on that card every ``torch.exp2`` raises ``NVRTC_ERROR_INVALID_OPTION``.

The V4 path uses ``exp2`` only to turn an integer exponent into a scale: an E8M0
byte, or ``ceil(log2(amax / qmax))``. That needs no compiler. ``pow2_from_exponent``
writes the exponent into a float32's bit pattern with integer add, clamp, shift,
``where`` and ``view``. torch ships all of them precompiled, on every device.

The values equal ``torch.exp2`` on float32 for every integer exponent:

- ``e`` in ``[-126, 127]``: a normal float, biased exponent ``e + 127``, mantissa 0.
- ``e`` in ``[-149, -127]``: the subnormal ``2**e`` (mantissa bit ``149 + e``).
- ``e < -149``: ``0.0``. ``e > 127``: ``+inf``.

For an E8M0 byte ``b`` the exponent is ``b - 127``. Byte 0 therefore gives the
subnormal ``2**-127`` and byte 255 gives ``+inf``, which is what
``torch.exp2(b - 127)`` gave before. The OCP MX spec reads byte 255 as NaN. This
module keeps ``exp2``'s ``inf`` on purpose, so that replacing ``exp2`` changes no
number anywhere it is used. A caller that wants the spec's NaN (or maps byte 0 to
zero, as ``deepseek_v4_quant.e8m0_to_scale`` does) applies its own ``where``.

A floating-point ``e`` must hold integer values (a ``ceil``/``floor`` result).
``-inf`` gives ``0.0``, ``+inf`` gives ``+inf`` and NaN gives NaN, as ``exp2``
does. A fractional ``e`` is truncated toward zero; ``exp2`` would not be, so do
not pass one.

This module is not a kernel file: it holds no ``@triton.jit`` body and no CUDA.
"""
from __future__ import annotations

import torch

__all__ = ["pow2_from_exponent", "e8m0_to_float32"]

# float32 layout: 23 mantissa bits, exponent bias 127.
_MANT_BITS = 23
_BIAS = 127
# The smallest normal exponent (biased 1) and the largest finite one (biased 254).
_E_MIN_NORMAL = 1 - _BIAS          # -126
_E_MAX_FINITE = 254 - _BIAS        # 127
# The smallest subnormal is 2**-149: mantissa bit 0 at biased exponent 0.
_E_MIN_SUBNORMAL = _E_MIN_NORMAL - _MANT_BITS   # -149


def pow2_from_exponent(e: torch.Tensor) -> torch.Tensor:
    """``2.0 ** e`` as float32, from the float's bits. Same shape and device as ``e``.

    Bit-identical to ``torch.exp2(e.float())`` for every integer-valued ``e``
    (see the module docstring for the subnormal, overflow and non-finite cases).
    Uses only precompiled torch ops, so it never calls NVRTC and is safe inside a
    CUDA graph capture (no host sync).
    """
    nan = None
    if e.is_floating_point():
        nan = torch.isnan(e)
        # Clamp before the integer cast: it bounds the cast (inf and huge values
        # are undefined as int32) and keeps every saturated case on its answer.
        e = e.clamp(_E_MIN_SUBNORMAL - 1, _E_MAX_FINITE + 1)
        e = torch.where(nan, torch.zeros_like(e), e)
    else:
        # The same bound for integer input: an int64 exponent outside the int32
        # range would wrap in the cast (2**32 would give 1.0, not +inf). Widen
        # first so a uint8 input does not wrap the negative bound itself.
        e = e.to(torch.int64).clamp(_E_MIN_SUBNORMAL - 1, _E_MAX_FINITE + 1)
    ei = e.to(torch.int32)
    # Normal range, plus e = 128 -> biased 255 with mantissa 0 = +inf bits.
    normal = (ei.clamp(_E_MIN_NORMAL, _E_MAX_FINITE + 1) + _BIAS) << _MANT_BITS
    # Subnormal range: one mantissa bit. Below 2**-149 the shift is clamped to 0
    # and the value masked to zero, so no shift count is ever negative.
    shift = (ei - _E_MIN_SUBNORMAL).clamp(0, _MANT_BITS - 1)
    sub = torch.where(ei >= _E_MIN_SUBNORMAL, torch.ones_like(ei) << shift,
                      torch.zeros_like(ei))
    out = torch.where(ei >= _E_MIN_NORMAL, normal, sub).view(torch.float32)
    if nan is not None:
        out = torch.where(nan, torch.full_like(out, float("nan")), out)
    return out


def e8m0_to_float32(b: torch.Tensor) -> torch.Tensor:
    """An E8M0 scale byte ``b`` (uint8, int, or float8_e8m0fnu) as ``2.0 ** (b - 127)``.

    Byte 0 gives ``2**-127`` and byte 255 gives ``+inf``, as ``torch.exp2(b - 127)``
    did (the module docstring says why 255 is not NaN here)."""
    if b.dtype == getattr(torch, "float8_e8m0fnu", None):
        b = b.view(torch.uint8)
    return pow2_from_exponent(b.to(torch.int32) - _BIAS)
