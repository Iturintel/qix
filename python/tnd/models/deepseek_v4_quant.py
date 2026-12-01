"""Dequantisation for DeepSeek-V4 checkpoints: MXFP4 experts, block-FP8 rest.

WHAT THE CHECKPOINT ACTUALLY STORES, read from the safetensors headers of
``deepseek-ai/DeepSeek-V4-Flash`` (no weights downloaded):

    layers.N.attn.*.weight          F8_E4M3   e.g. [1024, 4096]
    layers.N.attn.*.scale           F8_E8M0        [8, 32]      block 128x128
    layers.N.ffn.experts.M.w*.weight  I8      [2048, 2048]  = PACKED e2m1
    layers.N.ffn.experts.M.w*.scale F8_E8M0   [2048, 128]   block 32 -> MXFP4
    norms / gate / embed            BF16
    hc_*                            F32
    tid2eid                         I64

TWO THINGS THIS MEANS FOR TND, both of which block a naive load:

  * **The scales are E8M0, not FP32.** ``model_loader._dequant_fp8_block``
    reads fp32 scale grids, which is the GLM/DeepSeek-V3 convention. An E8M0
    byte is an EXPONENT: its value is ``2**(byte - 127)``, and there is no
    mantissa. Reinterpreting those bytes as fp32 magnitudes -- or feeding them
    to the existing helper -- produces scales wrong by many orders of magnitude,
    silently.

  * **Expert weights are PACKED two-per-byte.** The stored shape is half the
    logical width: ``[2048, 2048]`` bytes for a ``[2048, 4096]`` weight. Loading
    it as if the shape were literal gives a matrix of the wrong size, which at
    least fails loudly -- but unpacking the nibbles in the wrong order does not.

E2M1 is 1 sign + 2 exponent + 1 mantissa, so it represents exactly
``{0, 0.5, 1, 1.5, 2, 3, 4, 6}`` and their negatives. The table is small enough
to write out, which is also the clearest specification of it.
"""
from __future__ import annotations

import torch

from tnd.fp_bits import e8m0_to_float32, pow2_from_exponent

__all__ = ["E2M1_VALUES", "e8m0_to_scale", "unpack_e2m1", "dequant_mxfp4",
           "dequant_fp8_block_e8m0", "round_to_e2m1", "fp4_act_quant",
           "fp4_act_quant_e4m3"]

# e2m1, index = the 4-bit code. Sign is the top bit, so codes 8..15 mirror 0..7.
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def e8m0_to_scale(e8m0: torch.Tensor) -> torch.Tensor:
    """E8M0 byte -> multiplier. Value is ``2 ** (byte - 127)``; no mantissa.

    Byte 0 is the conventional zero/NaN encoding in MX; it is mapped to 0 so a
    fully-zero block stays zero rather than becoming ``2**-127``.
    """
    b = e8m0.view(torch.uint8).to(torch.int32)
    scale = e8m0_to_float32(b)
    return torch.where(b == 0, torch.zeros_like(scale), scale)


def unpack_e2m1(packed: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Unpack two e2m1 nibbles per byte along ``dim``, doubling that extent.

    Nibble order is LOW-first: byte ``b`` holds value ``2k`` in ``b & 0xF`` and
    value ``2k+1`` in ``b >> 4``. Reversing that transposes every adjacent pair
    of weights -- a permutation the shapes cannot catch.
    """
    b = packed.view(torch.uint8)
    lo = (b & 0x0F).to(torch.long)
    hi = ((b >> 4) & 0x0F).to(torch.long)
    table = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=packed.device)
    signed = torch.cat([table, -table])          # codes 0..7 then 8..15
    lo_v, hi_v = signed[lo], signed[hi]
    out = torch.stack([lo_v, hi_v], dim=dim + 1 if dim >= 0 else -1)
    shape = list(b.shape)
    shape[dim] = shape[dim] * 2
    return out.reshape(shape)


def _expand_scale(scale: torch.Tensor, shape, block) -> torch.Tensor:
    """Repeat a block-scale grid up to the weight's shape, with a size check."""
    br, bc = block
    want = (-(-shape[0] // br), -(-shape[1] // bc))
    if tuple(scale.shape) != want:
        raise ValueError(
            f"scale grid {tuple(scale.shape)} does not match a {shape} weight at "
            f"block {block}; expected {want}. A mismatched grid means the block "
            f"size is wrong, and the result would be scaled by the wrong "
            f"exponents rather than failing.")
    s = scale.repeat_interleave(br, 0).repeat_interleave(bc, 1)
    return s[:shape[0], :shape[1]]


def dequant_mxfp4(weight: torch.Tensor, scale: torch.Tensor, block: int = 32,
                  out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Packed e2m1 + E8M0 block scales -> dense.

    ``weight`` is ``[rows, cols/2]`` bytes; the result is ``[rows, cols]``.
    ``block`` is along the INPUT (column) axis, 32 for MXFP4.
    """
    if weight.dim() != 2:
        raise ValueError(f"expected a 2-D packed weight, got {tuple(weight.shape)}")
    vals = unpack_e2m1(weight, dim=1)                    # [rows, cols]
    s = e8m0_to_scale(scale)
    s = _expand_scale(s, vals.shape, (1, block))
    return (vals * s).to(out_dtype)


def dequant_fp8_block_e8m0(weight: torch.Tensor, scale: torch.Tensor,
                           block=(128, 128),
                           out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """F8_E4M3 payload + E8M0 block scales -> dense.

    Distinct from ``model_loader._dequant_fp8_block``, which expects FP32 scales.
    Handing these bytes to that helper reads an exponent as a magnitude.
    """
    w = weight.to(torch.float32) if weight.dtype != torch.float8_e4m3fn \
        else weight.to(torch.float32)
    s = _expand_scale(e8m0_to_scale(scale), w.shape, block)
    return (w * s).to(out_dtype)


# ---------------------------------------------------------------- activations

FP4_MAX = 6.0

# Midpoints between adjacent e2m1 magnitudes. Rounding is to NEAREST, and the
# hardware cast breaks exact ties to EVEN CODE -- codes 0, 2, 4, 6, i.e.
# magnitudes 0.0, 1.0, 2.0, 4.0. Rounding ties away from zero instead biases
# every quantised activation upward, which is small per value and systematic
# across a tensor.
_E2M1_MID = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_TIE_TO_EVEN = (0, 2, 2, 4, 4, 6, 6)     # code chosen when a value lands on a midpoint

# Per-(device, dtype) constants. Built ONCE on first use and reused thereafter
# so round_to_e2m1 is host-read-free and performs no per-call host->device
# copies -- both are illegal inside CUDA-graph capture. The tensors live at
# stable addresses after first build, which graph replay requires.
_CONST_CACHE: dict = {}


def _const(device, dtype):
    """(mids, tie, table) for ``(device, dtype)``, built once and cached."""
    key = (device, dtype)
    cached = _CONST_CACHE.get(key)
    if cached is None:
        mids = torch.tensor(_E2M1_MID, dtype=dtype, device=device)
        tie = torch.tensor(_TIE_TO_EVEN, dtype=torch.long, device=device)
        table = torch.tensor(E2M1_VALUES, dtype=dtype, device=device)
        cached = (mids, tie, table)
        _CONST_CACHE[key] = cached
    return cached


# The three constant grids, one copy per (device, dtype). Building them with
# `torch.tensor(list, device=cuda)` on every call is a host->device copy of
# unpinned memory -- harmless eagerly, fatal inside a CUDA graph capture
# ("Cannot copy between CPU and CUDA tensors during CUDA graph capture"),
# and `round_to_e2m1` runs on every decode step through the indexer.
_CONST_CACHE: dict = {}


def round_to_e2m1(x: torch.Tensor) -> torch.Tensor:
    """Round to the nearest e2m1-representable value, ties to even code.

    e2m1 represents {0, 0.5, 1, 1.5, 2, 3, 4, 6} and their negatives, so this is
    a 15-value grid -- coarse enough that the rounding rule is visible in the
    result rather than a rounding detail.
    """
    mag = x.abs()
    mids, tie, table = _const(mag.device, mag.dtype)
    code = torch.bucketize(mag, mids, right=True)          # nearest, ties up
    left = torch.bucketize(mag, mids, right=False)
    # The two bucketizes differ exactly where ``mag`` equals a midpoint. That
    # replaces ``(mag[..., None] == mids).any(-1)``: an [.., 7] comparison and a
    # reduce, 14 ms of every 2,048-row chunk on a B300 (42 calls, 2026-10-13).
    # Unconditional: when nothing is on a midpoint, on_mid is all-False and the
    # where picks ``code`` unchanged -- a pure GPU no-op, so no host sync is
    # needed to gate it (a sync is forbidden inside a CUDA graph capture).
    on_mid = code != left
    idx = left.clamp(max=len(_E2M1_MID) - 1)
    code = torch.where(on_mid, tie[idx], code)
    return torch.sign(x) * table[code.clamp(max=7)]


def fp4_act_quant(x: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    """Quantise activations to FP4 and back (the reference's ``inplace=True``).

    This is QAT SIMULATION, not storage: the reference runs it on the indexer's
    queries and on its compressed cache before scoring, so the scores the indexer
    compares are the ones an FP4 kernel would produce. Skipping it leaves the
    scores slightly too precise and can move the selected block set at the
    margin -- which is CSA attending different context, silently.

    The scale is a POWER OF TWO, ``2 ** ceil(log2(amax / 6))`` per block of
    ``block_size`` along the last dim, so it is exactly E8M0-representable. A
    plain ``amax / 6`` scale is not, and would not survive a round trip through
    the format the reference stores.
    """
    n = x.shape[-1]
    if n % block_size:
        raise ValueError(
            f"last dim {n} must be a multiple of the FP4 block {block_size}; "
            f"a partial block has no scale of its own")
    xf = x.float().reshape(*x.shape[:-1], n // block_size, block_size)
    amax = xf.abs().amax(dim=-1, keepdim=True)
    # The reference floors amax at 6 * 2**-126 so an all-zero block does not
    # produce log2(0) = -inf.
    amax = amax.clamp(min=FP4_MAX * (2.0 ** -126))
    # 2**ceil(log2(.)) from the float bits, not torch.exp2: exp2 is compiled at
    # run time by NVRTC, which cannot target every GPU (tnd/fp_bits.py).
    scale = pow2_from_exponent(torch.ceil(torch.log2(amax / FP4_MAX)))
    q = round_to_e2m1(torch.clamp(xf / scale, -FP4_MAX, FP4_MAX))
    return (q * scale).reshape(x.shape).to(x.dtype)


def fp4_act_quant_e4m3(x: torch.Tensor, block_size: int = 16) -> torch.Tensor:
    """FP4 with an E4M3 scale per ``block_size`` values, quantised and back.

    DeepSeek-V4.1 stores its compressed KV this way (reference
    ``fp4_act_quant(latent, 16, True, scale_dtype=torch.float8_e4m3fn)``). It
    differs from ``fp4_act_quant`` in the scale only:

    * the scale is ``amax / 6`` rounded to E4M3, not a power of two;
    * ``amax`` is floored at ``6 * 2**-9``, so an all-zero group keeps a nonzero
      scale (the reference: "keep even an all-zero group's scale nonzero").

    Values are then rounded to the e2m1 grid, ties to even, as in
    ``fp4_act_quant``.
    """
    n = x.shape[-1]
    if n % block_size:
        raise ValueError(
            f"last dim {n} must be a multiple of the FP4 block {block_size}; "
            f"a partial block has no scale of its own")
    xf = x.float().reshape(*x.shape[:-1], n // block_size, block_size)
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=FP4_MAX * (2.0 ** -9))
    scale = (amax / FP4_MAX).to(torch.float8_e4m3fn).float()
    q = round_to_e2m1(torch.clamp(xf / scale, -FP4_MAX, FP4_MAX))
    return (q * scale).reshape(x.shape).to(x.dtype)
