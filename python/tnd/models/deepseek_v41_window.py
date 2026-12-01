"""DeepSeek-V4.1's window K/V store: FP8 E4M3 with an E8M0 scale per 32 values, lossless.

Part of the V4.1 window planes, step C0.

``V41Attention.window_kv`` already rounds every row to E4M3 with a power-of-two scale per
32 values, RoPE tail included. Re-encoding such a row is exact (plan §3): the new scale
``s'`` is the smallest power of two that fits the group, so ``s' <= s``, and each code
becomes the old code times ``s / s'``, a power of two that keeps it within E4M3's range.
So this store returns the same numbers a bf16 store would, at ``width + width / 32`` bytes
a row per layer instead of ``2 * width`` (528 against 1,024 on V4.1-Flash).

The scale exponent comes from ``torch.frexp``, and the scale itself is built from its
bits, so both are exact on every device (CUDA's ``log2`` / ``exp2`` may be one ulp off).

Addressing is ``V4PagedWindow``'s: ``slot = block * block_size + offset``, plus one trash
slot at the end that ``-1`` writes land in, so a write asks the host nothing.
"""

from __future__ import annotations

import torch

from tnd.models.deepseek_v4_paged_window import V4PagedWindow

__all__ = ["GROUP", "V41WindowStore", "dequant_window", "quant_window", "scale_of", "scale_of_bf16"]

GROUP = 32
_E4M3_MAX = 448.0
# Exponents a float32 scale can carry as a normal number. A group needing a smaller
# scale has amax < 448 * 2**-126; window_kv never produces one (plan §3).
_E_MIN, _E_MAX = -126, 127


def scale_of(byte: torch.Tensor) -> torch.Tensor:
    """fp32 ``2 ** (byte - 127)`` built from its bits: exact on every device."""
    b = byte.to(torch.int32).clamp(_E_MIN + 127, _E_MAX + 127)
    return torch.bitwise_left_shift(b, 23).view(torch.float32)


def quant_window(rows: torch.Tensor):
    """``rows [..., D]`` -> (E4M3 values ``[..., D]``, E8M0 scale bytes ``[..., D/32]``)."""
    D = rows.shape[-1]
    if D % GROUP:
        raise ValueError(f"window width {D} is not a multiple of {GROUP}")
    g = rows.float().reshape(*rows.shape[:-1], D // GROUP, GROUP)
    amax = g.abs().amax(-1)
    m, e = torch.frexp(amax / _E4M3_MAX)          # amax / 448 = m * 2**e, m in [0.5, 1)
    e = e - (m == 0.5).to(e.dtype)                 # ceil(log2(amax / 448))
    e = torch.where(amax > 0, e, torch.zeros_like(e)).clamp(_E_MIN, _E_MAX)
    b = (e + 127).to(torch.uint8)
    q = (g / scale_of(b).unsqueeze(-1)).to(torch.float8_e4m3fn)
    return q.reshape(rows.shape), b


def scale_of_bf16(byte: torch.Tensor) -> torch.Tensor:
    """bf16 ``2 ** (byte - 127)`` built from its bits (``byte << 7``): exact on every device."""
    b = byte.to(torch.int16).clamp(_E_MIN + 127, _E_MAX + 127)
    return torch.bitwise_left_shift(b, 7).view(torch.bfloat16)


def dequant_window(vals: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """The inverse of ``quant_window``, as bf16.

    Computed in bf16, with no fp32 copy of the rows: an E4M3 value has 3 mantissa bits
    and the scale is a power of two, so the bf16 product is exact and equals the fp32
    product rounded to bf16 bit for bit (the trick of #856's fp8 attention tile)."""
    D = vals.shape[-1]
    v = vals.to(torch.bfloat16).reshape(*vals.shape[:-1], D // GROUP, GROUP)
    return (v * scale_of_bf16(scales).unsqueeze(-1)).reshape(vals.shape)


class V41WindowStore:
    """Per-layer window K/V for every token slot, in V4.1's FP8 format.

    The same calls as ``V4PagedWindow`` (``write``, ``read_planned``,
    ``slots_for_positions_batched``), so ``V41PagedRunner`` swaps one for the other."""

    def __init__(self, n_layers: int, num_blocks: int, block_size: int, width: int,
                 device=None):
        if width % GROUP:
            raise ValueError(f"window width {width} is not a multiple of {GROUP}")
        self.n_layers, self.num_blocks = n_layers, num_blocks
        self.block_size, self.width = block_size, width
        self.trash = num_blocks * block_size
        n = num_blocks * block_size + 1
        self.vals = torch.zeros(n_layers, n, width, dtype=torch.float8_e4m3fn, device=device)
        self.scales = torch.full((n_layers, n, width // GROUP), 127, dtype=torch.uint8,
                                 device=device)

    @staticmethod
    def bytes_per_slot(n_layers: int, width: int) -> int:
        return n_layers * (width + width // GROUP)

    slots_for_positions_batched = V4PagedWindow.slots_for_positions_batched

    def write(self, layer: int, slots: torch.Tensor, kv: torch.Tensor) -> None:
        """``kv [T, width]`` into ``slots [T]``; a ``-1`` slot writes to the trash slot."""
        if not slots.numel():
            return
        s = slots.long()
        s = torch.where(s >= 0, s, torch.full_like(s, self.trash))
        q, b = quant_window(kv)
        # Index the fp8 plane through a uint8 view: torch 2.8's CPU build has no
        # index / index_put kernel for Float8_e4m3fn (CI's core-tests gate runs
        # on it), the bytes are the same, and CUDA does not care.
        self.vals[layer].view(torch.uint8)[s] = q.view(torch.uint8)
        self.scales[layer, s] = b

    def read_planned(self, layer: int, slots: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """bf16 rows at ``slots``, zero where ``valid`` is false."""
        idx = slots.clamp(min=0)
        vals = self.vals[layer].view(torch.uint8)[idx].view(torch.float8_e4m3fn)
        kv = dequant_window(vals, self.scales[layer][idx])
        return kv * valid.unsqueeze(-1).to(kv.dtype)
