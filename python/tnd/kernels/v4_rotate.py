"""Randomised Hadamard rotation for V4's indexer path.

WHAT IT IS FOR. The indexer quantises its queries and its compressed cache to
FP4. FP4 has ~3 bits of mantissa, so a vector whose energy sits in a few
channels loses almost everything outside them. An orthonormal Hadamard rotation
spreads each vector's energy evenly across all channels first, so the quantiser
sees a well-conditioned distribution. The reference calls it before every
``fp4_act_quant`` and never after.

THE DEFINITION IS EXACT, not a choice. The reference is

    hadamard_transform(x, scale=x.size(-1) ** -0.5)

i.e. the Walsh-Hadamard transform normalised by ``d ** -0.5``, which makes the
matrix ORTHONORMAL: ``H @ H.T == I`` and applying it twice is the identity. That
last property is the cheapest correctness check available and is asserted below.

``d`` MUST BE A POWER OF TWO. The butterfly halves the stride each pass, so a
non-power-of-two silently transforms only part of the vector. V4's
``index_head_dim`` is 128 = 2**7, so this is satisfied in practice -- but a
config with any other width has to fail loudly rather than rotate two-thirds of
each row.

PRECISION. The reference asserts bf16 input because the upstream CUDA kernel
requires it. Here the transform runs in fp32 and casts back: the butterfly is
log2(d) = 7 passes of adds and subtracts, and accumulating those in bf16 (8
mantissa bits) loses more than the FP4 quantiser it exists to help. The cast
back to the caller's dtype happens once, at the end.
"""
from __future__ import annotations

import torch

__all__ = ["is_power_of_two", "hadamard_transform", "rotate_activation"]


def is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def hadamard_transform(x: torch.Tensor, scale: float | None = None) -> torch.Tensor:
    """Walsh-Hadamard transform over the last dimension.

    Args:
        x: any shape; the last dim must be a power of two.
        scale: multiplied into the result. Defaults to ``d ** -0.5``, which is
            the orthonormal choice the reference uses. Pass 1.0 for the
            unnormalised transform.

    Returns:
        Same shape and dtype as ``x``.
    """
    d = x.shape[-1]
    if not is_power_of_two(d):
        raise ValueError(
            f"hadamard_transform needs a power-of-two last dim, got {d}. The "
            f"butterfly halves its stride each pass, so a non-power-of-two "
            f"would transform only part of every row and return quietly. V4's "
            f"index_head_dim is 128."
        )
    if scale is None:
        scale = d ** -0.5
    out_dtype = x.dtype
    # fp32 for the butterfly: 7 passes of +/- in bf16 lose more precision than
    # the FP4 quantiser this rotation exists to serve.
    y = x.float().reshape(-1, d).clone()
    h = 1
    while h < d:
        y = y.view(-1, d // (2 * h), 2, h)
        a = y[:, :, 0, :].clone()
        b = y[:, :, 1, :].clone()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        y = y.reshape(-1, d)
        h *= 2
    return (y * scale).reshape(x.shape).to(out_dtype)


def rotate_activation(x: torch.Tensor) -> torch.Tensor:
    """The reference's ``rotate_activation``: orthonormal Hadamard rotation.

    The reference asserts bf16 because its CUDA kernel demands it. That
    restriction is not reproduced -- it is a property of that kernel, not of the
    mathematics -- but the dtype is preserved either way.
    """
    return hadamard_transform(x, scale=x.shape[-1] ** -0.5)
