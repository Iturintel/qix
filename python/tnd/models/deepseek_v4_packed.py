"""Keep MXFP4 expert weights packed in memory and dequantise per use.

WHY THIS EXISTS. DeepSeek-V4-Flash's routed experts are 277B parameters. The
checkpoint stores them as packed e2m1 -- 138 GiB -- which is the only reason the
model fits a single 275 GiB B300 at all. Materialising them as bf16 costs 554 GiB
and fits nothing on this box, so a dense load can only ever hold a few layers.

The trade is arithmetic, not preference:

    dense bf16     554 GiB   does not fit; 4 layers max
    packed e2m1    138 GiB   fits, with room for KV and activations
                             + one dequant per expert per forward

At top-6 of 256 experts, a token touches 6 experts, so a step dequantises 6/256
of each layer's expert weights rather than reading all of them. The dequant is a
nibble unpack and a scale multiply -- cheap next to the GEMM it feeds.

WHAT IS STORED. Exactly what the checkpoint holds, unchanged: the packed bytes
and the E8M0 scale grid, as BUFFERS. Nothing is converted at load, so load time
drops too (no 4x expansion to write).

THE SHAPE TRAP. The packed buffer is HALF the logical width -- ``[out, in//2]``
for an ``[out, in]`` weight. Anything that infers a layer's width from its stored
tensor gets half. ``in_features`` is therefore carried explicitly and checked
against the buffer, so a mismatch is an error rather than a silently narrow
matmul.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from tnd.models.deepseek_v4_quant import dequant_mxfp4

__all__ = ["PackedMxFp4Linear", "MXFP4_BLOCK"]

MXFP4_BLOCK = 32


class PackedMxFp4Linear(nn.Module):
    """``F.linear`` whose weight lives packed and is unpacked on each call."""

    def __init__(self, in_features: int, out_features: int,
                 block: int = MXFP4_BLOCK, compute_dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        if in_features % 2:
            raise ValueError(
                f"in_features must be even to pack two e2m1 per byte, got "
                f"{in_features}")
        if in_features % block:
            raise ValueError(
                f"in_features {in_features} must be a multiple of the MX block "
                f"{block}; otherwise the scale grid does not tile the row")
        self.in_features = in_features
        self.out_features = out_features
        self.block = block
        self.compute_dtype = compute_dtype
        # Exactly the checkpoint's own tensors.
        self.register_buffer("packed",
                             torch.zeros(out_features, in_features // 2,
                                         dtype=torch.uint8), persistent=True)
        self.register_buffer("scale",
                             torch.zeros(out_features, in_features // block,
                                         dtype=torch.uint8), persistent=True)

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"packed=mxfp4/{self.block}")

    def dequantised(self) -> torch.Tensor:
        """The dense weight this layer stands for. Allocates; do not cache it."""
        w = dequant_mxfp4(self.packed, self.scale, self.block, self.compute_dtype)
        if w.shape != (self.out_features, self.in_features):
            raise RuntimeError(
                f"packed buffer unpacked to {tuple(w.shape)} but this layer is "
                f"[{self.out_features}, {self.in_features}]. The packed tensor is "
                f"HALF the logical width, so a buffer of the wrong size yields a "
                f"silently narrow matmul rather than an error.")
        return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Fused dequant+GEMM on CUDA; dequantise-then-matmul otherwise.

        The fused path never materialises the weight. Measured motivation: the
        torch dequant needs ~10 tensor ops per weight (including two table
        GATHERS) and writes a 16 MB temporary that is immediately re-read, and at
        6 experts x 3 weights x 43 layers that was 215.6 ms of a 531 ms decode
        step -- against 12.6 ms of actual GEMM.
        """
        from tnd.kernels.v4_mxfp4_gemm import HAVE_TRITON, mxfp4_gemm
        if HAVE_TRITON and x.is_cuda:
            flat = x.reshape(-1, x.shape[-1])
            out = mxfp4_gemm(flat, self.packed, self.scale, self.block,
                             out_dtype=x.dtype)
            return out.reshape(*x.shape[:-1], self.out_features)
        return F.linear(x, self.dequantised().to(x.dtype))
