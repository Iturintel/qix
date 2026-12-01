"""``BlockFP8Linear`` — an ``nn.Linear`` that keeps the checkpoint's own e4m3.

WHY THIS EXISTS
---------------
``model_loader._materialize_weight`` dequantizes block-FP8 to bf16 at load, so a
checkpoint that ships 756 GB of e4m3 becomes ~1.5 TB of bf16 in VRAM. Measured on
8xB300 (2026-08-24), GLM-5.2-FP8 at TP=8:

    tnd_serve   176 GiB/GPU   ~167 min projected load (1,081 MiB/GPU/min)
    vllm         88 GiB/GPU     23 min measured

Twice the memory and seven times the load, for the same file. vLLM and SGLang
read the e4m3 payload in place; we were the only engine expanding it.

``kernels/fp8_linear_triton.blockfp8_linear`` was written for exactly this and
was wired to nothing -- `grep -rl fp8_linear_triton python/` returned only its
own tests. This module is the missing consumer: it holds the checkpoint's
``[N, K]`` e4m3 weight and its ``[ceil(N/Br), ceil(K/Bc)]`` fp32 inverse-scale
grid, and calls that kernel.

W8A16, NOT W8A8. Weights are dequantized in-register per block; activations stay
in the model dtype. Stock SGLang's block-FP8 linear quantizes activations per
128-group, so this is the higher-precision side of that comparison -- the same
relationship the MoE wedge has.

WHAT THIS DOES NOT COVER. Dense linears only: on GLM-5.2 that is the MLA
projections (``q_a_proj``, ``q_b_proj``, ``kv_a_proj_with_mqa``, ``kv_b_proj``,
``o_proj``) and the dense MLP of the non-MoE layers. The routed experts are the
bulk of the checkpoint and need ``fused_moe_triton``'s ``WEIGHT_FP8`` arm, which
is a separate consumer of the same idea.
"""
from __future__ import annotations

import torch
import torch.nn as nn


# The block-FP8 tile size the whole resident path is built on: the kernel takes
# it as a constexpr, the eligibility gate checks scale grids against it, and
# `models/deepseek.py` validates the grid before absorbing `kv_b_proj`.
#
# It lives HERE, not next to the kernel, because two of those three callers must
# work on a host with no triton -- `fp8_linear_triton` imports triton at module
# scope, so importing it just to read an int turns "this box has no triton" into
# an ImportError on a path that never needed a kernel.
FP8_BLOCK = 128


class BlockFP8Linear(nn.Module):
    """Drop-in for ``nn.Linear`` over a block-quantized checkpoint weight.

    Holds the payload as buffers rather than Parameters: these are not trained,
    and an e4m3 Parameter trips optimizer and dtype-cast machinery that has no
    meaning here.
    """

    __constants__ = ["in_features", "out_features"]

    def __init__(
        self,
        weight: torch.Tensor,        # [N, K] e4m3
        weight_scale: torch.Tensor,  # [ceil(N/Br), ceil(K/Bc)] fp32
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if weight.dim() != 2:
            raise RuntimeError(
                f"BlockFP8Linear: weight must be [N, K], got {tuple(weight.shape)}"
            )
        self.out_features, self.in_features = weight.shape
        self.register_buffer("weight", weight, persistent=True)
        self.register_buffer("weight_scale_inv", weight_scale, persistent=True)
        if bias is None:
            self.bias = None
        else:
            self.register_buffer("bias", bias, persistent=True)

    def _apply(self, fn, *args, **kwargs):
        """Survive ``model.to(dtype)``.

        THE PAYLOAD MUST NOT BE CAST, AND nn.Module WILL CAST IT. `.to(dtype)`
        walks every buffer and converts anything floating-point -- and e4m3 IS
        floating-point, so the one tensor whose whole purpose is staying 8-bit
        is exactly what gets widened.

        Measured on 8xB300 (2026-08-25): the module installed correctly with an
        e4m3 payload, a later `model.to(bfloat16)` silently widened it, and the
        first forward raised

            RuntimeError: blockfp8_linear: weight dtype=torch.bfloat16, not e4m3.

        So apply the transform (device moves must still work) and then put the
        storage dtypes back. Restoring rather than skipping keeps `.cuda()`,
        `.cpu()` and pinning working; only the dtype is pinned.
        """
        w_dtype = self.weight.dtype
        s_dtype = self.weight_scale_inv.dtype
        out = super()._apply(fn, *args, **kwargs)
        if out.weight.dtype != w_dtype:
            out.weight = out.weight.to(w_dtype)
        if out.weight_scale_inv.dtype != s_dtype:
            out.weight_scale_inv = out.weight_scale_inv.to(s_dtype)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from tnd.kernels.fp8_linear_triton import blockfp8_linear
        return blockfp8_linear(x, self.weight, self.weight_scale_inv, self.bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, block_fp8=True"
        )


def scale_rows_for(out_features: int, block_rows: int) -> int:
    """How many scale-grid rows cover ``out_features`` rows of weight.

    The grid is one scale per ``block_rows x block_cols`` tile, so a row shard
    of the weight must take the MATCHING rows of the grid -- and only lands on a
    tile boundary when the local row count is a multiple of ``block_rows``.
    Callers check that; this is the arithmetic they check against.
    """
    return (out_features + block_rows - 1) // block_rows


def shard_scale_rows(
    scale: torch.Tensor, local_out: int, rank: int, block_rows: int,
) -> torch.Tensor:
    """Row-slice a scale grid to match a row-sharded weight.

    REFUSES A SHARD THAT SPLITS A TILE. If ``local_out`` is not a multiple of
    ``block_rows`` the rank's weight rows straddle a scale tile, and there is no
    correct slice of the grid -- the neighbouring rank would need the same tile.
    Silently taking `floor` there produces a plausible tensor and wrong numbers,
    which is the failure mode this whole file exists to avoid.
    """
    if local_out % block_rows != 0:
        raise RuntimeError(
            f"block-FP8 row shard splits a scale tile: local_out={local_out} is "
            f"not a multiple of block_rows={block_rows}. The rank's rows straddle "
            f"a scale block, so no slice of the grid is correct for it."
        )
    per = local_out // block_rows
    return scale[rank * per:(rank + 1) * per]


def shard_scale_cols(
    scale: torch.Tensor, local_in: int, rank: int, block_cols: int,
) -> torch.Tensor:
    """Column-slice a scale grid to match a column-sharded weight (o_proj,
    down_proj). Same tile-boundary rule as :func:`shard_scale_rows`."""
    if local_in % block_cols != 0:
        raise RuntimeError(
            f"block-FP8 column shard splits a scale tile: local_in={local_in} is "
            f"not a multiple of block_cols={block_cols}."
        )
    per = local_in // block_cols
    return scale[:, rank * per:(rank + 1) * per]
