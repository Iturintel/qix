"""W8A8 int8 quantization helpers for BERT-family encoders (Frame B Phase 5).

Strategy:
  - **Per-channel int8 weights**: for each ``nn.Linear`` weight ``[out, in]``,
    compute a per-output-channel max-abs and derive a per-channel scale.
    Quantized weights are ``int8[out, in]`` + ``fp16[out]`` scales.
  - **Per-tensor int8 activations**: for each activation tensor entering a
    Linear, derive a single fp16 scale via 256-sample calibration on
    MTEB-derived sentences (percentile-based to avoid outliers).
  - **Dequant-then-matmul GEMM**: the Triton kernel multiplies
    ``int8_W * fp16_input``, accumulates in int32, then applies the
    per-output-channel scale + per-tensor input scale + optional bias and
    casts to fp16.

This module owns ONLY the offline quantization side (weight quantization,
calibration). The runtime int8 GEMM lives in ``int8_gemm_triton.py``.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable, Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


@dataclass
class Int8Linear:
    """Quantized replacement for ``nn.Linear``.

    Stored: int8 weight [out, in], fp16 per-channel scale [out], fp16 bias [out],
    fp16 activation scale (per-tensor, computed at calibration time).

    The runtime GEMM consumes raw fp16 input. Multiplication by the activation
    scale happens at the end (folded with the per-channel weight scale into
    one fp16 multiply per output element).
    """
    weight_int8: torch.Tensor       # [out, in] int8
    weight_scale: torch.Tensor      # [out]     fp16  (per-output-channel)
    bias: Optional[torch.Tensor]    # [out]     fp16  (None if no bias)
    act_scale: torch.Tensor         # []        fp16  (per-tensor input)
    in_features: int
    out_features: int

    def __repr__(self) -> str:
        return (
            f"Int8Linear(in={self.in_features}, out={self.out_features}, "
            f"act_scale={float(self.act_scale):.4g})"
        )


def quantize_weight_per_channel(
    weight: torch.Tensor,           # [out, in] fp16 or fp32
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-output-channel symmetric quantization.

    Returns:
      weight_int8: [out, in] int8 = round(weight / scale_per_row)
      scale: [out] fp16 = max_abs_per_row / 127
    """
    assert weight.dim() == 2, f"expected 2D weight, got {weight.shape}"
    w = weight.to(torch.float32)
    # Per-output-row max-abs. Avoid div-by-zero for all-zero rows.
    max_abs = w.abs().amax(dim=1).clamp_min(eps)             # [out]
    scale = (max_abs / 127.0)                                # fp32 [out]
    q = (w / scale.unsqueeze(1)).round().clamp(-128, 127)
    return q.to(torch.int8), scale.to(torch.float16)


@torch.no_grad()
def calibrate_activation_scale(
    activations: Iterable[torch.Tensor],
    percentile: float = 99.9,
) -> torch.Tensor:
    """Per-tensor symmetric scale from a stream of activation samples.

    Uses the ``percentile``-th absolute value across all samples (instead
    of strict max-abs) to discard rare outliers that would compress the
    int8 dynamic range. Returns a 0-D fp16 tensor on the same device as
    the first sample.
    """
    quantiles = []
    device = None
    for act in activations:
        if device is None:
            device = act.device
        flat = act.detach().to(torch.float32).flatten()
        # Per-batch percentile, then average — cheaper than concatenating.
        q = torch.quantile(flat.abs(), percentile / 100.0)
        quantiles.append(float(q))
    if not quantiles:
        raise ValueError("no activations supplied to calibrate_activation_scale")
    max_abs = max(quantiles)  # use the worst-case across calibration batches
    scale = max_abs / 127.0
    return torch.tensor(scale, dtype=torch.float16, device=device or "cuda")


@torch.no_grad()
def quantize_linear(
    linear: nn.Linear,
    activations: Iterable[torch.Tensor],
) -> Int8Linear:
    """Convert an ``nn.Linear`` to ``Int8Linear`` given calibration activations.

    The ``activations`` iterable should be a generator that produces fp16
    tensors of shape ``[N, in_features]`` — one per calibration sample.
    """
    weight_int8, weight_scale = quantize_weight_per_channel(linear.weight.data)
    bias = (
        linear.bias.data.to(torch.float16) if linear.bias is not None else None
    )
    act_scale = calibrate_activation_scale(activations)
    return Int8Linear(
        weight_int8=weight_int8,
        weight_scale=weight_scale,
        bias=bias,
        act_scale=act_scale,
        in_features=linear.in_features,
        out_features=linear.out_features,
    )
