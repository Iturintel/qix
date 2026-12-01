"""Checkpoint quantization-format readers that are not tied to one model.

``tnd.models.deepseek_v4_quant`` reads V4's MXFP4/E8M0 layout and
``tnd.model_loader`` reads HF block-FP8 inline. This package holds formats that
arrive from a third-party quantizer and can appear on any architecture.
"""
from __future__ import annotations

__all__ = ["compressed_tensors"]
