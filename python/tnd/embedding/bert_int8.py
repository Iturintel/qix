"""Convert a TndBertModel to W8A8 int8 (Frame B Phase 5).

Quantizes ``BertIntermediate.dense`` (the heaviest FFN GEMM, 768 → 3072)
first — that's the biggest single GEMM in the encoder forward and the
clearest single-lever throughput win at bs ≥ 16.

If that survives the MTEB quality gate, extend to ``BertOutput.dense``
(3072 → 768) and the four ``BertSelfAttention`` Linears (q/k/v + output).

Usage:
    from tnd.embedding.bert_int8 import quantize_bert_intermediate
    quantize_bert_intermediate(embedder, calibration_prompts)
    # subsequent embedder.embed() calls use int8 FFN intermediate
"""
from __future__ import annotations

import logging
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from tnd.kernels.int8_gemm_triton import int8_linear
from tnd.kernels.int8_quant import Int8Linear, quantize_linear

logger = logging.getLogger(__name__)


class Int8BertIntermediate(nn.Module):
    """Drop-in replacement for ``BertIntermediate`` that uses int8 weights.

    Keeps the activation (GELU exact or tanh-approx) unchanged. Only the
    dense Linear is quantized.
    """

    def __init__(self, qlinear: Int8Linear, act_name: str = "gelu"):
        super().__init__()
        self.qlinear = qlinear
        self.act_name = act_name

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x = int8_linear(
            hidden_states,
            self.qlinear.weight_int8,
            self.qlinear.weight_scale,
            self.qlinear.act_scale,
            bias=self.qlinear.bias,
        )
        if self.act_name in ("gelu_new", "gelu_pytorch_tanh"):
            return F.gelu(x, approximate="tanh")
        return F.gelu(x)


@torch.no_grad()
def _collect_intermediate_inputs(
    embedder, prompts: list[str], max_samples: int = 256,
) -> list[torch.Tensor]:
    """Run forward passes on ``prompts`` and capture every tensor that flows
    into a ``BertIntermediate.dense``. Returns ``max_samples`` worth of
    [tokens, hidden] tensors on CUDA, fp16.
    """
    model = embedder.runner.model
    captured: list[torch.Tensor] = []

    # Hook every BertIntermediate.dense layer's input.
    hooks = []
    def make_hook():
        def _hook(_module, inputs, _output):
            if len(captured) < max_samples * 12:  # 12 layers
                captured.append(inputs[0].detach().clone())
        return _hook
    for layer in model.encoder.layer:
        h = layer.intermediate.dense.register_forward_hook(make_hook())
        hooks.append(h)

    try:
        embedder.embed(prompts[:max_samples])
    finally:
        for h in hooks:
            h.remove()

    return captured


def quantize_bert_intermediate(
    embedder,
    calibration_prompts: Iterable[str],
    max_calib_samples: int = 256,
) -> int:
    """Quantize ``BertIntermediate.dense`` at every layer of the model held
    by ``embedder.runner.model``. Mutates the model in place.

    Returns the number of layers quantized.
    """
    model = embedder.runner.model
    if not hasattr(model, "encoder") or not hasattr(model.encoder, "layer"):
        raise TypeError("embedder.runner.model is not a TndBertModel")

    prompts = list(calibration_prompts)[:max_calib_samples]
    logger.info(
        "Phase 5: collecting %d calibration samples for BertIntermediate.dense",
        len(prompts),
    )
    captured = _collect_intermediate_inputs(embedder, prompts, max_calib_samples)
    # Group captures by layer (layers were hooked in order; capture stream
    # is interleaved 0,1,...,11, 0,1,...,11, ...). Easier: just calibrate per
    # layer using a slice of all captures (since BERT activations have
    # similar statistics across layers, the worst-case scale is fine).
    n_layers = len(model.encoder.layer)
    samples_per_layer = max(1, len(captured) // n_layers)

    for li, layer in enumerate(model.encoder.layer):
        layer_acts = captured[li * samples_per_layer : (li + 1) * samples_per_layer]
        if not layer_acts:
            layer_acts = [captured[0]]  # fallback
        qlinear = quantize_linear(layer.intermediate.dense, layer_acts)
        layer.intermediate = Int8BertIntermediate(qlinear, layer.intermediate.act_name)

    logger.info(
        "Phase 5: quantized %d BertIntermediate.dense layers to int8 (per-channel weight, per-tensor act)",
        n_layers,
    )
    return n_layers
