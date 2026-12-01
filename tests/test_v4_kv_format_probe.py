"""The load-time KV format probe on a toy DeepSeek-V4 (plan-2026-11-17 S1).

With today's default writers the values the model stores are:

- indexer keys: ``fp4_act_quant(rotate_activation(k))`` -> MXFP4 exactly;
- compressed entries: the reference's ``act_quant(e[..., :-rd], 64)``, which the model
  applies whatever the lane is stored in (since 2026-11-22) -> FP8 pages exactly;
- window: un-rounded (the reference's fp8 rounding of the window is opt-in,
  ``TND_V4_KV_FP8=1``) -> native.

So the detector must say mxfp4, fp8_page, native. The toy runs in float32; its lane
values are cast to bf16, the dtype V4 serves and stores in (an FP8 page keeps its
64 RoPE values in bf16, so float32 RoPE values would not fit it). CPU only.
"""
from __future__ import annotations

import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

from test_v4_decode_indexer import decode_logits, model, prefill_logits  # noqa: E402
from tnd.kv_storage import detect_format  # noqa: E402


def test_default_writers_detect_mxfp4_keys_fp8_entries_and_native_window():
    torch.manual_seed(1)
    toks = torch.randint(0, 64, (60,)).tolist()
    m = model()
    prefill_logits(m, toks[:48])
    for t in range(4):
        decode_logits(m, toks[48 + t], 48 + t)
    samples = m.kv_lane_samples()
    got = {name: detect_format(v.to(torch.bfloat16), ("mxfp4", "fp8_page"), rope=rope)[0]
           for name, (v, rope) in samples.items()}
    # 52 tokens close no ratio-128 entry, so that lane has no sample yet
    assert got == {"window": "native", "entries_r4": "fp8_page", "index_keys": "mxfp4"}, got
    assert all(v.shape[0] > 0 for v, _ in samples.values())


def test_with_the_references_fp8_rounding_entries_and_window_detect_fp8_pages(monkeypatch):
    """``TND_V4_KV_FP8=1`` applies the reference's ``act_quant(kv[..., :-rd], 64)`` to
    the window rows and the compressed entries; the detector then finds fp8 pages."""
    monkeypatch.setenv("TND_V4_KV_FP8", "1")
    torch.manual_seed(1)
    toks = torch.randint(0, 64, (60,)).tolist()
    m = model()
    prefill_logits(m, toks[:48])
    for t in range(4):
        decode_logits(m, toks[48 + t], 48 + t)
    got = {name: detect_format(v.to(torch.bfloat16), ("mxfp4", "fp8_page"), rope=rope)[0]
           for name, (v, rope) in m.kv_lane_samples().items()}
    assert got == {"window": "fp8_page", "entries_r4": "fp8_page", "index_keys": "mxfp4"}, got
