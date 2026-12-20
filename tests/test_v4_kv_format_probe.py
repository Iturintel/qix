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


def test_kv_lane_samples_samples_evenly_across_all_layers():
    """`V4ForCausalLM.kv_lane_samples` and `packed_lane_rows` sample evenly
    across all layers rather than truncating flattened layer-0 entries."""
    import types
    from tnd.models.deepseek_v4_runner import V4ForCausalLM, packed_lane_rows

    n_layers, nb, P, W = 8, 2, 16, 32
    entries = torch.zeros((n_layers, nb, P, W), dtype=torch.bfloat16)
    for li in range(n_layers):
        # Distinct marker per layer in col 0; late layer 7 carries an off-grid value
        entries[li].fill_(float(li + 1))
    win_pool = torch.zeros((n_layers, nb * P, W), dtype=torch.bfloat16)
    for li in range(n_layers):
        win_pool[li].fill_(float(li + 10))

    stub = object.__new__(V4ForCausalLM)
    stub._win = types.SimpleNamespace(pool=win_pool, page=None, fp8=False)
    stub._comps = {4: types.SimpleNamespace(entries=entries, packed=None)}
    stub.stack = types.SimpleNamespace(
        blocks=[types.SimpleNamespace(attn=types.SimpleNamespace(rope_head_dim=0))]
    )

    samples = stub.kv_lane_samples(max_entries=16)
    e_vals, _ = samples["entries_r4"]
    w_vals, _ = samples["window"]
    assert e_vals.shape == (16, W)
    assert w_vals.shape == (16, W)
    # Every layer 0..7 contributes exactly 2 rows (16 / 8 = 2)
    layer_markers = [int(v) for v in e_vals[:, 0].tolist()]
    assert sorted(set(layer_markers)) == list(range(1, n_layers + 1))
    assert all(layer_markers.count(li) == 2 for li in range(1, n_layers + 1))
    win_markers = [int(v) for v in w_vals[:, 0].tolist()]
    assert sorted(set(win_markers)) == list(range(10, 10 + n_layers))

    # Endpoint-inclusive even sampling when max_entries < n_layers hits both first (0)
    # and last (7) layer: round(i * 7 / 3) -> [0, 2, 5, 7], markers [1, 3, 6, 8].
    small = stub.kv_lane_samples(max_entries=4)["entries_r4"][0]
    assert small.shape == (4, W)
    assert [int(v) for v in small[:, 0].tolist()] == [1, 3, 6, 8]

    # packed_lane_rows also distributes across all layers instead of stopping at layer 0
    class _Lane:
        layers = n_layers
        num_blocks = nb
        entries_per_block = P
        width = W
        dtype = torch.bfloat16
        data = torch.zeros(1)

    class _Packed:
        lane = _Lane()

        def __getitem__(self, idx):
            layer, b, e = idx
            return entries[layer, b, e]

    packed_out = packed_lane_rows(_Packed(), max_entries=16)
    assert packed_out.shape == (16, W)
    p_markers = [int(v) for v in packed_out[:, 0].tolist()]
    assert sorted(set(p_markers)) == list(range(1, n_layers + 1))

    packed_small = packed_lane_rows(_Packed(), max_entries=4)
    assert packed_small.shape == (4, W)
    assert [int(v) for v in packed_small[:, 0].tolist()] == [1, 3, 6, 8]
