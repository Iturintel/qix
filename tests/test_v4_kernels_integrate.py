"""The seams written when three V4 kernel branches were integrated into pre-develop
(2026-11-20). CPU only.

  * ``TND_V4_FI_DECODE=0`` keeps `sparse_attn_2src`: the FlashInfer sparse MLA decode
    is never timed, so `v4_fi_sparse_decode.use_fi` stays False for every row count.
    Unset, the load-time timing runs.
  * The DeepGEMM indexer route table (`v4_index_dg.calibrate`) is measured, memoized
    and kept on disk per ``TND_V4_WIDE_TOPK`` setting: past 16,384 entries both timed
    routes run the top-k that switch picks, so a table timed under one setting must
    not be read under the other.
"""
from __future__ import annotations

import os
import sys
import types
from unittest import mock

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from tnd.kernels import v4_fi_sparse_decode as fi_dec  # noqa: E402
from tnd.models import deepseek_v4_runner as R  # noqa: E402


def _fake_v4(heads=64):
    """The attributes `V4ForCausalLM._calibrate_attn` reads, on a CPU sink that claims CUDA."""
    sink = types.SimpleNamespace(is_cuda=True, device=torch.device("cpu"))
    attn = types.SimpleNamespace(attn_sink=sink, n_heads=heads, head_dim=512, window_size=128)
    return types.SimpleNamespace(stack=types.SimpleNamespace(blocks=[types.SimpleNamespace(attn=attn)]))


def test_fi_decode_off_switch_skips_the_timing(monkeypatch):
    monkeypatch.setenv("TND_V4_FI_DECODE", "0")
    monkeypatch.setattr(fi_dec, "_FI_MAX_ROWS", {})
    with mock.patch.object(fi_dec, "supported", return_value=True) as sup, \
            mock.patch.object(fi_dec, "calibrate", return_value={}) as cal:
        R.V4ForCausalLM._calibrate_attn(_fake_v4())
    cal.assert_not_called()
    sup.assert_not_called()
    # nothing timed: no row count, not even one row, takes FlashInfer
    assert not fi_dec.use_fi(1, 64) and not fi_dec.use_fi(2048, 64)


def test_fi_decode_default_runs_the_timing(monkeypatch):
    monkeypatch.delenv("TND_V4_FI_DECODE", raising=False)
    monkeypatch.setattr(fi_dec, "_FI_MAX_ROWS", {})

    def fake_cal(H, dev):
        fi_dec._FI_MAX_ROWS[H] = 64
        return {1: (10.0, 5.0), 64: (20.0, 9.0), 128: (30.0, 31.0)}

    with mock.patch.object(fi_dec, "supported", return_value=True), \
            mock.patch.object(fi_dec, "calibrate", side_effect=fake_cal) as cal:
        R.V4ForCausalLM._calibrate_attn(_fake_v4())
    cal.assert_called_once()
    assert fi_dec.use_fi(64, 64) and not fi_dec.use_fi(65, 64) and not fi_dec.use_fi(0, 64)
    assert R.v4_fi_decode_allowed({}) and R.v4_fi_decode_allowed({"TND_V4_FI_DECODE": "1"})
    assert not R.v4_fi_decode_allowed({"TND_V4_FI_DECODE": "0"})


def test_route_table_is_kept_per_wide_topk_setting(tmp_path, monkeypatch):
    import tnd.kernels.v4_index_dg as dgm
    n = []

    def fake(B, ctx, H, D, epb, topk, dev, layers, ratio=4, keys_format="native"):
        n.append((B, ctx))
        return (2.0, 1.0)

    monkeypatch.setenv("TND_V4_INDEX_DG_TABLE_CACHE", str(tmp_path))
    patches = [mock.patch.object(dgm, "measure_cell", fake),
               mock.patch.object(torch.cuda, "is_current_stream_capturing", lambda: False),
               mock.patch.object(torch.cuda, "device", lambda d: mock.MagicMock()),
               mock.patch.object(torch.cuda, "empty_cache", lambda: None),
               mock.patch.object(torch.cuda, "get_device_name", lambda i: "NVIDIA B300")]
    for p in patches:
        p.start()
    try:
        dgm._TABLE.clear()
        monkeypatch.setenv("TND_V4_WIDE_TOPK", "1")
        dgm.calibrate(0, 64, 128, 32, 512, 21, keys_format="mxfp4")
        once = len(n)
        assert once > 0
        monkeypatch.setenv("TND_V4_WIDE_TOPK", "0")
        dgm.calibrate(0, 64, 128, 32, 512, 21, keys_format="mxfp4")
        assert len(n) == 2 * once, "the memo served a table timed under the other setting"
        names = sorted(p.name for p in tmp_path.iterdir())
        assert len(names) == 2 and any("-wide0-" in x for x in names) \
            and any("-wide1-" in x for x in names)
        # a restart under the first setting reads its own file back
        dgm._TABLE.clear()
        monkeypatch.setenv("TND_V4_WIDE_TOPK", "1")
        dgm.calibrate(0, 64, 128, 32, 512, 21, keys_format="mxfp4")
        assert len(n) == 2 * once
    finally:
        for p in patches:
            p.stop()
        dgm._TABLE.clear()
    # the old six-field key (no switch) still names a file, without the suffix
    old = dgm.route_table_cache_path({"XDG_CACHE_HOME": "/x"}, "g", (64, 128, 32, 512, 21, "mxfp4"))
    assert "-wide" not in old
