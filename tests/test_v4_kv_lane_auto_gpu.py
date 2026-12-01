"""With no flag a toy DeepSeek-V4 stores its indexer keys in MXFP4 and its entries and
window native, and generates what the all-native run generates
.

The test runs the load-time flow of `GenerationModelRunner._decide_kv_lanes` by hand
(the runner needs TND's CUDA library to build here): a probe pool with every candidate
lane native, one prompt through it, `kv_lane_samples`, `decide_lane_storage` on this
GPU, `set_kv_lane_formats`, then the served pool built from the model's spec. Logits of
a prompt (in two chunks) and decode steps past the top-k must be bitwise equal to
``TND_KV_STORAGE=native``.
"""
from __future__ import annotations

import os
import sys
import types

import pytest
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

from test_v4_decode_indexer import BS  # noqa: E402
from test_v4_kv_storage_lanes import GPU_CFG, _bits, _run  # noqa: E402

PROMPT, STEPS, CHUNK = 300, 6, 256


def _feed(m, cache, cfg, dev):
    g = torch.Generator().manual_seed(1)
    toks = torch.randint(0, cfg.vocab_size, (PROMPT + STEPS,), generator=g).tolist()
    n_blk = -(-(PROMPT + STEPS) // BS)
    bt = torch.tensor([list(range(1, 1 + n_blk))], device=dev)

    def slots(p):
        return bt[0, p // BS] * BS + p % BS
    out = []
    for lo, hi in ((0, CHUNK), (CHUNK, PROMPT)):
        pos = torch.arange(lo, hi, device=dev)
        out.append(m(torch.tensor(toks[lo:hi], device=dev), pos, kv_cache=cache,
                     slot_mapping=slots(pos), block_table=bt,
                     query_start_loc=torch.tensor([0, hi - lo], device=dev), num_prefills=1,
                     max_seq_len=hi)[-1])
    for t in range(STEPS):
        p = torch.tensor([PROMPT + t], device=dev)
        out.append(m(torch.tensor([toks[PROMPT + t]], device=dev), p, kv_cache=cache,
                     slot_mapping=slots(p), block_table=bt,
                     query_start_loc=torch.tensor([0, 1], device=dev), num_decodes=1,
                     max_seq_len=PROMPT + t + 1)[0])
    return torch.stack(out)


def _model(cfg, dev):
    from tnd.models.deepseek_v4_runner import V4ForCausalLM
    torch.manual_seed(0)
    m = V4ForCausalLM(cfg, max_seq_len=1024, dtype=torch.bfloat16).to(dev)
    m.set_spec_slot_space(4)
    return m


def _cache(m, cfg, dev):
    from tnd.kv_cache import build_v4_kv_cache
    return build_v4_kv_cache(cfg, num_layers=cfg.num_hidden_layers, num_gpu_blocks=8,
                             block_size=BS, head_dim=cfg.head_dim, max_batch_size=4,
                             dtype=torch.bfloat16, device=dev, spec=m.kv_cache_spec(BS))


def test_no_flag_keys_mxfp4_entries_window_native_and_same_tokens(monkeypatch):
    from tnd.kv_spec import (AWAITING_PROBE, FP8_PAGE, MXFP4, NATIVE, decide_lane_storage,
                             decided_formats)
    monkeypatch.setenv("TND_V4_MOE_KERNEL", "gemv")
    monkeypatch.delenv("TND_KV_STORAGE_LANES", raising=False)
    # No pair ships as measured safe since 2026-11-17 (`kv_spec.MEASURED_UNSAFE`). This
    # test checks the load-time flow of a lane that IS safe, so it marks the index
    # readers safe for its own duration.
    import tnd.kv_spec as _KS
    for _p in ("index_score", "index_gather"):
        monkeypatch.setitem(_KS.MEASURED_SAFE, (_p, MXFP4), _KS.MeasuredSafe(_p, MXFP4, "this test"))
    _, _, native = _run("native", "paged", "cuda", torch.bfloat16, monkeypatch,
                        cfg_dict=GPU_CFG, prompt=PROMPT, steps=STEPS, chunk=CHUNK)
    monkeypatch.delenv("TND_KV_STORAGE", raising=False)
    cfg, dev = types.SimpleNamespace(**GPU_CFG), torch.device("cuda")

    # the probe pool: every candidate lane native
    m = _model(cfg, dev)
    spec = m.kv_cache_spec(BS)
    assert spec.lane("index_keys").format == NATIVE
    assert spec.lane("index_keys").reason == AWAITING_PROBE
    cache = _cache(m, cfg, dev)
    assert cache.index_format == "native"
    _feed(m, cache, cfg, dev)
    samples = m.kv_lane_samples()
    new, ds = decide_lane_storage(spec, samples, dev)
    by = {d.lane: d for d in ds}
    for d in ds:
        print(d.line())
    assert by["index_keys"].format == MXFP4, by["index_keys"].why
    assert by["index_keys"].detected == MXFP4
    for name in ("window", "entries_r4", "entries_r128"):
        assert by[name].format == NATIVE, name
        assert by[name].declared == FP8_PAGE
    # entries: the model rounds them to the fp8 grid (b) and both read paths read the
    # pages in place on CUDA (c); only (d), no measured-safe run, keeps them native
    assert by["entries_r4"].detected == FP8_PAGE
    assert by["entries_r4"].why.startswith("(d)"), by["entries_r4"].why
    del m, cache
    torch.cuda.empty_cache()

    # the served pool, built after the decision
    m = _model(cfg, dev)
    m.set_kv_lane_formats(decided_formats(ds))
    spec2 = m.kv_cache_spec(BS)
    assert spec2.bytes_per_block(BS) == new.bytes_per_block(BS)
    assert spec2.lane("index_keys").format == MXFP4
    cache = _cache(m, cfg, dev)
    assert cache.index_format == "mxfp4" and cache.index_pool is None
    auto = _feed(m, cache, cfg, dev)
    assert m._comps["index"].packed is not None and m._comps["index"].packed.format == MXFP4
    assert all(getattr(m._comps[r], "packed", None) is None for r in (4, 128))
    assert getattr(m._win, "page", None) is None
    diff = _bits(native) != _bits(auto)
    assert not bool(diff.any()), (
        f"{int(diff.sum())} logits differ; first at {diff.nonzero()[0].tolist()}")
    assert torch.equal(native.float().argmax(-1), auto.float().argmax(-1))
