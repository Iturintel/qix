"""The cache spec (`tnd.kv_spec`, plan-2026-11-17 S0): every model family's
declared bytes per block equal the bytes its cache builders allocate per block,
and with every lane native the allocation is what it was before the spec.

Families: dense (`PagedKVCache`), MLA (`MLAPagedKVCache`), DeepSeek-V4
(`build_v4_kv_cache` + `V4ForCausalLM._window`, a toy model, with and without
request slots), DeepSeek-V4.1 (`V41PagedRunner`, the toy model of
tests/test_deepseek_v41_model.py). CPU only.
"""
from __future__ import annotations

import json
import os
import sys
import types

import pytest
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

from tnd.kv_spec import (ENGINE_FP8, MXFP4, NATIVE, CacheSpec, LaneSpec,  # noqa: E402
                         dense_cache_spec, mla_cache_spec)

_FLASH = os.path.join(_HERE, "fixtures", "deepseek_v4_flash", "config.json")


def _nbytes(t):
    return t.numel() * t.element_size()


# ---- dense and MLA --------------------------------------------------------------

@pytest.mark.parametrize("kv_dtype", [torch.float16, torch.float8_e4m3fn])
def test_dense_spec_equals_the_paged_cache(kv_dtype):
    from tnd.config import _per_block_kv_bytes
    from tnd.kv_cache import PagedKVCache
    spec = dense_cache_spec(num_layers=3, num_kv_heads=2, head_dim=16, dtype=torch.float16,
                            kv_dtype=kv_dtype)
    c = PagedKVCache(3, 2, 16, num_blocks=5, block_size=8, dtype=kv_dtype, device="cpu")
    assert c.memory_bytes() == 5 * spec.bytes_per_block(8)
    assert tuple(c.cache.shape) == (3, 2, 5, 2, 8, 16) and c.cache.dtype == kv_dtype
    fmt = ENGINE_FP8 if kv_dtype == torch.float8_e4m3fn else NATIVE
    assert {ln.format for ln in spec.lanes} == {fmt}
    if fmt == ENGINE_FP8:
        assert "engine choice" in spec.lane("keys").reason
    cfg = types.SimpleNamespace(num_hidden_layers=3, num_attention_heads=4,
                                num_key_value_heads=2, hidden_size=64, head_dim=16)
    assert _per_block_kv_bytes(cfg, 8, c.cache.element_size()) == spec.bytes_per_block(8)


def test_mla_spec_equals_the_latent_cache():
    from tnd.config import _per_block_kv_bytes
    from tnd.kv_cache import MLAPagedKVCache
    spec = mla_cache_spec(num_layers=4, kv_lora_rank=32, qk_rope_head_dim=8,
                          dtype=torch.bfloat16)
    c = MLAPagedKVCache(4, num_blocks=6, block_size=16, kv_lora_rank=32, qk_rope_head_dim=8,
                        dtype=torch.bfloat16, device="cpu")
    assert c.memory_bytes() == 6 * spec.bytes_per_block(16)
    cfg = types.SimpleNamespace(num_hidden_layers=4, kv_lora_rank=32, qk_rope_head_dim=8,
                                num_attention_heads=4, hidden_size=64)
    assert _per_block_kv_bytes(cfg, 16, 2) == spec.bytes_per_block(16)


def test_model_classes_declare_their_family():
    from tnd.kv_spec import declared_spec
    cfg = types.SimpleNamespace(num_hidden_layers=2, num_attention_heads=4,
                                num_key_value_heads=2, hidden_size=32)
    spec = declared_spec(object(), cfg, block_size=16, num_layers=2, num_kv_heads=2,
                         head_dim=8, dtype=torch.float16, kv_dtype=torch.float16)
    assert spec.family == "dense" and not spec.model_owned
    cfg.kv_lora_rank, cfg.qk_rope_head_dim = 16, 4
    spec = declared_spec(object(), cfg, block_size=16, num_layers=2, num_kv_heads=2,
                         head_dim=8, dtype=torch.float16, kv_dtype=torch.float16)
    assert spec.family == "mla" and spec.lane("latent").width == 20


def test_summary_names_every_lane():
    spec = CacheSpec("x", (LaneSpec("a", 2, 4, dtype=torch.bfloat16),
                           LaneSpec("b", 1, 64, format=MXFP4, ratio=4, reason="why")))
    s = spec.summary(16)
    assert s.startswith("KV cache spec (x, block_size 16):")
    assert "a native bfloat16 2x16x4 256 B/block" in s
    assert "b mxfp4 1x4x64 136 B/block (why)" in s
    assert s.endswith(f"{spec.bytes_per_block(16)} B/block")


# ---- DeepSeek-V4 ----------------------------------------------------------------

def _v4_model(slots: int):
    from test_v4_decode_indexer import CFG
    from tnd.models.deepseek_v4_runner import V4ForCausalLM
    torch.manual_seed(0)
    m = V4ForCausalLM(types.SimpleNamespace(**CFG), max_seq_len=512, dtype=torch.float32)
    if slots:
        m.set_spec_slot_space(slots)
    return m, types.SimpleNamespace(**CFG)


def _v4_allocated_per_block(m, cache):
    """Bytes per block of every lane tensor the cache and the model allocated: the
    window arenas (less the one bin row) and each compressor's entries and
    per-block softmax state. The per-request HCA state and the 1-byte coverage
    marks (state, not KV) are left out, as the spec leaves them out."""
    nb = cache.num_blocks + cache.spare_blocks
    win = sum(_nbytes(t) - t.shape[0] * t.shape[2] * t.element_size() for t in m._win.arenas())
    total = win
    seen = set()
    for c in m._comps.values():
        ts = [c.entries] if c.ring_of is not None else [c.entries, c.m, c.l, c.acc]
        for t in ts:
            if t is not None and t.data_ptr() not in seen:
                seen.add(t.data_ptr())
                total += _nbytes(t)
    if cache.index_mx4_pool is not None:
        total += _nbytes(cache.index_mx4_pool)
    assert total % nb == 0
    return total // nb


@pytest.mark.parametrize("slots", [0, 8])
def test_v4_spec_equals_what_the_cache_and_the_model_allocate(slots):
    from tnd.kv_cache import build_v4_kv_cache
    m, cfg = _v4_model(slots)
    spec = m.kv_cache_spec(128)
    cache = build_v4_kv_cache(cfg, num_layers=cfg.num_hidden_layers, num_gpu_blocks=6,
                              block_size=128, head_dim=cfg.head_dim, max_batch_size=4,
                              dtype=torch.bfloat16, device="cpu", spec=spec)
    m._window(cache, "cpu", torch.bfloat16)
    assert _v4_allocated_per_block(m, cache) == spec.bytes_per_block(128) == \
        m.kv_bytes_per_block(128)
    # every native lane is the model dtype the cache was built with
    assert cache.index_pool.dtype == torch.bfloat16 and cache.index_format == "native"
    assert {r: p.dtype for r, p in cache.pools.items()} == {4: torch.bfloat16,
                                                            128: torch.bfloat16}
    hca = spec.lane("state_r128")
    assert hca.space == ("requests" if slots else "blocks")


def test_v4_cache_tensors_are_unchanged_by_the_spec():
    """Same tensors, shapes, dtypes and bytes with and without the spec argument."""
    from tnd.kv_cache import build_v4_kv_cache
    m, cfg = _v4_model(8)
    kw = dict(num_layers=cfg.num_hidden_layers, num_gpu_blocks=6, block_size=128,
              head_dim=cfg.head_dim, max_batch_size=4, dtype=torch.bfloat16, device="cpu")
    a = build_v4_kv_cache(cfg, **kw)
    b = build_v4_kv_cache(cfg, spec=m.kv_cache_spec(128), **kw)
    for x, y in [(a.pools[4], b.pools[4]), (a.pools[128], b.pools[128]),
                 (a.index_pool, b.index_pool)]:
        assert x.shape == y.shape and x.dtype == y.dtype
    assert a.index_mx4_pool is None and b.index_mx4_pool is None
    assert a.pool_bytes() == b.pool_bytes()


def test_v4_flash_bytes_per_block_from_its_config():
    """The V4-Flash numbers (arithmetic from the config; the server's view: request
    slots declared, no MTP row, bf16 window)."""
    from tnd.models.deepseek_v4_runner import v4_cache_spec_from_config
    with open(_FLASH) as fh:
        cfg = types.SimpleNamespace(**json.load(fh))
    os.environ.pop("TND_V4_MTP", None)
    spec = v4_cache_spec_from_config(cfg, 128, storage="native")
    by = {ln.name: ln.block_bytes(128) for ln in spec.lanes}
    assert by["window"] == 43 * 128 * 1024
    assert by["entries_r4"] == 21 * 32 * 512 * 2
    assert by["entries_r128"] == 20 * 1 * 512 * 2
    assert by["index_keys"] == 21 * 32 * 128 * 2 == 172032
    assert by["state_r128"] == 0                          # per request, outside the blocks
    model = v4_cache_spec_from_config(cfg, 128, storage="model")
    assert model.lane("index_keys").format == MXFP4
    assert model.lane("index_keys").block_bytes(128) == 21 * 32 * 68 == 45696
    assert model.lane("entries_r4").block_bytes(128) == 21 * 19008       # FP8 pages of 32
    assert model.lane("entries_r128").block_bytes(128) == 20 * 1152      # a 1-row page pads to 2 x 576


# ---- DeepSeek-V4.1 ---------------------------------------------------------------

def test_v41_spec_equals_the_paged_runner():
    from test_deepseek_v41_model import _pair
    from tnd.models.deepseek_v41_budget import kv_bytes_per_token, v41_cache_spec
    from tnd.models.deepseek_v41_paged import V41PagedRunner
    _, _, _, mine = _pair()
    bs, nb = 16, 5
    r = V41PagedRunner(mine, num_blocks=nb, block_size=bs)
    spec = v41_cache_spec(mine.cfg)
    total = sum(_nbytes(t) for t in (r.window.vals, r.window.scales))
    total -= r.window.vals.shape[0] * (r.window.vals.shape[2] + r.window.scales.shape[2])
    total += sum(_nbytes(t) for t in r.comp.values())
    total += sum(_nbytes(a) + _nbytes(b) for a, b in r.pend.values())
    total += sum(_nbytes(t) for t in r.keys.values()) + _nbytes(r.tokens)
    assert total % (nb + 1) == 0
    assert total // (nb + 1) == spec.bytes_per_block(bs)
    import math
    assert spec.bytes_per_block(bs) == math.ceil(kv_bytes_per_token(mine.cfg, bs)["total"] * bs)
