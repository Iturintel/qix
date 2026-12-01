"""DeepSeek-V4 lanes in the model's formats (plan-2026-11-17 S2), lane 1: the
indexer keys in MXFP4 only.

Gate: a toy V4 model's logits over a prefill and decode steps past
``index_topk`` (selection live) are BITWISE equal between ``TND_KV_STORAGE=native``
(bf16/fp32 key pool) and ``TND_KV_STORAGE=model`` (the keys only as MXFP4 pages),
on CPU and, where it runs, on this machine's GPU.

Two cache shapes: the rig (a stub cache, the lane allocates itself) and the
server's (`build_v4_kv_cache` from the model's spec, the lane bound to the cache's
pages, no bf16 key pool).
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

from test_v4_decode_indexer import BS, CFG, VOCAB  # noqa: E402
from tnd.kv_spec import KV_STORAGE_DEFAULT, kv_storage_mode  # noqa: E402

L_PROMPT, STEPS = 44, 10            # 11 entries > index_topk = 2 from the first step


def _bits(t):
    return t.contiguous().view(torch.int32 if t.element_size() == 4 else torch.int16)


class _Stub:
    num_blocks, block_size = 8, BS


#: The GPU toy: the CPU toy's shape with an indexer wide enough for the Triton
#: kernels' tl.dot (16+ rows per tile): 64 heads of 128, top-k 64. Its prompt of
#: 300 tokens closes 75 entries, past the top-k, over three blocks.
GPU_CFG = dict(CFG, index_n_heads=64, index_head_dim=128, index_topk=64)


def _run(mode: str, cache_kind: str, device: str, dtype, monkeypatch, cfg_dict=CFG,
         prompt: int = L_PROMPT, steps: int = STEPS, chunk: int = 0):
    from tnd.kv_cache import build_v4_kv_cache
    from tnd.models.deepseek_v4_runner import V4ForCausalLM
    monkeypatch.setenv("TND_KV_STORAGE", mode)
    torch.manual_seed(0)
    cfg = types.SimpleNamespace(**cfg_dict)
    m = V4ForCausalLM(cfg, max_seq_len=1024, dtype=dtype).to(device)
    n_blk = -(-(prompt + steps) // BS)
    if cache_kind == "paged":
        m.set_spec_slot_space(4)
        cache = build_v4_kv_cache(cfg, num_layers=cfg.num_hidden_layers, num_gpu_blocks=8,
                                  block_size=BS, head_dim=cfg.head_dim, max_batch_size=4,
                                  dtype=dtype, device=device, spec=m.kv_cache_spec(BS))
    else:
        cache = _Stub()
    g = torch.Generator().manual_seed(1)
    toks = torch.randint(0, cfg.vocab_size, (prompt + steps,), generator=g).tolist()
    dev = torch.device(device)
    bt = torch.tensor([list(range(1, 1 + n_blk))], device=dev)

    def slots(p):
        return bt[0, p // BS] * BS + p % BS
    # ``chunk``: the prompt in two prefill steps, the second starting at ``chunk``
    # (a context chunk: the compressors' chunk feed runs)
    out = []
    for lo, hi in ([(0, chunk), (chunk, prompt)] if chunk else [(0, prompt)]):
        pos = torch.arange(lo, hi, device=dev)
        out.append(m(torch.tensor(toks[lo:hi], device=dev), pos, kv_cache=cache,
                     slot_mapping=slots(pos), block_table=bt,
                     query_start_loc=torch.tensor([0, hi - lo], device=dev), num_prefills=1,
                     max_seq_len=hi)[-1])
    for t in range(steps):
        p = torch.tensor([prompt + t], device=dev)
        out.append(m(torch.tensor([toks[prompt + t]], device=dev), p, kv_cache=cache,
                     slot_mapping=slots(p), block_table=bt,
                     query_start_loc=torch.tensor([0, 1], device=dev), num_decodes=1,
                     max_seq_len=prompt + t + 1)[0])
    return m, cache, torch.stack(out)


def _check(cache_kind, device, dtype, monkeypatch, **kw):
    # lane 1 alone: both arms run today's default writers (entries rounded to the fp8
    # grid, the window not rounded), so only the keys' storage differs
    monkeypatch.setenv("TND_KV_STORAGE_LANES", "index_keys")
    from tnd.kv_storage import FUSED_STORES, UNPACKS
    _, _, native = _run("native", cache_kind, device, dtype, monkeypatch, **kw)
    UNPACKS.clear()
    FUSED_STORES.clear()
    m, cache, packed = _run("model", cache_kind, device, dtype, monkeypatch, **kw)
    lane = m._comps["index"]
    assert lane.packed is not None and lane.packed.format == "mxfp4"
    if cache_kind == "paged":
        assert cache.index_pool is None and cache.index_format == "mxfp4"
        assert lane.packed.data.data_ptr() == cache.index_mx4_pool.data_ptr()
    diff = _bits(native) != _bits(packed)
    assert not bool(diff.any()), (
        f"{int(diff.sum())} logits differ; first at step/vocab {diff.nonzero()[0].tolist()}, "
        f"max |d| {(native.float() - packed.float()).abs().max().item():.3e}")
    return dict(UNPACKS), dict(FUSED_STORES)


@pytest.mark.parametrize("cache_kind", ["rig", "paged"])
def test_index_keys_mxfp4_logits_are_bitwise_native_cpu(cache_kind, monkeypatch):
    unpacks, _ = _check(cache_kind, "cpu", torch.float32, monkeypatch)
    assert unpacks, "the CPU readers read the packed keys through load"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("cache_kind", ["rig", "paged"])
def test_index_keys_mxfp4_logits_are_bitwise_native_gpu(cache_kind, monkeypatch):
    # the toy's experts are random, not relaid out at load: the pair GEMV
    monkeypatch.setenv("TND_V4_MOE_KERNEL", "gemv")
    unpacks, fused = _check(cache_kind, "cuda", torch.bfloat16, monkeypatch, cfg_dict=GPU_CFG,
                            prompt=300, steps=6, chunk=256)
    print("unpacks", unpacks, "fused stores", fused)
    # every fused writer of the indexer lane ran on the MXFP4 lane: none was turned off
    for kernel in ("compressor_prefill", "compressor_feed", "compressor_step"):
        assert fused.get(("index_keys", kernel), 0) > 0, (kernel, fused)


def test_the_default_is_one_constant_and_auto(monkeypatch):
    # the default decides each lane at load
    monkeypatch.delenv("TND_KV_STORAGE", raising=False)
    assert KV_STORAGE_DEFAULT == "auto" == kv_storage_mode()
    monkeypatch.setenv("TND_KV_STORAGE", "native")
    assert kv_storage_mode() == "native"
    monkeypatch.setenv("TND_KV_STORAGE", "model")
    assert kv_storage_mode() == "model"
    monkeypatch.setenv("TND_KV_STORAGE", "bogus")
    with pytest.raises(ValueError):
        kv_storage_mode()


@pytest.mark.parametrize("mode,fmt", [("native", "native"), ("model", "mxfp4")])
def test_the_spec_follows_the_switch(mode, fmt, monkeypatch):
    from tnd.models.deepseek_v4_runner import V4ForCausalLM
    monkeypatch.setenv("TND_KV_STORAGE", mode)
    m = V4ForCausalLM(types.SimpleNamespace(**CFG), max_seq_len=512, dtype=torch.float32)
    spec = m.kv_cache_spec(BS)
    assert spec.lane("index_keys").format == fmt
    assert spec.lane("index_keys_mx4") is None


# ---- lane 2: compressed entries in FP8 pages --------------------------------------
#
# The gate (plan rule 2): the FP8 page is lossless against the REFERENCE's fp8
# rounding, so both arms run with TND_V4_KV_FP8=1 (native bf16 entries rounded to
# the fp8 grid, against the same entries held in FP8 pages). bf16, because a page
# keeps its 64 RoPE values in bf16. 200 prompt tokens + 60 decode steps close
# ratio-128 entries at positions 127 and 255 (one in the prompt, one in decode).

def _check_lane2(cache_kind, device, monkeypatch, **kw):
    monkeypatch.setenv("TND_V4_KV_FP8", "1")
    monkeypatch.setenv("TND_KV_STORAGE_LANES", "index_keys,entries")
    from tnd.kv_storage import UNPACKS
    _, _, native = _run("native", cache_kind, device, torch.bfloat16, monkeypatch, **kw)
    UNPACKS.clear()
    m, cache, packed = _run("model", cache_kind, device, torch.bfloat16, monkeypatch, **kw)
    for r in (4, 128):
        c = m._comps[r]
        assert c.packed is not None and c.packed.format == "fp8_page", r
        assert c._indexer_keyed is not None
    if cache_kind == "paged":
        assert cache.entries_format == "fp8_page"
        assert cache.pools[4].dtype == torch.uint8 and cache.pools[128].dtype == torch.uint8
        # one ratio-128 entry per closed 128 tokens: blocks 1 and 2 hold one each
        held = m._comps[128].packed.load(0, torch.tensor([1, 2], device=device),
                                         torch.tensor([0, 0], device=device))
        assert bool((held != 0).any(-1).all()), "entries_r128 were not written"
    diff = _bits(native) != _bits(packed)
    assert not bool(diff.any()), (
        f"{int(diff.sum())} logits differ; first at step/vocab {diff.nonzero()[0].tolist()}, "
        f"max |d| {(native.float() - packed.float()).abs().max().item():.3e}")
    return dict(UNPACKS)


@pytest.mark.parametrize("cache_kind", ["rig", "paged"])
def test_entries_fp8_pages_are_bitwise_the_references_rounding_cpu(cache_kind, monkeypatch):
    unpacks = _check_lane2(cache_kind, "cpu", monkeypatch, prompt=200, steps=60)
    print("unpacks", unpacks)


def test_default_writers_put_entries_on_the_fp8_page_grid_cpu(monkeypatch):
    """70M plan §9 W5: with no ``TND_V4_KV_FP8`` the model rounds every entry the
    reference's way, so a native bf16 entry lane and an FP8-page lane hold the same
    entries bit for bit (the pages read back through the torch reader, `load`), the
    logits agree bitwise, and the load-time probe passes checks (a) and (b). What still
    keeps the lane native is named: (c) on a device with no in-place reader, then (d)
    until each read path has a `MEASURED_SAFE` entry."""
    import tnd.kv_spec as KS
    monkeypatch.delenv("TND_V4_KV_FP8", raising=False)
    monkeypatch.setenv("TND_KV_STORAGE_LANES", "entries")
    kw = dict(prompt=200, steps=8)          # a ratio-128 entry closes at position 127
    mn, _, native = _run("native", "paged", "cpu", torch.bfloat16, monkeypatch, **kw)
    mp, _, packed = _run("model", "paged", "cpu", torch.bfloat16, monkeypatch, **kw)
    for r in (4, 128):
        lane, ent = mp._comps[r].packed, mn._comps[r].entries
        assert lane is not None and lane.format == KS.FP8_PAGE, r
        for layer in range(lane.layers):
            b, e = (ent[layer] != 0).any(-1).nonzero(as_tuple=True)
            assert b.numel() > 0, (r, layer)
            assert torch.equal(_bits(lane.load(layer, b, e)), _bits(ent[layer, b, e])), (r, layer)
    assert torch.equal(_bits(native), _bits(packed))

    monkeypatch.setenv("TND_KV_STORAGE", "auto")
    spec, samples = mn.kv_cache_spec(BS), mn.kv_lane_samples()

    def entries_r4():
        new, ds = KS.decide_lane_storage(spec, samples, "cpu")
        return new.lane("entries_r4").format, next(d for d in ds if d.lane == "entries_r4")

    fmt, d = entries_r4()
    assert d.detected == KS.FP8_PAGE and d.why.startswith("(c)"), d.line()
    for p in ("sparse_attn_page", "entries_gather"):          # V4_LANE_READERS["entries"]
        monkeypatch.setitem(KS._READERS, (p, KS.FP8_PAGE), lambda dev: "")
    fmt, d = entries_r4()
    assert fmt == KS.NATIVE and d.why.startswith("(d)"), d.line()
    for p in ("sparse_attn_page", "entries_gather"):
        monkeypatch.setitem(KS.MEASURED_SAFE, (p, KS.FP8_PAGE),
                            KS.MeasuredSafe(p, KS.FP8_PAGE, "this test"))
    fmt, d = entries_r4()
    assert fmt == KS.FP8_PAGE, d.line()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("cache_kind", ["rig", "paged"])
def test_entries_fp8_pages_are_bitwise_the_references_rounding_gpu(cache_kind, monkeypatch):
    monkeypatch.setenv("TND_V4_MOE_KERNEL", "gemv")
    unpacks = _check_lane2(cache_kind, "cuda", monkeypatch, cfg_dict=GPU_CFG, prompt=300,
                           steps=20, chunk=256)
    print("unpacks", unpacks)


# ---- lane 3: the window in FP8 pages ------------------------------------------------
#
# Gate (rule 2): lossless against the fp8 window TND already has, under the same
# rounding in both arms. Baselines: TND_V4_KV_FP8=1 (the reference's rounding on a
# native bf16 window, `_round_kv`; runs on CPU) and, on the GPU, TND_V4_WINDOW_FP8=1
# (the split fp8 window; CPU torch cannot index fp8 tensors). The GPU toy has a
# 128-wide head with 64 RoPE dims, so the Triton window kernels see one 64-value
# scale group.

GPU_W_CFG = dict(GPU_CFG, head_dim=128, qk_rope_head_dim=64)


def _check_lane3(cache_kind, device, monkeypatch, baseline, **kw):
    monkeypatch.setenv(baseline, "1")
    monkeypatch.setenv("TND_KV_STORAGE_LANES", "window")
    from tnd.kv_storage import FUSED_STORES, UNPACKS
    _, _, native = _run("native", cache_kind, device, torch.bfloat16, monkeypatch, **kw)
    UNPACKS.clear()
    FUSED_STORES.clear()
    m, _, packed = _run("model", cache_kind, device, torch.bfloat16, monkeypatch, **kw)
    assert m._win.page is not None and not m._win.fp8
    diff = _bits(native) != _bits(packed)
    assert not bool(diff.any()), (
        f"{int(diff.sum())} logits differ; first at step/vocab {diff.nonzero()[0].tolist()}, "
        f"max |d| {(native.float() - packed.float()).abs().max().item():.3e}")
    return dict(UNPACKS), dict(FUSED_STORES)


@pytest.mark.parametrize("cache_kind", ["rig", "paged"])
def test_window_fp8_pages_are_bitwise_the_rounded_window_cpu(cache_kind, monkeypatch):
    print(_check_lane3(cache_kind, "cpu", monkeypatch, "TND_V4_KV_FP8", prompt=200, steps=20))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("cache_kind", ["rig", "paged"])
def test_window_fp8_pages_are_bitwise_the_rounded_window_gpu(cache_kind, monkeypatch):
    monkeypatch.setenv("TND_V4_MOE_KERNEL", "gemv")
    unpacks, fused = _check_lane3(cache_kind, "cuda", monkeypatch, "TND_V4_KV_FP8",
                                  cfg_dict=GPU_W_CFG, prompt=300, steps=20, chunk=256)
    print(unpacks, fused)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.xfail(strict=True, reason=(
    "the READER differs, not the stored values: against the split fp8 window "
    "(TND_V4_WINDOW_FP8=1) every window row is bit-equal up to the first differing "
    "attention output, which comes from the reader: "
    "sparse_attn_2src's FP8_1 tile path and its bf16 path give one output value of "
    "22,528 differing by 4.8e-7 on the chunk-2 call of layer 0 (q [44, 8 keys]), "
    "with identical q and identical dequantised rows; the fp8 path also tiles 32 "
    "keys by default (TND_V4_FP8_ATTN_BLOCK_K) against 64. Strict: passing means "
    "the two kernel paths agree, and this mark must go"))
@pytest.mark.parametrize("cache_kind", ["rig"])
def test_window_fp8_pages_against_the_split_fp8_window_gpu(cache_kind, monkeypatch):
    monkeypatch.setenv("TND_V4_MOE_KERNEL", "gemv")
    monkeypatch.setenv("TND_V4_FP8_ATTN_BLOCK_K", "64")
    _, fused = _check_lane3(cache_kind, "cuda", monkeypatch, "TND_V4_WINDOW_FP8",
                            cfg_dict=GPU_W_CFG, prompt=300, steps=20, chunk=256)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_the_fused_window_writer_stores_pages(monkeypatch):
    """Under the split-window baseline the fused kv path runs (no `kv_fp8`): the
    page arm's window is written by `norm_rope_write`'s PAGE branch, and every
    stored row equals the split window's."""
    from tnd.kv_storage import FUSED_STORES
    monkeypatch.setenv("TND_V4_MOE_KERNEL", "gemv")
    monkeypatch.setenv("TND_V4_WINDOW_FP8", "1")
    monkeypatch.setenv("TND_V4_FP8_ATTN_BLOCK_K", "64")     # the same key tile in both readers
    monkeypatch.setenv("TND_KV_STORAGE_LANES", "window")
    a, _, _ = _run("native", "rig", "cuda", torch.bfloat16, monkeypatch, cfg_dict=GPU_W_CFG,
                   prompt=300, steps=0, chunk=256)
    FUSED_STORES.clear()
    b, _, _ = _run("model", "rig", "cuda", torch.bfloat16, monkeypatch, cfg_dict=GPU_W_CFG,
                   prompt=300, steps=0, chunk=256)
    assert FUSED_STORES.get(("window", "norm_rope_write"), 0) > 0
    slots = torch.arange(128, 128 + 300, device="cuda")
    for L in range(a._win.n_layers):
        assert torch.equal(_bits(a._win.read_slots(L, slots)), _bits(b._win.read_slots(L, slots))), L


def test_the_plane_store_follows_the_window_format():
    """Window planes: the spec's window lane is in the ``planes`` index space (no
    bytes in a block), and the plane store is ``planes + stages + 1`` FP8 pages."""
    from tnd.kv_spec import FP8_PAGE, v4_cache_spec
    from tnd.models.deepseek_v4_paged_window import V4PagedWindow, plane_pool_bytes
    spec = v4_cache_spec(n_window_rows=5, head_dim=32, rope_dim=8, ratio_counts={4: 2},
                         index_head_dims={}, dtype=torch.bfloat16, window_format=FP8_PAGE,
                         window_space="planes")
    lane = spec.lane("window")
    assert lane.block_bytes(BS) == 0
    win = V4PagedWindow(5, 9, BS, 32, device="cpu", dtype=torch.bfloat16, rope_dim=8,
                        planes=6, stage_planes=2, page=True)
    assert win.pool.shape == (5, 6 + 2 + 1, lane.layer_block_bytes(BS))
    assert win.nbytes() == plane_pool_bytes(6, 2, BS, 5, 0, lane=lane)
    # a block bound to plane 3 writes and reads its rows there
    win.bind_planes(torch.tensor([[4]]), torch.tensor([[3]]))
    kv = torch.randn(2, 32).to(torch.bfloat16)
    slots = torch.tensor([4 * BS + 5, 4 * BS + 6])
    win.write(0, slots, kv)
    got = win.read_slots(0, win.store_slots(slots))
    assert torch.equal(_bits(got), _bits(win.round_trip(kv)))
    assert bool((win.pool[0, 3] != 0).any()) and not bool((win.pool[0, :3] != 0).any())
