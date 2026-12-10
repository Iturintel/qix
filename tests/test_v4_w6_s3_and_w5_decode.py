"""CPU and Triton-interpreter verification for:
1. Resume-point compressor state on window planes in fused kernels (`compressor_prefill`,
   `compressor_feed`, `ring_table_for`, deferred `state_faults` check, default engagement,
   and auto-config pricing).
2. FP8-page decode attention reader (`page_num_stages` smem sizing, FlashInfer selected-entry
   FP8-page unpack kernel & bridge, remapped index table, scratch family isolation,
   calibration, reader registration, and attention dispatch).

Runs on CPU with zero skips under core tests, and executes the real Triton kernels in-process
when ``TRITON_INTERPRET=1`` is set alongside Triton.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import sys
import types
from unittest import mock

import pytest
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_ROOT, "python"))

from tnd import kv_spec as KS  # noqa: E402
from tnd.kernels import v4_compress_prefill as cp  # noqa: E402
from tnd.kernels import v4_fi_sparse_decode as fi_dec  # noqa: E402
from tnd.kernels import v4_sparse_attn_split as sp_attn  # noqa: E402
from tnd.kernels import v4_variant_warm as vwarm  # noqa: E402
from tnd.kv_spec import FP8_PAGE, fp8_page_bytes, fp8_page_row_bytes  # noqa: E402
from tnd.kv_storage import Fp8PageLane, fp8_page_pack_rows, fp8_page_unpack_rows  # noqa: E402
from tnd.models import deepseek_v4_paged_window as pw  # noqa: E402
from tnd.models.deepseek_v4_compressor import V4Compressor  # noqa: E402
from tnd.models.deepseek_v4_paged_compressor import V4PagedCompressor  # noqa: E402
from tnd.models.deepseek_v4_runner import (  # noqa: E402
    V4ForCausalLM,
    _ChunkGraphs,
    v4_kv_bytes_per_block_from_config,
)

INTERP = os.environ.get("TRITON_INTERPRET") == "1"
HAVE_TRITON = bool(cp.HAVE_TRITON)
RUN_TRITON = INTERP and HAVE_TRITON


@contextlib.contextmanager
def _interp_numpy2_fix():
    """Triton 3.4's CPU interpreter implements `tensor.__index__` as `int(self.handle.data)`,
    which raises TypeError under NumPy 2.x on 1-element scalar arrays inside dynamic `range()`.
    Wrap `_patch_lang_tensor` in-test so `_compressor_prefill_kernel` and `_compressor_feed_kernel`
    execute end-to-end under `TRITON_INTERPRET=1` without modifying the kernel or venv."""
    if not RUN_TRITON:
        yield
        return
    import triton.language as tl
    from triton.runtime import interpreter as _ti

    orig_patch = _ti._patch_lang_tensor
    orig_index = getattr(tl.core.tensor, "__index__", None)

    def _safe_index(self):
        return int(self.handle.data.item())

    def _wrapped_patch(tensor):
        orig_patch(tensor)
        tensor.__index__ = _safe_index

    _ti._patch_lang_tensor = _wrapped_patch
    tl.core.tensor.__index__ = _safe_index
    try:
        yield
    finally:
        _ti._patch_lang_tensor = orig_patch
        if orig_index is not None:
            tl.core.tensor.__index__ = orig_index

_FLASH_CFG = os.path.join(_HERE, "fixtures", "deepseek_v4_flash", "config.json")


def _freqs(max_pos: int, rd: int) -> torch.Tensor:
    t = torch.arange(max_pos, dtype=torch.float32)
    inv = 1.0 / (10000.0 ** (torch.arange(0, rd, 2, dtype=torch.float32) / rd))
    ang = torch.outer(t, inv)
    return torch.polar(torch.ones_like(ang), ang)


def _pair_arenas(n_layers: int, num_blocks: int, block_size: int, ratio: int, width: int,
                 plane_map: dict[int, int], plane_rows: int, *,
                 entry_format: str = "native", rope_dim: int = 0):
    """Build matched block-addressed and plane-addressed `V4PagedCompressor` arenas."""
    b2p = torch.full((num_blocks,), -1, dtype=torch.int32)
    for blk, pl in plane_map.items():
        b2p[blk] = pl
    ref = V4PagedCompressor(
        n_layers, num_blocks, block_size, ratio, width, device="cpu",
        entry_dtype=torch.bfloat16, entry_format=entry_format, rope_dim=rope_dim,
    )
    pl_arena = V4PagedCompressor(
        n_layers, num_blocks, block_size, ratio, width, device="cpu",
        entry_dtype=torch.bfloat16, entry_format=entry_format, rope_dim=rope_dim,
        plane_of=b2p, plane_rows=plane_rows,
    )
    return ref, pl_arena, b2p


def _assert_entries_bit_equal(ref: V4PagedCompressor, got: V4PagedCompressor,
                              layer: int, blocks: list[int]):
    if ref.packed is not None:
        for b in blocks:
            assert torch.equal(ref.packed.data[layer, b], got.packed.data[layer, b]), (
                f"fp8_page bytes differ at block {b}")
    else:
        for b in blocks:
            assert torch.equal(
                ref.entries[layer, b].view(torch.uint16),
                got.entries[layer, b].view(torch.uint16),
            ), f"bf16 entries differ at block {b}"


def _assert_rings_bit_equal(ref: V4PagedCompressor, got: V4PagedCompressor,
                            layer: int, plane_map: dict[int, int]):
    for blk, pl in plane_map.items():
        for name in ("m", "l", "acc"):
            a = getattr(ref, name)[layer, blk].view(torch.int32)
            b = getattr(got, name)[layer, pl].view(torch.int32)
            assert torch.equal(a, b), f"ring {name} differs for block {blk} -> plane {pl}"


# ======================================================================================
# Part A: Resume state on window planes in fused kernels + state_faults + pricing
# ======================================================================================


def test_ring_table_for_maps_planes_and_trash_and_preserves_unplaned():
    ref, pl, _ = _pair_arenas(2, 12, 16, 4, 64, {1: 5, 3: 2, 7: 0}, plane_rows=6)
    bt1 = torch.tensor([1, 2, 3, -1, 7, 99], dtype=torch.int32)
    assert cp.ring_table_for(ref, bt1) is bt1

    rbt1 = cp.ring_table_for(pl, bt1)
    assert rbt1.dtype == torch.int32 and rbt1.shape == bt1.shape
    assert rbt1.tolist() == [5, 6, 2, 6, 0, 6]

    bt2 = torch.tensor([[1, 2, 7], [3, -1, 4]], dtype=torch.int64)
    rbt2 = cp.ring_table_for(pl, bt2)
    assert rbt2.dtype == torch.int64 and rbt2.shape == bt2.shape
    assert rbt2.tolist() == [[5, 6, 0], [2, 6, 6]]

    # Fallback attribute `b2p` on a lightweight stub also works.
    stub = types.SimpleNamespace(b2p=pl.plane_of, ring_trash=pl.ring_trash)
    assert cp.ring_table_for(stub, bt1).tolist() == [5, 6, 2, 6, 0, 6]


@pytest.mark.parametrize("rotate", [False, True])
@pytest.mark.parametrize("entry_format", ["native", "fp8_page"])
def test_compressor_prefill_plane_addressed_matches_block_addressed_bit_for_bit(
    rotate: bool, entry_format: str
):
    if rotate and entry_format == "fp8_page":
        return  # rotating indexer keys use native or mxfp4, not fp8_page
    torch.manual_seed(11)
    n_layers, num_blocks, bs, ratio, W, rd = 2, 14, 16, 4, 128, 64
    # Interior block 2 and 9 deliberately unmapped -> mapped to ring_trash while resume blocks have planes.
    pmap = {1: 4, 3: 1, 5: 6, 8: 2, 10: 0}
    ref, pl, _ = _pair_arenas(
        n_layers, num_blocks, bs, ratio, W, pmap, plane_rows=7,
        entry_format=entry_format, rope_dim=rd if entry_format == "fp8_page" else 0,
    )
    B, S = 2, 42  # crosses 2 full blocks (0..31) plus open tail in block 2 (32..41)
    bt = torch.tensor([[1, 2, 3, 5], [8, 9, 10, 5]], dtype=torch.int32)
    lens = torch.tensor([42, 35], dtype=torch.int32)
    kv = torch.randn(B, S, 2 * W, dtype=torch.bfloat16)
    sc = torch.randn(B, S, 2 * W, dtype=torch.bfloat16)
    mod = V4Compressor(W, W, rd, ratio, rotate=rotate, eps=1e-6, dtype=torch.float32)
    freqs = _freqs(64, rd)
    rbt = cp.ring_table_for(pl, bt)

    out_ref = cp.compressor_prefill_torch(
        ref, 1, bt, kv, sc, mod.ape, mod.norm.weight, mod.norm.eps, freqs, rd, rotate, lens,
    )
    out_pl = cp.compressor_prefill_torch(
        pl, 1, bt, kv, sc, mod.ape, mod.norm.weight, mod.norm.eps, freqs, rd, rotate, lens,
        ring_block_table=rbt,
    )
    assert out_ref is not None and out_pl is not None
    assert torch.equal(out_ref.view(torch.uint16), out_pl.view(torch.uint16))
    _assert_entries_bit_equal(ref, pl, 1, [1, 2, 3, 8, 9, 10])
    _assert_rings_bit_equal(ref, pl, 1, {1: 4, 3: 1, 8: 2, 10: 0})
    assert torch.equal(ref.keyed_bytes(), pl.keyed_bytes())

    if RUN_TRITON and entry_format == "native":
        ref_k, pl_k, _ = _pair_arenas(n_layers, num_blocks, bs, ratio, W, pmap, plane_rows=7)
        with _interp_numpy2_fix():
            out_rk = cp.compressor_prefill(
                ref_k, 1, bt, kv, sc, mod.ape, mod.norm.weight, mod.norm.eps, freqs, rd, rotate, lens,
            )
            out_pk = cp.compressor_prefill(
                pl_k, 1, bt, kv, sc, mod.ape, mod.norm.weight, mod.norm.eps, freqs, rd, rotate, lens,
                ring_block_table=cp.ring_table_for(pl_k, bt),
            )
        assert torch.equal(out_rk.view(torch.uint16), out_pk.view(torch.uint16))
        _assert_entries_bit_equal(ref_k, pl_k, 1, [1, 2, 3, 8, 9, 10])
        _assert_rings_bit_equal(ref_k, pl_k, 1, {1: 4, 3: 1, 8: 2, 10: 0})
        assert torch.equal(ref_k.keyed_bytes(), pl_k.keyed_bytes())


@pytest.mark.parametrize("rotate", [False, True])
def test_compressor_feed_plane_addressed_chunk2_and_prefix_hit_suffix(rotate: bool):
    """Chunk 2+ (aligned and unaligned starts) and two prefix-hit suffixes sharing one
    prefix plane match block-addressed reference bit-for-bit without mutating the shared plane."""
    torch.manual_seed(23)
    n_layers, num_blocks, bs, ratio, W, rd = 2, 16, 16, 4, 128, 64
    pmap = {1: 5, 2: 1, 3: 7, 4: 2, 6: 0, 7: 3, 8: 4, 9: 6}
    ref, pl, _ = _pair_arenas(n_layers, num_blocks, bs, ratio, W, pmap, plane_rows=8)
    mod = V4Compressor(W, W, rd, ratio, rotate=rotate, eps=1e-6, dtype=torch.float32)
    freqs = _freqs(128, rd)

    # Sequence A: prefill 0..22 (mid-block), then chunk 2 at 22..51 (crosses blocks 2, 3, 4).
    # Sequence B & C: shared prefix 0..16 in block 6 (plane 0), then two distinct suffixes
    # starting at p=16 into blocks [7, 8] and [9, 8->distinct] sharing block 6's plane!
    bt_p1 = torch.tensor([[1, 2, 3, 4]], dtype=torch.int32)
    kv_a0 = torch.randn(1, 22, 2 * W, dtype=torch.bfloat16)
    sc_a0 = torch.randn(1, 22, 2 * W, dtype=torch.bfloat16)
    cp.compressor_prefill_torch(ref, 0, bt_p1, kv_a0, sc_a0, mod.ape, mod.norm.weight,
                                mod.norm.eps, freqs, rd, rotate, None)
    cp.compressor_prefill_torch(pl, 0, bt_p1, kv_a0, sc_a0, mod.ape, mod.norm.weight,
                                mod.norm.eps, freqs, rd, rotate, None,
                                ring_block_table=cp.ring_table_for(pl, bt_p1))

    bt_shared = torch.tensor([[6, 7]], dtype=torch.int32)
    kv_sh = torch.randn(1, 16, 2 * W, dtype=torch.bfloat16)
    sc_sh = torch.randn(1, 16, 2 * W, dtype=torch.bfloat16)
    cp.compressor_prefill_torch(ref, 0, bt_shared, kv_sh, sc_sh, mod.ape, mod.norm.weight,
                                mod.norm.eps, freqs, rd, rotate, None)
    cp.compressor_prefill_torch(pl, 0, bt_shared, kv_sh, sc_sh, mod.ape, mod.norm.weight,
                                mod.norm.eps, freqs, rd, rotate, None,
                                ring_block_table=cp.ring_table_for(pl, bt_shared))

    shared_m0 = pl.m[0, 0].clone()
    shared_l0 = pl.l[0, 0].clone()
    shared_a0 = pl.acc[0, 0].clone()

    # One batched feed: seq A (mid-block 22, len 29), seq B (aligned 16, len 19), seq C (aligned 16, len 14).
    bt_feed = torch.tensor([[1, 2, 3, 4], [6, 7, 8, 0], [6, 9, 0, 0]], dtype=torch.int32)
    starts = torch.tensor([22, 16, 16], dtype=torch.int32)
    lens = torch.tensor([29, 19, 14], dtype=torch.int32)
    kv_f = torch.randn(int(lens.sum()), 2 * W, dtype=torch.bfloat16)
    sc_f = torch.randn(int(lens.sum()), 2 * W, dtype=torch.bfloat16)

    cp.compressor_feed_torch(ref, 0, bt_feed, starts, lens, kv_f, sc_f, mod.ape,
                             mod.norm.weight, mod.norm.eps, freqs, rd, rotate)
    cp.compressor_feed_torch(pl, 0, bt_feed, starts, lens, kv_f, sc_f, mod.ape,
                             mod.norm.weight, mod.norm.eps, freqs, rd, rotate,
                             ring_block_table=cp.ring_table_for(pl, bt_feed))

    _assert_entries_bit_equal(ref, pl, 0, [1, 2, 3, 4, 6, 7, 8, 9])
    _assert_rings_bit_equal(ref, pl, 0, pmap)
    assert int(pl.state_faults.item()) == 0
    # Shared prefix plane 0 (block 6) must be completely untouched by both suffixes.
    assert torch.equal(pl.m[0, 0], shared_m0)
    assert torch.equal(pl.l[0, 0], shared_l0)
    assert torch.equal(pl.acc[0, 0], shared_a0)

    if RUN_TRITON:
        ref_k, pl_k, _ = _pair_arenas(n_layers, num_blocks, bs, ratio, W, pmap, plane_rows=8)
        with _interp_numpy2_fix():
            cp.compressor_prefill(ref_k, 0, bt_p1, kv_a0, sc_a0, mod.ape, mod.norm.weight,
                                  mod.norm.eps, freqs, rd, rotate, None)
            cp.compressor_prefill(pl_k, 0, bt_p1, kv_a0, sc_a0, mod.ape, mod.norm.weight,
                                  mod.norm.eps, freqs, rd, rotate, None,
                                  ring_block_table=cp.ring_table_for(pl_k, bt_p1))
            cp.compressor_prefill(ref_k, 0, bt_shared, kv_sh, sc_sh, mod.ape, mod.norm.weight,
                                  mod.norm.eps, freqs, rd, rotate, None)
            cp.compressor_prefill(pl_k, 0, bt_shared, kv_sh, sc_sh, mod.ape, mod.norm.weight,
                                  mod.norm.eps, freqs, rd, rotate, None,
                                  ring_block_table=cp.ring_table_for(pl_k, bt_shared))
            sh_m, sh_l, sh_a = pl_k.m[0, 0].clone(), pl_k.l[0, 0].clone(), pl_k.acc[0, 0].clone()
            cp.compressor_feed(ref_k, 0, bt_feed, starts, lens, kv_f, sc_f, mod.ape,
                               mod.norm.weight, mod.norm.eps, freqs, rd, rotate)
            cp.compressor_feed(pl_k, 0, bt_feed, starts, lens, kv_f, sc_f, mod.ape,
                               mod.norm.weight, mod.norm.eps, freqs, rd, rotate,
                               ring_block_table=cp.ring_table_for(pl_k, bt_feed))
        _assert_entries_bit_equal(ref_k, pl_k, 0, [1, 2, 3, 4, 6, 7, 8, 9])
        _assert_rings_bit_equal(ref_k, pl_k, 0, pmap)
        assert int(pl_k.state_faults.item()) == 0
        assert torch.equal(pl_k.m[0, 0], sh_m)
        assert torch.equal(pl_k.l[0, 0], sh_l)
        assert torch.equal(pl_k.acc[0, 0], sh_a)


def test_evicted_plane_increments_state_faults_and_deferred_check_raises():
    """Carrying state from an evicted block (mapped to ring_trash) increments `state_faults`
    with zero host sync, and `V4ForCausalLM.check_deferred()` / `check_async_select_faults()`
    raises `RuntimeError` and resets the counter."""
    torch.manual_seed(7)
    n_layers, num_blocks, bs, ratio, W, rd = 1, 8, 16, 4, 64, 32
    _, pl, b2p = _pair_arenas(n_layers, num_blocks, bs, ratio, W, {1: 0, 2: 1}, plane_rows=3)
    mod = V4Compressor(W, W, rd, ratio, rotate=False, eps=1e-6, dtype=torch.float32)
    freqs = _freqs(64, rd)
    bt = torch.tensor([[1, 2]], dtype=torch.int32)
    kv = torch.randn(10, 2 * W, dtype=torch.bfloat16)
    sc = torch.randn(10, 2 * W, dtype=torch.bfloat16)

    # Evict block 1 before a continuation starting at p = 16 (carries from token 15 in block 1).
    b2p[1] = -1
    starts = torch.tensor([16], dtype=torch.int32)
    lens = torch.tensor([10], dtype=torch.int32)
    cp.compressor_feed_torch(pl, 0, bt, starts, lens, kv, sc, mod.ape,
                             mod.norm.weight, mod.norm.eps, freqs, rd, False)
    assert int(pl.state_faults.item()) == 1

    if RUN_TRITON:
        with _interp_numpy2_fix():
            cp.compressor_feed(pl, 0, bt, starts, lens, kv, sc, mod.ape,
                               mod.norm.weight, mod.norm.eps, freqs, rd, False)
        assert int(pl.state_faults.item()) == 2

    # Wire onto a toy V4ForCausalLM and verify deferred host check + async slot check + reset
    # + lazy indexer_lane state_faults collection without double-counting.
    from test_v4_window_planes import _model
    m = _model(planes=6, state=True)
    m._comps = {4: pl}
    # Lazy indexer lane attached to pl is also discovered by `_state_faults_tensors` without duplicating pl.
    il = pl.require_indexer_lane(32)
    assert len(m._state_faults_tensors()) == 2
    m._comps["index"] = il
    assert len(m._state_faults_tensors()) == 2
    m._queue_state_faults()
    with pytest.raises(RuntimeError, match="window plane"):
        m.check_deferred()
    # Counter and pending flag cleared; subsequent check is clean.
    assert int(pl.state_faults.item()) == 0
    m.check_deferred()

    # Async slot path: set active async slot, queue, verify `check_async_select_faults(1)` raises.
    pl.state_faults.fill_(3)
    m._select_faults_slot = 1
    try:
        m._queue_state_faults()
    finally:
        m._select_faults_slot = None
    with pytest.raises(RuntimeError, match="window plane"):
        m.check_async_select_faults(1)
    assert int(pl.state_faults.item()) == 0
    m.check_async_select_faults(1)

    # Multi-inflight / dual-stream / pipelined async path: step 1 landed (fault=2) while
    # step 2 is still in flight (ev2.query() == False). Step 1's check_deferred must raise
    # immediately without starving behind step 2, and steady-state clean steps reuse buffers.
    class _FakeEvent:
        def __init__(self, done: bool):
            self.done = done
            self.synced = False
        def query(self) -> bool:
            return self.done
        def synchronize(self) -> None:
            self.synced = True
            self.done = True

    m._zero_state_faults()
    m._state_faults_free = []
    ev1, ev2 = _FakeEvent(True), _FakeEvent(False)
    h1, h2 = torch.tensor(0, dtype=torch.int64), torch.tensor(0, dtype=torch.int64)
    m._state_faults_inflight = [(h1, ev1), (h2, ev2)]
    m.check_deferred()
    # Landed h1 recycled into free pool; still-inflight h2 stays queued without syncing.
    assert len(m._state_faults_free) == 1 and len(m._state_faults_inflight) == 1
    assert not ev2.synced
    # Now step 1 lands with a fault while step 2 is still in flight: raises immediately.
    h_bad = torch.tensor(2, dtype=torch.int64)
    ev_bad = _FakeEvent(True)
    m._state_faults_inflight = [(h_bad, ev_bad), (h2, ev2)]
    with pytest.raises(RuntimeError, match="window plane"):
        m.check_deferred()
    assert ev2.synced and len(m._state_faults_inflight) == 0


def test_state_planes_engaged_default_override_pricing_and_chunk_graphs(monkeypatch, caplog):
    """State planes are engaged by default whenever window planes are on, disabled by
    `TND_V4_STATE_PLANES=0`, priced at 6,880 B/tok alone (3,655.5 B/tok with compact
    index keys + fp8_page entries), and accepted by `_ChunkGraphs.any_start_ok`."""
    assert pw.fused_ring_writers() == ""
    assert pw.state_planes_engaged(True, env={}) == (True, "")
    on, why = pw.state_planes_engaged(False, env={})
    assert not on and "window planes off" in why
    on, why = pw.state_planes_engaged(True, env={"TND_V4_STATE_PLANES": "0"})
    assert not on and "TND_V4_STATE_PLANES=0" in why

    # Pricing on V4-Flash config.
    with open(_FLASH_CFG) as fh:
        raw = json.load(fh)
    cfg = types.SimpleNamespace(**raw)
    base_env = {"TND_V4_MTP": "0", "TND_V4_WINDOW_FP8": "0", "TND_V4_INDEX_DG": "0"}
    with mock.patch.dict(os.environ, dict(base_env, TND_V4_WINDOW_PLANES="1")):
        os.environ.pop("TND_V4_STATE_PLANES", None)
        assert v4_kv_bytes_per_block_from_config(cfg, 128) == 6_880 * 128
        with mock.patch.dict(os.environ, {"TND_KV_STORAGE": "model"}):
            # 3,655.5 B/tok * 128 = 467,904 B/block (MXFP4 keys + FP8-page entries + state planes)
            assert v4_kv_bytes_per_block_from_config(cfg, 128) == 467_904
    with mock.patch.dict(os.environ, dict(base_env, TND_V4_WINDOW_PLANES="1",
                                          TND_V4_STATE_PLANES="0")):
        assert v4_kv_bytes_per_block_from_config(cfg, 128) == 9_400 * 128

    # Auto-config logs 6,880 B/token by default and cached plane count covers resident sessions.
    from tnd import serve
    import tnd.kv_cache as kv_cache
    for k in ("TND_V4_WINDOW_PLANES", "TND_V4_WINDOW_PLANES_CACHED", "TND_WINDOW_PLANES",
              "TND_MAX_PREFILL_TOKENS", "TND_V4_MTP", "TND_V4_WINDOW_FP8",
              "TND_V4_STATE_PLANES", "TND_EP_WORLD_SIZE", "TND_TP_WORLD_SIZE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(serve, "_v41_hf_config", lambda model, revision=None: cfg)
    monkeypatch.setattr(serve, "_read_config_json", lambda model, revision=None: raw)
    monkeypatch.setattr(serve, "_device_profile",
                        lambda: {"name": "NVIDIA B300", "cc": "10.3", "vram_gb": 287.4,
                                 "bandwidth_gbs": 8000.0, "sms": 148})
    monkeypatch.setattr(serve, "_checkpoint_weight_bytes",
                        lambda model, revision, ep=1: int(148.65 * (1024 ** 3)))
    monkeypatch.setattr(kv_cache, "rdma_enabled", lambda: False)
    try:
        args = argparse.Namespace(
            model="deepseek-ai/DeepSeek-V4-Flash", model_revision=None,
            trust_remote_code=False, expected_seq_len=32768, expected_sessions=192,
            max_num_seqs=128, max_prefill_tokens=None, max_num_batched_tokens=8192,
            quantization=None, gpu_memory_utilization=0.9, block_size=None,
            expert_parallel_size=1, tensor_parallel_size=1,
        )
        with caplog.at_level(logging.INFO):
            serve._apply_auto_config(args, explicit_max_num_seqs=False)
        msg = next(r.getMessage() for r in caplog.records if "DeepSeek-V4 measured" in r.getMessage())
        assert "kv=6880 B/token" in msg and "window planes, store" in msg
        planes, stages, cached = serve._v4_plane_counts(128, 32768, 128, expected_sessions=192)
        assert cached >= 192 and planes == 4 * 128 + cached and stages == 32768 // 128 + 1
    finally:
        for k in ("TND_V4_WINDOW_PLANES", "TND_MAX_PREFILL_TOKENS"):
            os.environ.pop(k, None)

    # `_ChunkGraphs.any_start_ok` accepts plane-addressed arenas when fused feed is available.
    _, pl, _ = _pair_arenas(1, 8, 16, 4, 64, {1: 0}, plane_rows=2)
    fake_blk = types.SimpleNamespace(
        attn=types.SimpleNamespace(compress_ratio=4, compressor=object(), indexer=None)
    )
    fake_lm = types.SimpleNamespace(weight=torch.empty((4, 4), dtype=torch.bfloat16))
    fake_model = types.SimpleNamespace(
        _comps={4: pl},
        stack=types.SimpleNamespace(blocks=[fake_blk], ratios=[4], lm_head=fake_lm),
        dtype=torch.bfloat16,
    )
    with mock.patch.dict(os.environ, {"TND_V4_FEED_FUSED": "1"}), \
            mock.patch.object(cp, "feed_fused_ok", lambda *a, **k: True):
        assert _ChunkGraphs.any_start_ok(fake_model) is True


# ======================================================================================
# Part B: FP8-page decode attention reader (smem stages + FlashInfer unpack bridge)
# ======================================================================================


def test_page_num_stages_scales_with_device_shared_memory():
    """`page_num_stages` preserves >=2 CTAs/SM occupancy: stays at 1 stage on 227 KB smem
    GPUs (sm_100/103) for D=512, bk=64 (where 2 stages takes 214 KB -> 1 CTA/SM, measured
    1.70x slower on B300), stays at 1 stage on 101 KB smem GPUs (sm_120) or CPU, and enables
    2 stages only when 2 concurrent CTAs/SM still fit (e.g. smaller D=256 or >=448 KB smem)."""
    sm100 = types.SimpleNamespace(shared_memory_per_block_optin=232_448,
                                  shared_memory_per_block=49_152)
    sm120 = types.SimpleNamespace(shared_memory_per_block_optin=101_376,
                                  shared_memory_per_block=49_152)
    sm_large = types.SimpleNamespace(shared_memory_per_block_optin=458_752,
                                     shared_memory_per_block=49_152)
    cuda_dev = torch.device("cuda", 0)

    assert sp_attn.page_num_stages(512, 64, torch.device("cpu")) == 1
    with mock.patch.object(torch.cuda, "is_available", lambda: True):
        sp_attn._SMS.pop(("smem", 0), None)
        with mock.patch.object(torch.cuda, "get_device_properties", lambda _d: sm100):
            assert sp_attn.page_block_k(512, cuda_dev) == 64
            assert sp_attn.page_num_stages(512, 64, cuda_dev) == 1
            assert sp_attn.page_num_stages(256, 64, cuda_dev) == 2
        sp_attn._SMS.pop(("smem", 0), None)
        with mock.patch.object(torch.cuda, "get_device_properties", lambda _d: sm120):
            assert sp_attn.page_block_k(512, cuda_dev) == 32
            assert sp_attn.page_num_stages(512, 64, cuda_dev) == 1
            assert sp_attn.page_num_stages(512, 32, cuda_dev) == 1
        sp_attn._SMS.pop(("smem", 0), None)
        with mock.patch.object(torch.cuda, "get_device_properties", lambda _d: sm_large):
            assert sp_attn.page_num_stages(512, 64, cuda_dev) == 2
        sp_attn._SMS.pop(("smem", 0), None)


@pytest.mark.parametrize("P", [1, 32])
def test_unpack_fp8_page_selected_matches_reference_bit_for_bit(P: int):
    """Selected-entry FP8-page unpack matches `fp8_page_unpack_rows` bit-for-bit across
    valid entries, `-1` and OOB masked entries, and explicit `-0.0` sign bits (both
    payload fp8 `-0.0` and bf16 RoPE `-0.0`), under both torch twin and Triton interpreter."""
    torch.manual_seed(31 + P)
    D, rope = 512, 64
    num_pages = 5
    lane = Fp8PageLane("entries", 1, num_pages, P, D, rope=rope, dtype=torch.bfloat16)

    # Populate all pages with random rows plus an explicit row carrying -0.0 in payload and RoPE.
    total_rows = num_pages * P
    src = (torch.randn(total_rows, D) * 2.5).to(torch.bfloat16)
    src[0, :D - rope] = -0.0
    src[0, D - rope:] = -0.0
    src[0, 3] = 1.5
    src[0, D - rope + 5] = -3.25
    data_r, sc_r = fp8_page_pack_rows(src, rope)
    # Inject explicit fp8 -0.0 (0x80) at payload col 0 of row 0 to pin exact sign preservation,
    # and an explicit E8M0 scale byte 0 (2^-127 subnormal) on row 0's second group with a
    # non-zero e4m3 payload (448.0 -> 448 * 2^-127, normal bf16 != 0.0).
    data_r[0, 0] = 0x80
    data_r[0, 64] = 0x7E  # +448.0 in float8_e4m3fn
    sc_r[0, 1] = 0
    rowb, srow = fp8_page_row_bytes(D, rope)
    pages = lane.data[0]
    for pg in range(num_pages):
        lo, hi = pg * P, (pg + 1) * P
        pages[pg, :P * rowb] = data_r[lo:hi].reshape(-1)
        pages[pg, P * rowb:P * rowb + P * srow] = sc_r[lo:hi].view(torch.uint8).reshape(-1)

    # Reference unpack of every row.
    ref_all = fp8_page_unpack_rows(data_r, sc_r, D, rope, torch.bfloat16)
    assert int(ref_all[0, 0].view(torch.uint16).item()) == 0x8000
    assert int(ref_all[0, D - rope].view(torch.uint16).item()) == 0x8000

    B, K = 3, 6
    ids = torch.tensor([
        [0, total_rows - 1, -1, min(1, total_rows - 1), -1, total_rows + 5],
        [-1, -1, -1, -1, -1, -1],
        [min(2, total_rows - 1), 0, min(3, total_rows - 1), -2, 0, min(4, total_rows - 1)],
    ], dtype=torch.int32)

    want = torch.zeros((B * K, 1, D), dtype=torch.bfloat16)
    flat_ids = ids.reshape(-1)
    valid = (flat_ids >= 0) & (flat_ids < total_rows)
    want[valid, 0] = ref_all[flat_ids[valid].long()]

    # Pre-allocated scratch reused in place (no new backing storage).
    scratch = torch.full((B * K + 4, 1, D), 7.0, dtype=torch.bfloat16)
    got_torch = fi_dec._unpack_fp8_page_selected_torch(pages, ids, P, D=D, rope=rope, out=scratch)
    assert got_torch.data_ptr() == scratch.data_ptr()
    assert torch.equal(got_torch.view(torch.uint16), want.view(torch.uint16))
    # Verify -0.0 bit pattern 0x8000 survived in both payload and RoPE positions,
    # and E8M0 scale byte 0 produced non-zero 448 * 2^-127 (not 0.0).
    assert int(got_torch[0, 0, 0].view(torch.uint16).item()) == 0x8000
    assert int(got_torch[0, 0, D - rope].view(torch.uint16).item()) == 0x8000
    assert float(got_torch[0, 0, 64].item()) > 0.0

    if RUN_TRITON:
        scratch_k = torch.full((B * K + 4, 1, D), 7.0, dtype=torch.bfloat16)
        got_k = fi_dec.unpack_fp8_page_selected(pages, ids, P, D=D, rope=rope, out=scratch_k)
        assert got_k.data_ptr() == scratch_k.data_ptr()
        assert torch.equal(got_k.view(torch.uint16), want.view(torch.uint16))


def test_index_table_remap_matches_reference_and_handles_masked_rows():
    """`index_table(..., remap=True)` fills columns `0..WINDOW-1` from `widx` (clamping -1 to 0,
    `seq_lens = max(valid_w, 1)`), left-packs remapped valid entry positions `b * K + k` into
    columns `WINDOW..`, and sets `lens = WINDOW + valid_e` under both torch and Triton."""
    W = fi_dec.WINDOW
    widx = torch.full((3, W), -1, dtype=torch.int32)
    widx[0, 0], widx[0, 1] = 10, 12
    # Row 1: all window positions masked (-1) -> seq_len clamped to 1.
    widx[2, :4] = torch.tensor([3, 4, 5, 6], dtype=torch.int32)
    eidx = torch.tensor([
        [500, -1, 900, 1200, -1],
        [-1, -1, -1, -1, -1],
        [7, 8, -1, -1, 99],
    ], dtype=torch.int32)

    tab_t, lens_t, sl_t = fi_dec._index_table_torch(widx, eidx, remap=True)
    assert tab_t.shape == (3, W + 8)
    assert sl_t.tolist() == [2, 1, 4]
    assert lens_t.tolist() == [W + 3, W + 0, W + 3]
    assert tab_t[0, :3].tolist() == [10, 12, 0]
    # Row 0: valid at k=0, 2, 3 -> base 0 -> [0, 2, 3], padded with 0
    assert tab_t[0, W:W + 5].tolist() == [0, 2, 3, 0, 0]
    # Row 1: all masked -> all zeros in entry tail
    assert (tab_t[1, W:] == 0).all()
    # Row 2: valid at k=0, 1, 4 -> base 2*5=10 -> [10, 11, 14]
    assert tab_t[2, W:W + 5].tolist() == [10, 11, 14, 0, 0]

    # Empty eidx (K=0)
    tab_e, lens_e, sl_e = fi_dec._index_table_torch(widx, None, remap=True)
    assert tab_e.shape == (3, W)
    assert sl_e.tolist() == [2, 1, 4]
    assert lens_e.tolist() == [W, W, W]

    if RUN_TRITON:
        tab_k, lens_k, sl_k = fi_dec.index_table(widx, eidx, remap=True)
        assert torch.equal(tab_k, tab_t)
        assert torch.equal(lens_k, lens_t)
        assert torch.equal(sl_k, sl_t)


def test_decode_fp8_page_bridge_scratch_isolation_and_edge_cases(monkeypatch):
    """`decode_fp8_page` unpacks selected rows into per-family scratch, passes exact remapped
    indices to `decode`, handles empty/masked inputs, isolates families, and refuses dynamic
    allocation during CUDA graph capture."""
    D, rope, P, H, W = 512, 64, 4, 8, fi_dec.WINDOW
    pages = torch.zeros((3, fp8_page_bytes(P, D, rope)), dtype=torch.uint8)
    win = torch.randn(16, D, dtype=torch.bfloat16)
    sink = torch.zeros(H, dtype=torch.float32)

    # Clear page scratch state for isolated testing.
    saved_scratch = dict(fi_dec._page_scratch)
    fi_dec._page_scratch.clear()
    try:
        # Family isolation: None vs PREFILL_SIDE get distinct buffers.
        s_main = fi_dec.reserve_page_scratch("cpu", 32, D=D, family=None)
        s_pref = fi_dec.reserve_page_scratch("cpu", 32, D=D, family=fi_dec.PREFILL_SIDE)
        assert s_main.data_ptr() != s_pref.data_ptr()

        # Capturing with insufficient reserved scratch must raise (never allocate during capture).
        fake_cuda = torch.device("cuda", 0)
        with mock.patch.object(torch.cuda, "is_available", lambda: True), \
                mock.patch.object(torch.cuda, "is_current_stream_capturing", lambda: True):
            with pytest.raises(RuntimeError, match="CUDA graph capture"):
                fi_dec._page_scratch_buf(fake_cuda, 64, D=D)

        # Empty batch B=0 returns [0, 1, H, D] without calling decode.
        q0 = torch.empty((0, 1, H, D), dtype=torch.bfloat16)
        out0 = fi_dec.decode_fp8_page(
            q0, win, pages, torch.empty((0, W), dtype=torch.int32),
            torch.empty((0, 2), dtype=torch.int32), P, rope, sink, 0.1,
        )
        assert out0.shape == (0, 1, H, D) and out0.dtype == torch.bfloat16

        # Normal & all-masked & K=0 calls forward exact unpacked buffer and remapped table.
        seen = []
        def fake_decode(q, w, tab2, table, sk, sc):
            seen.append((tab2, table))
            return torch.zeros_like(q)

        monkeypatch.setattr(fi_dec, "decode", fake_decode)
        q = torch.randn(2, 1, H, D, dtype=torch.bfloat16)
        widx = torch.full((2, W), -1, dtype=torch.int32)
        widx[0, 0], widx[0, 1] = 0, 1
        widx[1, 0] = 2
        eidx = torch.tensor([[0, -1, 5], [-1, -1, -1]], dtype=torch.int32)
        out = fi_dec.decode_fp8_page(q, win, pages, widx, eidx, P, rope, sink, 0.1, scratch=s_main)
        assert out.shape == (2, 1, H, D)
        tab2, (tab, lens, sl) = seen[-1]
        assert tab2.shape == (6, 1, D) and tab2.data_ptr() == s_main.data_ptr()
        assert sl.tolist() == [2, 1]
        assert lens.tolist() == [W + 2, W + 0]
        assert tab[0, :2].tolist() == [0, 1]
        assert tab[0, W:W + 3].tolist() == [0, 2, 0]
        assert tab[1, 0].item() == 2
        assert (tab[1, W:] == 0).all()

        # K=0 passes tab2=None straight to decode.
        fi_dec.decode_fp8_page(q, win, pages, widx, torch.empty((2, 0), dtype=torch.int32),
                               P, rope, sink, 0.1)
        assert seen[-1][0] is None
    finally:
        fi_dec._page_scratch.clear()
        fi_dec._page_scratch.update(saved_scratch)


def test_calibrate_fp8_page_override_reader_registry_and_warm_plan(monkeypatch):
    """`calibrate_fp8_page` sets `_FI_PAGE_MAX_ROWS`, `use_fi_page` honors
    `TND_V4_FI_DECODE_FP8_PAGE=0`, `fi_sparse_decode` is registered in `kv_spec` for
    `FP8_PAGE`, and `v4_variant_warm.plan()` covers remapped table and unpack kernels."""
    saved_page_max = dict(fi_dec._FI_PAGE_MAX_ROWS)
    saved_page_topk = dict(fi_dec._FI_PAGE_TOPK)
    saved_scratch = dict(fi_dec._page_scratch)
    saved_retired = list(fi_dec._retired)
    fi_dec._FI_PAGE_MAX_ROWS.clear()
    fi_dec._FI_PAGE_TOPK.clear()
    fi_dec._page_scratch.clear()
    fi_dec._retired.clear()
    try:
        # Fake timings (tri_us, fi_us): FlashInfer wins at B=1, 4, 16 and loses at B=32.
        times = iter([20.0, 10.0, 25.0, 15.0, 35.0, 30.0, 40.0, 60.0])
        monkeypatch.setattr(fi_dec, "_op", lambda: object())
        monkeypatch.setattr(fi_dec, "_buffers", lambda dev, b, h, graph=None: None)
        monkeypatch.setattr(fi_dec, "_time_us", lambda fn: next(times))
        monkeypatch.setattr(fi_dec, "_reserve", lambda family, dev: None)
        monkeypatch.delenv(fi_dec.FI_DECODE_FP8_PAGE_ENV, raising=False)
        # Bypass disk cache so this synthetic measurement always runs.
        from tnd import startup_cache as sc
        monkeypatch.setattr(sc, "measured", lambda _k, _key, measure, **_kw: measure())

        res = fi_dec.calibrate(64, "cpu", rows=(1, 4, 16, 32), topk=8, fp8_page=True, P=4)
        assert res == {1: (20.0, 10.0), 4: (25.0, 15.0), 16: (35.0, 30.0), 32: (40.0, 60.0)}
        assert fi_dec._FI_PAGE_MAX_ROWS[64] == 16
        assert fi_dec._FI_PAGE_TOPK[64] == 8
        # Persistent scratch is sized ONCE to winning `frm * topk = 16 * 8 = 128` (not max row 32*8),
        # with zero obsolete buffers leaked into `_retired`.
        buf = fi_dec._page_scratch[(torch.device("cpu"), None)]
        assert buf.shape == (16 * 8, 1, 512)
        assert fi_dec._retired == []
        assert fi_dec.use_fi_page(16, 64) is True
        assert fi_dec.use_fi_page(16, 64, 8) is True
        # Overflowing B * K past calibrated capacity (16 * 8 = 128) returns False BOTH
        # eagerly and during capture so warm-up and capture never diverge on HCA K > topk.
        assert fi_dec.use_fi_page(16, 64, 16) is False
        assert fi_dec.use_fi_page(8, 64, 16) is True
        assert fi_dec.use_fi_page(32, 64) is False
        assert fi_dec.use_fi_page(0, 64) is False

        # Override env turns it off cleanly.
        monkeypatch.setenv(fi_dec.FI_DECODE_FP8_PAGE_ENV, "0")
        assert fi_dec.fi_decode_fp8_page_allowed() is False
        assert fi_dec.use_fi_page(1, 64) is False
    finally:
        fi_dec._FI_PAGE_MAX_ROWS.clear()
        fi_dec._FI_PAGE_MAX_ROWS.update(saved_page_max)
        fi_dec._FI_PAGE_TOPK.clear()
        fi_dec._FI_PAGE_TOPK.update(saved_page_topk)
        fi_dec._page_scratch.clear()
        fi_dec._page_scratch.update(saved_scratch)
        fi_dec._retired[:] = saved_retired

    # Verify zero served-step specialization leaks via AST inspection of do_not_specialize.
    import ast
    def _dns(rel_path: str, fn_name: str) -> set[str]:
        tree = ast.parse(open(os.path.join(_ROOT, rel_path)).read())
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == fn_name:
                for dec in node.decorator_list:
                    if isinstance(dec, ast.Call):
                        for kw in dec.keywords:
                            if kw.arg == "do_not_specialize":
                                return {ast.literal_eval(e) for e in kw.value.elts}
        raise AssertionError(f"{fn_name} not found in {rel_path}")

    assert {"rbt_ptr", "stride_rbt"} <= _dns(
        "python/tnd/kernels/v4_compress_prefill.py", "_compressor_prefill_kernel")
    assert {"rbt_ptr", "stride_rbt"} <= _dns(
        "python/tnd/kernels/v4_compress_prefill.py", "_compressor_feed_kernel")
    assert {"pages_ptr", "ids_ptr", "out_ptr", "B", "K", "N_ENT", "stride_p", "stride_ib"} <= _dns(
        "python/tnd/kernels/v4_fi_sparse_decode.py", "_unpack_fp8_page_selected_kernel")

    # Reader registry: `fi_sparse_decode` is registered via `kv_spec.READER_MODULES`.
    assert "tnd.kernels.v4_fi_sparse_decode" in KS.READER_MODULES
    reason = KS.reader_reason("fi_sparse_decode", FP8_PAGE, "cpu")
    assert reason != "" and "no reader" not in reason.lower()

    # Warm plan covers remapped index_table and unpack_fp8_page_selected.
    items = vwarm.plan(vwarm.Geometry())
    names = {it.launcher for it in items}
    assert "unpack_fp8_page_selected" in names
    assert any(it.launcher == "index_table" and "REMAP" in it.bucket for it in items)


def test_attention_decode_step_paged_dispatches_to_fi_decode_fp8_page(monkeypatch):
    """When entries live in `Fp8PageLane` and `use_fi_page` is True, `V4Attention.decode_step_paged`
    dispatches to `fi_dec.decode_fp8_page` (and memoizes the remapped table on `plan`); when
    `use_fi_page` is False it falls back to `sparse_attn_2src`."""
    from tnd.models import deepseek_v4_attention as attn_mod
    from tnd.models.deepseek_v4_paged_window import V4PagedWindow

    torch.manual_seed(41)
    D, rd, H, bs, ratio = 512, 64, 4, 128, 4
    attn = attn_mod.V4Attention(
        layer_id=0, dim=64, n_heads=H, head_dim=D, rope_head_dim=rd,
        q_lora_rank=32, o_lora_rank=16, o_groups=1, window_size=bs,
        compress_ratio=ratio, max_seq_len=512,
        index_n_heads=4, index_head_dim=64, index_topk=64,
        dtype=torch.bfloat16,
    )
    win = V4PagedWindow(1, 6, bs, D, device="cpu", dtype=torch.bfloat16)
    comp = V4PagedCompressor(
        1, 6, bs, ratio, D, device="cpu", entry_dtype=torch.bfloat16,
        entry_format="fp8_page", rope_dim=rd,
    )
    B = 2
    x = torch.randn(B, 1, 64, dtype=torch.bfloat16)
    freqs = _freqs(512, rd)
    bt = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    pos = torch.tensor([140, 135], dtype=torch.int64)
    slots = bt[:, 1].long() * bs + (pos - bs)
    win_plan = win.plan_window(bt, pos, bs)
    cplan = comp.plan(bt, pos)

    fi_calls = []
    triton_calls = []
    monkeypatch.setattr(comp, "page_table",
                        lambda row, dtype=None: (comp.packed.data[row],
                                                 comp.packed.entries_per_block,
                                                 comp.packed.rope))
    monkeypatch.setattr(attn_mod, "use_split_kernel", lambda q: True)
    monkeypatch.setattr(fi_dec, "supported", lambda q, w, ws: True)
    monkeypatch.setattr(fi_dec, "use_fi", lambda b, h: False)
    monkeypatch.setattr(fi_dec, "decode_fp8_page",
                        lambda q, w, pages, widx, eidx, P, rope, sk, sc, table=None:
                        fi_calls.append((P, rope, table)) or torch.zeros_like(q))
    monkeypatch.setattr(sp_attn, "sparse_attn_2src",
                        lambda q, *a, **k: triton_calls.append(k.get("t2_page", 0))
                        or torch.zeros_like(q))

    # Branch 1: `use_fi_page` True -> takes FlashInfer FP8-page bridge.
    monkeypatch.setattr(fi_dec, "use_fi_page", lambda b, h, k=None, device=None: True)
    with torch.no_grad():
        attn.decode_step_paged(x, freqs, win, bt, pos, slots, comp=comp, comp_row=0,
                               plan=cplan, win_plan=win_plan)
    assert len(fi_calls) == 1 and len(triton_calls) == 0
    assert fi_calls[0][0] == bs // ratio and fi_calls[0][1] == rd
    assert ("fi_table_remap", bs) in cplan

    # Branch 2: `use_fi_page` False -> falls back to Triton `sparse_attn_2src` with t2_page > 0.
    monkeypatch.setattr(fi_dec, "use_fi_page", lambda b, h, k=None, device=None: False)
    with torch.no_grad():
        attn.decode_step_paged(x, freqs, win, bt, pos, slots, comp=comp, comp_row=0,
                               plan=cplan, win_plan=win_plan)
    assert len(triton_calls) == 1 and triton_calls[0] == bs // ratio


def test_state_and_select_fault_host_buffers_allocated_inside_inference_mode():
    """The CPU case; the CUDA case is in `test_v4_w6_s3_and_w5_decode_gpu.py`, so this core-set
    file runs whole on a machine with no GPU."""
    check_fault_host_buffers_allocated_inside_inference_mode(False)


def check_fault_host_buffers_allocated_inside_inference_mode(use_cuda):
    """Regression for 4x B300 EP4 warm crash: `_queue_state_faults` and `_queue_select_faults`
    run inside `torch.inference_mode()` during forward/warm steps while `check_deferred`,
    `_check_state_faults`, `_zero_state_faults`, and `_zero_select_faults` run outside
    `inference_mode()` and call `host.zero_()`. Pinned host buffers must be allocated outside
    `inference_mode` so `.zero_()` outside `inference_mode` never raises RuntimeError."""
    from tnd.models.deepseek_v4_runner import V4ForCausalLM, _zero_select_faults

    dev = torch.device("cuda:0" if use_cuda else "cpu")
    plane_of = torch.arange(4, dtype=torch.int32, device=dev)
    with torch.inference_mode():
        comp = V4PagedCompressor(
            1, 4, 128, 4, 64, device=dev, entry_dtype=torch.bfloat16,
            plane_of=plane_of, plane_rows=4,
        )
        idx_comp = comp.require_indexer_lane(64)

    runner = V4ForCausalLM.__new__(V4ForCausalLM)
    runner._comps = {4: comp, "index": idx_comp}
    runner._select_faults_slot = None
    runner._select_faults_host = None
    runner._select_faults_slots = None
    runner._state_faults_free = None
    runner._state_faults_inflight = None
    runner._state_faults_slots = None
    runner._state_faults_slot_evs = None
    runner._state_faults_slot_pending = None

    # Queue inside inference_mode (mirrors _warm_serve_steps_ep / decode forward).
    with torch.inference_mode():
        runner._queue_state_faults()
        runner._queue_select_faults()
        runner._select_faults_slot = 0
        runner._queue_state_faults()
        runner._queue_select_faults()
        runner._select_faults_slot = None

    if use_cuda:
        torch.cuda.synchronize(dev)

    # Check and zero OUTSIDE inference_mode (mirrors serve_loop collect / check_deferred).
    runner.check_deferred()
    runner._check_state_faults(wait=True)
    runner._check_async_state_faults(0)
    _zero_select_faults(runner)
    assert int(comp.state_faults.item()) == 0
    assert int(idx_comp.select_faults.sum().item()) == 0

