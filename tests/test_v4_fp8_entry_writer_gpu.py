"""The fused compressor writers store DeepSeek-V4's compressed entries in FP8 pages
themselves.

Each of the three fused writers -- the decode step (`v4_decode_fused.compressor_step`),
the prompt prefill (`v4_compress_prefill.compressor_prefill`) and the segment feed
(`v4_compress_prefill.compressor_feed`, chunk 2+ and the ragged step) -- runs twice
on the same inputs and the same ring state:

* into a NATIVE bf16 arena with ``fp8_round=True``: the entries the model attends
  under the reference's rounding (`V4Compressor._round_entry`, ``TND_V4_KV_FP8=1``);
* into an FP8-PAGE arena (`tnd.kv_storage.Fp8PageLane`).

Checked, bit for bit:

1. the page bytes equal `fp8_page_pack_rows` of the native arm's entries, row by row
   (payload, RoPE tail, scale bytes, zero pad), and no other byte moved;
2. the native arm's entries are the reference's rounding of the unrounded entries
   (`fp8_round_trip` on the non-rope dims, the tail untouched);
3. the rings (m, l, acc) of the two arms are equal: storage does not touch state;
4. ``FUSED_STORES`` counts the page writer; nothing went through `UNPACKS`.

Widths: 128 with 64 RoPE dims (the GPU toy: one scale group) and 512 with 64 (V4-Flash:
7 scale groups + 1 pad byte); ratios 4 (overlap) and 128.
"""
from __future__ import annotations

import copy
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "python"))

GPU = torch.cuda.is_available()
try:
    import triton  # noqa: F401
except Exception:                                    # pragma: no cover
    GPU = False

pytestmark = pytest.mark.skipif(not GPU, reason="needs CUDA + Triton")

RD = 64
BS = 128
SHAPES = [(4, 128), (128, 128), (4, 512), (128, 512)]


def _rope(n: int, rd: int, theta: float = 160000.0) -> torch.Tensor:
    inv = 1.0 / (theta ** (torch.arange(0, rd, 2, device="cuda").float() / rd))
    t = torch.arange(n, device="cuda").float()
    return torch.polar(torch.ones(n, rd // 2, device="cuda"), torch.outer(t, inv))


def _setup(ratio: int, width: int, nb: int, seed: int = 0):
    from tnd.models.deepseek_v4_compressor import V4Compressor
    from tnd.models.deepseek_v4_paged_compressor import V4PagedCompressor
    torch.manual_seed(seed)
    mod = V4Compressor(dim=64, head_dim=width, rope_head_dim=RD, ratio=ratio,
                       dtype=torch.bfloat16).cuda()
    with torch.no_grad():
        mod.norm.weight.copy_(torch.rand_like(mod.norm.weight) + 0.5)
        mod.ape.copy_(torch.randn_like(mod.ape))
    nat = V4PagedCompressor(n_layers=2, num_blocks=nb, block_size=BS, ratio=ratio,
                            width=width, device="cuda", kmax_comp=4)
    pk = V4PagedCompressor(n_layers=2, num_blocks=nb, block_size=BS, ratio=ratio,
                           width=width, device="cuda", kmax_comp=4,
                           entry_format="fp8_page", rope_dim=RD)
    raw = copy.deepcopy(nat)                          # the same writer, no rounding
    for c in (nat, pk, raw):
        c.trash_block = nb - 1
    g = torch.Generator(device="cuda").manual_seed(seed + 1)
    m = -torch.rand(nat.m.shape, device="cuda", generator=g)
    l = torch.rand(nat.l.shape, device="cuda", generator=g) + 0.1
    a = torch.randn(nat.acc.shape, device="cuda", generator=g)
    for c in (nat, pk, raw):
        c.m.copy_(m); c.l.copy_(l); c.acc.copy_(a)
    return mod, nat, pk, raw


def _check(nat, pk, raw, layer: int = 1):
    from tnd.kernels.v4_fp8_linear import fp8_round_trip
    from tnd.kv_storage import Fp8PageLane
    W = nat.width
    for name in ("m", "l", "acc"):
        assert torch.equal(getattr(nat, name), getattr(pk, name)), name
    written = (raw.entries[layer] != 0).any(-1)                     # [nb, P]
    assert int(written.sum()) > 0, "the writer stored nothing"
    b, e = written.nonzero(as_tuple=True)
    y = nat.entries[layer][b, e]                                    # bf16 [n, W]
    x = raw.entries[layer][b, e]
    ref = torch.cat([fp8_round_trip(x[:, :-RD], 64), x[:, -RD:]], dim=-1)
    assert torch.equal(y.view(torch.int16), ref.view(torch.int16)), "rounding differs"
    # what an `Fp8PageLane.store` of those values puts in an empty page
    exp = Fp8PageLane("x", 2, nat.num_blocks, nat.entries_per_block, W, rope=RD,
                      dtype=torch.bfloat16, device="cuda")
    exp.store(layer, b, e, y)
    got = pk.packed.data
    diff = got != exp.data
    assert not bool(diff.any()), (
        f"{int(diff.sum())} page bytes differ; first at {diff.nonzero()[0].tolist()}")


@pytest.mark.parametrize("ratio,width", SHAPES)
def test_feed_writes_the_pages_fp8_page_pack_rows_writes(ratio, width):
    from tnd.kernels import v4_compress_prefill as cp
    from tnd.kv_storage import FUSED_STORES, UNPACKS
    nb = 12
    mod, nat, pk, raw = _setup(ratio, width, nb)
    freqs = _rope(BS * nb, RD)
    # three segments of three sequences: a mid-block start, a block start, one row
    bt = torch.arange(nb - 1, device="cuda")[:9].view(3, 3).contiguous()
    starts = torch.tensor([5, 128, 300], device="cuda")
    lens = torch.tensor([250, 129, 1], device="cuda")
    T = int(lens.sum())
    kv = torch.randn(T, nat.coff * width, device="cuda").bfloat16()
    sc = torch.randn(T, nat.coff * width, device="cuda").bfloat16()
    FUSED_STORES.clear(); UNPACKS.clear()
    for c, rnd in ((nat, True), (pk, False), (raw, False)):
        cp.compressor_feed(c, 1, bt, starts, lens, kv, sc, mod.ape, mod.norm.weight,
                           mod.norm.eps, freqs, RD, False, fp8_round=rnd)
    assert FUSED_STORES[(pk.packed.name, "compressor_feed")] == 1
    assert not UNPACKS
    _check(nat, pk, raw)


@pytest.mark.parametrize("ratio,width", SHAPES)
def test_prefill_writes_the_pages_and_returns_the_rounded_entries(ratio, width):
    from tnd.kernels import v4_compress_prefill as cp
    nb = 12
    mod, nat, pk, raw = _setup(ratio, width, nb)
    freqs = _rope(BS * nb, RD)
    B, S = 2, 384
    bt = torch.arange(6, device="cuda", dtype=torch.int32).view(2, 3).contiguous()
    lens = torch.tensor([384, 301], device="cuda", dtype=torch.int32)
    kv = torch.randn(B, S, nat.coff * width, device="cuda").bfloat16()
    sc = torch.randn(B, S, nat.coff * width, device="cuda").bfloat16()
    outs = [cp.compressor_prefill(c, 1, bt, kv, sc, mod.ape, mod.norm.weight, mod.norm.eps,
                                  freqs, RD, False, lens, fp8_round=rnd)
            for c, rnd in ((nat, True), (pk, False), (raw, False))]
    # the prompt attends the dense entries: the packed arm's are the rounded ones
    assert torch.equal(outs[0].view(torch.int16), outs[1].view(torch.int16))
    _check(nat, pk, raw)


@pytest.mark.parametrize("ratio,width", SHAPES)
def test_decode_step_writes_the_pages_fp8_page_pack_rows_writes(ratio, width):
    from tnd.kernels.v4_decode_fused import compressor_step
    from tnd.kv_storage import FUSED_STORES
    B = 6
    nb = 3 * B + 1
    mod, nat, pk, raw = _setup(ratio, width, nb)
    freqs = _rope(BS * nb, RD)
    bt = torch.arange(3 * B, device="cuda").view(B, 3).contiguous()
    pos0 = torch.tensor([0, 3, 127, 128, 255, 129], device="cuda")
    FUSED_STORES.clear()
    for step in range(ratio + 2):
        pos = pos0 + step
        kv = torch.randn(B, nat.coff * width, device="cuda").bfloat16()
        sc = torch.randn(B, nat.coff * width, device="cuda").bfloat16()
        for c, rnd in ((nat, True), (pk, False), (raw, False)):
            plan = c.plan(bt, pos, graph_safe=True)
            compressor_step(c, 1, plan, kv, sc, mod.ape, mod.norm.weight, mod.norm.eps,
                            freqs, RD, rotate=False, fp8_round=rnd)
    assert FUSED_STORES[(pk.packed.name, "compressor_step")] == ratio + 2
    _check(nat, pk, raw)


def test_the_gates_take_fp8_pages_and_kv_fp8():
    """The writers' gates accept an FP8-page lane and a ``kv_fp8`` compressor (both
    were refused, which sent every V4 step through the torch writers), and still
    refuse a geometry with no fp8 tile."""
    from tnd.kernels.v4_compress_prefill import _fused_store_ok, feed_fused_ok
    from tnd.kernels.v4_decode_fused import fp8_group
    mod, nat, pk, _ = _setup(4, 512, 4)
    probe = torch.empty(0, device="cuda", dtype=torch.bfloat16)
    assert feed_fused_ok(pk, mod, probe, torch.bfloat16)
    mod.kv_fp8 = True
    assert feed_fused_ok(nat, mod, probe, torch.bfloat16)
    assert _fused_store_ok(pk, mod)
    assert fp8_group(512, 64) == 64 and fp8_group(128, 64) == 64 and fp8_group(64, 32) == 32
    assert fp8_group(512, 0) is None and fp8_group(512, 32) is None and fp8_group(384, 64) is None


def test_workspace_gather_reads_pages_as_the_unpacked_arena():
    """FlashMLA's chunk road gathers the visible entries into its workspace; with the
    entries in FP8 pages that gather dequantises them (``t2_page``), and the rows
    equal the unpacked arena's, bit for bit (invalid ids give zero rows)."""
    from tnd.kernels.v4_flashmla_prefill import gather_workspace
    from tnd.kv_storage import Fp8PageLane
    from tnd.kernels.v4_fp8_linear import fp8_round_trip
    for W in (128, 512):
        P, nb = 32, 6
        lane = Fp8PageLane("e", 1, nb, P, W, rope=RD, dtype=torch.bfloat16, device="cuda")
        x = torch.randn(nb * P, W, device="cuda").bfloat16()
        x = torch.cat([fp8_round_trip(x[:, :-RD], 64), x[:, -RD:]], -1)
        ids = torch.arange(nb * P, device="cuda")
        lane.store(0, ids // P, ids % P, x)
        win = torch.randn(50, W, device="cuda").bfloat16()
        slots = torch.randint(0, 50, (40,), device="cuda")
        rows2 = torch.randint(0, nb * P, (70,), device="cuda")
        rows2[::7] = -1
        got = gather_workspace(win, slots, lane.data[0], rows2, t2_page=P, page_rope=RD)
        dense = lane.load(0, ids // P, ids % P)
        ref = gather_workspace(win, slots, dense, rows2)
        assert torch.equal(got.view(torch.int16), ref.view(torch.int16)), W


def test_toy_steps_take_the_fused_writers_and_flashmla_road(monkeypatch):
    """A toy V4 prompt (two chunks) and 20 decode steps with the entries in FP8 pages:
    every entry write goes through a fused writer (``FUSED_STORES`` counts
    `compressor_prefill`, `compressor_feed` and `compressor_step` for both ratios),
    no reader unpacks an entry (`UNPACKS` has no ``entries_r*`` key), and the chunk
    road attends through FlashMLA's workspace gather with the pages
    (``ent_page``; FlashMLA itself stood in for by its torch twin, the op is
    sm_100-only). The logits equal the native arm's under the same fp8 rounding
    (``TND_V4_KV_FP8=1``) on the same road, bit for bit."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from test_v4_kv_storage_lanes import GPU_W_CFG, _bits, _run
    from tnd.kernels import v4_flashmla_prefill as fmla
    from tnd.kv_storage import FUSED_STORES, UNPACKS
    monkeypatch.setenv("TND_V4_MOE_KERNEL", "gemv")
    monkeypatch.setenv("TND_V4_KV_FP8", "1")
    monkeypatch.setenv("TND_KV_STORAGE_LANES", "index_keys,entries")
    pages = []
    real = fmla.attend_arenas

    def spy(*a, **k):
        pages.append(k.get("ent_page", 0))
        return real(*a, **k)
    monkeypatch.setattr(fmla, "enabled", lambda q, ws_rows=None: True)
    def twin(q, kv, idx, length, sink, scale, scratch=None, rope_fp8=None):
        assert rope_fp8 is None, "the toy has no fp8 wo_a epilogue"
        return fmla.sparse_prefill_torch(q, kv, idx, length, sink, scale)
    monkeypatch.setattr(fmla, "sparse_prefill", twin)
    monkeypatch.setattr(fmla, "attend_arenas", spy)
    kw = dict(cfg_dict=GPU_W_CFG, prompt=300, steps=20, chunk=256)
    _, _, native = _run("native", "paged", "cuda", torch.bfloat16, monkeypatch, **kw)
    n_native = len(pages)
    pages.clear(); UNPACKS.clear(); FUSED_STORES.clear()
    m, _, packed = _run("model", "paged", "cuda", torch.bfloat16, monkeypatch, **kw)
    assert m._comps[4].packed.format == "fp8_page"
    # one call per layer on the chunk: 0 on the window-only layer, the rows per page
    # (32 at ratio 4, 1 at ratio 128) on every layer with entries
    want = {m._comps[4].packed.entries_per_block, m._comps[128].packed.entries_per_block}
    assert n_native > 0 and want <= set(pages) <= want | {0}, pages
    kernels = {(lane, k) for (lane, k) in FUSED_STORES if lane.startswith("entries_r")}
    for r in (4, 128):
        for k in ("compressor_prefill", "compressor_feed", "compressor_step"):
            assert (f"entries_r{r}", k) in kernels, (r, k, dict(FUSED_STORES))
    assert not [k for k in UNPACKS if k[0].startswith("entries_r")], dict(UNPACKS)
    diff = _bits(native) != _bits(packed)
    assert not bool(diff.any()), f"{int(diff.sum())} logits differ"
