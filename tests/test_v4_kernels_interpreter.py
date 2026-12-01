"""DeepSeek-V4 prompt top-k and FP8-page writer kernels, run on a CPU under Triton's
interpreter (``TRITON_INTERPRET=1``), against the torch references their modules hold.

Why this file exists. The GPU tests of these kernels (`tests/test_v4_topk_entries_gpu.py`,
`tests/test_v4_fp8_entry_writer_gpu.py`) skip without CUDA, and so does every test the
`/kernel-preflight` gate 1 finds for them by file name. A passing preflight record for
`v4_index_score.py`, `v4_decode_fused.py`, `v4_compress_prefill.py` or `v4_flashmla_prefill.py`
therefore never ran the kernels. This file asks the same questions on the interpreter where it
can. Run it in the preflight image:

    TRITON_INTERPRET=1 python3 -m pytest -q tests/test_v4_kernels_interpreter.py

What it checks:

* `_topk_entries_kernel` (`tnd.kernels.v4_index_score`), one launch per row, against
  `_topk_entries_chain` (mask + `topk_low_index` + entry order + the +-inf sentinel): heavy
  ties with -0.0 beside +0.0, rows with fewer than k finite entries (where each -1 lands),
  scattered masks, +-inf, ``KEEP_POS_INF``, ``HAS_NV`` (columns past a row's visible count
  hold garbage and must not be read as scores), bf16 scores, ``offset`` and ``flat``.
* `topk_entries_wide`'s two-pass kernel route (`_topk_entries_wide_kernel`) at small parts:
  ``tail == part`` with ``n * k == part``, a last part narrower than k, ``tail == k``.
* `_fp8_round` + `_fp8_page_store` (`tnd.kernels.v4_decode_fused`, shared by the decode,
  prefill and feed writers) against `fp8_round_trip` and `Fp8PageLane.store`, byte for byte,
  for widths whose scale groups end where the RoPE tail starts (``RD % G == 0``).
* `compressor_step` (the decode writer) into an FP8-page lane against the packer, the
  `tests/test_v4_fp8_entry_writer_gpu.py` decode case on a CPU. The prefill and feed wrappers
  refuse CPU tensors (`v4_compress_prefill.py` `compressor_prefill`, `compressor_feed`), so
  their call sites stay GPU-only; the helpers they call are the ones checked here.
* `_gather_ws_kernel`'s FP8-page read (`tnd.kernels.v4_flashmla_prefill`, ``PAGE2``) against
  the unpacked arena.

What it cannot check. `_topk_slots` calls ``libdevice.popc``, ``libdevice.clz`` and
``libdevice.erfinv``. Triton 3.4's interpreter implements no extern (libdevice) call
(`InterpreterBuilder.create_extern_elementwise` raises; `v4_decode_fused.py` records
``libdevice.log1p`` returning None in the preflight image). The top-k tests probe those three
calls first and skip with that reason when they do not run, so on Triton 3.4 the top-k kernels
are verified only on a GPU (tier 2).
"""
from __future__ import annotations

import contextlib
import copy
import os
import sys
from unittest import mock

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "python"))

INTERP = os.environ.get("TRITON_INTERPRET") == "1"
try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
    HAVE_TRITON = True
except Exception:                                    # pragma: no cover - no Triton wheel here
    HAVE_TRITON = False

pytestmark = pytest.mark.skipif(
    not (HAVE_TRITON and INTERP),
    reason="needs Triton and TRITON_INTERPRET=1 (the kernels run on CPU tensors under the "
           "interpreter); run it in the /kernel-preflight image")

if HAVE_TRITON:
    from tnd.kernels import v4_decode_fused as vdf

    @triton.jit
    def _libdevice_probe(i_ptr, f_ptr, popc_ptr, clz_ptr, erfinv_ptr):
        o = tl.arange(0, 32)
        i = tl.load(i_ptr + o)
        f = tl.load(f_ptr + o)
        tl.store(popc_ptr + o, libdevice.popc(i))
        tl.store(clz_ptr + o, libdevice.clz(i))
        tl.store(erfinv_ptr + o, libdevice.erfinv(f))

    @triton.jit
    def _fp8_writer_probe(x_ptr, y_ptr, pg_ptr, ok_ptr, W: tl.constexpr, RD: tl.constexpr,
                          G: tl.constexpr, PROWS: tl.constexpr, DS: tl.constexpr,
                          SROW: tl.constexpr):
        """One entry per program, as the fused writers finish one: round it
        (`_fp8_round`), store the rounded bf16 values, and write its page row
        (`_fp8_page_store`) at row ``program_id`` when ``ok``."""
        r = tl.program_id(0)
        d = tl.arange(0, W)
        e = tl.load(x_ptr + r * W + d).to(tl.float32)
        y = vdf._fp8_round(e, W, RD, G)
        tl.store(y_ptr + r * W + d, y.to(tl.bfloat16))
        ok = tl.load(ok_ptr + r) != 0
        vdf._fp8_page_store(y, pg_ptr, r, ok, W, RD, G, PROWS, DS, SROW)


INF = float("inf")


def _libdevice_reason() -> str:
    """'' when popc / clz / erfinv run under this interpreter with the right values."""
    i = torch.tensor([0, 1, 3, 255, -1, 1 << 30] + list(range(7, 33)), dtype=torch.int32)
    f = torch.linspace(-0.9, 0.9, 32, dtype=torch.float32)
    popc = torch.full((32,), -1, dtype=torch.int32)
    clz = torch.full((32,), -1, dtype=torch.int32)
    erfinv = torch.full((32,), float("nan"), dtype=torch.float32)
    try:
        _libdevice_probe[(1,)](i, f, popc, clz, erfinv)
    except Exception as e:  # noqa: BLE001 - the interpreter's own message is the reason
        return (f"the interpreter cannot run libdevice.popc/clz/erfinv, which _topk_slots "
                f"calls ({type(e).__name__}: {str(e)[:120]}); verify on a GPU")
    u = i.to(torch.int64) & 0xFFFFFFFF
    want_popc = torch.tensor([bin(int(x)).count("1") for x in u], dtype=torch.int32)
    want_clz = torch.tensor([32 - int(x).bit_length() for x in u], dtype=torch.int32)
    if not torch.equal(popc, want_popc) or not torch.equal(clz, want_clz):
        return "libdevice.popc/clz return wrong values under the interpreter; verify on a GPU"
    if not torch.allclose(erfinv, torch.erfinv(f), atol=1e-5):
        return "libdevice.erfinv returns wrong values under the interpreter; verify on a GPU"
    return ""


@pytest.fixture(scope="module")
def topk_kernels():
    why = _libdevice_reason()
    if why:
        pytest.skip(why)
    from tnd.kernels import v4_index_score as vs
    return vs


@contextlib.contextmanager
def _sentinel_outputs():
    """``torch.empty`` / ``empty_like`` start full of -777, so a slot the kernel never
    writes shows in its output (`tests/test_v4_topk_entries_gpu.py` does the same)."""
    empty, like = torch.empty, torch.empty_like

    def mark(t):
        return t.fill_(-777) if t.dtype == torch.int64 else t   # the top-k outputs are int64

    with mock.patch.object(torch, "empty", lambda *a, **kw: mark(empty(*a, **kw))), \
            mock.patch.object(torch, "empty_like", lambda *a, **kw: mark(like(*a, **kw))):
        yield


def _rows(B: int, Kc: int, k: int, seed: int):
    """Row kinds by ``b % 6``: distinct, four tied values (the k-th score tied), all
    +-0.0, fewer visible than k, a scattered mask, +-inf among negatives. Row 0 all
    valid, row 1 none (`tests/test_v4_topk_entries_gpu.py:_rows`, on a CPU)."""
    g = torch.Generator().manual_seed(seed)
    kind = (torch.arange(B) % 6).view(-1, 1)
    score = torch.randn(B, Kc, generator=g)
    tied = torch.tensor([-1.0, 0.0, 0.25, 0.5])[torch.randint(0, 4, (B, Kc), generator=g)]
    score = torch.where(kind == 1, tied, score)
    score = torch.where(kind == 2, torch.zeros_like(score), score)
    flip = (score == 0) & (torch.rand(B, Kc, generator=g) < 0.5)
    score = torch.where(flip, -torch.zeros_like(score), score)            # -0.0
    hot = torch.randint(0, Kc, (B, 2), generator=g)
    infs = (-score.abs()).scatter(1, hot[:, :1], INF).scatter(1, hot[:, 1:], -INF)
    score = torch.where(kind == 5, infs, score)
    js = torch.arange(Kc).view(1, -1)
    n = torch.randint(0, Kc + 1, (B, 1), generator=g)
    n_few = torch.randint(0, min(k, Kc) + 1, (B, 1), generator=g)
    valid = js < torch.where(kind == 3, n_few, n)
    valid = torch.where(kind == 4, torch.rand(B, Kc, generator=g) < 0.7, valid)
    valid = valid | (kind == 1) | (kind == 5)
    valid[0] = True
    if B > 1:
        valid[1] = False
    return score.contiguous(), valid.contiguous()


def _narrow(vs, score, k, valid=None, offset=0, flat=None, keep_pos_inf=False, n_vis=None):
    """`topk_entries`' one launch of `_topk_entries_kernel` (v4_index_score.py, the
    ``Kc <= TOPK_FLAT_MAX_KC`` branch), on CPU tensors: the wrapper refuses a score that
    is not on CUDA, so the launch is repeated here with the wrapper's arguments."""
    B, Kc = score.shape
    k = max(min(int(k), Kc), 0)
    sel = torch.full((B, k), -777, dtype=torch.int64)
    ent = None if flat is None else torch.full((B, k), -777, dtype=torch.int64)
    s = score if score.dtype in (torch.float32, torch.bfloat16) else score.float()
    s = s.contiguous()
    v = s if valid is None else valid.view(torch.uint8)
    BLOCK = max(triton.next_power_of_2(Kc), 32)
    vs._topk_entries_kernel[(B,)](
        s, v, sel if flat is None else flat, sel, sel if ent is None else ent, Kc, k, int(offset),
        s.stride(0), v.stride(0) if valid is not None else 0,
        v.stride(1) if valid is not None else 0, 0 if flat is None else flat.stride(0),
        sel.stride(0), sel.stride(0), s, 0, 0, s if n_vis is None else n_vis,
        HAS_VALID=valid is not None, HAS_FLAT=flat is not None, HAS_NV=n_vis is not None,
        KEEP_POS_INF=bool(keep_pos_inf), CAND=False, PART=BLOCK, BLOCK=BLOCK, num_warps=4)
    return sel, ent


def _assert_same(got, want, what):
    for name, g, w in (("sel", got[0], want[0]), ("ent", got[1], want[1])):
        if w is None:
            assert g is None, f"{what}: {name} should be None"
            continue
        assert g.shape == w.shape and g.dtype == torch.int64, (what, name, g.shape, w.shape)
        bad = (g != w).any(-1)
        if bool(bad.any()):
            b = int(bad.nonzero()[0])
            raise AssertionError(f"{what}: {name} differs on {int(bad.sum())} rows; row {b}: "
                                 f"got {g[b].tolist()[:24]} want {w[b].tolist()[:24]}")


# ---------------------------------------------------------------- the narrow kernel

@pytest.mark.parametrize("Kc", [16, 40, 300])
def test_narrow_kernel_equals_the_chain(topk_kernels, Kc):
    """Ids, entry order and every -1 place as `_topk_entries_chain`, with the mask,
    an offset and the arena rows (``flat``); every slot written."""
    vs = topk_kernels
    k = 16
    score, valid = _rows(12, Kc, k, seed=Kc)
    flat = torch.randperm(Kc + 5, generator=torch.Generator().manual_seed(1)) * 3
    _assert_same(_narrow(vs, score, k, valid, 7, flat),
                 vs._topk_entries_chain(score, k, valid, 7, flat), f"Kc={Kc}")
    _assert_same(_narrow(vs, score.masked_fill(~valid, -INF), k),
                 vs._topk_entries_chain(score.masked_fill(~valid, -INF), k), f"Kc={Kc} no mask")


def test_narrow_kernel_keeps_pos_inf(topk_kernels):
    """``KEEP_POS_INF`` (the wide route's first pass): a +inf winner keeps its number,
    only a -inf winner is -1."""
    vs = topk_kernels
    k = 16
    score, valid = _rows(12, 200, k, seed=3)
    score[6, 10:40:3] = INF                                  # 10 +inf entries, fewer than k
    score[7, :] = INF                                        # every entry +inf: more than k
    valid[7] = True
    _assert_same(_narrow(vs, score, k, valid, 0, None, keep_pos_inf=True),
                 vs._topk_entries_chain(score, k, valid, 0, None, keep_pos_inf=True), "keep +inf")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_narrow_kernel_masks_past_the_visible_count(topk_kernels, dtype):
    """``HAS_NV``: columns at or past ``n_vis[b]`` hold garbage the score kernel never
    wrote (here +inf, NaN and large values) and must score -inf; ``n_vis`` 0, below k,
    and the full width."""
    vs = topk_kernels
    k, Kc = 16, 120
    score, _ = _rows(8, Kc, k, seed=11)
    nv = torch.tensor([Kc, 0, 5, k, k + 1, 60, Kc - 1, 1], dtype=torch.int32)
    js = torch.arange(Kc).view(1, -1)
    junk = torch.tensor([INF, float("nan"), 1e30])[js % 3].expand(8, Kc)
    s = torch.where(js >= nv.view(-1, 1).long(), junk, score).to(dtype)
    want = vs._topk_entries_chain(s.float(), k, vs._with_n_vis(None, nv, s), 2)
    _assert_same(_narrow(vs, s, k, None, 2, None, n_vis=nv), want, f"n_vis {dtype}")


# ---------------------------------------------------------------- the two-pass wide route

@pytest.mark.parametrize("Kc,part,k", [
    (1024, 128, 16),   # tail == part, n * k == part (the largest row wide_parts accepts)
    (906, 128, 16),    # last part 10 wide: narrower than k, its slots past 10 are -1
    (200, 64, 8),      # last part 8 wide: tail == k
    (70, 64, 8),       # two parts, the second 6 wide
])
def test_wide_route_equals_the_chain(topk_kernels, Kc, part, k):
    """`topk_entries_wide` through its two kernel launches (``narrow=None``) returns the
    chain's ids in the chain's places, rows of every kind, mask, offset and arena rows."""
    vs = topk_kernels
    assert vs.wide_parts(Kc, k, part) is not None
    score, valid = _rows(12, Kc, k, seed=Kc + part)
    score[2, ::part // 2] = INF                              # +inf in every part
    valid[2] = True
    flat = torch.arange(Kc) * 2 + 1
    with _sentinel_outputs():
        got = vs.topk_entries_wide(score, k, valid, 5, flat, part=part)
    _assert_same(got, vs._topk_entries_chain(score, k, valid, 5, flat), f"{Kc}/{part}/{k}")


def test_wide_route_masks_past_the_visible_count(topk_kernels):
    """``n_vis`` on the wide route with bf16 scores (DeepGEMM's prompt logits), a row's
    count landing inside the last part, at a part edge, and at 0."""
    vs = topk_kernels
    k, part, Kc = 8, 64, 300
    score, _ = _rows(6, Kc, k, seed=5)
    nv = torch.tensor([Kc, 0, 3, 64, 257, 128], dtype=torch.int32)
    js = torch.arange(Kc).view(1, -1)
    s = torch.where(js >= nv.view(-1, 1).long(), torch.full_like(score, INF), score)
    s = s.to(torch.bfloat16)
    with _sentinel_outputs():
        got = vs.topk_entries_wide(s, k, None, 0, None, part=part, n_vis=nv)
    _assert_same(got, vs._topk_entries_chain(s.float(), k, vs._with_n_vis(None, nv, s)),
                 "wide n_vis")


# ---------------------------------------------------------------- the FP8-page writers

# Triton 3.4's interpreter cannot encode fp32 -> float8e4nv. Measured in the preflight image
# (2026-11-22): a value that rounds up across a power of two loses the carry (125.0 -> 64.0;
# torch and the GPU's cvt.rn.satfinite.e4m3x2 give 128.0), and ties do not round to even
# (147 of 4,096 random bf16 values wrong). Its decode is right for every code but the two NaNs.
# So the writer tests, which compare the kernel's rounding bit for bit, skip on an interpreter
# that fails this probe; the GPU test `tests/test_v4_fp8_entry_writer_gpu.py` covers them.
if HAVE_TRITON:
    @triton.jit
    def _fp8_cast_probe(x_ptr, y_ptr):
        o = tl.arange(0, 4)
        tl.store(y_ptr + o, tl.load(x_ptr + o).to(tl.float8e4nv).to(tl.float32))


def _skip_if_interp_cannot_encode_fp8():
    x = torch.tensor([125.0, -125.0, 0.0302734375, 3.0])
    y = torch.empty(4)
    _fp8_cast_probe[(1,)](x, y)
    if not torch.equal(y, x.to(torch.float8_e4m3fn).float()):
        pytest.skip(f"this Triton interpreter encodes fp8 wrongly ({x.tolist()} -> {y.tolist()}, "
                    f"torch {x.to(torch.float8_e4m3fn).float().tolist()}); GPU test covers it")


@pytest.mark.parametrize("W,RD", [(128, 64), (512, 64), (64, 32)])
def test_fp8_round_and_page_store_write_what_the_packer_writes(W, RD):
    """`_fp8_round` equals `fp8_round_trip` on the non-rope dims (tail untouched), and
    `_fp8_page_store` of the rounded entry writes the bytes `Fp8PageLane.store` writes:
    payload, RoPE tail, one scale byte per group, zero pad; a row with ``ok`` false
    writes nothing. The groups end where the tail starts (``RD % G == 0``)."""
    _skip_if_interp_cannot_encode_fp8()
    from tnd.kernels.v4_fp8_linear import fp8_round_trip
    from tnd.kv_storage import Fp8PageLane
    G = vdf.fp8_group(W, RD)
    pay = W - RD
    assert G is not None and RD % G == 0 and pay % G == 0
    P = 32
    g = torch.Generator().manual_seed(W + RD)
    x = torch.randn(P, W, generator=g)
    x = x * torch.logspace(-6, 4, P).view(-1, 1)             # scales from 1e-6 to 1e4
    x[3, :pay] = 0.0                                         # amax floored at 1e-4
    x[4, 5] = 448.0 * 2 ** 9                                 # amax / 448 a power of two: scale exact
    x = x.bfloat16()
    ok = (torch.arange(P) % 5 != 2).to(torch.uint8)
    y = torch.full((P, W), -777.0, dtype=torch.bfloat16)
    lane = Fp8PageLane("x", 1, 1, P, W, rope=RD, dtype=torch.bfloat16)
    page = torch.zeros(lane.page_bytes, dtype=torch.uint8)
    _fp8_writer_probe[(P,)](x, y, page, ok, W=W, RD=RD, G=G, PROWS=P,
                            DS=lane.data_stride, SROW=lane.scale_row)
    ref = torch.cat([fp8_round_trip(x[:, :pay], G), x[:, pay:]], dim=-1)
    assert torch.equal(y.view(torch.int16), ref.view(torch.int16)), "rounding differs"
    rows = ok.nonzero().view(-1)
    # the packer gets the kernel's own rounded rows: the page check tests the byte layout
    lane.store(0, torch.zeros_like(rows), rows, y[rows])
    diff = page != lane.data[0, 0]
    assert not bool(diff.any()), (
        f"{int(diff.sum())} page bytes differ; first at byte {int(diff.nonzero()[0])}")


def _rope_table(n: int, rd: int, theta: float = 160000.0):
    inv = 1.0 / (theta ** (torch.arange(0, rd, 2).float() / rd))
    t = torch.arange(n).float()
    return torch.polar(torch.ones(n, rd // 2), torch.outer(t, inv))


@pytest.mark.parametrize("width", [128, 512])
def test_compressor_step_writes_the_pages_the_packer_writes(width):
    """`compressor_step` into a native arena with ``fp8_round`` and into an FP8-page lane,
    same inputs and rings: the rings stay equal, the native entries are the reference's
    rounding, and the pages hold `Fp8PageLane.store` of them byte for byte
    (`tests/test_v4_fp8_entry_writer_gpu.py`'s decode case, ratio 4, on a CPU)."""
    _skip_if_interp_cannot_encode_fp8()
    from tnd.kernels.v4_fp8_linear import fp8_round_trip
    from tnd.kv_storage import FUSED_STORES, Fp8PageLane
    from tnd.models.deepseek_v4_compressor import V4Compressor
    from tnd.models.deepseek_v4_paged_compressor import V4PagedCompressor
    RD, BS, ratio, B = 64, 128, 4, 6
    nb = 3 * B + 1
    torch.manual_seed(width)
    mod = V4Compressor(dim=64, head_dim=width, rope_head_dim=RD, ratio=ratio, dtype=torch.bfloat16)
    with torch.no_grad():
        mod.norm.weight.copy_(torch.rand_like(mod.norm.weight) + 0.5)
        mod.ape.copy_(torch.randn_like(mod.ape))
    kw = dict(n_layers=2, num_blocks=nb, block_size=BS, ratio=ratio, width=width,
              device="cpu", kmax_comp=4)
    nat = V4PagedCompressor(**kw)
    pk = V4PagedCompressor(**kw, entry_format="fp8_page", rope_dim=RD)
    raw = copy.deepcopy(nat)
    for c in (nat, pk, raw):
        c.trash_block = nb - 1
    g = torch.Generator().manual_seed(width + 1)
    m = -torch.rand(nat.m.shape, generator=g)
    l = torch.rand(nat.l.shape, generator=g) + 0.1
    a = torch.randn(nat.acc.shape, generator=g)
    for c in (nat, pk, raw):
        c.m.copy_(m); c.l.copy_(l); c.acc.copy_(a)
    freqs = _rope_table(BS * nb, RD)
    bt = torch.arange(3 * B).view(B, 3).contiguous()
    pos0 = torch.tensor([0, 3, 127, 128, 255, 129])
    FUSED_STORES.clear()
    for step in range(ratio + 2):
        kv = torch.randn(B, nat.coff * width).bfloat16()
        sc = torch.randn(B, nat.coff * width).bfloat16()
        for c, rnd in ((nat, True), (pk, False), (raw, False)):
            plan = c.plan(bt, pos0 + step, graph_safe=True)
            vdf.compressor_step(c, 1, plan, kv, sc, mod.ape, mod.norm.weight, mod.norm.eps,
                                freqs, RD, rotate=False, fp8_round=rnd)
    assert FUSED_STORES[(pk.packed.name, "compressor_step")] == ratio + 2
    for name in ("m", "l", "acc"):
        assert torch.equal(getattr(nat, name), getattr(pk, name)), name
    written = (raw.entries[1] != 0).any(-1)
    assert int(written.sum()) > 0, "the writer stored nothing"
    b, e = written.nonzero(as_tuple=True)
    y, x = nat.entries[1][b, e], raw.entries[1][b, e]
    ref = torch.cat([fp8_round_trip(x[:, :-RD], 64), x[:, -RD:]], dim=-1)
    assert torch.equal(y.view(torch.int16), ref.view(torch.int16)), "rounding differs"
    exp = Fp8PageLane("x", 2, nb, nat.entries_per_block, width, rope=RD, dtype=torch.bfloat16)
    exp.store(1, b, e, y)
    diff = pk.packed.data != exp.data
    assert not bool(diff.any()), f"{int(diff.sum())} page bytes differ"


def _gather_pages(W: int, RD: int, x: torch.Tensor, rows2: torch.Tensor):
    """`gather_workspace(win, slots, pages, rows2, t2_page=P, page_rope=RD)`'s launch of
    `_gather_ws_kernel` on CPU tensors (the wrapper takes its torch twin off CUDA), and
    the reference: the same gather from the unpacked arena."""
    from tnd.kernels import v4_flashmla_prefill as fm
    from tnd.kv_spec import fp8_page_row_bytes
    from tnd.kv_storage import Fp8PageLane
    P = 32
    nb = x.shape[0] // P
    lane = Fp8PageLane("e", 1, nb, P, W, rope=RD, dtype=torch.bfloat16)
    ids = torch.arange(nb * P)
    lane.store(0, ids // P, ids % P, x)
    g = torch.Generator().manual_seed(W)
    win = torch.randn(50, W, generator=g).bfloat16()
    slots = torch.randint(0, 50, (40,), generator=g)
    slots[::9] = -1
    pages = lane.data[0]
    rowb, srow = fp8_page_row_bytes(W, RD)
    pay = W - RD
    ws = torch.full((slots.shape[0] + rows2.shape[0], W), -777.0, dtype=torch.bfloat16)
    fm._gather_ws_kernel[(ws.shape[0],)](
        ws, ws.stride(0),
        win, win.stride(0), slots, win.shape[0], slots.shape[0],
        win, win.stride(0), win, win.stride(0),
        pages, pages.stride(0), rows2, nb * P,
        D=W, FP8_1=False, RD=0, SB=64, HAS2=True,
        PAGE2=P, RD2=RD, SB2=pay if pay < 64 else 64, ROWB2=rowb, SROW2=srow)
    ref = fm.gather_workspace_torch(win, slots, lane.load(0, ids // P, ids % P), rows2)
    return ws, ref


@pytest.mark.parametrize("W", [128, 512])
def test_gather_reads_fp8_pages_as_the_unpacked_arena(W):
    """``PAGE2``: the workspace rows read from FP8 pages equal the unpacked arena's rows,
    bit for bit; an invalid id gives a zero row. No payload here is -0.0 (see the next
    test)."""
    from tnd.kernels.v4_fp8_linear import fp8_round_trip
    RD = 64
    g = torch.Generator().manual_seed(W + 7)
    x = torch.randn(6 * 32, W, generator=g).bfloat16()
    x = torch.cat([fp8_round_trip(x[:, :-RD], 64), x[:, -RD:]], -1)
    x[:, :-RD] = torch.where(x[:, :-RD] == 0, torch.ones_like(x[:, :-RD]), x[:, :-RD])
    rows2 = torch.randint(0, x.shape[0], (70,), generator=g)
    rows2[::7] = -1
    ws, ref = _gather_pages(W, RD, x, rows2)
    assert torch.equal(ws.view(torch.int16), ref.view(torch.int16))


def test_gather_keeps_the_sign_of_a_negative_zero():
    """A payload value of -0.0 (an fp8 code 0x80) reads back as -0.0, as the unpacked
    arena holds it."""
    RD, W = 64, 128
    x = torch.randn(32, W, generator=torch.Generator().manual_seed(3)).bfloat16()
    from tnd.kernels.v4_fp8_linear import fp8_round_trip
    x = torch.cat([fp8_round_trip(x[:, :-RD], 64), x[:, -RD:]], -1)
    x[0, 1] = -0.0
    rows2 = torch.arange(32)
    ws, ref = _gather_pages(W, RD, x, rows2)
    assert torch.equal(ws.view(torch.int16), ref.view(torch.int16))


@pytest.mark.parametrize("ratio", [4, 128])
def test_compressor_step_shadow_sized_by_request_slots(ratio):
    """`compressor_step` with a SHADOW sized by the engine's request slots (as the runner
    allocates it under MTP, `alloc_shadow(spec_slot_space + 1)`), not by the block pool,
    against the torch twin `feed_planned(shadow=...)`. Before 2026-11-23 the kernel addressed
    the shadow with the arena's layer stride and the check refused any other slot count, so
    every capture of an MTP decode graph raised "the shadow must have the arena's shape and
    strides" (4x B300 run of perf/v4-planes-dynamic @ 8a416f1e6). Ratio 4 is the CSA arena,
    always per block; ratio 128 the HCA one."""
    from tnd.models.deepseek_v4_compressor import V4Compressor
    from tnd.models.deepseek_v4_paged_compressor import V4PagedCompressor
    RD, BS, B, width = 64, 128, 6, 128
    nb = 3 * B + 1
    torch.manual_seed(ratio)
    mod = V4Compressor(dim=64, head_dim=width, rope_head_dim=RD, ratio=ratio, dtype=torch.bfloat16)
    with torch.no_grad():
        mod.norm.weight.copy_(torch.rand_like(mod.norm.weight) + 0.5)
        mod.ape.copy_(torch.randn_like(mod.ape))
    comp = V4PagedCompressor(n_layers=2, num_blocks=nb, block_size=BS, ratio=ratio, width=width,
                             device="cpu", kmax_comp=4)
    comp.trash_block = nb - 1
    comp.alloc_shadow(B + 1)                       # request slots + the trash slot
    assert comp.shadow_m.shape[1] == B + 1 != comp.m.shape[1]
    g = torch.Generator().manual_seed(ratio + 1)
    comp.m.copy_(-torch.rand(comp.m.shape, generator=g))
    comp.l.copy_(torch.rand(comp.l.shape, generator=g) + 0.1)
    comp.acc.copy_(torch.randn(comp.acc.shape, generator=g))
    comp.shadow_m.copy_(-torch.rand(comp.shadow_m.shape, generator=g))
    comp.shadow_l.copy_(torch.rand(comp.shadow_l.shape, generator=g) + 0.1)
    comp.shadow_acc.copy_(torch.randn(comp.shadow_acc.shape, generator=g))
    ref = copy.deepcopy(comp)
    freqs = _rope_table(BS * nb, RD)
    bt = torch.arange(3 * B).view(B, 3).contiguous()
    pos0 = torch.tensor([0, 3, 127, 128, 255, 129])
    sslot = torch.arange(B)                        # the rows' request slots
    for step in range(ratio + 2 if ratio == 4 else 3):
        pos = pos0 + step
        kv = torch.randn(B, comp.coff * width, generator=g).bfloat16()
        sc = torch.randn(B, comp.coff * width, generator=g).bfloat16()
        rej = (torch.rand(B, generator=g) < 0.5).to(torch.uint8)
        plan = ref.plan(bt, pos, graph_safe=True)
        ent = ref.feed_planned(1, plan, kv.float(), sc.float(), mod.ape, shadow=(sslot, rej))
        fe = freqs[plan["j"] * ratio].unsqueeze(1)
        ref.write_planned(1, plan, mod.finish_entry(ent, fe, torch.bfloat16).reshape(B, -1))
        plan = comp.plan(bt, pos, graph_safe=True)
        vdf.compressor_step(comp, 1, plan, kv, sc, mod.ape, mod.norm.weight, mod.norm.eps,
                            freqs, RD, rotate=False, shadow=(sslot, rej))
    for name in ("m", "l", "acc", "shadow_m", "shadow_l", "shadow_acc"):
        a, b = getattr(comp, name), getattr(ref, name)
        fin = torch.isfinite(b)
        bad = ((a - b).abs() > 1e-5 + 1e-5 * b.abs()) & fin
        assert int(bad.sum()) == 0, f"{name}: {int(bad.sum())} values differ"
        assert torch.equal(torch.isfinite(a), fin), name + " finiteness"


@pytest.mark.parametrize("planes", [False, True])
def test_window_plan_kernel_matches_the_torch_chain(planes):
    """`_window_plan_kernel` (`tnd.kernels.v4_window_plan`) against the chain it replaces in
    the decode step (`plan_window(graph_safe=True)` + the int32 list): padding lanes, a block
    edge, the clamped last column, a -1 block id, and a block with no plane."""
    from tnd.kernels import v4_window_plan as wp
    from tnd.models.deepseek_v4_paged_window import V4PagedWindow

    class _Store:
        plan_window = V4PagedWindow.plan_window
        slots_for_positions_batched = V4PagedWindow.slots_for_positions_batched
        store_slots = V4PagedWindow.store_slots

    bs, W, nb = 16, 128, 40
    st = _Store()
    st.block_size, st._slot_memo = bs, None
    st.planes, st.b2p, st.trash = 0, None, 0
    if planes:
        g = torch.Generator().manual_seed(3)
        st.b2p = torch.randint(-1, 9, (nb + 1,), generator=g).long()
        st.planes, st.trash = 9, 9 * bs
    bt = torch.randint(0, nb, (5, 12), generator=torch.Generator().manual_seed(4))
    bt[1, 3] = -1
    pos = torch.tensor([0, 63, 127, 150, 400])           # 400 needs column 25: clamped to 11
    want = wp.plan_window_reference(st, bt, pos, W)
    got = wp.plan_window_fused(st, bt, pos, W)
    for name, a, b in zip(("ws", "wv", "ws32"), got, want):
        assert a.dtype == b.dtype, name
        assert torch.equal(a, b), name


def test_argmax_rows_kernels_match_torch():
    """`_argmax_part_kernel` + `_argmax_join_kernel` (`tnd.kernels.argmax_rows`) against torch.argmax:
    ties across parts, NaN, an all -inf row, bf16 and fp32."""
    from tnd.kernels import argmax_rows as am
    g = torch.Generator().manual_seed(1)
    for dt in (torch.bfloat16, torch.float32):
        x = torch.randn(5, 20000, generator=g).to(dt)
        x[0, 7] = x[0, 19999] = 9.0
        x[1, 3000] = float("nan"); x[1, 9000] = float("nan")
        x[2] = float("-inf")
        x[3, 10240] = x[3, 10239] = 8.0
        R, V = x.shape
        for parts in (1, 3, 5):
            CH = am.chunk_for(V, parts)
            NP = -(-V // CH)
            pv = torch.empty(R, NP); pi = torch.empty(R, NP, dtype=torch.int32)
            pn = torch.empty(R, NP, dtype=torch.int32); out = torch.empty(R, dtype=torch.long)
            am._argmax_part_kernel[(R, NP)](x, x.stride(0), V, pv, pi, pn, NP, CH=CH, BLOCK=am.BLOCK)
            am._argmax_join_kernel[(R,)](pv, pi, pn, out, NP, NP2=triton.next_power_of_2(NP))
            assert torch.equal(out, x.argmax(-1)), (dt, NP, out, x.argmax(-1))
