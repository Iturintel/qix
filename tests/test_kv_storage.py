"""Exactness of the KV storage formats (`tnd.kv_storage`, plan-2026-11-17 S1).

For each format: ``load(store(x))`` is bit-identical to ``x`` for values the
model's own rounding produces; a value off the format's grid makes a checked
``store`` raise; and the bytes sit where the reading kernel expects them.

The values come from the model's own rounding functions:

- MXFP4 indexer keys: ``fp4_act_quant(rotate_activation(k))`` (V4's
  `V4Indexer.finish_entry`), in bf16 and fp32.
- FP8 pages: the reference's ``act_quant(kv[..., :-rd], 64, ue8m0, inplace=True)``
  on the non-rope dims, which `tnd.kernels.v4_fp8_linear.fp8_round_trip`
  reproduces (amax floored at 1e-4, scale ``2^ceil(log2(amax / 448))``), the 64
  rope dims left in bf16.

CPU only, except the two tests at the end that compare with the Triton packer
(skipped without CUDA).
"""
from __future__ import annotations

import os
import sys

import pytest
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

from tnd.kernels.v4_fp8_linear import fp8_round_trip  # noqa: E402
from tnd.kernels.v4_rotate import rotate_activation  # noqa: E402
from tnd.kv_spec import fp8_page_bytes, format_entry_bytes  # noqa: E402
from tnd.kv_storage import (Fp8PageLane, Mxfp4Lane, NativeLane, OffGridError,  # noqa: E402
                            mx4_pack_rows)
from tnd.models.deepseek_v4_quant import fp4_act_quant  # noqa: E402


def bits(t: torch.Tensor) -> torch.Tensor:
    it = {1: torch.uint8, 2: torch.int16, 4: torch.int32}[t.element_size()]
    return t.contiguous().view(it)


def assert_bit_equal(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    diff = bits(a) != bits(b)
    assert not bool(diff.any()), (
        f"{int(diff.sum())} values differ; first at {diff.nonzero()[0].tolist()}: "
        f"{a[tuple(diff.nonzero()[0])]!r} vs {b[tuple(diff.nonzero()[0])]!r}")


def index_keys(n, width=128, dtype=torch.bfloat16, seed=0, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    k = torch.randn(n, width, generator=g) * scale
    return fp4_act_quant(rotate_activation(k.to(dtype)), 32)


def kv_rows(n, width=512, rope=64, seed=0, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    kv = (torch.randn(n, width, generator=g) * scale).to(torch.bfloat16)
    return torch.cat([fp8_round_trip(kv[:, :width - rope], 64), kv[:, width - rope:]], -1)


def addr(n, P, nb, seed=1):
    g = torch.Generator().manual_seed(seed)
    flat = torch.randperm(nb * P, generator=g)[:n]
    return flat // P, flat % P


# ---- native -------------------------------------------------------------------

def test_native_round_trip_and_off_grid():
    lane = NativeLane("keys", 2, 5, 8, 16, dtype=torch.bfloat16)
    x = torch.randn(10, 16).to(torch.bfloat16)
    b, e = addr(10, 8, 5)
    lane.store(1, b, e, x)
    assert_bit_equal(lane.load(1, b, e), x)
    assert lane.bytes_per_entry() == 32
    with pytest.raises(OffGridError):
        lane.store(0, b[:1], e[:1], torch.tensor([[1.0 + 2 ** -20] * 16]), check=True)


# ---- MXFP4 --------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_mxfp4_round_trip_is_bit_exact_on_model_values(dtype):
    P, nb = 32, 6
    lane = Mxfp4Lane("index_keys", 3, nb, P, 128, dtype=dtype)
    x = index_keys(150, dtype=dtype)
    assert bool((torch.signbit(x) & (x == 0)).any()), "the sample should carry -0.0"
    b, e = addr(150, P, nb)
    lane.store(2, b, e, x, check=True)
    assert_bit_equal(lane.load(2, b, e), x)
    assert lane.bytes_per_entry() == 68 == format_entry_bytes("mxfp4", 128)
    assert lane.data.shape == (3, nb, P * 68)


def test_mxfp4_extreme_scales_and_zeros():
    P, nb = 4, 3
    lane = Mxfp4Lane("k", 1, nb, P, 64, dtype=torch.float32)
    tiny = index_keys(1, 64, torch.float32, seed=3) * 2.0 ** -120       # near the smallest scale
    big = index_keys(1, 64, torch.float32, seed=4) * 2.0 ** 100
    zero = torch.zeros(1, 64)
    negzero = -torch.zeros(1, 64)
    smallest = torch.zeros(1, 64)
    smallest[0, :32] = 0.5 * 2.0 ** -126                               # code 0.5 at e = -126
    x = torch.cat([tiny, big, zero, negzero, smallest])
    b = torch.tensor([0, 0, 1, 1, 2])
    e = torch.tensor([0, 3, 1, 2, 0])
    lane.store(0, b, e, x, check=True)
    assert_bit_equal(lane.load(0, b, e), x)
    # the smallest scale byte is 1 (e = -126), never 0
    codes, sc = mx4_pack_rows(smallest)
    assert int(sc.min()) == 1


def test_mxfp4_layout_is_deepgemms():
    """Codes of entry j at ``j * 64``, even dim in the low nibble; scales at
    ``P * 64 + j * 4``, byte ``e + 127``; `v4_index_dg.dequant_pages` (DeepGEMM's
    reading, in torch) reads the values back."""
    from tnd.kernels.v4_index_dg import dequant_pages, mx4_page_view
    P, nb, D = 32, 2, 128
    lane = Mxfp4Lane("k", 1, nb, P, D, dtype=torch.float32)
    x = torch.zeros(1, D)
    x[0, 0], x[0, 1] = 1.0, -6.0           # codes 2 and 8|7 = 15 -> byte 0xF2
    x[0, 32] = 0.5 * 2.0 ** 3              # group 1: amax 4 = 1.0 * 2^2 -> e = 0
    lane.store(0, torch.tensor([1]), torch.tensor([5]), x, check=True)
    page = lane.data[0, 1]
    assert int(page[5 * 64]) == 0xF2
    assert int(page[P * 64 + 5 * 4 + 0]) == 127 + 0            # amax 6 -> e = 0
    assert int(page[P * 64 + 5 * 4 + 1]) == 127 + 0            # amax 4 -> e = 0
    assert int(page[P * 64 + 5 * 4 + 2]) == 127 - 126           # all-zero group: e = -126
    full = dequant_pages(lane.data[0], P, D)
    assert torch.equal(full[1, 5], x[0])
    v = lane.page_view(0)
    assert v.shape == (nb, P, 1, 68) and v.stride() == (P * 68, 68, 68, 1)
    assert torch.equal(v, mx4_page_view(lane.data[0], P, D))


def test_mxfp4_off_grid_raises_when_checked():
    lane = Mxfp4Lane("k", 1, 2, 4, 32, dtype=torch.float32)
    x = torch.zeros(1, 32)
    x[0, 0], x[0, 1] = 6.0, 0.3            # 0.3 is not a code at scale 1
    with pytest.raises(OffGridError):
        lane.store(0, torch.tensor([0]), torch.tensor([0]), x, check=True)
    lane.store(0, torch.tensor([0]), torch.tensor([0]), x, check=False)   # unchecked rounds


def test_mxfp4_partial_block_and_trash_block():
    P, nb = 8, 4
    trash = nb - 1
    lane = Mxfp4Lane("k", 1, nb, P, 64, dtype=torch.bfloat16)
    x = index_keys(3, 64)
    lane.store(0, torch.tensor([1, 1, 1]), torch.tensor([0, 1, 2]), x)
    before = lane.data.clone()
    lane.store(0, torch.tensor([trash]), torch.tensor([7]), index_keys(1, 64, seed=9))
    assert torch.equal(lane.data[:, :trash], before[:, :trash])   # the trash block disturbs no block
    assert_bit_equal(lane.load(0, torch.tensor([1] * 3), torch.tensor([0, 1, 2])), x)
    rest = lane.load(0, torch.tensor([1] * 5), torch.tensor([3, 4, 5, 6, 7]))
    assert bool((rest == 0).all())                                 # unwritten entries read 0


# ---- FP8 pages ------------------------------------------------------------------

def test_fp8_page_round_trip_is_bit_exact_on_model_values():
    P, nb = 32, 5
    lane = Fp8PageLane("entries_r4", 2, nb, P, 512, rope=64, dtype=torch.bfloat16)
    x = kv_rows(100)
    b, e = addr(100, P, nb)
    lane.store(1, b, e, x, check=True)
    assert_bit_equal(lane.load(1, b, e), x)
    assert lane.page_bytes == 19008 == fp8_page_bytes(32, 512, 64)
    assert lane.bytes_per_entry() == 584


@pytest.mark.parametrize("P,page", [(128, 74880), (32, 19008), (1, 1152), (2, 1728)])
def test_fp8_page_sizes_match_plan_8_2(P, page):
    assert fp8_page_bytes(P, 512, 64) == page


def test_fp8_page_layout_is_flashmlas():
    """Data row r at ``r * 576``: 448 e4m3 bytes then 64 bf16 rope values; scale
    row r at ``P * 576 + r * 8``: 7 UE8M0 bytes then a 0 pad byte; the page pad
    untouched. Compared byte for byte with FlashMLA's own test quantizer
    (``tests/quant.py`` @ vllm-project/FlashMLA 0eee43b1, `V4_FP8Sparse`), on rows
    whose amax is far above 1e-4 (where its scale floor and the reference's agree)."""
    P, nb = 4, 2
    lane = Fp8PageLane("w", 1, nb, P, 512, rope=64, dtype=torch.bfloat16)
    x = kv_rows(P, seed=5) + 0
    lane.store(0, torch.zeros(P, dtype=torch.long), torch.arange(P), x, check=True)
    page = lane.data[0, 0]

    # FlashMLA's quantize_k_cache, V4_FP8Sparse branch, for one page of P rows.
    d_nope, d_rope, tile, num_tiles = 448, 64, 64, 7
    bpt = d_nope + 2 * d_rope + num_tiles + 1
    ref = torch.zeros(P * bpt, dtype=torch.uint8)
    nope_rope = ref[:P * (d_nope + 2 * d_rope)].view(P, d_nope + 2 * d_rope)
    nope_rope[:, d_nope:] = x[:, d_nope:].contiguous().view(torch.uint8).view(P, 2 * d_rope)
    sf = ref[P * (d_nope + 2 * d_rope):].view(P, 8)
    for t in range(num_tiles):
        blk = x[:, t * tile:(t + 1) * tile].float()
        s = torch.pow(2, torch.clamp_min(blk.abs().amax(-1) / 448.0, 1e-4).log2().ceil())
        sf[:, t] = (torch.log2(s).to(torch.int32) + 127).to(torch.uint8)
        nope_rope[:, t * tile:(t + 1) * tile] = (blk / s[:, None]).to(
            torch.float8_e4m3fn).view(torch.uint8)
    assert torch.equal(page[:P * bpt], ref)
    assert bool((page[P * 576 + 7::8][:P] == 0).all())             # pad scale bytes are 0
    assert bool((page[P * bpt:] == 0).all())                       # page pad untouched
    v = lane.page_view(0)
    assert v.shape == (nb, P, 1, 584) and v.stride() == (lane.page_bytes, 584, 584, 1)


def test_fp8_page_off_grid_raises_when_checked():
    lane = Fp8PageLane("w", 1, 2, 4, 512, rope=64, dtype=torch.bfloat16)
    x = kv_rows(1)
    x[0, 0] = 448.0 * 2                                   # sets the group's scale to 2 ...
    x[0, 1] = 1.0 + 2 ** -6                               # ... so 1.0156 is not on its grid
    with pytest.raises(OffGridError):
        lane.store(0, torch.tensor([0]), torch.tensor([0]), x, check=True)


def test_fp8_page_extremes_zeros_partial_and_trash():
    P, nb = 8, 3
    trash = nb - 1
    lane = Fp8PageLane("w", 1, nb, P, 512, rope=64, dtype=torch.bfloat16)
    tiny = kv_rows(1, seed=2, scale=1e-7)                # amax below 1e-4: the floor scale
    big = kv_rows(1, seed=3, scale=2.0 ** 100)
    zero = torch.zeros(1, 512, dtype=torch.bfloat16)
    x = torch.cat([tiny, big, zero])
    b, e = torch.tensor([0, 0, 1]), torch.tensor([0, 7, 3])
    lane.store(0, b, e, x, check=True)
    assert_bit_equal(lane.load(0, b, e), x)
    before = lane.data.clone()
    lane.store(0, torch.tensor([trash]), torch.tensor([0]), kv_rows(1, seed=8))
    assert torch.equal(lane.data[:, :trash], before[:, :trash])
    rest = lane.load(0, torch.tensor([1, 1]), torch.tensor([0, 7]))
    assert bool((rest == 0).all())


def test_fp8_page_matches_the_split_window_values():
    """The page holds the same values the fp8 split window (`V4PagedWindow(fp8=True)`)
    reads back: one quantiser, two layouts."""
    from tnd.models.deepseek_v4_paged_window import V4PagedWindow
    g = torch.Generator().manual_seed(11)
    kv = torch.randn(6, 512, generator=g).to(torch.bfloat16)
    win = V4PagedWindow(1, 2, 8, 512, device="cpu", fp8=True, rope_dim=64)
    want = win.round_trip(kv)
    lane = Fp8PageLane("w", 1, 2, 8, 512, rope=64, dtype=torch.bfloat16)
    lane.store(0, torch.zeros(6, dtype=torch.long), torch.arange(6), kv)
    assert_bit_equal(lane.load(0, torch.zeros(6, dtype=torch.long), torch.arange(6)), want)


# ---- against the Triton packer (GPU) ----------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA for Triton")
def test_mxfp4_bytes_equal_the_triton_packer():
    from tnd.kernels.v4_index_dg import pack_rows
    x = index_keys(64, 128).cuda()
    try:
        codes, sc = pack_rows(x)
    except Exception as e:  # noqa: BLE001 -- the e2m1 cvt needs an sm_100a/sm_120a target
        pytest.skip(f"the Triton MXFP4 packer does not run here: {type(e).__name__}: {e}")
    c2, s2 = mx4_pack_rows(x.cpu())
    assert torch.equal(codes.cpu(), c2) and torch.equal(sc.cpu(), s2)


# ---- runtime format detection ------------------------------------------------------

def test_detect_mxfp4_for_fp4_act_quant_output():
    from tnd.kv_storage import detect_format
    assert detect_format(index_keys(64)) == ("mxfp4", 68)


def test_detect_fp8_page_for_the_references_fp8_rounding():
    from tnd.kv_storage import detect_format
    assert detect_format(kv_rows(64), rope=64) == ("fp8_page", 584)


def test_detect_native_for_random_bf16():
    from tnd.kv_storage import detect_format
    x = torch.randn(64, 512, generator=torch.Generator().manual_seed(2)).to(torch.bfloat16)
    assert detect_format(x, rope=64) == ("native", 1024)


def test_one_off_grid_value_flips_detection_to_native():
    from tnd.kv_storage import detect_format
    k = index_keys(64)
    k[17, :32] = 0
    k[17, 0], k[17, 5] = 6.0, 0.3                   # scale 1: 0.3 is between codes 0 and 0.5
    fmt, _ = detect_format(k, candidates=("mxfp4",))
    assert fmt == "native"
    x = kv_rows(64)
    x[3, 10] = 0.75
    x[3, 11] = 0.75 + 2 ** -7               # one bf16 ulp above an e4m3 value: off the grid
    assert detect_format(x, rope=64)[0] == "native"


def test_a_detected_lane_counts_the_store_that_missed():
    lane = Mxfp4Lane("k", 1, 3, 4, 32, dtype=torch.float32)
    lane.enable_verify()
    lane.store(0, torch.tensor([1]), torch.tensor([2]), index_keys(1, 32, torch.float32))
    lane.raise_if_missed()                                  # exact: nothing to report
    bad = torch.zeros(1, 32)
    bad[0, 0], bad[0, 1] = 6.0, 0.3
    lane.store(0, torch.tensor([2]), torch.tensor([3]), bad)
    with pytest.raises(OffGridError, match="block 2, entry 3"):
        lane.raise_if_missed()


@pytest.mark.parametrize("dtype,want_bytes", [
    (torch.bfloat16, 584),
    (torch.float16, 584),
    (torch.float32, 712),
])
def test_detect_fp8_page_preserves_rope_dtype_for_fp16_and_fp32(dtype, want_bytes):
    """`detect_format` forwards `rope_dtype=dt` to `round_trip_rows` so valid
    fp16/fp32 FP8-page lanes are not falsely rejected by bf16 RoPE truncation."""
    from tnd.kv_storage import detect_format
    g = torch.Generator().manual_seed(17)
    kv = torch.randn(32, 512, generator=g).to(dtype)
    rows = torch.cat([fp8_round_trip(kv[:, :448], 64), kv[:, 448:]], -1)
    assert detect_format(rows, ("fp8_page",), rope=64) == ("fp8_page", want_bytes)
    # Explicitly asking for bf16 storage on float32 RoPE values still rejects off-grid RoPE
    if dtype == torch.float32:
        assert detect_format(rows, ("fp8_page",), rope=64, dtype=torch.bfloat16)[0] == "native"


def test_detect_and_round_trip_fp8_b32_fp8_split_and_fp4_e4m3():
    """`round_trip_rows` and `detect_format` support `FP8_B32`, `FP8_SPLIT`, and `FP4_E4M3`."""
    from tnd.kv_spec import FP4_E4M3, FP8_B32, FP8_SPLIT
    from tnd.kv_storage import detect_format, round_trip_rows
    from tnd.models.deepseek_v4_paged_window import V4PagedWindow
    from tnd.models.deepseek_v4_quant import fp4_act_quant_e4m3
    from tnd.models.deepseek_v41_window import dequant_window, quant_window

    g = torch.Generator().manual_seed(23)
    raw = torch.randn(32, 512, generator=g).to(torch.bfloat16)

    # FP8_B32: V4.1 window store format (512 + 16 = 528 B/entry)
    q, sc = quant_window(raw)
    b32_rows = dequant_window(q, sc)
    assert detect_format(b32_rows, (FP8_B32,)) == (FP8_B32, 528)
    assert_bit_equal(round_trip_rows(FP8_B32, b32_rows), b32_rows)
    assert detect_format(raw, (FP8_B32,))[0] == "native"

    # FP8_SPLIT: V4 split FP8 window format (448 + 7 + 128 = 583 B/entry)
    win = V4PagedWindow(1, 2, 16, 512, device="cpu", fp8=True, rope_dim=64)
    split_rows = win.round_trip(raw)
    assert detect_format(split_rows, (FP8_SPLIT,), rope=64) == (FP8_SPLIT, 583)
    assert_bit_equal(round_trip_rows(FP8_SPLIT, split_rows, rope=64), split_rows)
    assert detect_format(raw, (FP8_SPLIT,), rope=64)[0] == "native"

    # FP4_E4M3: V4.1 compressed KV format (256 + 32 = 288 B/entry), normal & subnormal scales
    for scale in (0.01, 1.0, 50.0):
        fp4_rows = fp4_act_quant_e4m3((raw.float() * scale).to(torch.bfloat16), 16)
        assert detect_format(fp4_rows, (FP4_E4M3,)) == (FP4_E4M3, 288), scale
        assert_bit_equal(round_trip_rows(FP4_E4M3, fp4_rows), fp4_rows)
    assert detect_format(raw, (FP4_E4M3,))[0] == "native"


def test_store_unpacks_once_when_both_check_and_verify_are_enabled(monkeypatch):
    """`Fp8PageLane.store` and `Mxfp4Lane.store` reuse one unpack across
    `check=True` and `enable_verify()` instead of unpacking twice."""
    import tnd.kv_storage as kvs

    calls = {"fp8": 0, "mx4": 0}
    orig_fp8 = kvs.fp8_page_unpack_rows
    orig_mx4 = kvs.mx4_unpack_rows

    def count_fp8(*a, **kw):
        calls["fp8"] += 1
        return orig_fp8(*a, **kw)

    def count_mx4(*a, **kw):
        calls["mx4"] += 1
        return orig_mx4(*a, **kw)

    monkeypatch.setattr(kvs, "fp8_page_unpack_rows", count_fp8)
    monkeypatch.setattr(kvs, "mx4_unpack_rows", count_mx4)

    fp8_lane = Fp8PageLane("e", 1, 2, 4, 512, rope=64, dtype=torch.bfloat16)
    fp8_lane.enable_verify()
    fp8_lane.store(0, torch.tensor([0, 0]), torch.tensor([0, 1]), kv_rows(2), check=True)
    assert calls["fp8"] == 1

    mx4_lane = Mxfp4Lane("k", 1, 2, 4, 128, dtype=torch.bfloat16)
    mx4_lane.enable_verify()
    mx4_lane.store(0, torch.tensor([0, 0]), torch.tensor([0, 1]), index_keys(2), check=True)
    assert calls["mx4"] == 1


@pytest.mark.parametrize("dtype,want_bytes,rope_fine", [
    (torch.bfloat16, 584, 1.0 + 2.0 ** -7),
    (torch.float16, 584, 1.0 + 2.0 ** -10),
    (torch.float32, 712, 1.0 + 2.0 ** -20),
])
def test_lane_for_fp8_page_forwards_rope_dtype_and_matches_detect_format(
    dtype, want_bytes, rope_fine
):
    """Regression: `lane_for("fp8_page", ..., dtype=dtype, rope=64)` forwards
    `rope_dtype=dtype` so `float16` and `float32` lanes match `detect_format`'s
    byte size, pass `store(..., check=True)` without `OffGridError`, and keep
    exact RoPE tail fidelity on round trip."""
    from tnd.kv_storage import detect_format, lane_for

    g = torch.Generator().manual_seed(31)
    kv = torch.randn(4, 512, generator=g).to(dtype)
    kv[:, 448] = rope_fine
    rows = torch.cat([fp8_round_trip(kv[:, :448], 64), kv[:, 448:]], -1)

    assert detect_format(rows, ("fp8_page",), rope=64) == ("fp8_page", want_bytes)
    lane = lane_for("fp8_page", "entries", 1, 2, 4, 512, dtype=dtype, device="cpu", rope=64)
    assert lane.rope_dtype == dtype
    assert lane.bytes_per_entry() == want_bytes

    b = torch.tensor([0, 0, 1, 1])
    e = torch.tensor([0, 1, 2, 3])
    lane.enable_verify()
    lane.store(0, b, e, rows, check=True)
    lane.raise_if_missed()
    got = lane.load(0, b, e)
    assert got.dtype == dtype
    assert_bit_equal(got, rows)
