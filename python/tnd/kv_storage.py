"""How a KV lane's values sit in memory: one class per storage format.

This is step S1 of the KV storage-format work. The
formats are named in `tnd.kv_spec`; this module holds their bytes.

Every class has the same three members:

- ``store(layer, block_ids, entry_ids, values)``: write ``values`` ``[N, width]``
  as entries ``entry_ids`` of blocks ``block_ids`` of one layer;
- ``load(layer, block_ids, entry_ids) -> values``: read them back, ``[N, width]``
  in the lane's value dtype;
- ``bytes_per_entry``.

``load(store(x))`` returns ``x`` bit for bit when ``x`` holds values the model's
own rounding produces (the format's grid). A value off the grid is rounded by
``store`` unless the store is checked: ``check=True`` (or ``TND_KV_STORE_CHECK=1``)
makes ``store`` raise instead (plan §1 rule 2).

Pages and their layouts:

- `Mxfp4Lane`: per block and layer, ``P`` entries of ``width/2`` code bytes (dim
  ``2i`` in the low nibble of byte ``i``), then ``P`` x ``width/32`` UE8M0 scale
  bytes: DeepGEMM's fused paged layout, `tnd.kernels.v4_index_dg`. 68 B a
  128-wide key. Scale: the smallest power of two that puts every value of a
  group of 32 on the e2m1 grid (`tnd.kernels.v4_decode_fused._mx4_codes`).
- `Fp8PageLane`: FlashMLA's ``ModelType::V4`` page (``kv_cache_format.h``): row
  ``r`` of a page of ``P`` rows starts at ``r * 576``: 448 e4m3 bytes, then 64
  bf16 RoPE values; the scale row of ``r`` starts at ``P * 576 + r * 8``: 7 UE8M0
  bytes (byte ``i`` scales dims ``64i .. 64i + 63``), then a 0 pad byte. The page
  is padded to a multiple of 576 B. Scale rule: the reference's ``act_quant(x,
  64, ue8m0)`` (`tnd.kernels.v4_fp8_linear.act_quant_fp8_torch`).

**Unpack counter.** A reader that has no kernel for a lane's format reads through
``load``. `UNPACKS` counts those calls by ``(lane, reader)``, so a run can show
which readers still unpack. It is a host-side count of Python calls: a CUDA-graph
replay re-runs the unpack without passing through Python, so inside a captured
step it counts the capture, not the replays.
"""
from __future__ import annotations

import collections
import os

import torch

from tnd.kv_spec import (FP4_E4M3, FP8_B32, FP8_PAGE, FP8_SPLIT, MXFP4, NATIVE,
                         fp8_page_bytes, fp8_page_row_bytes, format_entry_bytes)

# Detection (`detect_format`) and the store-time exactness check of a detected lane
# are described at `detect_format`.

__all__ = ["NativeLane", "Mxfp4Lane", "Fp8PageLane", "UNPACKS", "count_unpack",
           "FUSED_STORES", "count_fused_store",
           "OffGridError", "store_check_on", "mx4_pack_rows", "mx4_unpack_rows",
           "fp4_e4m3_pack_rows", "fp4_e4m3_unpack_rows",
           "fp8_b32_pack_rows", "fp8_b32_unpack_rows",
           "fp8_page_pack_rows", "fp8_page_unpack_rows", "lane_for", "detect_format",
           "round_trip_rows"]

#: ``(lane, reader) -> calls of load`` on a path with no native reader.
UNPACKS: collections.Counter = collections.Counter()


def count_unpack(lane: str, reader: str) -> None:
    UNPACKS[(lane, reader)] += 1


#: ``(lane, kernel) -> launches`` of a fused writer that stored a packed lane in
#: its own format (host-side count of launches, like `UNPACKS`).
FUSED_STORES: collections.Counter = collections.Counter()


def count_fused_store(lane: str, kernel: str) -> None:
    FUSED_STORES[(lane, kernel)] += 1


class OffGridError(ValueError):
    """A checked store met a value its format cannot hold exactly."""


def store_check_on(check: bool | None = None) -> bool:
    """A checked store compares on the host (a device read), so it is never on
    inside a CUDA-graph capture; a lane with `enable_verify` keeps its device-side
    count there instead."""
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return False
    if check is not None:
        return bool(check)
    return os.environ.get("TND_KV_STORE_CHECK", "0") == "1"


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per-element bit equality of two tensors of one dtype (so -0.0 != 0.0)."""
    it = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
    return a.contiguous().view(it) == b.contiguous().view(it)


def _flat(block_ids, entry_ids, P: int) -> torch.Tensor:
    return block_ids.reshape(-1).long() * P + entry_ids.reshape(-1).long()


# ---- MXFP4 rows (torch; the CPU twin of `_mx4_codes`) -------------------------

_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_MIDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
MX4_GROUP = 32


def mx4_pack_rows(x: torch.Tensor):
    """``x [R, D]`` (values on the e2m1 grid times a power of two per 32) ->
    ``(codes [R, D/2], scales [R, D/32])`` uint8, and the values the bytes hold.

    The exponent of a group comes from its maximum's bits, as `_mx4_codes` does:
    ``amax = 1.m * 2^E`` (floored at ``6 * 2^-126``) gives ``e = E - 2`` when the
    mantissa is at most 1.5, else ``E - 1``: the smallest ``e`` with ``amax <= 6 *
    2^e``. Each value over ``2^e`` is then a code; a value between two codes goes
    to the nearest, ties to the even code (what `cvt.rn` does), so the returned
    values equal ``x`` exactly when ``x`` was on the grid."""
    R, D = x.shape
    xb = x.float().reshape(R, D // MX4_GROUP, MX4_GROUP)
    amax = xb.abs().amax(-1).clamp(min=6.0 * 2.0 ** -126)
    bits = amax.contiguous().view(torch.int32)
    ex = ((bits >> 23) & 0xFF) - 127
    ex = torch.where((bits & 0x7FFFFF) <= 0x400000, ex - 2, ex - 1)
    v = torch.ldexp(xb, (-ex).unsqueeze(-1).float())
    mag = v.abs().clamp(max=6.0)
    # The code index from comparisons with the midpoints as Python scalars: no
    # table tensor, so no host-to-device copy (illegal inside a CUDA-graph capture).
    idx = torch.zeros_like(mag, dtype=torch.int32)
    tie = torch.zeros_like(mag, dtype=torch.bool)
    for m in _E2M1_MIDS:
        idx += (mag > m).to(torch.int32)                   # ties go down ...
        tie |= mag == m
    idx = torch.where(tie & (idx % 2 == 1), idx + 1, idx)  # ... then to the even code
    code = idx.to(torch.uint8) | (torch.signbit(v).to(torch.uint8) << 3)
    code = code.reshape(R, D // 2, 2)
    codes = code[..., 0] | (code[..., 1] << 4)
    return codes, (ex + 127).to(torch.uint8)


def mx4_unpack_rows(codes: torch.Tensor, scales: torch.Tensor, dtype) -> torch.Tensor:
    """The inverse of `mx4_pack_rows`: ``[R, D/2]`` codes, ``[R, D/32]`` UE8M0 ->
    ``[R, D]`` values in ``dtype`` (the sign of zero kept)."""
    R = codes.shape[0]
    D = codes.shape[1] * 2
    c = torch.stack([codes & 0xF, codes >> 4], -1).reshape(R, D).to(torch.int32)
    # e2m1 magnitude from the code's bits, no table tensor (capture-safe): exponent
    # bits e = (c >> 1) & 3, mantissa bit m = c & 1; e == 0 is the subnormal 0 / 0.5
    e = (c >> 1) & 3
    m = (c & 1).float()
    mag = torch.where(e == 0, 0.5 * m, (1.0 + 0.5 * m) * torch.exp2((e - 1).float()))
    val = torch.where((c & 8) != 0, -mag, mag)
    e = scales.to(torch.int32) - 127
    out = torch.ldexp(val.reshape(R, D // MX4_GROUP, MX4_GROUP), e.unsqueeze(-1).float())
    return out.reshape(R, D).to(dtype)


# ---- FP4 E4M3 (group 16) and FP8 B32 (group 32) rows -------------------------

FP4_E4M3_GROUP = 16
FP8_B32_GROUP = 32


def _ceil_e4m3(x_pos: torch.Tensor) -> torch.Tensor:
    """Smallest positive ``float8_e4m3fn`` >= ``x_pos``, clamped to ``[2^-9, 448]``.

    Using ceiling (not round-to-nearest) guarantees ``6 * scale >= amax`` so
    re-packing values already produced by ``fp4_act_quant_e4m3`` never clips
    subnormal groups."""
    x_clamped = x_pos.clamp(min=2.0 ** -9, max=448.0)
    q = x_clamped.to(torch.float8_e4m3fn)
    bits = q.view(torch.uint8)
    bump = (q.float() < x_clamped) & (bits < 0x7E)
    return torch.where(bump, bits + 1, bits).view(torch.float8_e4m3fn)


def fp4_e4m3_pack_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``x [R, D]`` -> ``(codes [R, D/2], scales [R, D/16])`` uint8 for `FP4_E4M3`:
    e2m1 codes with one E4M3 scale byte per 16 values (``signbit`` preserved)."""
    R, D = x.shape
    xf = x.float().reshape(R, D // FP4_E4M3_GROUP, FP4_E4M3_GROUP)
    amax = xf.abs().amax(-1).clamp(min=6.0 * (2.0 ** -9))
    sc_fp8 = _ceil_e4m3(amax / 6.0)
    v = xf / sc_fp8.float().unsqueeze(-1)
    mag = v.abs().clamp(max=6.0)
    idx = torch.zeros_like(mag, dtype=torch.int32)
    tie = torch.zeros_like(mag, dtype=torch.bool)
    for m in _E2M1_MIDS:
        idx += (mag > m).to(torch.int32)
        tie |= mag == m
    idx = torch.where(tie & (idx % 2 == 1), idx + 1, idx)
    code = idx.to(torch.uint8) | (torch.signbit(v).to(torch.uint8) << 3)
    code = code.reshape(R, D // 2, 2)
    codes = code[..., 0] | (code[..., 1] << 4)
    return codes, sc_fp8.view(torch.uint8)


def fp4_e4m3_unpack_rows(codes: torch.Tensor, scales: torch.Tensor, dtype) -> torch.Tensor:
    """Inverse of `fp4_e4m3_pack_rows`: ``[R, D/2]`` codes, ``[R, D/16]`` E4M3 scale bytes."""
    R = codes.shape[0]
    D = codes.shape[1] * 2
    c = torch.stack([codes & 0xF, codes >> 4], -1).reshape(R, D).to(torch.int32)
    e = (c >> 1) & 3
    m = (c & 1).float()
    mag = torch.where(e == 0, 0.5 * m, (1.0 + 0.5 * m) * torch.exp2((e - 1).float()))
    val = torch.where((c & 8) != 0, -mag, mag)
    sc = scales.view(torch.float8_e4m3fn).float().unsqueeze(-1)
    out = val.reshape(R, D // FP4_E4M3_GROUP, FP4_E4M3_GROUP) * sc
    return out.reshape(R, D).to(dtype)


def fp8_b32_pack_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``x [R, D]`` -> ``(vals [R, D] float8_e4m3fn, scales [R, D/32] uint8)`` via
    ``tnd.models.deepseek_v41_window.quant_window``."""
    from tnd.models.deepseek_v41_window import quant_window
    return quant_window(x)


def fp8_b32_unpack_rows(vals: torch.Tensor, scales: torch.Tensor, dtype) -> torch.Tensor:
    """Inverse of `fp8_b32_pack_rows` via ``deepseek_v41_window.dequant_window`` (bf16)
    or exact fp32 ``scale_of`` scaling (fp16/fp32)."""
    from tnd.models.deepseek_v41_window import dequant_window, scale_of
    if dtype == torch.bfloat16:
        return dequant_window(vals, scales)
    D = vals.shape[-1]
    v = vals.float().reshape(*vals.shape[:-1], D // FP8_B32_GROUP, FP8_B32_GROUP)
    return (v * scale_of(scales).unsqueeze(-1)).reshape(vals.shape).to(dtype)


# ---- FP8 page rows -----------------------------------------------------------

def fp8_page_pack_rows(x: torch.Tensor, rope: int, rope_dtype=torch.bfloat16):
    """``x [R, W]`` -> ``(data [R, stride] uint8, scale row [R, srow] uint8)``: the
    non-rope dims through the reference's ``act_quant(x, 64, ue8m0)`` (e4m3 payload
    + UE8M0 byte ``e + 127`` per 64), the rope dims as ``rope_dtype`` bytes, the
    pad scale bytes 0."""
    from tnd.kernels.v4_fp8_linear import act_quant_fp8_torch
    R, W = x.shape
    pay = W - int(rope)
    data_w, srow = fp8_page_row_bytes(W, rope, rope_dtype)
    group = pay if pay < 64 else 64
    q, s = act_quant_fp8_torch(x[:, :pay], group)
    data = torch.empty(R, data_w, dtype=torch.uint8, device=x.device)
    data[:, :pay] = q.view(torch.uint8)
    if rope:
        data[:, pay:] = x[:, pay:].to(rope_dtype).contiguous().view(torch.uint8)
    sc = torch.zeros(R, srow, dtype=torch.uint8, device=x.device)
    sc[:, :pay // group] = s
    return data, sc


def fp8_page_unpack_rows(data: torch.Tensor, sc: torch.Tensor, width: int, rope: int,
                         dtype, rope_dtype=torch.bfloat16) -> torch.Tensor:
    """The inverse of `fp8_page_pack_rows`, ``[R, width]`` in ``dtype``. The
    payload times its power-of-two scale is exact in fp32, then rounded once to
    ``dtype`` (exact for every value the reference's rounding produces)."""
    R = data.shape[0]
    pay = int(width) - int(rope)
    group = pay if pay < 64 else 64
    q = data[:, :pay].contiguous().view(torch.float8_e4m3fn).float()
    e = sc[:, :pay // group].to(torch.int32) - 127
    y = torch.ldexp(q.reshape(R, pay // group, group), e.unsqueeze(-1).float())
    out = torch.empty(R, width, dtype=dtype, device=data.device)
    out[:, :pay] = y.reshape(R, pay).to(dtype)
    if rope:
        out[:, pay:] = data[:, pay:].contiguous().view(rope_dtype).to(dtype)
    return out


# ---- the lanes ---------------------------------------------------------------

class _Lane:
    format = ""

    def __init__(self, name: str, layers: int, num_blocks: int, entries_per_block: int,
                 width: int, *, dtype, device):
        self.name = name
        self.layers, self.num_blocks = int(layers), int(num_blocks)
        self.entries_per_block, self.width = int(entries_per_block), int(width)
        self.dtype = dtype                      # the value dtype store takes and load returns
        self.device = device

    #: Set on a lane whose format was DETECTED from sample values rather than
    #: declared by the model (`detect_format`): every store then compares what
    #: the bytes hold with what was given, on the device, and counts misses in
    #: `miss` (``[count, largest flat entry id that missed]``). No host read on
    #: the step; `raise_if_missed` reads it at a point that already syncs.
    verify: bool = False
    miss: torch.Tensor | None = None

    def enable_verify(self) -> None:
        self.verify = True
        self.miss = torch.zeros(2, dtype=torch.int64, device=self.device)

    def _note_miss(self, values, held, block_ids, entry_ids) -> None:
        bad = ~_same_bits(held.to(values.dtype), values).all(-1)
        flat = _flat(block_ids, entry_ids, self.entries_per_block)
        self.miss[0] += bad.sum()
        self.miss[1] = torch.maximum(self.miss[1], torch.where(bad, flat, -1).max())

    def raise_if_missed(self) -> None:
        """Host read of `miss`: raise naming the entry when any store missed."""
        if self.miss is None:
            return
        n, flat = (int(x) for x in self.miss.tolist())
        if n:
            P = self.entries_per_block
            raise OffGridError(
                f"lane {self.name}: {n} stored entries are not exact in the detected format "
                f"{self.format} (one of them: block {flat // P}, entry {flat % P}); the "
                f"format was detected from a sample, and later values do not fit it")

    def tensors(self) -> list[torch.Tensor]:
        return [self.data]

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.tensors())

    def bytes_per_entry(self) -> float:
        raise NotImplementedError

    def _check(self, values: torch.Tensor, held: torch.Tensor, check: bool | None) -> None:
        if not store_check_on(check):
            return
        ok = _same_bits(held.to(values.dtype), values)
        if not bool(ok.all()):
            bad = (~ok).nonzero()[0].tolist()
            raise OffGridError(
                f"lane {self.name} ({self.format}): value {values[tuple(bad)].item()!r} at "
                f"{bad} is not on the format's grid; it would be stored as "
                f"{held.to(values.dtype)[tuple(bad)].item()!r}")


class NativeLane(_Lane):
    """``data [layers, num_blocks, P, width]`` in the model dtype."""
    format = NATIVE

    def __init__(self, name, layers, num_blocks, entries_per_block, width, *, dtype,
                 device="cpu", data: torch.Tensor | None = None):
        super().__init__(name, layers, num_blocks, entries_per_block, width,
                         dtype=dtype, device=device)
        shape = (self.layers, self.num_blocks, self.entries_per_block, self.width)
        if data is None:
            data = torch.zeros(shape, dtype=dtype, device=device)
        elif tuple(data.shape) != shape:
            raise ValueError(f"lane {name}: native data is {tuple(data.shape)}, expected {shape}")
        self.data = data

    def bytes_per_entry(self) -> float:
        return format_entry_bytes(NATIVE, self.width, dtype=self.dtype)

    def store(self, layer, block_ids, entry_ids, values, check: bool | None = None) -> None:
        v = values.reshape(-1, self.width)
        if store_check_on(check):
            self._check(v, v.to(self.dtype), True)
        self.data[layer, block_ids.reshape(-1).long(), entry_ids.reshape(-1).long()] = \
            v.to(self.dtype)

    def load(self, layer, block_ids, entry_ids) -> torch.Tensor:
        return self.data[layer, block_ids.reshape(-1).long(), entry_ids.reshape(-1).long()]


class Mxfp4Lane(_Lane):
    """``data [layers, num_blocks, P * (width/2 + width/32)]`` uint8 pages
    (`tnd.kernels.v4_index_dg`'s layout; `page_view` is DeepGEMM's view)."""
    format = MXFP4

    def __init__(self, name, layers, num_blocks, entries_per_block, width, *, dtype,
                 device="cpu", data: torch.Tensor | None = None):
        super().__init__(name, layers, num_blocks, entries_per_block, width,
                         dtype=dtype, device=device)
        if self.width % MX4_GROUP:
            raise ValueError(f"lane {name}: MXFP4 needs width % 32 == 0, got {self.width}")
        self.code_bytes = self.width // 2
        self.scale_bytes = self.width // MX4_GROUP
        shape = (self.layers, self.num_blocks,
                 self.entries_per_block * (self.code_bytes + self.scale_bytes))
        if data is None:
            data = torch.zeros(shape, dtype=torch.uint8, device=device)
        elif tuple(data.shape) != shape or data.dtype != torch.uint8:
            raise ValueError(f"lane {name}: MXFP4 pages are {tuple(data.shape)} {data.dtype}, "
                             f"expected {shape} uint8")
        self.data = data

    def bytes_per_entry(self) -> float:
        return format_entry_bytes(MXFP4, self.width)

    def page_view(self, layer: int) -> torch.Tensor:
        from tnd.kernels.v4_index_dg import mx4_page_view
        return mx4_page_view(self.data[layer], self.entries_per_block, self.width)

    def _addr(self, block_ids, entry_ids):
        P, cb, sb = self.entries_per_block, self.code_bytes, self.scale_bytes
        b = block_ids.reshape(-1).long()
        e = entry_ids.reshape(-1).long()
        c0 = e * cb
        s0 = P * cb + e * sb
        return b, c0, s0

    def store(self, layer, block_ids, entry_ids, values, check: bool | None = None) -> None:
        v = values.reshape(-1, self.width)
        if not v.shape[0]:
            return
        codes, sc = mx4_pack_rows(v)
        do_check = store_check_on(check)
        if do_check or self.verify:
            held = mx4_unpack_rows(codes, sc, torch.float32)
            if do_check:
                self._check(v, held, True)
            if self.verify:
                self._note_miss(v, held, block_ids, entry_ids)
        b, c0, s0 = self._addr(block_ids, entry_ids)
        page = self.data[layer]
        cols_c = c0.unsqueeze(1) + torch.arange(self.code_bytes, device=b.device)
        cols_s = s0.unsqueeze(1) + torch.arange(self.scale_bytes, device=b.device)
        page[b.unsqueeze(1), cols_c] = codes
        page[b.unsqueeze(1), cols_s] = sc

    def load(self, layer, block_ids, entry_ids) -> torch.Tensor:
        b, c0, s0 = self._addr(block_ids, entry_ids)
        page = self.data[layer]
        codes = page[b.unsqueeze(1), c0.unsqueeze(1) + torch.arange(self.code_bytes,
                                                                    device=b.device)]
        sc = page[b.unsqueeze(1), s0.unsqueeze(1) + torch.arange(self.scale_bytes,
                                                                 device=b.device)]
        return mx4_unpack_rows(codes, sc, self.dtype)


class Fp8PageLane(_Lane):
    """``data [layers, num_blocks, page_bytes]`` uint8 FlashMLA V4 pages of ``P =
    entries_per_block`` rows. `page_view` is FlashMLA's ``[nb, P, 1, 584]`` view
    (strides page bytes, 584, 584, 1) for a 512-wide row with 64 RoPE values."""
    format = FP8_PAGE

    def __init__(self, name, layers, num_blocks, entries_per_block, width, *, rope: int,
                 dtype, device="cpu", rope_dtype=torch.bfloat16,
                 data: torch.Tensor | None = None):
        super().__init__(name, layers, num_blocks, entries_per_block, width,
                         dtype=dtype, device=device)
        self.rope, self.rope_dtype = int(rope), rope_dtype
        self.data_stride, self.scale_row = fp8_page_row_bytes(self.width, self.rope, rope_dtype)
        self.page_bytes = fp8_page_bytes(self.entries_per_block, self.width, self.rope,
                                         rope_dtype)
        shape = (self.layers, self.num_blocks, self.page_bytes)
        if data is None:
            # zeros: a stray e4m3 0x7F is NaN, and a pad row may be read
            data = torch.zeros(shape, dtype=torch.uint8, device=device)
        elif tuple(data.shape) != shape or data.dtype != torch.uint8:
            raise ValueError(f"lane {name}: fp8 pages are {tuple(data.shape)} {data.dtype}, "
                             f"expected {shape} uint8")
        self.data = data

    def bytes_per_entry(self) -> float:
        return format_entry_bytes(FP8_PAGE, self.width, dtype=self.rope_dtype, rope=self.rope)

    def page_view(self, layer: int) -> torch.Tensor:
        t = self.data[layer]
        row = self.data_stride + self.scale_row
        return t.as_strided((t.shape[0], self.entries_per_block, 1, row),
                            (t.stride(0), row, row, 1))

    def _cols(self, block_ids, entry_ids):
        P = self.entries_per_block
        b = block_ids.reshape(-1).long()
        e = entry_ids.reshape(-1).long()
        dev = b.device
        cd = (e * self.data_stride).unsqueeze(1) + torch.arange(self.data_stride, device=dev)
        cs = (P * self.data_stride + e * self.scale_row).unsqueeze(1) + torch.arange(
            self.scale_row, device=dev)
        return b.unsqueeze(1), cd, cs

    def store(self, layer, block_ids, entry_ids, values, check: bool | None = None) -> None:
        v = values.reshape(-1, self.width)
        if not v.shape[0]:
            return
        data, sc = fp8_page_pack_rows(v, self.rope, self.rope_dtype)
        do_check = store_check_on(check)
        if do_check or self.verify:
            held = fp8_page_unpack_rows(data, sc, self.width, self.rope, v.dtype,
                                        self.rope_dtype)
            if do_check:
                self._check(v, held, True)
            if self.verify:
                self._note_miss(v, held, block_ids, entry_ids)
        b, cd, cs = self._cols(block_ids, entry_ids)
        page = self.data[layer]
        page[b, cd] = data
        page[b, cs] = sc

    def load(self, layer, block_ids, entry_ids) -> torch.Tensor:
        b, cd, cs = self._cols(block_ids, entry_ids)
        page = self.data[layer]
        return fp8_page_unpack_rows(page[b, cd], page[b, cs], self.width, self.rope,
                                    self.dtype, self.rope_dtype)


def lane_for(fmt: str, name: str, layers: int, num_blocks: int, entries_per_block: int,
             width: int, *, dtype, device, rope: int = 0, data=None):
    """The storage class for ``fmt``."""
    if fmt == NATIVE:
        return NativeLane(name, layers, num_blocks, entries_per_block, width, dtype=dtype,
                          device=device, data=data)
    if fmt == MXFP4:
        return Mxfp4Lane(name, layers, num_blocks, entries_per_block, width, dtype=dtype,
                         device=device, data=data)
    if fmt == FP8_PAGE:
        return Fp8PageLane(name, layers, num_blocks, entries_per_block, width, rope=rope,
                           dtype=dtype, device=device, rope_dtype=dtype, data=data)
    raise NotImplementedError(f"no storage class for format {fmt!r} yet")


# ---- runtime format detection ----------------------------------------------------

def round_trip_rows(fmt: str, x: torch.Tensor, *, rope: int = 0,
                    rope_dtype=None) -> torch.Tensor:
    """``x [R, W]`` stored in ``fmt`` and read back (`load(store(x))` without a lane).

    ``rope_dtype`` sets the RoPE tail dtype for `FP8_PAGE` and `FP8_SPLIT`
    (defaults to ``x.dtype`` so fp16 and fp32 lanes preserve their RoPE tail)."""
    if fmt == NATIVE:
        return x
    if fmt == MXFP4:
        codes, sc = mx4_pack_rows(x)
        return mx4_unpack_rows(codes, sc, x.dtype)
    if fmt == FP4_E4M3:
        codes, sc = fp4_e4m3_pack_rows(x)
        return fp4_e4m3_unpack_rows(codes, sc, x.dtype)
    if fmt == FP8_B32:
        vals, sc = fp8_b32_pack_rows(x)
        return fp8_b32_unpack_rows(vals, sc, x.dtype)
    if fmt in (FP8_PAGE, FP8_SPLIT):
        rdt = x.dtype if rope_dtype is None else rope_dtype
        data, sc = fp8_page_pack_rows(x, rope, rdt)
        return fp8_page_unpack_rows(data, sc, x.shape[-1], rope, x.dtype, rdt)
    raise NotImplementedError(f"no round trip for format {fmt!r}")


def _fits(fmt: str, width: int, rope: int) -> bool:
    if fmt == MXFP4:
        return width > 0 and width % MX4_GROUP == 0
    if fmt == FP4_E4M3:
        return width > 0 and width % FP4_E4M3_GROUP == 0
    if fmt == FP8_B32:
        return width > 0 and width % FP8_B32_GROUP == 0
    if fmt in (FP8_PAGE, FP8_SPLIT):
        pay = width - rope
        return pay > 0 and (pay < 64 or pay % 64 == 0)
    return fmt == NATIVE


def detect_format(values: torch.Tensor, candidates=(MXFP4, FP8_PAGE), *, rope: int = 0,
                  dtype=None) -> tuple[str, int]:
    """The smallest format among ``candidates`` that holds ``values`` exactly.

    ``values`` ``[N, W]`` are what a lane's writer produced. The formats are tried
    smallest first (`tnd.kv_spec.format_entry_bytes`), and the first one whose
    ``load(store(x))`` gives back every value bit for bit (the sign of zero
    included) wins; `NATIVE` when none does. Returns ``(format, bytes per
    entry)``. ``rope``: the tail an `FP8_PAGE` / `FP8_SPLIT` keeps in ``dtype``
    (or ``values.dtype`` when ``dtype`` is None).

    A sample cannot prove later values fit. A lane whose format came from here
    (not from the model's declaration) must run with `enable_verify`: each
    store then checks its own bytes on the device (one unpack and one compare
    per stored entry, no host read) and `raise_if_missed` names the first
    entry that did not fit."""
    x = values.reshape(-1, values.shape[-1])
    W = x.shape[-1]
    dt = dtype or x.dtype
    order = sorted((f for f in candidates if f != NATIVE and _fits(f, W, rope)),
                   key=lambda f: format_entry_bytes(f, W, dtype=dt, rope=rope))
    if x.shape[0] == 0:                       # no evidence: the model dtype
        return NATIVE, int(format_entry_bytes(NATIVE, W, dtype=dt))
    for f in order:
        if bool(_same_bits(round_trip_rows(f, x, rope=rope, rope_dtype=dt), x).all()):
            return f, int(format_entry_bytes(f, W, dtype=dt, rope=rope))
    return NATIVE, int(format_entry_bytes(NATIVE, W, dtype=dt))
