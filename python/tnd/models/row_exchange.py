"""Row-sharded table lookups across expert-parallel ranks: any model, any row format.

Part of the V4.1-Flash 8x B300 placement work, Phase 2.

Under DEP (data-parallel attention, experts split over the ranks) each GPU serves
its own requests, while a large table is split by rows: rank ``r`` holds rows
``[r * part, (r + 1) * part)``. A lookup is then an exchange, not an all-reduce:

1. **dedupe and place**: sort this rank's ids, keep one of each, and put each in
   its owner's segment of a fixed-capacity send buffer ``[world, capacity]``;
2. **exchange ids** (all-to-all);
3. **serve**: each owner reads the rows it was asked for, in a wire format;
4. **exchange rows** back (all-to-all);
5. **gather**: every original id takes its row; ``decode`` turns wire bytes into
   values.

Every shape is fixed by ``world`` and ``capacity``, and nothing is read back to
the host: the exchange is CUDA-graph capturable and runs in lockstep (every rank
makes both all-to-alls on every call; a rank with no ids calls ``dummy``).
``capacity`` must bound the ids of one call on any rank; the default for a
serving table is the step's token budget times the ids per token, so a segment
can never overflow.

**Wire formats.** ``serve`` returns rows as bytes, so the transport carries any
format. The codecs here encode dense rows for tables that are not already
stored quantised:

| codec | bytes per row of width d | values | scale |
|---|---|---|---|
| ``HalfCodec(bf16 / fp16)`` | 2d | as is | none |
| ``FP8Codec(group)`` | d + d/group | E4M3 | E8M0 per ``group`` (16 or 32) |
| ``FP4Codec(32)`` | d/2 + d/32 | E2M1, two per byte, low nibble first | E8M0 per 32 (MXFP4; decodes with ``dequant_mxfp4``) |
| ``FP4Codec(16)`` | d/2 + d/16 | E2M1 | E4M3 per 16 (NVFP4-style, no global scale) |

A table already stored in a wire format (V4.1's Engram: FP8 + E8M0 per 32) serves
its stored bytes and decodes with its own arithmetic, so its lookups stay exact
(``tnd.models.deepseek_v41_engram_ep.EngramExchange``).

**Transports.** ``all_to_all(send[world, ...]) -> recv[world, ...]``:
``NcclTransport`` runs ``torch.ops.tnd_ep.all_to_all_bytes`` over the EP
dispatcher's NCCL communicator; ``ListTransport`` adapts a list-based exchange
(``deepseek_v41_engram_ep.ThreadTransport``) for CPU tests.
"""
from __future__ import annotations

from typing import Callable, Protocol

import torch

from tnd.fp_bits import pow2_from_exponent

from tnd._ep_ledger import LEDGER as _LEDGER
from tnd.models.deepseek_v4_quant import e8m0_to_scale

__all__ = [
    "RowCodec", "HalfCodec", "FP8Codec", "FP4Codec", "codec_for",
    "FixedTransport", "ListTransport", "NcclTransport",
    "RowShardExchange", "table_server",
]

_E4M3_MAX = 448.0
_E2M1_MAX = 6.0
# Midpoints between the E2M1 magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6. Midpoint i
# sits between codes i and i+1.
_E2M1_MIDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


# The two E2M1 helpers below compare with Python numbers and do bit arithmetic,
# so they build no constant tensor on the device. `torch.tensor(list, device=cuda)`
# is a host->device copy, which CUDA-graph capture refuses.

def _e2m1_code(mag: torch.Tensor) -> torch.Tensor:
    """Nearest E2M1 code (0..7) of ``mag >= 0``. A value on a midpoint takes the
    even code (round half to even, the OCP MX rule): odd midpoints round up, even
    ones down."""
    code = torch.zeros_like(mag, dtype=torch.uint8)
    for i, m in enumerate(_E2M1_MIDS):
        code = code + ((mag >= m) if i % 2 else (mag > m)).to(torch.uint8)
    return code


def _e2m1_value(code: torch.Tensor) -> torch.Tensor:
    """fp32 value of an E2M1 nibble (0..15): bit 3 sign, bits 2-1 exponent, bit 0
    mantissa. Equals ``deepseek_v4_quant.unpack_e2m1``'s table, -0.0 included."""
    c = code.to(torch.int32)
    e = (c >> 1) & 3
    m = (c & 1).to(torch.float32)
    mag = torch.where(e == 0, 0.5 * m, pow2_from_exponent(e - 1) * (1.0 + 0.5 * m))
    return torch.where((c & 8) != 0, -mag, mag)


# ---------------------------------------------------------------------------
# Wire codecs
# ---------------------------------------------------------------------------

class RowCodec(Protocol):
    name: str

    def row_bytes(self, width: int) -> int: ...
    def encode(self, rows: torch.Tensor) -> torch.Tensor: ...
    def decode(self, wire: torch.Tensor, width: int) -> torch.Tensor: ...


def _e8m0_for(amax: torch.Tensor, max_val: float) -> torch.Tensor:
    """E8M0 byte of the smallest power of two ``s`` with ``amax / s <= max_val``.
    Byte 0 (scale 0) for an all-zero group, as ``e8m0_to_scale`` reads it.

    ``frexp`` gives ``x = m * 2**e`` with ``m`` in [0.5, 1) exactly on every
    device, so ``ceil(log2(x))`` is ``e``, or ``e - 1`` when ``x`` is a power of two.
    (``torch.log2`` on CUDA may be one ulp off, which can flip the ceiling.)"""
    m, e = torch.frexp(amax.clamp_min(torch.finfo(torch.float32).tiny) / max_val)
    e = e - (m == 0.5).to(e.dtype)
    b = (e + 127).clamp(1, 254).to(torch.uint8)
    return torch.where(amax > 0, b, torch.zeros_like(b))


class HalfCodec:
    """bf16 or fp16 rows, 2 bytes a value."""

    def __init__(self, dtype: torch.dtype = torch.bfloat16):
        if dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(f"HalfCodec carries bf16 or fp16, not {dtype}")
        self.dtype = dtype
        self.name = "bf16" if dtype == torch.bfloat16 else "fp16"

    def row_bytes(self, width: int) -> int:
        return 2 * width

    def encode(self, rows: torch.Tensor) -> torch.Tensor:
        return rows.to(self.dtype).contiguous().view(torch.uint8)

    def decode(self, wire: torch.Tensor, width: int) -> torch.Tensor:
        return wire.contiguous().view(self.dtype)


class FP8Codec:
    """E4M3 values, one E8M0 (power-of-two) scale per ``group`` values."""

    def __init__(self, group: int = 32):
        if group not in (16, 32):
            raise ValueError(f"FP8Codec groups are 16 or 32 values, not {group}")
        self.group = group
        self.name = f"fp8_g{group}"

    def row_bytes(self, width: int) -> int:
        _check_width(width, self.group)
        return width + width // self.group

    def encode(self, rows: torch.Tensor) -> torch.Tensor:
        n, d = rows.shape
        _check_width(d, self.group)
        g = rows.float().reshape(n, d // self.group, self.group)
        sb = _e8m0_for(g.abs().amax(-1), _E4M3_MAX)                       # [n, d/g]
        s = e8m0_to_scale(sb).unsqueeze(-1)
        q = torch.where(s > 0, g / torch.where(s > 0, s, torch.ones_like(s)), torch.zeros_like(g))
        vals = q.clamp(-_E4M3_MAX, _E4M3_MAX).to(torch.float8_e4m3fn).view(torch.uint8)
        return torch.cat([vals.reshape(n, d), sb], dim=-1)

    def decode(self, wire: torch.Tensor, width: int) -> torch.Tensor:
        n = wire.shape[0]
        vals = wire[:, :width].contiguous().view(torch.float8_e4m3fn).float()
        s = e8m0_to_scale(wire[:, width:].contiguous())
        out = vals.reshape(n, width // self.group, self.group) * s.unsqueeze(-1)
        return out.reshape(n, width).to(torch.bfloat16)


class FP4Codec:
    """E2M1 values, two per byte (low nibble first, TND's checkpoint order),
    rounded to nearest with ties to the even code. ``group=32``: one E8M0 scale per 32 (MXFP4). ``group=16``: one E4M3 scale per
    16 (NVFP4-style; no per-tensor global scale, so a group's max must be within
    E4M3's range times 6)."""

    def __init__(self, group: int = 32):
        if group not in (16, 32):
            raise ValueError(f"FP4Codec groups are 16 (E4M3 scale) or 32 (E8M0), not {group}")
        self.group = group
        self.name = f"fp4_g{group}"

    def row_bytes(self, width: int) -> int:
        _check_width(width, self.group)
        return width // 2 + width // self.group

    def _scale(self, amax: torch.Tensor):
        if self.group == 32:
            b = _e8m0_for(amax, _E2M1_MAX)
            return b, e8m0_to_scale(b)
        s8 = (amax / _E2M1_MAX).clamp(max=_E4M3_MAX).to(torch.float8_e4m3fn)
        return s8.view(torch.uint8), s8.float()

    def encode(self, rows: torch.Tensor) -> torch.Tensor:
        n, d = rows.shape
        _check_width(d, self.group)
        g = rows.float().reshape(n, d // self.group, self.group)
        sb, s = self._scale(g.abs().amax(-1))
        s = s.unsqueeze(-1)
        q = torch.where(s > 0, g / torch.where(s > 0, s, torch.ones_like(s)), torch.zeros_like(g))
        code = _e2m1_code(q.abs())
        code = code | (((q < 0) & (code > 0)).to(torch.uint8) << 3)          # sign bit
        c = code.reshape(n, d)
        packed = c[:, 0::2] | (c[:, 1::2] << 4)
        return torch.cat([packed, sb.reshape(n, -1)], dim=-1)

    def decode(self, wire: torch.Tensor, width: int) -> torch.Tensor:
        n = wire.shape[0]
        b = wire[:, : width // 2]
        vals = torch.stack([_e2m1_value(b & 0x0F), _e2m1_value(b >> 4)], dim=-1).reshape(n, width)
        raw = wire[:, width // 2:].contiguous()
        s = e8m0_to_scale(raw) if self.group == 32 else raw.view(torch.float8_e4m3fn).float()
        out = vals.reshape(n, width // self.group, self.group) * s.unsqueeze(-1)
        return out.reshape(n, width).to(torch.bfloat16)


def _check_width(width: int, group: int) -> None:
    if width % group:
        raise ValueError(f"row width {width} is not a multiple of the scale group {group}")


def codec_for(name: str) -> RowCodec:
    """``bf16``, ``fp16``, ``fp8`` / ``fp8_g16`` / ``fp8_g32``, ``fp4`` / ``fp4_g16`` /
    ``fp4_g32`` (a bare ``fp8`` / ``fp4`` means group 32)."""
    table = {
        "bf16": lambda: HalfCodec(torch.bfloat16), "fp16": lambda: HalfCodec(torch.float16),
        "fp8": lambda: FP8Codec(32), "fp8_g32": lambda: FP8Codec(32), "fp8_g16": lambda: FP8Codec(16),
        "fp4": lambda: FP4Codec(32), "fp4_g32": lambda: FP4Codec(32), "fp4_g16": lambda: FP4Codec(16),
    }
    if name not in table:
        raise ValueError(f"unknown row wire format {name!r}; choose one of {sorted(table)}")
    return table[name]()


# ---------------------------------------------------------------------------
# Transports
# ---------------------------------------------------------------------------

class FixedTransport(Protocol):
    world: int
    rank: int

    def all_to_all(self, send: torch.Tensor) -> torch.Tensor: ...


class ListTransport:
    """Adapts an ``exchange(list) -> list`` transport (``ThreadTransport``) to
    ``all_to_all``: row ``j`` of ``send`` goes to rank ``j``."""

    def __init__(self, inner):
        self.inner, self.world, self.rank = inner, inner.world, inner.rank

    def all_to_all(self, send: torch.Tensor) -> torch.Tensor:
        return torch.stack(self.inner.exchange(list(send.unbind(0))))


class NcclTransport:
    """``all_to_all`` over the EP dispatcher's NCCL communicator
    (``torch.ops.tnd_ep.all_to_all_bytes``). Any dtype: the tensor travels as
    its bytes and comes back with the same dtype and shape."""

    def __init__(self, dispatcher, all_to_all_bytes: Callable | None = None):
        self.dispatcher = dispatcher
        self.world, self.rank = int(dispatcher.world_size()), int(dispatcher.rank())
        if all_to_all_bytes is None:
            from tnd import _ep_ops
            all_to_all_bytes = _ep_ops.all_to_all_bytes
        self._a2a = all_to_all_bytes

    def all_to_all(self, send: torch.Tensor) -> torch.Tensor:
        if send.shape[0] != self.world:
            raise ValueError(f"all_to_all needs one segment per rank ({self.world}), "
                             f"got {send.shape[0]}")
        src = send.contiguous()
        sb = src.view(-1).view(torch.uint8)
        rb = torch.empty_like(sb)
        self._a2a(self.dispatcher, sb, rb)
        return rb.view(src.dtype).view(src.shape)


# ---------------------------------------------------------------------------
# The exchange
# ---------------------------------------------------------------------------

def table_server(shard: torch.Tensor, codec: RowCodec) -> Callable[[torch.Tensor], torch.Tensor]:
    """``serve`` for a dense row shard ``[part, width]``: encode the asked rows."""
    return lambda local: codec.encode(shard[local])


class RowShardExchange:
    """One row-sharded table, looked up from every rank. See the module docstring.

    ``serve(local_ids [k]) -> uint8 [k, row_bytes]`` reads this rank's rows (local
    indices) in the wire format; ``decode(uint8 [n, row_bytes]) -> [n, ...]`` turns
    wire rows into values. An id this rank never asked for an owner to serve is
    impossible by construction; an id outside ``[0, num_rows)`` decodes to zeros.
    """

    def __init__(self, transport, *, num_rows: int, part: int, capacity: int,
                 serve: Callable[[torch.Tensor], torch.Tensor],
                 decode: Callable[[torch.Tensor], torch.Tensor], row_bytes: int,
                 dedupe: bool = True):
        if not hasattr(transport, "all_to_all"):
            transport = ListTransport(transport)
        if part * transport.world < num_rows:
            raise ValueError(f"{transport.world} shards of {part} rows cannot hold {num_rows} rows")
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.t, self.num_rows, self.part = transport, int(num_rows), int(part)
        self.capacity, self.row_bytes, self.dedupe = int(capacity), int(row_bytes), dedupe
        self.lo = transport.rank * self.part
        self.serve, self.decode = serve, decode
        self.calls = 0
        # What the EP exchange ledger (`tnd._ep_ledger`) checks this lookup against
        # in a step's plan; the owner sets it (`EngramExchange`). None: not checked.
        self.ledger_unit = None

    def wire_bytes_per_call(self) -> int:
        """Bytes each rank sends per call: ids then rows, every segment full."""
        return self.t.world * self.capacity * (8 + self.row_bytes)

    def __call__(self, ids: torch.Tensor) -> torch.Tensor:
        W, C = self.t.world, self.capacity
        flat = ids.reshape(-1).long()
        n = flat.numel()
        if n > C:
            raise ValueError(f"{n} ids in one call exceed the exchange capacity {C}")
        dev = flat.device
        # Ids outside the table become the sentinel num_rows BEFORE sorting, so
        # owners stay non-decreasing (searchsorted below relies on it); they
        # belong to "rank W" (nobody) and decode to zeros.
        flat = torch.where((flat < 0) | (flat >= self.num_rows),
                           torch.full_like(flat, self.num_rows), flat)
        srt, order = torch.sort(flat)
        if self.dedupe and n:
            new = torch.ones(n, dtype=torch.bool, device=dev)
            new[1:] = srt[1:] != srt[:-1]
            uidx = torch.cumsum(new, 0) - 1
            uvals = torch.full((n,), self.num_rows, dtype=torch.long, device=dev)
            uvals.scatter_(0, uidx, srt)
        else:
            uidx, uvals = torch.arange(n, device=dev), srt
        # The sentinel (and unused unique slots) belongs to "rank W": nobody.
        owner = torch.where(uvals >= self.num_rows, torch.full_like(uvals, W),
                            torch.div(uvals, self.part, rounding_mode="floor").clamp_(max=W))
        first = torch.searchsorted(owner, torch.arange(W + 1, device=dev))
        pos = torch.arange(n, device=dev) - first[owner]
        dest = torch.where(owner < W, owner * C + pos, torch.full_like(owner, W * C))
        send_ids = torch.full((W * C + 1,), -1, dtype=torch.long, device=dev)
        send_ids.scatter_(0, dest, torch.where(owner < W, uvals, torch.full_like(uvals, -1)))

        # Both all-to-alls are one exchange for the ledger: open before the
        # first, closed after the second.
        _LEDGER.opened(self.ledger_unit)
        asked = self.t.all_to_all(send_ids[: W * C].view(W, C))                  # [W, C]
        local = torch.where(asked >= 0, asked - self.lo, torch.zeros_like(asked))
        wire = self.serve(local.reshape(-1))                                     # [W*C, row_bytes]
        if wire.shape != (W * C, self.row_bytes) or wire.dtype != torch.uint8:
            raise ValueError(f"serve returned {wire.dtype} {tuple(wire.shape)}, expected "
                             f"uint8 ({W * C}, {self.row_bytes})")
        got = self.t.all_to_all(wire.view(W, C, self.row_bytes)).reshape(W * C, self.row_bytes)
        _LEDGER.closed(self.ledger_unit)
        self.calls += 1

        el_u = torch.empty(n, dtype=torch.long, device=dev)
        el_u[order] = uidx
        o, p = owner[el_u], pos[el_u]
        ok = o < W
        rows = got[torch.where(ok, o * C + p, torch.zeros_like(o))]
        out = self.decode(rows)
        out = torch.where(ok.view(-1, *([1] * (out.dim() - 1))), out, torch.zeros_like(out))
        return out.reshape(*ids.shape, *out.shape[1:])

    def dummy(self, device=None) -> None:
        """This rank's part of a lookup it has no ids for: both all-to-alls."""
        self(torch.empty(0, dtype=torch.long, device=device))
