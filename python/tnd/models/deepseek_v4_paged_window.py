"""V4's window KV in a paged arena, addressed by the server's block table.

WHY THIS EXISTS. `tnd_serve` assumes a model is STATELESS: all history lives in
the paged cache, and each call is described entirely by `slot_mapping` (where
this call's tokens go) and `block_table` (where a sequence's tokens are). The
adapter previously kept V4's window ring as a per-sequence Python tensor keyed on
`block_table[i, 0]`, reset whenever `positions[0] == 0`.

That is incompatible with how the server actually calls a model. Measured from a
live server:

    [probe 6] tok=[671,6102,294,8760,344] pos=[0,1,2,3,4] np=1   <- real prompt
    [probe 7] tok=[1]                     pos=[0]         nd=1   <- dummy, pos 0

The server interleaves warmup and profiling calls at position 0 using the same
block ids. Each one triggered the reset and WIPED the live sequence's window, so
every decode step began with an empty ring and attended only the current token --
degenerate repetition from correctly-loaded weights.

There is no keying fix, because the identity simply is not in the arguments. The
model has to stop keeping state.

WHAT IS STORED WHERE. The arena is `[n_layers, num_blocks * block_size, width]`,
addressed by the SAME flat slot the runner computes:

    slot = block_id * block_size + offset

so writing is `pool[layer, slot_mapping] = kv` and reading position `p` of a
sequence is `block_table[p // block_size] * block_size + p % block_size`. The
sliding window is then just the last `window_size` positions, which needs no
ring and no wrap arithmetic: the position IS the address.
"""
from __future__ import annotations

import contextlib
import os

import torch

from tnd.fp_bits import e8m0_to_float32

from tnd.kv_growth import kv_full

__all__ = ["V4PagedWindow", "window_fp8_enabled", "FP8_WINDOW_BLOCK",
           "window_planes_requested", "window_planes_from_env", "plane_pool_bytes",
           "plane_state_bytes", "state_planes_engaged", "fused_ring_writers",
           "STATE_PLANES_ENV"]

#: Elements per E8M0 scale in the fp8 window, matching the reference's
#: `act_quant(kv[..., :-rd], 64)` on the KV latent.
FP8_WINDOW_BLOCK = 64


def window_planes_requested(env=None) -> bool:
    """`TND_V4_WINDOW_PLANES=1`: keep V4-Flash's window in planes (default off).

    A **plane** is the window K/V of one block, every layer. Only the blocks
    inside a running row's window, and the last block of a finished
    conversation, hold one. The C++ block manager hands them out
    (`BlockManager::sync_window_planes`); this store holds them.
    Part of the V4-Flash window planes.
    """
    env = os.environ if env is None else env
    return env.get("TND_V4_WINDOW_PLANES", "0") == "1"


def window_planes_from_env(env=None) -> tuple[int, int]:
    """``(planes, stages)`` as `tnd.serve._v4_window_planes` published them, or
    ``(0, 0)``: the flag is off, or nothing was published (no server is running
    the C++ half, so no plane table will ever arrive).

    ``planes`` (``TND_WINDOW_PLANES``) is the C++ engine's pool. ``stages``
    (``TND_V4_WINDOW_STAGE_PLANES``) are planes only the model hands out, one
    step at a time, for blocks a step writes that hold no plane."""
    env = os.environ if env is None else env
    if not window_planes_requested(env):
        return 0, 0
    planes = int(env.get("TND_WINDOW_PLANES", "0") or 0)
    if planes <= 0:
        return 0, 0
    stages = int(env.get("TND_V4_WINDOW_STAGE_PLANES", "0") or 0)
    if stages <= 0:
        raise ValueError(
            f"TND_V4_WINDOW_PLANES=1 with {planes} window planes but "
            f"TND_V4_WINDOW_STAGE_PLANES={stages}: a step that writes a block with no "
            f"plane would have nowhere to put its window. tnd.serve publishes both")
    return planes, stages


#: The one A/B override of W6 (V4 state at resume points):
#: ``TND_V4_STATE_PLANES=0`` keeps the compressor state in every block even when
#: `state_planes_engaged` would put it on the window planes. Not a setting: the
#: engine decides W6 itself, and `tnd.autoconfig_report` logs the variable as an
#: override when it is set.
STATE_PLANES_ENV = "TND_V4_STATE_PLANES"


def state_planes_engaged(window_planes: bool, env=None) -> tuple[bool, str]:
    """``(on, why)``: whether DeepSeek-V4's overlap (CSA) compressor state lives on
    the window planes (W6, V4 state at resume points) instead of in
    every block. ``why`` names the reason when off.

    On exactly when all three hold:

    1. window planes are on (``window_planes``). Under RDMA KV transfer they are
       off (`tnd.serve.v4_window_planes_auto`), so the state stays per block there;
    2. the A/B override `STATE_PLANES_ENV` is not ``0``;
    3. no fused compressor writer can run in this process. `compressor_prefill`
       and `compressor_feed` (`tnd.kernels.v4_compress_prefill`) address the ring
       by block id; teaching them the plane table is step S3, not landed. They run
       on CUDA with Triton unless ``TND_V4_FEED_FUSED=0`` and
       ``TND_V4_FUSED_PREFILL=0`` (or ``TND_V4_FUSED_PREFILL_COMP=0``). With W6 on
       only the torch writers run, and the fused decode step (`compressor_step`)
       reads the plane ids `V4PagedCompressor.plan` translated.

    The model (`V4ForCausalLM`) and auto-config's estimate
    (`v4_cache_spec_from_config`) both ask here, so the pool they price is the pool
    the model builds."""
    env = os.environ if env is None else env
    if not window_planes:
        return False, "window planes off"
    if env.get(STATE_PLANES_ENV, "1") == "0":
        return False, f"{STATE_PLANES_ENV}=0 (A/B override)"
    fused = fused_ring_writers()
    if fused:
        return False, (f"the fused compressor writers ({fused}) address the state by block id; "
                       f"their plane table is step S3, not landed")
    return True, ""


def fused_ring_writers() -> str:
    """The fused compressor writers that can run in this process and address the
    softmax ring by block id, as a comma list (empty: none can). CUDA and Triton
    present, and each one's own switch on."""
    if not torch.cuda.is_available():
        return ""
    from tnd.kernels.v4_compress_prefill import HAVE_TRITON, feed_fused_on
    if not HAVE_TRITON:
        return ""
    from tnd.kernels.v4_decode_fused import prefill_fused_on
    names = []
    if feed_fused_on():
        names.append("compressor_feed")
    if prefill_fused_on() and os.environ.get("TND_V4_FUSED_PREFILL_COMP", "1") == "1":
        names.append("compressor_prefill")
    return ", ".join(names)


def plane_state_bytes(state_lanes, block_size: int) -> int:
    """Bytes ONE plane holds of the compressor-state lanes ``state_lanes`` (the
    spec's ``planes`` lanes with ``ratio == 0``, `tnd.kv_spec.LaneSpec`): every
    layer's ``3 x coff`` fp32 rows. 322,560 B on V4-Flash (``state_r4`` 258,048 +
    ``index_state`` 64,512)."""
    return int(sum(ln.layers * ln.layer_block_bytes(block_size) for ln in state_lanes))


def plane_pool_bytes(planes: int, stages: int, block_size: int, n_rows: int,
                     row_bytes: int, lane=None, state_lanes=()) -> int:
    """Bytes of a plane store: ``(planes + stages) * block_size`` window rows plus
    the trash row, each ``n_rows`` layers of ``row_bytes``. ``lane``: the window's
    `tnd.kv_spec.LaneSpec`; in FP8 pages the store is ``planes + stages + 1``
    pages (the last the trash page) of ``n_rows`` layers each.

    ``state_lanes``: the compressor-state lanes on the planes (W6,
    `plane_state_bytes`): ``planes + stages + 1`` rows of them (the last the trash
    row) are added."""
    state = (int(planes) + int(stages) + 1) * plane_state_bytes(state_lanes, block_size)
    if lane is not None and lane.format == "fp8_page":
        return (int(planes) + int(stages) + 1) * int(n_rows) * lane.layer_block_bytes(block_size) + state
    return ((int(planes) + int(stages)) * int(block_size) + 1) * int(n_rows) * int(row_bytes) + state


def window_fp8_enabled(flag: bool | None = None) -> bool:
    """`TND_V4_WINDOW_FP8=1` stores the window arena as fp8.

    NOT `TND_V4_KV_FP8`, which is a different thing wearing a similar name: that
    one round-trips the compressor entries through fp8 and stores the result
    back in bf16 (`fp8_round_trip` returns `y.to(x.dtype)`), so it costs accuracy
    and speed and saves no memory. This flag changes what the arena IS.
    """
    if flag is not None:
        return bool(flag)
    return os.environ.get("TND_V4_WINDOW_FP8") == "1"


def _page_bytes(rows: int, width: int, rope: int) -> int:
    from tnd.kv_spec import fp8_page_bytes
    return fp8_page_bytes(rows, width, rope)


def _version(t: torch.Tensor):
    """``t._version``, or None for an inference tensor (``torch.inference_mode``), which
    keeps no version counter: inside one `V4PagedWindow.slot_memo` scope such a tensor
    is matched by its bytes alone (the forward writes no slots tensor in place)."""
    try:
        return t._version
    except RuntimeError:
        return None


class V4PagedWindow:
    """Per-layer window KV, indexed by the runner's flat slot addressing."""

    def __init__(self, n_layers: int, num_blocks: int, block_size: int,
                 width: int, device="cuda", dtype=torch.bfloat16,
                 fp8: bool | None = None, rope_dim: int = 0,
                 scale_block: int = FP8_WINDOW_BLOCK, space=None,
                 planes: int = 0, stage_planes: int = 0, page: bool = False):
        # ``space``: a `tnd.kv_growth.KvSpace` when the KV pool can grow; then
        # ``num_blocks - 1`` is its capacity and the last block is the trash
        # block (the growable KV pool).
        #
        # ``planes`` > 0: WINDOW PLANES.
        # The arenas hold ``planes + stage_planes`` blocks' worth of rows instead
        # of ``num_blocks``, and a token's window row lives in its block's PLANE:
        # ``b2p[block] * block_size + offset``. `bind_planes` fills ``b2p`` once
        # per step; `store_slots` applies it. The store does not grow with the
        # block pool, so ``space`` is not used for it.
        self.n_layers = n_layers
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.width = width
        self.planes = max(0, int(planes))
        self.stage_planes = max(0, int(stage_planes)) if self.planes else 0
        if self.planes:
            space = None
        n_store_blocks = (self.planes + self.stage_planes) if self.planes else num_blocks
        # ONE EXTRA SLOT AT THE END is a bin for invalid writes. A `-1` slot
        # means "this row has nothing to write", and filtering those out needed
        # `bool((slots >= 0).all())` -- a device->host read on every layer, 43
        # per decode step. Routing them to a slot nobody reads makes the write
        # unconditional. Clamping to 0 instead would race: slot 0 is a real
        # target for some other sequence.
        self.trash = n_store_blocks * block_size
        n_slots = n_store_blocks * block_size + 1
        # THE BLOCK -> PLANE MAP. One entry per block id (the trash block
        # included) plus a SINK at the end, where masked scatters land. It is
        # allocated here, before any CUDA-graph capture, and only ever updated in
        # place, so a captured step reads the map of the step it replays for.
        self.b2p = None
        self.stage_overflow = None
        if self.planes:
            self.b2p = torch.full((num_blocks + 1,), -1, dtype=torch.long, device=device)
            self.stage_overflow = torch.zeros((), dtype=torch.long, device=device)

        # FP8 STORAGE. The window is 81% of V4's KV bytes (5,632 KiB of the
        # 6.76 MiB a block costs on V4-Flash), so halving it is the one change
        # that materially raises how many sequences fit. Three arenas, because
        # the reference quantises the KV latent's NON-ROPE dims only
        # (`act_quant(kv[..., :-rd], 64)`): rotated dims carry position and are
        # left in bf16.
        #
        #   pool  [L, N, width - rope_dim]            float8_e4m3fn payload
        #   scale [L, N, (width - rope_dim) / block]  uint8 E8M0 exponent
        #   rope  [L, N, rope_dim]                    bfloat16, unquantised
        #
        # On V4-Flash that is 448 + 7 + 128 = 583 bytes a row against 1,024 in
        # bf16 -- 1.76x on the window, 1.54x on the whole KV budget.
        # FP8 PAGES (``page``, plan-2026-11-17 S2 lane 3): the window as FlashMLA's
        # V4 page, one page of ``block_size`` rows per block (or plane), plus one
        # trash page whose row 0 is ``self.trash``. ``pool`` is the uint8 page
        # tensor ``[n_layers, n_store_blocks + 1, page_bytes]`` and ``lane`` the
        # `tnd.kv_storage.Fp8PageLane` over it. Same values as the split fp8 form
        # (one quantiser), another layout.
        self.page = None
        if page:
            from tnd.kv_storage import Fp8PageLane
            self.fp8 = False
            self.rope_dim = int(rope_dim)
            self.scale_block = int(scale_block)
            self.dtype = dtype
            data = kv_full(space, (n_layers, n_store_blocks + 1,
                                   _page_bytes(block_size, width, self.rope_dim)),
                           1, torch.uint8, device)
            self.page = Fp8PageLane("window", n_layers, n_store_blocks + 1, block_size, width,
                                    rope=self.rope_dim, dtype=dtype, device=device, data=data)
            self.pool = data
            self.scale = self.rope = None
            return
        self.fp8 = window_fp8_enabled(fp8) and rope_dim < width
        self.rope_dim = int(rope_dim) if self.fp8 else 0
        self.scale_block = int(scale_block)
        self.dtype = dtype
        if not self.fp8:
            self.pool = kv_full(space, (n_layers, n_slots, width), 1, dtype, device,
                                unit=block_size)
            self.scale = self.rope = None
            return
        pay = width - self.rope_dim
        # A toy model narrower than one block is one block, as `_act_block` does
        # for activations; the real widths (448 non-rope dims) are multiples.
        if pay < self.scale_block:
            self.scale_block = pay
        if pay % self.scale_block:
            raise ValueError(
                f"the fp8 window quantises {pay} non-rope dims in blocks of "
                f"{self.scale_block}, which does not divide it; a partial block "
                f"would need a ragged scale row and the kernels index the scale "
                f"as `d // {self.scale_block}`")
        # ALLOCATED EAGERLY, all three. A tensor born inside a CUDA-graph
        # capture cannot be replayed, and the decode write runs inside one.
        self.pool = kv_full(space, (n_layers, n_slots, pay), 1, torch.float8_e4m3fn,
                            device, unit=block_size)
        self.scale = kv_full(space, (n_layers, n_slots, pay // self.scale_block), 1,
                             torch.uint8, device, fill=127, unit=block_size)
        self.rope = kv_full(space, (n_layers, n_slots, self.rope_dim), 1, dtype, device,
                            unit=block_size)

    @property
    def holds_fp8(self) -> bool:
        """The arena holds fp8 values (the split form or FP8 pages): a table the
        prompt attends must be rounded the same way (`round_trip`)."""
        return bool(self.fp8 or self.page is not None)

    def _page_load(self, layer: int, slots, reader: str) -> torch.Tensor:
        import sys
        from tnd.kv_storage import count_unpack
        s = torch.as_tensor(slots).long()
        count_unpack("window", reader or sys._getframe(2).f_code.co_name)
        bs = self.block_size
        return self.page.load(layer, s // bs, s % bs).reshape(*s.shape, self.width)

    def page_table(self, layer: int, rope: int = 0, dtype=None):
        """``(pages, rows_per_page, rope)`` when the split attention kernel reads this
        layer's window in place (`sparse_attn_2src` ``t1_page``; a slot is row ``slot %
        block_size`` of page ``slot // block_size``): FP8 pages on CUDA with Triton,
        and ``rope`` (the other table's, 0 = none) equal to the page's. Else None
        and the caller unpacks through `table_for` (the packed-lane read)."""
        lane = self.page
        if lane is None or not lane.data.is_cuda or lane.entries_per_block != self.block_size:
            return None
        if rope and int(rope) != lane.rope:
            return None
        if dtype is not None and dtype != torch.bfloat16:
            return None                 # the page tile decodes to bf16; the dot takes one dtype
        from tnd.kernels.v4_sparse_attn_split import HAVE_TRITON
        if not HAVE_TRITON:
            return None
        return lane.data[layer], lane.entries_per_block, lane.rope

    def table_for(self, layer: int, ids: torch.Tensor):
        """``(table, ids)`` for a kernel that reads window rows by slot: the arena
        and ``ids`` as they are; for FP8 pages the rows ``ids`` names, unpacked
        into a dense table, and ids into it (``-1`` kept)."""
        if self.page is None:
            return self.pool[layer], ids
        import sys
        flat = ids.reshape(-1).long()
        table = self._page_load(layer, flat.clamp(min=0), sys._getframe(1).f_code.co_name)
        compact = torch.arange(flat.numel(), device=flat.device).view(ids.shape)
        return table, torch.where(ids >= 0, compact, torch.full_like(compact, -1)).to(ids.dtype)

    def arenas(self):
        """Every tensor that holds window bytes -- for RDMA registration and
        for the byte accounting, so neither can forget the scale lane."""
        return [t for t in (self.pool, self.scale, self.rope) if t is not None]

    # ---- window planes -------------------------------------------------------

    def store_slots(self, slots: torch.Tensor) -> torch.Tensor:
        """Block-pool slots -> rows of this store.

        Without planes this returns ``slots`` itself: the default path does no
        work. With planes, slot ``b * bs + o`` moves to ``b2p[b] * bs + o``; a
        block with no plane this step goes to the trash row (in bounds, so a
        kernel gathering by it never faults), and ``-1`` stays ``-1``.
        """
        if not self.planes:
            return slots
        memo = getattr(self, "_slot_memo", None)
        if memo is not None:
            # By storage, not by object: each layer reshapes the step's slots
            # into a new view of the same bytes. The memo holds the view, so
            # those bytes cannot be freed and reused while the scope is open.
            mkey = (slots.data_ptr(), tuple(slots.shape), tuple(slots.stride()), slots.dtype)
            hit = memo.get(mkey)
            if hit is not None and hit[1] == _version(slots):
                return hit[2]
        bs = self.block_size
        s = slots.long()
        pos = s.clamp(min=0)
        p = self.b2p[(pos // bs).clamp(max=self.b2p.numel() - 1)]
        out = torch.where(p >= 0, p * bs + pos % bs, torch.full_like(s, self.trash))
        out = out.masked_fill(s < 0, -1)
        out = out if slots.dtype == torch.long else out.to(slots.dtype)
        if memo is not None:
            memo[mkey] = (slots, _version(slots), out)
        return out

    @contextlib.contextmanager
    def slot_memo(self):
        """Inside, `store_slots` maps a slots tensor once and hands the same result
        back for any view of the same bytes (pointer, shape, strides, dtype) while
        they are unchanged (same ``_version``; an inference tensor keeps no version
        counter, and the forward writes no slots tensor in place).

        Every layer of a decode step maps the step's ``slots`` through the same
        block -> plane map (`bind_planes` runs before the forward, never inside
        it), so the 43 layers ran the same 13 small kernels each: 0.8 ms of a
        100-row decode step on B300. `V4LayerStack.decode_step_paged` opens one
        memo per forward, so a result never outlives the forward (or graph
        capture) that computed it."""
        prev = getattr(self, "_slot_memo", None)
        if prev is None:
            self._slot_memo = {}
        try:
            yield
        finally:
            if prev is None:
                self._slot_memo = None

    def bind_planes(self, block_table, plane_table, slot_mapping=None) -> None:
        """Fill the block -> plane map for one step. Device work only.

        1. Every entry goes to -1.
        2. ``b2p[block_table[r, j]] = plane_table[r, j]`` where the plane is set.
           The C++ engine sends -1 past a row's end and for a block with no
           plane, so the block table's padding never lands.
        3. A STAGE for each block this step writes that holds no plane (the
           middle blocks of a long chunk). A run of tokens writing one block
           takes the next stage id, ``planes .. planes + stage_planes - 1``.
           With the C++ hold rule a step of ``T`` tokens needs at most
           ``T // block_size`` stages; a run that finds none writes to the
           trash row and adds one to ``stage_overflow``.

        ``plane_table`` None leaves every block without a plane: a probe or
        warm-up step's writes go to the trash row.
        """
        if not self.planes:
            raise ValueError("window planes: bind_planes on a store built without planes")
        b2p = self.b2p
        sink = b2p.numel() - 1
        b2p.fill_(-1)
        if plane_table is None:
            return
        dev = b2p.device
        bt = torch.as_tensor(block_table).to(dev).long()
        pt = torch.as_tensor(plane_table).to(dev).long()
        bt = bt.reshape(-1, bt.shape[-1])
        pt = pt.reshape(-1, pt.shape[-1])
        cols = min(bt.shape[1], pt.shape[1])
        bt, pt = bt[:, :cols].reshape(-1), pt[:, :cols].reshape(-1)
        has = (pt >= 0) & (bt >= 0) & (bt < sink)
        b2p.scatter_(0, torch.where(has, bt, sink), torch.where(has, pt, -1))
        if slot_mapping is not None and self.stage_planes:
            s = torch.as_tensor(slot_mapping).to(dev).reshape(-1).long()
            live = s >= 0
            blk = torch.where(live, s // self.block_size, torch.full_like(s, -1))
            first = torch.ones_like(live)
            first[1:] = blk[1:] != blk[:-1]
            safe = torch.where(live, blk.clamp(max=sink), torch.full_like(s, sink))
            need = live & first & (b2p[safe] < 0)
            ids = torch.cumsum(need.long(), 0) - 1 + self.planes
            over = need & (ids >= self.planes + self.stage_planes)
            self.stage_overflow += over.sum()
            ok = need & ~over
            b2p.scatter_(0, torch.where(ok, safe, sink), torch.where(ok, ids, -1))
        b2p[sink:].fill_(-1)

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.arenas())

    def dequant(self, pay: torch.Tensor, scale: torch.Tensor,
                rope: torch.Tensor) -> torch.Tensor:
        """(payload, E8M0 scale, rope tail) -> one bf16 ``[..., width]`` row."""
        B = self.scale_block
        lead = pay.shape[:-1]
        sc = e8m0_to_float32(scale).unsqueeze(-1)   # no NVRTC (tnd/fp_bits.py)
        y = (pay.float().reshape(*lead, -1, B) * sc).reshape(*lead, pay.shape[-1])
        return torch.cat([y.to(self.dtype), rope], dim=-1)

    def read_slots(self, layer: int, slots) -> torch.Tensor:
        """Values at ``slots``, always in ``self.dtype``.

        THE accessor for anything that wants window VALUES -- a probe, a test,
        a parity check. Indexing ``pool`` directly gives the fp8 payload with no
        exponents when the arena is quantised, and fp8 has no arithmetic: even
        ``.abs().sum()`` raises.
        """
        if self.page is not None:
            return self._page_load(layer, slots, "read_slots")
        if not self.fp8:
            return self.pool[layer, slots]
        # CPU torch 2.8 cannot index float8 (`index_cpu`): index the payload as bytes
        pay = self.pool[layer].view(torch.uint8)[slots].view(self.pool.dtype)
        return self.dequant(pay, self.scale[layer, slots], self.rope[layer, slots])

    def round_trip(self, kv: torch.Tensor) -> torch.Tensor:
        """``kv`` as the arena will hold it: quantised and read back.

        The torch prefill path attends its own kv table and separately writes it
        here. Both must see the same values, or a token is attended in bf16
        while it is in the prompt and in fp8 from the next step on.
        """
        if self.page is not None:
            from tnd.kv_storage import round_trip_rows
            flat = kv.reshape(-1, kv.shape[-1])
            return round_trip_rows("fp8_page", flat, rope=self.rope_dim).reshape(kv.shape)
        if not self.fp8:
            return kv
        q, sc, rope = self.quant(kv)
        return self.dequant(q, sc, rope).to(kv.dtype)

    def quant(self, kv: torch.Tensor):
        """A bf16 ``[..., width]`` row -> (fp8 payload, E8M0 scale, rope tail)."""
        from tnd.kernels.v4_fp8_linear import act_quant_fp8_torch
        rd = self.rope_dim
        q, s = act_quant_fp8_torch(kv[..., :kv.shape[-1] - rd], self.scale_block)
        return q, s, kv[..., kv.shape[-1] - rd:].to(self.dtype)

    def write(self, layer: int, slots: torch.Tensor, kv: torch.Tensor) -> None:
        """``kv`` ``[T, width]`` into the slots this call was given.

        A ``-1`` slot writes to the bin at the end of the arena instead of being
        filtered out, so this asks the host nothing.
        """
        if not slots.numel():
            return
        s = self.store_slots(slots).long()
        s = torch.where(s >= 0, s, torch.full_like(s, self.trash))
        if self.page is not None:
            bs = self.block_size
            self.page.store(layer, s // bs, s % bs, kv.reshape(-1, self.width).to(self.dtype))
            return
        if not self.fp8:
            self.pool[layer, s] = kv.to(self.pool.dtype)
            return
        q, sc, rope = self.quant(kv)
        self.pool[layer, s] = q
        self.scale[layer, s] = sc
        self.rope[layer, s] = rope

    def slots_for_positions(self, block_table_row: torch.Tensor,
                            positions: torch.Tensor,
                            max_pos: int | None = None) -> torch.Tensor:
        """Flat slots for a sequence's absolute token positions.

        The same arithmetic the runner uses to build `slot_mapping`, run
        backwards. A position past the sequence's block table would read another
        sequence's KV, so it is refused rather than clamped. ``max_pos`` is a
        host-side upper bound on ``positions``; given, the check runs on host
        ints instead of reading ``positions.max()`` back from the device.
        """
        blk = positions // self.block_size
        if max_pos is not None:
            if max_pos // self.block_size >= block_table_row.numel():
                raise IndexError(
                    f"position {max_pos} needs block index {max_pos // self.block_size} "
                    f"but the row has {block_table_row.numel()}; reading anyway would "
                    f"land in another sequence's KV")
        elif int(blk.max()) >= block_table_row.numel():
            raise IndexError(
                f"position {int(positions.max())} needs block index "
                f"{int(blk.max())} but the row has {block_table_row.numel()}; "
                f"reading anyway would land in another sequence's KV")
        slots = block_table_row[blk].long() * self.block_size + positions % self.block_size
        return self.store_slots(slots) if getattr(self, "planes", 0) else slots

    def slots_for_positions_batched(self, block_table: torch.Tensor,
                                    positions: torch.Tensor,
                                    graph_safe: bool = False) -> torch.Tensor:
        """Flat slots for a whole batch. ``positions`` ``[B, K]`` -> ``[B, K]``.

        A negative position is padding and comes back as ``-1``, which is the
        sentinel `sparse_attn` already treats as "attend nothing" -- so
        sequences of different history lengths need no separate mask.

        ``graph_safe=True`` (CUDA-graph capture) replaces the bounds-check
        device->host read with a clamp: out-of-bounds rows are padded rows
        masked off downstream, so clamping is value-preserving on the real
        rows and keeps the gather in-bounds.
        """
        pad = positions < 0
        p = positions.clamp(min=0)
        blk = p // self.block_size
        if graph_safe:
            blk = blk.clamp(max=block_table.shape[1] - 1)
        elif int(blk.max()) >= block_table.shape[1]:
            raise IndexError(
                f"position {int(p.max())} needs block index {int(blk.max())} "
                f"but the block table has {block_table.shape[1]} columns; "
                f"reading anyway would land in another sequence's KV")
        slots = (torch.gather(block_table.long(), 1, blk) * self.block_size
                 + p % self.block_size)
        # `getattr`: DeepSeek-V4.1's store borrows this method and has no planes
        # of this kind (`V41WindowStore.slots_for_positions_batched`).
        if getattr(self, "planes", 0):
            slots = self.store_slots(slots)
        return slots.masked_fill(pad, -1)

    def plan_window(self, block_table: torch.Tensor, positions: torch.Tensor,
                    window_size: int, graph_safe: bool = False):
        """Addressing for one decode step, computed ONCE for every layer.

        The window's geometry does not depend on the layer -- slots come from
        the block table and the positions, both the same for all 43 layers. It
        was being rebuilt per layer, and each rebuild cost a device->host sync
        for the bounds check. 41 layers x ~10 syncs is ~400 pipeline drains per
        step, on a path measured launch-bound (652 ms CPU against 180 ms CUDA).

        Returns ``(slots [B, K], valid [B, K])``; ``-1`` marks padding.

        ``K`` is the STATIC ``window_size``, never the dynamic row width
        ``n.max()``: computing the latter is a device->host sync and makes the
        shape grow per step, both illegal inside a CUDA graph capture. Short
        sequences are padded by ``valid`` (and ``-1`` slots), so the gathered
        output is identical to the old per-step shape.
        """
        B = positions.shape[0]
        lo = (positions - window_size + 1).clamp(min=0)
        n = positions - lo + 1
        K = window_size                          # STATIC: window is always full-width
        j = torch.arange(K, device=positions.device).view(1, K)
        valid = j < n.view(B, 1)
        p = torch.where(valid, lo.view(B, 1) + j, torch.full_like(j, -1))
        return self.slots_for_positions_batched(block_table, p,
                                                graph_safe=graph_safe), valid

    def read_planned(self, layer: int, slots: torch.Tensor,
                     valid: torch.Tensor) -> torch.Tensor:
        """Gather one layer's window using a plan from :meth:`plan_window`.

        Always returns bf16, whatever the arena stores, so every torch consumer
        above this line is unchanged by the fp8 conversion.
        """
        idx = slots.clamp(min=0)
        if self.page is not None:
            kv = self._page_load(layer, idx, "read_planned")
            return kv * valid.unsqueeze(-1).to(kv.dtype)
        if not self.fp8:
            kv = self.pool[layer][idx]
            return kv * valid.unsqueeze(-1).to(kv.dtype)
        # An fp8 payload cannot be multiplied by the validity mask (no fp8
        # arithmetic), so dequantise first and mask in bf16.
        kv = self.dequant(self.pool[layer][idx], self.scale[layer][idx],
                          self.rope[layer][idx])
        return kv * valid.unsqueeze(-1).to(kv.dtype)

    def read_window_batched(self, layer: int, block_table: torch.Tensor,
                            positions: torch.Tensor, window_size: int):
        """The last ``window_size`` positions for every sequence at once.

        Args:
            block_table: ``[B, n_blocks]``
            positions: ``[B]`` -- each sequence's current absolute position.

        Returns:
            ``(kv [B, K, width], valid [B, K])`` where ``K`` is the longest
            window in the batch. Rows are LEFT-ALIGNED ascending by position and
            padded on the right; padded entries are zero and marked invalid.

        Sequences at different positions have different history lengths, which
        is the whole reason this pads rather than slices.
        """
        slots, valid = self.plan_window(block_table, positions, window_size)
        return self.read_planned(layer, slots, valid), valid

    def read_window(self, layer: int, block_table_row: torch.Tensor, pos: int,
                    window_size: int):
        """The last ``window_size`` positions up to and including ``pos``.

        Returns ``(kv [n, width], positions [n])``. No ring and no wrap: the
        position is the address, so "the last N tokens" is a slice.
        """
        lo = max(0, pos - window_size + 1)
        p = torch.arange(lo, pos + 1, device=self.pool.device)
        slots = self.slots_for_positions(block_table_row, p)
        if self.page is not None:
            return self._page_load(layer, slots, "read_window"), p
        if not self.fp8:
            return self.pool[layer, slots], p
        return self.dequant(self.pool[layer, slots], self.scale[layer, slots],
                            self.rope[layer, slots]), p
