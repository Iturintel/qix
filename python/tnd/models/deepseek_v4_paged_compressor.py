"""V4's KV compressor with no per-sequence state, addressed by block id.

WHAT COMPRESSION IS. Each group of `ratio` consecutive tokens becomes ONE cache
entry by a softmax-weighted sum, and the softmax runs independently for every
channel:

    entry_j = sum_over_window( kv * softmax(score + ape) )

where `kv = wkv_c(x)` and `score = wgate(x)`. CSA (ratio 4) overlaps: those
projections are twice as wide (`coff = 2`) and entry j pools 2*ratio slots --
window j-1's tokens contribute their FIRST half dims, window j's their SECOND
half. HCA (ratio 128) is a plain window, `coff = 1`.

WHY THIS MODULE EXISTS. Decode sees one token at a time, so an entry can only be
emitted every `ratio` steps, and between emissions the window has to live
somewhere. `CompressorState` keeps it in a per-sequence Python tensor. That is
incompatible with how `tnd_serve` calls a model: the server interleaves warmup
calls at position 0 using the same block ids as live sequences, so any state
keyed on the sequence gets wiped mid-decode. `V4PagedWindow` already solved this
for the window KV by making the POSITION the address; this does the same for the
compressor.

WHY IT IS A RUNNING SOFTMAX AND NOT A BUFFER. Holding the tokens costs, per
token, across V4-Flash's 41 compressing layers:

    stage every token's kv and score        248.0 KiB
    stage the raw slots of the open windows  90.5 KiB
    running (m, l, acc) per open entry        2.9 KiB

against 8.33 KiB/token for the KV cache itself. Only the running form is
independent of the ratio -- HCA's window is 128 tokens, so buffering it is
80 KiB/token however cleverly it is arranged.

THE RECURRENCE is FlashAttention's, with the max per CHANNEL because V4's
softmax is per channel:

    m'  = max(m, score)
    a   = exp(m - m')
    l   = l * a + exp(score - m')
    acc = acc * a + kv * exp(score - m')
    entry = acc / l                            # on close

Two things make this EXACTLY the batch form, not an approximation:

  * The `-inf` fill disappears. `overlap_transform` fills window 0's absent
    predecessor with `-inf` so softmax gives it zero weight. Here an absent slot
    simply never contributes -- same result, no sentinel to get wrong.
  * At most `coff` entries are open at once. A token at position p contributes to
    entry `p // ratio` (second-half dims) and, when overlapping, to entry
    `p // ratio + 1` (first-half dims). Entry j opens when window j-1 starts and
    closes when window j ends, so a ring of `coff` accumulators per block is
    enough: with coff=2, entry j+2 opens at the very position where entry j
    closes, and j closes first.

THE ADDRESSING. `V4PagedKVCache` already requires `block_size % max_ratio == 0`,
so a compression window never straddles a block and entry j belongs to exactly
one block. Both the accumulator and the finished entry are addressed by that
block:

    accum[layer_row, block_id, j % coff]                -> (m, l, acc)
    pool [layer_row, block_id, j % entries_per_block]   -> the entry

Nothing is keyed on a sequence -- except the HCA accumulators of a server.

THE HCA RING PER REQUEST (``ring_slots``). An HCA window is at most one block
wide (`ratio` divides `block_size`), so at every block end its entry has
closed and nothing is open: a per-block HCA ring is `coff` empty accumulators
in every block (960 B/token on V4-Flash). Built with ``ring_slots``, an HCA
compressor keeps the one open entry of a sequence in that request's SLOT
instead -- the engine's per-request index, stable for the request's lifetime
and never shared by two live requests:

    accum[layer_row, 2 * slot + bank, 0]                -> (m, l, acc)

Each slot has two banks: bank 0 holds the accumulator, bank 1 is the read copy
the batched prefill feed takes inside a step (`compressor_feed`). The code
below still addresses the ring by block id: `ring_of` maps a block to the ring
address of the request writing it, bound once per step (`ring_bind`) before
any forward or graph replay, so a captured graph replays with the step's
addresses and no per-row slot travels through the forward.
A block is written by one live request only: the scheduler attaches a cached
block to a request only before its cut, and a block the request recomputes is
its own, so no two rows of a step bind one block. A block no step bound maps
to the trash slot. Without
``ring_slots`` (a rig, a unit test, a caller with no request slots) the HCA
ring stays per block, exactly as the CSA ring always is.

THE CSA RING ON THE WINDOW PLANES (``plane_of``, W6 of
the V4 state-at-resume-points work). A CSA ring is
read again only at the block where a later request's prefix hit ends, and the
scheduler resumes only at a block that still has its window plane
(`BlockManager::resume_advance`). So with window planes on, an overlap
compressor keeps its ring on the PLANE of each block instead of in every block:

    accum[layer_row, b2p[block_id], j % coff]           -> (m, l, acc)

``plane_of`` is the window store's block -> plane map (`V4PagedWindow.b2p`),
bound once per step before any forward or replay; `_ra` translates every ring
access through it, and a block with no plane this step addresses the trash
row. The carry between blocks stays (two planes, one copy). The entries stay
per block. On V4-Flash this takes 2,520 B a token out of the block pool.

THE INDEXER LANE. A CSA (ratio-4) layer's lightning indexer has its OWN
compressor at index_head_dim, and its per-entry keys must persist or no one
can score closed blocks past index_topk. ``require_indexer_lane`` hangs a
second V4PagedCompressor off the ratio-4 arena at that width: same blocks,
same entries, same plan -- only the width differs -- so the write points and
read paths reuse every method below unchanged. When the KV cache owns the
budgeted ("index", 4) pool it is handed in at construction
(``indexer_entries=``) and the lane is EAGER: allocation happens with the
cache, so a captured CUDA graph can replay the writes and the cache's
budget counts the bytes. Without it the lane is created lazily on first
write -- fine for standalone rigs, wrong for a captured, auto-sized server.
"""
from __future__ import annotations

import os

import torch

from tnd.kernels.v4_compress import coff_for_ratio, compress_prefill, is_overlap_ratio
from tnd.kv_growth import kv_full

__all__ = ["V4PagedCompressor"]

_NEG_INF = float("-inf")


# TND_V4_FEED_LOG=1: count which `feed_chunk` form each call took and print the
# running totals every 200 calls -- the measurement plan-2026-10-11 Phase A(a)
# asks for (did a shared step's chunks fall back to the serial loop?). Off by
# default; one dict update per call when on.
_FEED_LOG = os.environ.get("TND_V4_FEED_LOG", "0") == "1"
_FEED_COUNTS = {"batched": 0, "serial": 0, "unaligned": 0}


def _note_feed_path(batched: bool, start_pos: int, s: int, ratio: int) -> None:
    _FEED_COUNTS["batched" if batched else "serial"] += 1
    if start_pos % ratio:
        _FEED_COUNTS["unaligned"] += 1
    n = _FEED_COUNTS["batched"] + _FEED_COUNTS["serial"]
    if n % 200 == 0:
        print(f"[TND-V4-FEED] calls={n} batched={_FEED_COUNTS['batched']} "
              f"serial={_FEED_COUNTS['serial']} unaligned_starts={_FEED_COUNTS['unaligned']} "
              f"last start_pos={start_pos} s={s} ratio={ratio}", flush=True)


def _chunk_feed_batched_on() -> bool:
    """`V4PagedCompressor.feed_chunk` takes its batched form unless
    ``TND_V4_CHUNK_FEED_BATCHED=0`` (the serial reference)."""
    return os.environ.get("TND_V4_CHUNK_FEED_BATCHED", "1") != "0"


def plan_rows(plan: dict, lo: int, hi: int) -> dict:
    """Rows ``lo:hi`` of a plan from `V4PagedCompressor.plan`: every tensor in it
    is row-major over the step's rows, the two host ints are shared, and so is
    the ``mark_once`` list itself (`_mark_indexer_keyed_planned`)."""
    return {k: (v[lo:hi] if torch.is_tensor(v) else v) for k, v in plan.items()}


class _PackedEntries:
    """``V4PagedCompressor.entries`` of a lane stored in a compact format
    (`tnd.kv_storage`, plan-2026-11-17 S2): the torch writers and readers keep
    indexing ``entries[layer, blocks, offsets]``, and this object packs on
    assignment (`store`) and unpacks on read (`load`, counted in
    `tnd.kv_storage.UNPACKS` under the reading function's name). Kernels never
    see it: they take the pages (`V4PagedCompressor.packed.data`)."""

    def __init__(self, lane):
        self.lane = lane
        self.shape = (lane.layers, lane.num_blocks, lane.entries_per_block, lane.width)
        self.dtype = lane.dtype
        self.device = lane.data.device

    @staticmethod
    def _addr(idx):
        if not (isinstance(idx, tuple) and len(idx) == 3):
            raise TypeError("a packed lane is indexed as entries[layer, blocks, offsets]; "
                            "read whole layers through the lane's load")
        layer, b, e = idx
        b = torch.as_tensor(b)
        e = torch.as_tensor(e, device=b.device)
        b, e = torch.broadcast_tensors(b, e)
        return int(layer), b, e

    def __getitem__(self, idx):
        import sys
        from tnd.kv_storage import count_unpack
        if not (isinstance(idx, tuple) and len(idx) == 3):
            # [layers, blocks] slices: the raw page BYTES of those blocks (state
            # snapshots and comparisons); values come only from (layer, block, entry)
            return self.lane.data[idx]
        layer, b, e = self._addr(idx)
        count_unpack(self.lane.name, sys._getframe(1).f_code.co_name)
        return self.lane.load(layer, b, e).reshape(*b.shape, self.lane.width)

    def __setitem__(self, idx, values):
        layer, b, e = self._addr(idx)
        v = torch.as_tensor(values)
        if v.dim() < 2 or v.shape[:-1] != b.shape:
            v = v.expand(*b.shape, self.lane.width)
        self.lane.store(layer, b, e, v.reshape(-1, self.lane.width))

    def clone(self):
        """The pages' bytes (a state snapshot)."""
        return self.lane.data.clone()

    def copy_(self, src):
        """Restore a snapshot taken with `clone` (page bytes)."""
        self.lane.data.copy_(src)
        return self

    def new_zeros(self, shape):
        return torch.zeros(shape, dtype=self.dtype, device=self.device)

    def is_contiguous(self) -> bool:
        return True

    def numel(self) -> int:
        return self.lane.data.numel()

    def element_size(self) -> int:
        return 1

    def data_ptr(self) -> int:
        return self.lane.data.data_ptr()


class _PackedFlat:
    """``entries_flat(layer)`` of a packed lane: indexing by flat ids unpacks.

    An MXFP4 lane is also readable IN PLACE: ``mx4_pages`` (one layer's pages,
    ``[num_blocks, P * (width/2 + width/32)]`` uint8) and ``entries_per_block``
    are what the gathered score kernel (`tnd.kernels.v4_index_score.
    index_score_gathered`) takes instead of a bf16 table
    (the packed-lane read). ``mx4_pages`` is None for other formats."""

    def __init__(self, lane, layer: int):
        self.lane, self.layer = lane, int(layer)
        self.shape = (lane.num_blocks * lane.entries_per_block, lane.width)
        self.dtype = lane.dtype
        self.entries_per_block = lane.entries_per_block
        self.mx4_pages = lane.data[self.layer] if lane.format == "mxfp4" else None
        self.is_cuda = lane.data.is_cuda

    def __getitem__(self, ids):
        import sys
        from tnd.kv_storage import count_unpack
        ids = torch.as_tensor(ids).long()
        P = self.lane.entries_per_block
        count_unpack(self.lane.name, sys._getframe(1).f_code.co_name)
        if self.mx4_pages is not None and self.is_cuda and self.dtype == torch.bfloat16:
            # one Triton launch with no temporaries, the bits of the torch unpack
            # (`Mxfp4Lane.load`): 0.014 ms against 1.36 ms for 50,000 keys on an RTX
            # 5080 (packed-lane read measurement)
            from tnd.kernels.v4_index_score import _HAS_TRITON, mx4_gather
            if _HAS_TRITON:
                return mx4_gather(self.mx4_pages, ids, P, self.lane.width).reshape(
                    *ids.shape, self.lane.width)
        return self.lane.load(self.layer, ids // P, ids % P).reshape(*ids.shape, self.lane.width)


class V4PagedCompressor:
    """Running compressor state for the layers at one ratio.

    Args:
        n_layers: how many layers sit at this ratio.
        num_blocks: logical blocks in the arena -- the same id space the window
            and the entry pools use.
        block_size: tokens per logical block. Must be a multiple of ``ratio``.
        ratio: 4 (CSA) or 128 (HCA).
        width: cache entry width (512 on both V4 variants).
        indexer_entries: the KV cache's budgeted ("index", 4) pool, when the
            cache owns it. The indexer lane is then created EAGERLY over this
            very tensor -- one arena, counted by the cache's budget, allocated
            before any forward so a captured CUDA graph can replay the writes.
            None keeps the lane lazy: created on first write with its own
            tensor.
    """

    def __init__(self, n_layers: int, num_blocks: int, block_size: int,
                 ratio: int, width: int, device="cuda",
                 dtype: torch.dtype = torch.float32,
                 entries: torch.Tensor | None = None,
                 entry_dtype: torch.dtype = torch.bfloat16,
                 kmax_comp: int = 0,
                 indexer_entries: torch.Tensor | None = None,
                 space=None, ring_slots: int | None = None,
                 packed=None, indexer_format: str = "native",
                 entry_format: str = "native", rope_dim: int = 0,
                 plane_of: torch.Tensor | None = None, plane_rows: int = 0):
        # ``space``: a `tnd.kv_growth.KvSpace` when the KV pool can grow; the
        # ring state then maps only the blocks the pool has
        # (the growable KV pool).
        #
        # ``plane_of`` / ``plane_rows`` (W6, see THE CSA RING ON THE WINDOW PLANES
        # in the module docstring): the window store's block -> plane map
        # (`V4PagedWindow.b2p`) and its plane count (planes + stages). The ring
        # then has ``plane_rows + 1`` rows, the last the trash row.
        if ratio <= 0:
            raise ValueError(
                f"ratio must be positive, got {ratio}; an uncompressed layer "
                f"has no compressor and must not be given one")
        if block_size % ratio:
            raise ValueError(
                f"block_size={block_size} is not a multiple of ratio={ratio}, "
                f"so a compression window would straddle two blocks and the "
                f"entry would have no single block to live in. V4PagedKVCache "
                f"enforces the same rule for the entry pools.")
        self.n_layers = n_layers
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.ratio = ratio
        self.width = width
        self.overlap = is_overlap_ratio(ratio)
        self.coff = coff_for_ratio(ratio)
        self.entries_per_block = block_size // ratio
        self.device = device
        self.dtype = dtype
        self.space = space
        # CUDA-graph capture needs STATIC shapes, so the compressed-entry
        # gather is padded to this many slots every step (0 = legacy dynamic
        # sizing). The runner passes index_topk (512 on V4-Flash); entries
        # past n_comp are gathered from block 0 and masked off by ent_valid.
        self.kmax_comp = kmax_comp

        # The ring is `coff` deep because that is how many entries can be open.
        # `ring_of` (THE HCA RING PER REQUEST): block id -> ring address, None
        # when the ring is per block. The last slot is the trash slot: every
        # block starts there, and so do the rows nobody bound.
        self.ring_of = None
        self.plane_of = None
        self.state_faults = None
        if plane_of is not None:
            if not self.overlap or ring_slots:
                raise ValueError(
                    f"the ring on window planes is for an overlap (CSA) compressor, not "
                    f"ratio {ratio}: an HCA entry closes on its block's last token, so "
                    f"nothing is open at a block end (its state is per request)")
            if int(plane_rows) <= 0:
                raise ValueError(f"the ring on window planes needs plane_rows > 0, got {plane_rows}")
            if plane_of.numel() < num_blocks:
                raise ValueError(f"the block -> plane map has {plane_of.numel()} entries for "
                                 f"{num_blocks} blocks")
            shape = (n_layers, int(plane_rows) + 1, self.coff, width)
            self.m = torch.full(shape, _NEG_INF, dtype=dtype, device=device)
            self.l = torch.zeros(shape, dtype=dtype, device=device)
            self.acc = torch.zeros(shape, dtype=dtype, device=device)
            self.ring_trash = int(plane_rows)
            self.plane_of = plane_of
            # rows of a step whose carry source has no plane (`plan`): added on the
            # device by a graph-safe plan, read by the caller like `select_faults`.
            # Allocated here, before any capture, so a graph adds into a fixed address.
            # Allocated outside inference_mode so .zero_() outside inference_mode
            # (e.g. teardown/reset after a warm step) is always valid.
            with torch.inference_mode(False):
                self.state_faults = torch.zeros((), dtype=torch.long, device=device)
        elif ring_slots:
            if self.overlap:
                raise ValueError(
                    f"a per-request ring exists only for a non-overlap (HCA) "
                    f"compressor, not ratio {ratio}: a CSA entry straddles the "
                    f"block end, so its open state is read from the block")
            n_ring = 2 * int(ring_slots)
            shape = (n_layers, n_ring, self.coff, width)
            self.m = torch.full(shape, _NEG_INF, dtype=dtype, device=device)
            self.l = torch.zeros(shape, dtype=dtype, device=device)
            self.acc = torch.zeros(shape, dtype=dtype, device=device)
            self.ring_trash = n_ring - 2
            self.ring_of = torch.full((num_blocks,), self.ring_trash,
                                      dtype=torch.long, device=device)
        else:
            shape = (n_layers, num_blocks, self.coff, width)
            self.m = kv_full(space, shape, 1, dtype, device, fill=_NEG_INF)
            self.l = kv_full(space, shape, 1, dtype, device)
            self.acc = kv_full(space, shape, 1, dtype, device)

        # FINISHED entries. Passed in when `V4PagedKVCache` already owns the
        # pool for this ratio, so there is one arena rather than two that can
        # disagree. What is stored is post-norm and post-RoPE -- exactly what
        # the stateful path put in its cache -- so a read needs no extra work.
        # A PACKED LANE (`packed`, a `tnd.kv_storage` lane; plan-2026-11-17 S2): the
        # entries live only in the lane's pages, ``entries`` is the `_PackedEntries`
        # view over them, and ``mx4`` names the same pages (the indexer keys in
        # MXFP4 are what the DeepGEMM decode score reads in place).
        if packed is None and entry_format != "native" and entries is None:
            # a self-allocated arena in a compact format (a rig; the server's comes
            # from the cache)
            from tnd.kv_storage import lane_for
            packed = lane_for(entry_format, f"entries_r{ratio}", n_layers, num_blocks,
                              block_size // ratio, width, dtype=entry_dtype, device=device,
                              rope=rope_dim)
        self.packed = packed
        self.indexer_format = indexer_format
        if packed is not None:
            entries = _PackedEntries(packed)
        elif entries is None:
            entries = kv_full(space, (n_layers, num_blocks, self.entries_per_block, width),
                              1, entry_dtype, device)
        exp = (n_layers, num_blocks, self.entries_per_block, width)
        if tuple(entries.shape) != exp:
            raise ValueError(
                f"entry pool is {tuple(entries.shape)}, expected {exp} for "
                f"{n_layers} layers at ratio {ratio} over {num_blocks} blocks")
        self.entries = entries
        # MXFP4 COPIES of the entries (`tnd.kernels.v4_index_dg`), ``[n_layers,
        # num_blocks, entries_per_block * 68]`` uint8: on the indexer lane only, bound
        # by the runner to the KV cache's ``index_mx4_pool`` when the DeepGEMM decode
        # score is on. None everywhere else; then nothing below packs.
        self.mx4: torch.Tensor | None = (packed.data if packed is not None
                                         and packed.format == "mxfp4" else None)
        # SHADOW ACCUMULATORS for speculative decoding (`alloc_shadow`): the
        # arena's [layer, slot, coff, W] layout indexed by a per-SEQUENCE slot
        # instead of a block. None until a spec-decoding runner asks for them.
        self.shadow_m = self.shadow_l = self.shadow_acc = None

        # THE INDEXER LANE. CSA (overlap) layers persist one lightning-indexer
        # key per closed entry -- the indexer's own compressor output at
        # index_head_dim -- so suffix prefill and decode can SCORE the whole
        # closed history instead of attending its oldest index_topk entries.
        # The lane is a full V4PagedCompressor at the indexer's width: the
        # block/entry/ring addressing, the online softmax and the per-step
        # plan are all width-independent, so a second instance reuses them
        # verbatim.
        #
        # Two storage modes. ``indexer_entries`` given: the lane is created
        # EAGERLY over the KV cache's budgeted ("index", 4) pool -- the lane's
        # `entries` IS that tensor, so there is one arena, the cache's
        # bytes_per_token/pool_bytes already count it, and the allocation
        # predates any forward (CUDA-graph-safe). Not given: the lane is
        # created lazily on first write with its own tensor -- the standalone
        # rig mode, sized from this compressor's geometry.
        if indexer_entries is not None:
            if not self.overlap:
                raise ValueError(
                    f"an indexer lane exists only on an overlap (CSA, "
                    f"ratio-4) compressor, not ratio {self.ratio}; an HCA "
                    f"layer has no lightning indexer to persist keys for")
            # kmax_comp=0 ON PURPOSE (see `require_indexer_lane`).
            # ``indexer_entries`` is a tensor (native keys) or a `tnd.kv_storage`
            # lane (keys in a compact format, e.g. the cache's MXFP4 pages).
            is_lane = not isinstance(indexer_entries, torch.Tensor)
            self._indexer_lane: V4PagedCompressor | None = V4PagedCompressor(
                self.n_layers, self.num_blocks, self.block_size, self.ratio,
                int(indexer_entries.width if is_lane else indexer_entries.shape[-1]),
                device=self.device, dtype=self.dtype,
                entries=None if is_lane else indexer_entries,
                entry_dtype=indexer_entries.dtype, kmax_comp=0, space=space,
                packed=indexer_entries if is_lane else None,
                plane_of=self.plane_of, plane_rows=self._plane_rows)
        else:
            self._indexer_lane = None

        # PER-BLOCK KEY COVERAGE. The old signal was one process-global counter
        # (`_indexer_writes`), so once ANY sequence's write path had run, every
        # sequence looked keyed -- a later request whose prefix blocks were
        # injected WITHOUT the indexer write path then scored unkeyed arena
        # rows silently. Coverage is per ARENA BLOCK instead: the write path
        # marks the logical blocks it stores indexer keys into, and the read
        # guard asks whether every CLOSED block a sequence is about to score is
        # marked. Each object keeps its OWN `_indexer_keyed`, which is what
        # keeps the lane's coverage distinct from this compressor's KV writes;
        # the read guard consults the LANE's, via `indexer_coverage`.
        #
        # NO BLOCK-FREE HOOK. The compressor never learns that a block was
        # freed and handed to another sequence -- block reuse is the KV cache's
        # job. Safety does NOT rest on any clear-on-reuse: every write is
        # content-addressed (a block's ring slot for the entry opened at that
        # block's end is a pure function of that block's own tokens, seeded
        # before any read that consumes it; a reused block's rows are
        # overwritten by the same deterministic math before any reader touches
        # them). For the indexer bit specifically: a prefix-cache HIT implies
        # the producer wrote the same content into the same content-addressed
        # block id, so a stale True is the TRUE state for that content.
        self._indexer_keyed = torch.zeros(
            self.num_blocks, dtype=torch.bool, device=self.device)
        # [unkeyed blocks scored, rows past the static width], accumulated by
        # captured selecting steps (`note_select_faults`). Allocated here, before
        # any capture, so a graph adds into a fixed address.
        with torch.inference_mode(False):
            self.select_faults = torch.zeros(2, dtype=torch.int64, device=self.device)

    def require_indexer_lane(self, width: int) -> "V4PagedCompressor":
        """The indexer lane, for the write path. See ``__init__``.

        ``width`` is the indexer's ``index_head_dim`` (128 on V4). Every CSA
        layer of a model shares it, so a later caller asking for a different
        width is a bug, not a new lane.

        With a cache-owned pool the lane already exists and this call only
        checks the width; without one the lane is created here, lazily, with
        its own tensor. Lane EXISTENCE is not the read-side guard -- a
        cache-owned lane is allocated eagerly, before any key is written. The
        guard is per-block coverage (``indexer_coverage``), recorded by the
        lane as it stores entries.
        """
        width = int(width)
        if self._indexer_lane is None:
            # kmax_comp=0: the lane's per-step entry gather is DYNAMIC -- the
            # indexer must see EVERY closed entry to pick the top index_topk,
            # so its `plan` grows with the context (a host int, eager only).
            # The ATTENTION arena's gather is the static one (kmax_comp =
            # index_topk): it takes the 512 ids the indexer selected.
            packed = None
            if self.indexer_format != "native":
                from tnd.kv_storage import lane_for
                packed = lane_for(self.indexer_format, "index_keys", self.n_layers,
                                  self.num_blocks, self.entries_per_block, width,
                                  dtype=self.entries.dtype, device=self.device)
            self._indexer_lane = V4PagedCompressor(
                self.n_layers, self.num_blocks, self.block_size, self.ratio,
                width, device=self.device, dtype=self.dtype,
                entry_dtype=self.entries.dtype, kmax_comp=0, space=self.space,
                packed=packed, plane_of=self.plane_of, plane_rows=self._plane_rows)
            self._indexer_lane.trash_block = self.trash_block
        elif self._indexer_lane.width != width:
            raise ValueError(
                f"the indexer lane exists at width {self._indexer_lane.width} "
                f"but a layer asked for {width}; a model's CSA layers share "
                f"one index_head_dim")
        return self._indexer_lane

    @property
    def indexer_lane(self) -> "V4PagedCompressor | None":
        """The indexer lane, or None when it is lazy and no write ran yet.

        None is reachable only on the lazy path (no cache-owned pool). A
        cache-owned lane exists from CONSTRUCTION, possibly unwritten -- so
        read paths must gate on per-block coverage (``indexer_coverage``), not
        on this being non-None, or an empty arena would score garbage silently.
        """
        return self._indexer_lane

    @property
    def indexer_keys_persisted(self) -> bool:
        """True once THIS compressor has stored an entry in any block.

        On the indexer lane this says "indexer keys exist somewhere". The
        read-side guard no longer uses it: a single global bool cannot say
        WHICH sequence's blocks are keyed, so a read consults
        ``indexer_coverage`` on the lane instead.
        """
        return bool(self._indexer_keyed.any())

    def keyed(self, block_ids: torch.Tensor) -> torch.Tensor:
        """Per-block bool: True where THIS arena has stored an entry into that
        logical block (``_mark_indexer_keyed``). On the indexer lane this is
        the coverage the read guard consults; `indexer_coverage` on the KV
        compressor delegates here."""
        return self._indexer_keyed[block_ids.long()]

    def keyed_bytes(self) -> torch.Tensor:
        """The per-block coverage bits `keyed` reads, as a uint8 VIEW of the same
        memory (bool and uint8 are both one byte). The fused chunk feed
        (`kernels/v4_compress_prefill.compressor_feed`) stores 1 through it for
        every block it stores an entry into, inside the same launch, so the
        coverage needs no extra kernel and no host read."""
        return self._indexer_keyed.view(torch.uint8)

    def indexer_coverage(self, block_ids: torch.Tensor) -> torch.Tensor:
        """Per-block bool: True where that logical block's indexer keys were
        persisted.

        The read-side guard for an already-closed history: index the LANE's
        coverage by the destination blocks of the entries about to be scored
        (``V4PagedCompressor.entry_block`` addressing). False for every block
        while no lane exists -- the lazy path before the first write -- which
        is the loud-boundary signal. The decode-side guard memoizes its
        missing-count in the shared per-step plan (one host read per step, not
        one per CSA layer); this method itself is pure device indexing.
        """
        lane = self._indexer_lane
        if lane is None:
            return torch.zeros_like(block_ids, dtype=torch.bool)
        return lane.keyed(block_ids)

    @property
    def indexer_entries(self) -> torch.Tensor | None:
        """The persisted indexer-key arena, ``[n_layers, num_blocks,
        entries_per_block, index_head_dim]`` with the same (block, entry)
        addressing as ``entries`` -- or None while no lane exists (the lazy
        path before the first write). When the KV cache owns the pool this IS
        the cache's tensor, not a copy."""
        return None if self._indexer_lane is None else self._indexer_lane.entries

    def nbytes(self) -> int:
        """The ACCUMULATORS only -- the entry pool is sized by the KV cache."""
        n = 3 * self.m.numel() * self.m.element_size()
        if self._indexer_lane is not None:
            n += self._indexer_lane.nbytes()
        return n

    # ---- addressing ---------------------------------------------------------

    def alloc_shadow(self, n_slots: int | None = None) -> None:
        """One [coff, W] fp32 (m, l, acc) row per layer and per-sequence slot.

        WHY. A speculative verify step feeds two tokens of one sequence, the
        second a DRAFT. If the draft is rejected the second token's update to
        the open accumulators has to be undone, and pooled softmax accumulators
        cannot be un-updated. So group 0 of every step (the token that IS
        committed) stores its post-update (m, l, acc) here, and when the
        previous step's second row was rejected, group 0 of the next step
        loads from here instead of from the arena. The window slot, the closed
        entry's slot and the block carry need no rollback: each is rewritten
        at the same address by the corrected token.

        ``n_slots`` is the SLOT SPACE the caller keys with. It used to default
        to ``num_blocks`` because a sequence's slot was its FIRST block id --
        unique among live sequences only while prefix caching is off, which is
        why MTP forced caching off. The runner now keys by the engine's
        per-request index, so the shadow is sized by that space (plus one trash
        slot) instead: correct under prefix caching, and far smaller --
        ~0.9 GiB at 2,049 blocks becomes a few MiB at 128 request slots.
        """
        n = int(n_slots or self.num_blocks)
        if self.plane_of is not None:
            # W6: the same rule as the per-request ring below. The fused step's
            # equal-shape check needs the ring's row count, so a slot space larger
            # than the plane store is refused (a server has 4 planes per row).
            rows = int(self.m.shape[1])
            if n > rows:
                raise ValueError(
                    f"alloc_shadow: {n} speculative slots but the ring on window planes has "
                    f"{rows} rows; the fused step needs the shadow in the ring's shape")
            n = rows
        elif self.ring_of is not None:
            # The fused step addresses the shadow with the ring's own strides,
            # so it takes the ring's shape; slot s uses row s.
            n = int(self.m.shape[1])
        shape = (self.n_layers, n, self.coff, self.width)
        self.shadow_m = torch.full(shape, _NEG_INF, device=self.m.device, dtype=self.dtype)
        self.shadow_l = torch.zeros(shape, device=self.m.device, dtype=self.dtype)
        self.shadow_acc = torch.zeros(shape, device=self.m.device, dtype=self.dtype)

    # ---- the per-request ring (HCA, `ring_slots`) --------------------------

    @property
    def _plane_rows(self) -> int:
        """Planes + stages of the ring on window planes (its trash row's index), or 0."""
        return int(self.ring_trash) if self.plane_of is not None else 0

    def _ra(self, block):
        """The ring address of ``block`` (an int or a tensor of block ids): the
        block itself for a per-block ring, else the address bound to it. On window
        planes (W6) that is the block's plane, and the trash row for a block with
        none this step."""
        if self.plane_of is not None:
            if torch.is_tensor(block):
                p = self.plane_of[block.long()]
                return torch.where(p >= 0, p, torch.full_like(p, self.ring_trash))
            p = int(self.plane_of[int(block)])
            return p if p >= 0 else self.ring_trash
        if self.ring_of is None:
            return block
        if torch.is_tensor(block):
            return self.ring_of[block.long()]
        return int(self.ring_of[block])

    def _has_plane(self, block: int) -> bool:
        """``block`` holds a window plane this step (always true off the planes)."""
        return self.plane_of is None or int(self.plane_of[int(block)]) >= 0

    def ring_bind(self, blocks: torch.Tensor, rings: torch.Tensor) -> None:
        """Point ``blocks`` ``[n]`` at ring addresses ``rings`` ``[n]`` until
        the next bind of those blocks."""
        self.ring_of.index_copy_(0, blocks.long(), rings.long())

    def ring_reset(self, rings: torch.Tensor) -> None:
        """Empty the accumulators at ring addresses ``rings`` ``[n]``, in
        every layer: what a request slot holds before its first token."""
        idx = rings.long()
        self.m.index_fill_(1, idx, _NEG_INF)
        self.l.index_fill_(1, idx, 0.0)
        self.acc.index_fill_(1, idx, 0.0)

    def entry_index(self, pos: int) -> int:
        """Which entry the token at ``pos`` belongs to."""
        return pos // self.ratio

    def entry_block(self, block_table_row: torch.Tensor, entry: int) -> int:
        """The block holding ``entry``, via the sequence's block table.

        An entry whose block is not yet in the row is refused rather than
        clamped: writing it into block 0 would corrupt whichever sequence owns
        that block.
        """
        bi = (entry * self.ratio) // self.block_size
        if bi >= block_table_row.numel():
            raise IndexError(
                f"entry {entry} (ratio {self.ratio}) needs block index {bi} but "
                f"the block table row has {block_table_row.numel()} entries; "
                f"the block for this entry has not been allocated yet")
        return int(block_table_row[bi])

    def token_block(self, block_table_row: torch.Tensor, pos: int) -> int:
        """The block holding the token at ``pos``.

        THE ACCUMULATOR RING IS ADDRESSED BY THIS, not by the entry's block.

        Entry j's own block would be the obvious choice and it does not work.
        With overlap, feeding window j opens entry j+1, and when window j is the
        last window of a block, entry j+1 lives in the NEXT block -- which the
        server has not allocated yet, because its first token has not been
        written. That happens every `block_size` tokens, so it is the common
        case, not an edge.

        Keying on the current token's block always resolves, and `carry_across`
        moves the open accumulators when the block changes. At the moment an
        entry CLOSES the two agree anyway: entry j closes on the last token of
        window j, and `ratio` divides `block_size`, so that token sits in
        entry j's own block.
        """
        bi = pos // self.block_size
        if bi >= block_table_row.numel():
            raise IndexError(
                f"position {pos} needs block index {bi} but the block table row "
                f"has {block_table_row.numel()} entries")
        return int(block_table_row[bi])

    def entry_offset(self, entry: int) -> int:
        """Where the entry sits inside its block's entry pool."""
        return entry % self.entries_per_block

    # ---- the recurrence -----------------------------------------------------

    def reset_slot(self, layer_row: int, block: int, entry: int) -> None:
        """Open a fresh accumulator for ``entry``.

        `m = -inf`, `l = 0`, `acc = 0` is the empty softmax: the first
        contribution takes weight 1, whatever its score.
        """
        r = entry % self.coff
        self.m[layer_row, block, r] = _NEG_INF
        self.l[layer_row, block, r] = 0.0
        self.acc[layer_row, block, r] = 0.0

    def _absorb(self, layer_row: int, block: int, entry: int,
                kv: torch.Tensor, score: torch.Tensor) -> None:
        """One online-softmax update. ``kv``/``score`` are ``[width]`` fp32."""
        r = entry % self.coff
        m = self.m[layer_row, block, r]
        m_new = torch.maximum(m, score)
        # m_new is -inf only where both are, and there the weight is zero
        # anyway; without this the exponentials become -inf - -inf = nan.
        finite = torch.isfinite(m_new)
        a = torch.where(finite, torch.exp(torch.where(finite, m - m_new, m_new)),
                        torch.zeros_like(m_new))
        w = torch.where(finite, torch.exp(torch.where(finite, score - m_new,
                                                      m_new)),
                        torch.zeros_like(m_new))
        self.l[layer_row, block, r] = self.l[layer_row, block, r] * a + w
        self.acc[layer_row, block, r] = self.acc[layer_row, block, r] * a + kv * w
        self.m[layer_row, block, r] = m_new

    def carry_across(self, layer_row: int, src_block: int, dst_block: int) -> None:
        """Move the open accumulators when a sequence crosses into a new block.

        Both blocks are in the block table by now -- the destination is where
        the token being fed lives -- so this needs nothing the caller does not
        already have.
        """
        if src_block == dst_block or self.ring_of is not None:
            return                  # (a per-request ring is not the block's to carry)
        # On window planes the two blocks are two planes: the same copy, plane to plane.
        src, dst = self._ra(src_block), self._ra(dst_block)
        if src == dst:
            return                  # (both without a plane: the trash row)
        if self.plane_of is not None and src == self.ring_trash:
            raise ValueError(
                f"carry from block {src_block}, which holds no window plane, into block "
                f"{dst_block}: the open accumulators are on the planes and this one is "
                f"gone (coverage holds a plane for the block of every row's previous "
                f"token; a stage overflow loses it)")
        src_block, dst_block = src, dst
        self.m[layer_row, dst_block] = self.m[layer_row, src_block]
        self.l[layer_row, dst_block] = self.l[layer_row, src_block]
        self.acc[layer_row, dst_block] = self.acc[layer_row, src_block]

    def _assert_carried_state(self, layer_row: int, src_block: int,
                              entry: int) -> None:
        """Refuse to carry from a shared block with no open accumulator.

        Finding 4 hardening (2026-09-11): under prefix caching, ``src_block``
        is the last SHARED prefix block and its ring must hold the open
        accumulator for ``entry``. ``l <= 0`` means nothing ever pooled into
        it -- the prefix was written by a path that did not seed per-block
        carry state. Carrying anyway would merge the suffix's window into an
        EMPTY accumulator and silently drop window j0-1's first-half dims
        from entry j0, so refuse loudly instead.
        """
        ring = entry % self.coff
        if not self._has_plane(src_block):
            # W6: the state of a block lives on its window plane. The scheduler
            # resumes only at a block that kept one (`BlockManager::resume_advance`),
            # so a hit here means that rule was broken; the trash row is not state.
            raise ValueError(
                f"shared prefix block {src_block} holds no window plane, so its open "
                f"accumulator for entry {entry} is gone (the compressor state is on the "
                f"planes); a resume must start at a block that kept its plane")
        if float(self.l[layer_row, self._ra(src_block), ring].sum()) <= 0.0:
            raise ValueError(
                f"shared prefix block {src_block} carries no open accumulator "
                f"for entry {entry} (ring slot l <= 0); the prefix was "
                f"written by a path that did not seed per-block carry state. "
                f"Refusing rather than merging into an empty ring -- this "
                f"would silently drop window {entry - 1}'s first-half dims "
                f"from entry {entry}.")

    def feed(self, layer_row: int, block_table_row: torch.Tensor, pos: int,
             kv_t: torch.Tensor, score_t: torch.Tensor, ape: torch.Tensor):
        """Feed the token at ``pos``; return its finished entry or ``None``.

        Args:
            layer_row: this layer's row within the ratio's arena.
            block_table_row: the sequence's block ids.
            pos: absolute position of this token.
            kv_t: ``[coff * width]`` -- ``wkv_c(x)`` for this token, fp32.
            score_t: ``[coff * width]`` -- ``wgate(x)``, fp32, WITHOUT ``ape``.
            ape: ``[ratio, coff * width]`` learned per-slot positional bias.

        Returns:
            ``(entry_index, entry [width])`` when ``pos`` closes a window, else
            ``None``. None is most steps, and is not a failure.
        """
        r, d = self.ratio, self.width
        slot = pos % r
        j = pos // r
        sc = score_t + ape[slot]

        blk = self.token_block(block_table_row, pos)
        if pos and pos % self.block_size == 0:
            self.carry_across(layer_row,
                              self.token_block(block_table_row, pos - 1), blk)
        blk = self._ra(blk)         # from here `blk` addresses the ring only

        if self.overlap:
            # WHICH ENTRY IS OPENED WHEN. Entry j was opened by window j-1's
            # first token and has been carrying its `:d` contributions ever
            # since; resetting it here would throw them away, which is the
            # overlap. Only entry 0 has no predecessor window, so only entry 0
            # is opened by its own window.
            if slot == 0 and j == 0:
                self.reset_slot(layer_row, blk, j)
            self._absorb(layer_row, blk, j, kv_t[d:], sc[d:])
            # This token's FIRST half dims belong to entry j+1. Window j's first
            # token is entry j+1's first contribution, so that is where it opens.
            if slot == 0:
                self.reset_slot(layer_row, blk, j + 1)
            self._absorb(layer_row, blk, j + 1, kv_t[:d], sc[:d])
        else:
            if slot == 0:
                self.reset_slot(layer_row, blk, j)
            self._absorb(layer_row, blk, j, kv_t, sc)

        if (pos + 1) % r:
            return None
        entry = self.close(layer_row, blk, j)
        self.reset_slot(layer_row, blk, j)          # CLEAR ON CLOSE, see `feed_planned`
        return j, entry

    def close(self, layer_row: int, block: int, entry: int) -> torch.Tensor:
        """The finished entry: ``acc / l``. ``[width]``."""
        rr = entry % self.coff
        l = self.l[layer_row, block, rr]
        acc = self.acc[layer_row, block, rr]
        # l == 0 means no slot ever contributed, which for a closing window
        # cannot happen -- but returning nan instead of zero would poison every
        # later layer, so it is pinned rather than left to chance.
        return torch.where(l > 0, acc / torch.where(l > 0, l,
                                                    torch.ones_like(l)),
                           torch.zeros_like(acc))

    # ---- the entry pool -----------------------------------------------------

    def _mark_indexer_keyed(self, blocks: torch.Tensor) -> None:
        """Record that indexer keys now live in these logical blocks.

        Called by every method that stores into ``entries`` (this object marks
        ITSELF): on the indexer lane that is exactly the key-coverage signal
        the read guard consults, and on a KV compressor the mark is unused.
        Duplicate block ids -- several entries closing into one block -- are
        harmless. See the NO BLOCK-FREE HOOK note in ``__init__`` for why a
        reused block is not cleared here.
        """
        blocks = blocks.long()
        if blocks.numel():
            # `index_fill_`, not `x[idx] = True`: the latter wraps the Python
            # scalar as an unpinned CPU tensor and copies it, which a CUDA-graph
            # capture refuses (the same failure took the decode graphs down on
            # 2026-09-15). The prefill graphs capture this call.
            self._indexer_keyed.index_fill_(0, blocks.reshape(-1), True)

    def _mark_indexer_keyed_planned(self, plan: dict) -> None:
        """`_mark_indexer_keyed` for a decode plan's CLOSED rows, with no host sync.

        `write_planned` marks ``blocks[closed]``, a boolean gather that reads
        the mask on the host and so cannot run inside a captured CUDA graph.
        Here the rows that did not close are sent to the trash block instead,
        so every row writes True and duplicate ids stay harmless. With no
        trash block (a standalone rig) it falls back to the gather.

        ONCE PER STEP. The plan does not depend on the layer, so every layer of
        this arena marks the same blocks. The first call marks the closed rows
        of the WHOLE step, taken from ``plan["mark_once"]``, and empties that
        list; later calls return. `plan_rows` hands the same list to every row
        group of an MTP step, so group 0 marks the rows of the later groups too.
        Nothing reads the bits before the step's selection, which runs after
        every group is fed. A plan belongs to the arena that built it; a plan
        without the list (hand-made) marks its own rows on every call.
        """
        once = plan.get("mark_once")
        if once is not None:
            if not once:
                return                    # an earlier layer or row group marked
            blocks, closed = once
            once.clear()
        else:
            blocks, closed = plan["w_blocks"], plan["closed"]
        if self.trash_block is None:
            self._mark_indexer_keyed(blocks[closed])
            return
        idx = torch.where(closed, blocks.long(), torch.full_like(blocks, self.trash_block).long())
        # `index_fill_`, not `x[idx] = True`: the index-put wraps the Python
        # scalar as an UNPINNED CPU tensor and copies it, which a CUDA-graph
        # capture refuses ("Cannot copy between CPU and CUDA tensors during CUDA
        # graph capture"). From 2026-09-25 (#798) to 2026-09-27 that line failed
        # the first decode capture of every V4 server and poisoned the pool for
        # the rest -- the 8xH200 EP8 outage of #803 and the 1xB300 EP1 runs alike.
        # `_mark_indexer_keyed` was moved to `index_fill_` for the same reason
        # on 2026-09-24; this is its per-plan twin.
        self._indexer_keyed.index_fill_(0, idx.reshape(-1), True)

    def write_entry(self, layer_row: int, block_table_row: torch.Tensor,
                    entry: int, vec: torch.Tensor) -> None:
        """Store a finished entry where attention will look for it."""
        blk = self.entry_block(block_table_row, entry)
        self.entries[layer_row, blk, self.entry_offset(entry)] = \
            vec.to(self.entries.dtype)
        self._indexer_keyed[blk] = True

    def n_entries_at(self, pos: int) -> int:
        """How many entries are closed once the token at ``pos`` is fed."""
        return (pos + 1) // self.ratio

    def read_entries(self, layer_row: int, block_table_row: torch.Tensor,
                     n: int) -> torch.Tensor:
        """Entries ``0..n-1`` for one sequence, in order. ``[n, width]``.

        Gathered rather than sliced: consecutive entries are contiguous only
        within a block, and a sequence's blocks are wherever the allocator put
        them.
        """
        if n <= 0:
            return self.entries.new_zeros((0, self.width))
        js = torch.arange(n, device=block_table_row.device)
        bi = (js * self.ratio) // self.block_size
        if int(bi.max()) >= block_table_row.numel():
            raise IndexError(
                f"{n} entries at ratio {self.ratio} need block index "
                f"{int(bi.max())} but the row has {block_table_row.numel()}")
        blocks = block_table_row[bi].long()
        return self.entries[layer_row, blocks, js % self.entries_per_block]

    # ---- the batch ----------------------------------------------------------

    def token_block_batched(self, block_table: torch.Tensor,
                            positions: torch.Tensor) -> torch.Tensor:
        """``[B]`` blocks for ``[B]`` positions, via each sequence's own row."""
        bi = positions // self.block_size
        if int(bi.max()) >= block_table.shape[1]:
            raise IndexError(
                f"position {int(positions.max())} needs block index "
                f"{int(bi.max())} but the block table has "
                f"{block_table.shape[1]} columns")
        return torch.gather(block_table.long(), 1, bi.view(-1, 1)).squeeze(1)

    def _reset_batched(self, layer_row, blocks, entries, active) -> None:
        """Open a fresh accumulator for the rows where ``active``."""
        rings = entries % self.coff
        a = active.view(-1, 1)
        for buf, fill in ((self.m, _NEG_INF), (self.l, 0.0), (self.acc, 0.0)):
            cur = buf[layer_row, blocks, rings]
            buf[layer_row, blocks, rings] = torch.where(
                a, torch.full_like(cur, fill), cur)

    def _absorb_batched(self, layer_row, blocks, entries, kv, score) -> None:
        """One online-softmax update for every row at once.

        Distinct sequences hold distinct blocks, so the ``(block, ring)`` pairs
        are distinct and this scatter has no duplicate-index hazard.
        """
        rings = entries % self.coff
        m = self.m[layer_row, blocks, rings]
        m_new = torch.maximum(m, score)
        finite = torch.isfinite(m_new)
        z = torch.zeros_like(m_new)
        a = torch.where(finite, torch.exp(torch.where(finite, m - m_new, m_new)), z)
        w = torch.where(finite, torch.exp(torch.where(finite, score - m_new, m_new)), z)
        self.l[layer_row, blocks, rings] = self.l[layer_row, blocks, rings] * a + w
        self.acc[layer_row, blocks, rings] = \
            self.acc[layer_row, blocks, rings] * a + kv * w
        self.m[layer_row, blocks, rings] = m_new

    def _close_batched(self, layer_row, blocks, entries) -> torch.Tensor:
        rings = entries % self.coff
        l = self.l[layer_row, blocks, rings]
        acc = self.acc[layer_row, blocks, rings]
        return torch.where(l > 0, acc / torch.where(l > 0, l, torch.ones_like(l)),
                           torch.zeros_like(acc))

    def plan(self, block_table: torch.Tensor, positions: torch.Tensor,
             graph_safe: bool = False, need_entries: bool = True,
             kmax: int | None = None):
        """All the addressing for one decode step, computed ONCE per ratio.

        ``graph_safe``: NO device->host read at all -- the bounds checks become
        clamps and ``n_real_max`` is None -- so the call can run inside a CUDA
        graph capture. Requires a static entry width (``kmax_comp``, or
        ``kmax`` for this call) when ``need_entries``. ``need_entries=False``
        skips the entry-gather part (the indexer arena is only FED in decode;
        its entries are read only when selecting).

        ``kmax``: the static entry width for THIS call, overriding
        ``kmax_comp``. The indexer lane has ``kmax_comp=0`` because it must see
        every closed entry, so an eager selecting step sizes its gather from
        the data. A captured selecting step cannot, so it passes the width of
        its context bucket instead (``bucket // ratio``): every entry that can
        exist below that context fits, and the padding is masked off in
        ``ent_valid``.

        None of this depends on the layer: the block a token lives in, which
        entry it feeds, whether it opens or closes one, and where the finished
        entries are read from all come from the block table and the positions.
        It was being recomputed for each of the ratio's layers, and each rebuild
        cost several device->host syncs -- `.any()`, `nonzero()`, `.max()` --
        which is ~400 pipeline drains per decode step across 41 layers, on a
        path measured launch-bound (652 ms CPU against 180 ms CUDA).

        Returns a dict of tensors plus the two host ints that shapes need.

        graph_safe=True skips every device->host read (bounds checks become
        clamped gathers) so the plan is capturable into a CUDA graph;
        n_comp_max/n_real_max are None then, and the caller must rely on the
        clamped static shapes instead of the true closed-entry count.
        """
        r = self.ratio
        slot = positions % r
        j = positions // r
        # This token's block and the previous token's, in ONE bounds check
        # rather than two calls to `token_block_batched` -- the check is a
        # device->host read and both columns come from the same table.
        pair = torch.stack([positions, (positions - 1).clamp(min=0)], dim=1)
        bi = pair // self.block_size
        if graph_safe:
            # CUDA-graph capture: no device->host reads. Clamping keeps the
            # padded gather in-bounds; the clamped hint only affects padded
            # rows that are masked out downstream.
            bi = bi.clamp(max=block_table.shape[1] - 1)
        elif int(bi.max()) >= block_table.shape[1]:
            raise IndexError(
                f"position {int(pair.max())} needs block index "
                f"{int(bi.max())} but the block table has "
                f"{block_table.shape[1]} columns")
        both = torch.gather(block_table.long(), 1, bi)
        # Contiguous copies: the fused Triton step reads these as flat [B] rows,
        # and a column view of `both` has stride 2.
        blk, prev = both[:, 0].contiguous(), both[:, 1].contiguous()
        # A sequence entering a new block brings its open accumulators along.
        # Unconditional: when the block has not changed the copy is from a block
        # to itself, which is a no-op. The alternative was `bool(cross.any())`
        # plus a python loop over `nonzero()`, i.e. two syncs per layer to skip
        # work that costs one masked copy.
        cross = (positions > 0) & (positions % self.block_size == 0)
        src = torch.where(cross, prev, blk)
        if self.ring_of is not None:
            # `blk` / `src` address the ring and nothing else (entries go by
            # `w_blocks`). Per request: read and write the address bound to
            # the token's block -- no accumulator crosses a block, so the
            # previous token's block is never the source.
            src = blk = self.ring_of[blk]
        elif self.plane_of is not None:
            # W6: the planes of the two blocks (device gathers only, so the plan
            # stays capturable; `b2p` is bound before the step's first replay).
            # Coverage (C++ `sync_window_planes`) holds a plane for the block of
            # the previous token, so a live row's source with none is a fault:
            # counted on the device here, refused on the host by an eager plan.
            # Dummy rows go to the trash block (`_decode_paged`) and are not live; a
            # row at position 0 carries nothing.
            p_src = self.plane_of[src]
            live = positions > 0
            if self.trash_block is not None:
                live = live & (src != self.trash_block)
            fault = live & (p_src < 0)
            self.state_faults.add_(fault.sum())
            if not graph_safe and bool(fault.any()):        # host read: eager plans only
                raise ValueError(
                    f"a decode row's compressor state is on a block with no window plane "
                    f"(blocks {src[fault].tolist()}); C++ coverage holds a plane for the "
                    f"block of every row's previous token")
            src = self._ra(src)
            blk = self._ra(blk)

        n_comp = (positions + 1) // r
        # THE REAL ENTRY COUNT, as a host int. `Kc` below may be the static pad
        # width, so a caller that needs to know how many entries EXIST (the
        # indexer's "must I select?") reads this, not `Kc`.
        n_real_max = None if graph_safe else int(n_comp.max())   # host read: one, shared
        # Defined for EVERY branch below (incl. the need_entries fast-path), so
        # the return dict's n_comp_max is always bound; branches that pay their
        # own bounds read reassign it to the same value.
        n_comp_max = n_real_max
        width = self.kmax_comp if kmax is None else int(kmax)
        if (width and not graph_safe and kmax is None and not self.overlap
                and n_real_max is not None and n_real_max > width):
            # An HCA (non-overlap) arena has no indexer: nothing selects past
            # its static width, so a static gather narrower than the real
            # entry count would attend a TRUNCATED history, silently. On
            # V4-Flash that was every eager step past 512 x 128 = 65,536
            # tokens (Phase 7 of V4 long-prompt parity). The
            # host read is already paid (`n_real_max`), so widen to the real
            # count: the dynamic branch below. A CSA (overlap) arena keeps its
            # static width -- past it the indexer's selection replaces the
            # planned ids, which is the design.
            width = 0
        if graph_safe and need_entries and not width:
            # The dynamic branch below sizes its gather with a host read, which
            # a capture refuses. Say so here instead of failing inside capture.
            raise ValueError(
                "a graph-safe plan that gathers entries needs a static width: "
                "this arena has kmax_comp=0 and the call passed no kmax")
        overflow = None          # the dynamic branch gathers every entry
        if not need_entries:
            B = positions.shape[0]
            Kc = 0
            ent_valid = torch.zeros(B, 0, dtype=torch.bool, device=positions.device)
            ent_blocks = torch.zeros(B, 0, dtype=torch.long, device=positions.device)
            ent_offs = torch.zeros(B, 0, dtype=torch.long, device=positions.device)
        elif width:
            # STATIC SHAPES for CUDA-graph capture: always gather `width`
            # slots, padding with block 0 (always a valid gather target) and
            # masking the padding off in ent_valid. The bounds check still
            # covers every REAL entry: the largest block index a valid entry
            # can need follows from n_comp alone.
            Kc = width
            B = positions.shape[0]
            e = torch.arange(Kc, device=positions.device).view(1, Kc).expand(B, Kc)
            ent_valid = e < n_comp.view(B, 1)
            if graph_safe:
                # No device->host read: n_comp_max stays None and the bounds
                # check below is a no-op (max_real == 0). Static shapes are
                # guaranteed by the clamped gathers.
                max_real = 0
                n_comp_max = None
            else:
                max_real = int(n_comp.max())      # host read #1: bounds only
                n_comp_max = max_real
            if max_real:
                top_bi = ((max_real - 1) * r) // self.block_size
                if top_bi >= block_table.shape[1]:
                    raise IndexError(
                        f"{max_real} entries at ratio {r} need block index "
                        f"{top_bi}, block table has {block_table.shape[1]}")
            bi = torch.where(ent_valid, (e * r) // self.block_size,
                             torch.zeros_like(e)).clamp(
                                 max=block_table.shape[1] - 1)
            ent_blocks = torch.gather(block_table.long(), 1, bi)
            ent_offs = e % self.entries_per_block
            # Rows holding more entries than a per-call width: their gather
            # dropped real entries. Kept on the device; a selecting step counts
            # it into `select_faults` (the host chose the width, so this is
            # the check that the choice was right). Only for `kmax`: the
            # attention arena's `kmax_comp` pad is index_topk by design and
            # past it the selected ids replace the planned ones, so the
            # short-context step computes nothing new.
            if kmax is not None:
                overflow = n_comp > Kc
        else:
            Kc = int(n_comp.max())                    # host read #1: a gather shape
            n_comp_max = Kc
            if Kc:
                B = positions.shape[0]
                e = torch.arange(Kc, device=positions.device).view(1, Kc).expand(B, Kc)
                ent_valid = e < n_comp.view(B, 1)
                bi = (e * r) // self.block_size
                if int(bi.max()) >= block_table.shape[1]:   # host read #2: bounds
                    raise IndexError(
                        f"{Kc} entries at ratio {r} need block index "
                        f"{int(bi.max())}, block table has {block_table.shape[1]}")
                ent_blocks = torch.gather(block_table.long(), 1, bi)
                ent_offs = e % self.entries_per_block
            else:
                # Empty, not None: decode_step_paged cats UNCONDITIONALLY so
                # the cache shape is static, and a 0-wide cat is a no-op.
                B = positions.shape[0]
                ent_valid = torch.zeros(B, 0, dtype=torch.bool,
                                        device=positions.device)
                ent_blocks = torch.zeros(B, 0, dtype=torch.long,
                                         device=positions.device)
                ent_offs = torch.zeros(B, 0, dtype=torch.long,
                                       device=positions.device)

        # Where a CLOSED entry is written. Entry j starts at position
        # j*r <= pos, so its block index never exceeds the current token's and
        # is always inside the table -- safe to compute for every row, closed or
        # not, which is what lets the write be masked instead of gathered.
        wbi = (j * r) // self.block_size
        if graph_safe:
            # "Always inside the table" holds for a position the table holds. A
            # graph-safe call has no bounds check above (it clamps), so a row
            # whose position is past the table -- a dummy row of a load-time
            # price run, 2026-11-11 -- reaches this line; clamp it like `bi`.
            wbi = wbi.clamp(max=block_table.shape[1] - 1)
        w_blocks = torch.gather(block_table.long(), 1, wbi.view(-1, 1)).squeeze(1)

        first = slot == 0
        closed = ((positions + 1) % r) == 0
        return {
            "slot": slot, "j": j, "blk": blk, "src": src,
            "first": first, "closed": closed,
            # uint8 twins for the fused Triton compressor_step (bool pointers
            # are not loadable in Triton).
            "first_u8": first.to(torch.uint8), "closed_u8": closed.to(torch.uint8),
            "n_comp": n_comp, "Kc": Kc,
            # The TRUE closed-entry count as a host int (None in graph_safe mode).
            # `Kc` is pinned to kmax_comp for static shapes, so it cannot answer
            # "is this sequence past index_topk?" -- this can, at no extra sync.
            "n_comp_max": n_comp_max,
            "n_real_max": n_comp_max,   # parity alias (the fused decode reads this)
            "ent_valid": ent_valid, "ent_blocks": ent_blocks,
            "ent_offs": ent_offs,
            "overflow": overflow,     # [B] bool on a static-width gather, else None
            "w_blocks": w_blocks, "w_offs": j % self.entries_per_block,
            # The step's key-coverage mark, spent by the first fused layer
            # (`_mark_indexer_keyed_planned`). A list, so `plan_rows` shares it.
            "mark_once": [w_blocks, closed],
        }

    def note_select_faults(self, plan: dict) -> None:
        """Count, ON THE DEVICE, what a captured selecting step cannot refuse
        from the host: closed blocks about to be scored that hold no indexer
        keys (``select_faults[0]``) and rows whose entries overflowed the
        static width (``select_faults[1]``). The eager step raises on the first
        with a host read (`V4Attention.decode_step_paged`); a captured step
        adds here, and the runner raises from the host copy one step later
        (`V4ForCausalLM._check_select_faults`). Called on the LANE."""
        valid, blocks = plan["ent_valid"], plan["ent_blocks"]
        if valid.is_cuda and valid.dim() == 2 and os.environ.get("TND_V4_SELECT_FAULTS") != "torch":
            # one launch, no reduce: the torch form's semaphore memset made the selecting
            # graph's launch 0.36 ms (`count_select_faults`)
            from tnd.kernels.v4_index_score import count_select_faults
            count_select_faults(valid, blocks, self._indexer_keyed, plan.get("overflow"),
                                self.select_faults)
            return
        miss = valid & ~self.keyed(blocks)
        self.select_faults[0:1].add_(miss.sum().view(1))
        if plan.get("overflow") is not None:
            self.select_faults[1:2].add_(plan["overflow"].sum().view(1))

    def _update(self, layer_row, blocks, entries, kv, score, reset) -> None:
        """Reset-then-absorb as ONE read and ONE write of (m, l, acc).

        Reset used to be its own indexed read/write pass before absorb, so every
        accumulator was gathered and scattered twice. An empty softmax is just
        `m = -inf, l = 0, acc = 0`, so the reset folds into the same expression.
        """
        rings = entries % self.coff
        idx = (layer_row, blocks, rings)
        z = torch.zeros((), dtype=self.m.dtype, device=self.m.device)
        rs = reset.view(-1, 1)
        m = torch.where(rs, torch.full_like(self.m[idx], _NEG_INF), self.m[idx])
        l = torch.where(rs, z.expand_as(self.l[idx]), self.l[idx])
        acc = torch.where(rs, z.expand_as(self.acc[idx]), self.acc[idx])

        m_new = torch.maximum(m, score)
        finite = torch.isfinite(m_new)
        zl = torch.zeros_like(m_new)
        a = torch.where(finite, torch.exp(torch.where(finite, m - m_new, m_new)), zl)
        w = torch.where(finite, torch.exp(torch.where(finite, score - m_new, m_new)), zl)
        self.l[idx] = l * a + w
        self.acc[idx] = acc * a + kv * w
        self.m[idx] = m_new

    def feed_planned(self, layer_row: int, plan: dict, kv_t: torch.Tensor,
                     score_t: torch.Tensor, ape: torch.Tensor,
                     shadow=None) -> torch.Tensor:
        """Advance one layer using a plan from :meth:`plan`. No syncs.

        Returns the closed entry for every row, ``[B, width]``. It is only
        meaningful where ``plan["closed"]``; elsewhere it is the still-open
        accumulator and must not be stored. Computing it unconditionally is
        cheaper than asking the host whether anyone closed.

        ``shadow = (slot [B] int, reject [B] uint8/bool)``: rows whose
        ``reject`` is set take their pre-update accumulators from the shadow
        row ``slot`` (see `alloc_shadow`) instead of the arena; every row then
        stores its post-update accumulators to its shadow row. This is the
        torch reference of the fused kernel's ``SHADOW`` path.
        """
        d = self.width
        blk, j, first = plan["blk"], plan["j"], plan["first"]
        sc = score_t + ape[plan["slot"]]

        self.carry_planned(layer_row, plan, shadow)
        if self.overlap:
            # Entry j was opened by window j-1's first token and has been
            # carrying its `:d` contributions since; only entry 0 has no
            # predecessor window, so only entry 0 opens on its own.
            self._update(layer_row, blk, j, kv_t[:, d:], sc[:, d:],
                         first & (j == 0))
            self._update(layer_row, blk, j + 1, kv_t[:, :d], sc[:, :d], first)
        else:
            self._update(layer_row, blk, j, kv_t, sc, first)
        rings = j % self.coff
        l = self.l[layer_row, blk, rings]
        acc = self.acc[layer_row, blk, rings]
        out = torch.where(l > 0, acc / torch.where(l > 0, l, torch.ones_like(l)),
                          torch.zeros_like(acc))
        # CLEAR ON CLOSE (2026-09-16). A closed entry's value now lives in
        # `entries`; its ring slot is dead until the next entry opens there
        # (reset on open), so whatever stays in it is invisible to attention --
        # but not to a prefix-cache sharer, which carries the block's whole
        # ring. The seed paths (`seed_prefill`, `seed_prefill_batched`, the
        # fused prefill kernel) leave a never-opened slot at the empty softmax
        # (-inf, 0, 0); leaving it here too makes a sequence's arena a function
        # of its tokens alone, whichever path fed them (full prefill == prefix
        # prefill + suffix, `test_v4_prefix_cache`). The shadow stores the
        # cleared state, so a speculative rollback restores it as well.
        self._reset_batched(layer_row, blk, j, plan["closed"])
        if shadow is not None:
            sslot = torch.as_tensor(shadow[0], device=self.m.device).long()
            for buf, sh in ((self.m, self.shadow_m), (self.l, self.shadow_l),
                            (self.acc, self.shadow_acc)):
                sh[layer_row, sslot] = buf[layer_row, blk]
        return out

    def carry_planned(self, layer_row: int, plan: dict, shadow=None) -> None:
        """Move open accumulators for sequences that changed block -- or, for a
        row whose previous speculative token was rejected, restore them from
        the shadow (`feed_planned`)."""
        src, dst = plan["src"], plan["blk"]
        if shadow is None:
            for buf in (self.m, self.l, self.acc):
                buf[layer_row, dst] = buf[layer_row, src]
            return
        if self.shadow_m is None:
            raise RuntimeError("feed_planned(shadow=...) before alloc_shadow()")
        sslot = torch.as_tensor(shadow[0], device=self.m.device).long()
        rej = torch.as_tensor(shadow[1], device=self.m.device).bool().view(-1, 1, 1)
        for buf, sh in ((self.m, self.shadow_m), (self.l, self.shadow_l),
                        (self.acc, self.shadow_acc)):
            buf[layer_row, dst] = torch.where(rej, sh[layer_row, sslot], buf[layer_row, src])

    def write_planned(self, layer_row: int, plan: dict,
                      vecs: torch.Tensor) -> None:
        """Store the entries that closed, as a MASKED write.

        No `nonzero()` and no `.any()`: the destination is valid for every row
        (see :meth:`plan`), so rows that did not close simply write back what
        was already there.
        """
        blocks, offs = plan["w_blocks"], plan["w_offs"]
        closed = plan["closed"]
        if self.packed is not None:
            # A packed lane is not read back to be rewritten: rows that did not
            # close write to the trash block, where nothing reads.
            trash = getattr(self, "trash_block", None)
            trash = self.num_blocks - 1 if trash is None else trash
            self.entries[layer_row, torch.where(closed, blocks, torch.full_like(blocks, trash)),
                         offs] = vecs
            # no boolean gather (a host read): the capture-safe mark
            self._mark_indexer_keyed_planned(plan)
            return
        cur = self.entries[layer_row, blocks, offs]
        self.entries[layer_row, blocks, offs] = torch.where(
            closed.view(-1, 1), vecs.to(cur.dtype), cur)
        # `blocks[closed]` is a boolean gather, a host read a CUDA-graph capture
        # refuses (the torch feed is captured under TND_V4_KV_FP8=1): the planned mark
        self._mark_indexer_keyed_planned(plan)
        if self.mx4 is not None:
            # the closed rows' MXFP4 copies: row b is block w_blocks[b] (a one-column
            # table) at slot w_offs[b], named by the position that closes it
            pos = torch.where(closed, offs * self.ratio + self.ratio - 1, torch.full_like(offs, -1))
            self.pack_mx4_tokens(blocks.view(-1, 1), torch.arange(blocks.shape[0], device=blocks.device),
                                 pos, layer_lo=layer_row, n_layers=1)

    def mx4_view(self, layer_row: int) -> torch.Tensor:
        """One layer's MXFP4 pages as DeepGEMM's fused paged cache, ``[num_blocks,
        entries_per_block, 1, 68]`` uint8 (`tnd.kernels.v4_index_dg.mx4_page_view`)."""
        from tnd.kernels.v4_index_dg import mx4_page_view
        return mx4_page_view(self.mx4[layer_row], self.entries_per_block, self.width)

    def pack_mx4_tokens(self, block_table: torch.Tensor, row: torch.Tensor, pos: torch.Tensor,
                        layer_lo: int = 0, n_layers: int | None = None) -> None:
        """Pack into `mx4` the entries the tokens at ``pos`` ``[T]`` close (``pos <
        0``: a pad, skipped), token ``t`` addressed through ``block_table[row[t]]``, for
        every layer (or ``layer_lo .. + n_layers``). The copy is a function of the
        bf16 entry at the same address, so packing an entry twice is harmless.
        No-op without `mx4`. One launch; static shapes, no host read."""
        if self.mx4 is None or self.packed is not None:     # packed: the store packed them
            return
        from tnd.kernels.v4_index_dg import pack_tokens
        pack_tokens(self.entries, self.mx4, block_table, row, pos, self.ratio,
                    layer_lo=layer_lo, n_layers=n_layers)

    def read_selected(self, layer_row: int, block_table: torch.Tensor,
                      sel: torch.Tensor):
        """Gather the entries a SELECTION names: ``sel`` is ``[B, k]`` entry ids
        (entry ``j`` covers tokens ``[j*ratio, (j+1)*ratio)``), ``-1`` for none.
        Returns ``(entries [B, k, width], valid [B, k])``. The width is the
        caller's ``k``, so with ``k = index_topk`` the shape is as static as the
        padded read -- which is what lets the selecting decode step keep the
        CUDA-graph-friendly cache layout ``[B, window + index_topk, width]``."""
        valid = sel >= 0
        j = sel.clamp(min=0)
        bi = (j * self.ratio) // self.block_size
        blocks = torch.gather(block_table.long(), 1, bi)
        ent = self.entries[layer_row, blocks, j % self.entries_per_block]
        return ent * valid.unsqueeze(-1).to(ent.dtype), valid

    # ---- flat entry addressing, for kernels that read the arena in place ----

    def entries_flat(self, layer_row: int) -> torch.Tensor:
        """This layer's entry arena as one table, ``[num_blocks * entries_per_block,
        width]`` -- a view, no copy. Flat id = ``block * entries_per_block + offset``."""
        if self.packed is not None:
            return _PackedFlat(self.packed, layer_row)
        return self.entries[layer_row].reshape(-1, self.width)

    def keys_for_ids(self, layer_row: int, ids: torch.Tensor):
        """``(table, ids)`` a gathered score kernel takes: this layer's flat table
        and ``ids`` as they are for native entries; for a packed lane the entries
        ``ids`` names, unpacked into a dense ``[N, width]`` table, and ids into it
        (``-1`` kept). Same key values either way, so the score is the same."""
        if self.packed is None:
            return self.entries_flat(layer_row), ids
        if self.packed.format == "mxfp4" and self.packed.data.is_cuda and ids.is_cuda:
            # MXFP4 keys are read in place by the gathered score kernel (`mx4_pages`):
            # no dense table, no temporaries sized B x Kc x width
            # (the packed-lane read). The CPU twin of the score indexes
            # this object, which unpacks (counted).
            from tnd.kernels.v4_index_score import _HAS_TRITON
            if _HAS_TRITON:
                return self.entries_flat(layer_row), ids
        import sys
        from tnd.kv_storage import count_unpack
        flat = ids.reshape(-1).long()
        P = self.entries_per_block
        safe = flat.clamp(min=0)
        count_unpack(self.packed.name, sys._getframe(1).f_code.co_name)
        table = self.packed.load(layer_row, safe // P, safe % P)
        compact = torch.arange(flat.numel(), device=flat.device).view(ids.shape)
        return table, torch.where(ids >= 0, compact, torch.full_like(compact, -1)).to(ids.dtype)

    def page_table(self, layer_row: int, dtype=None):
        """``(pages, rows_per_page, rope)`` when the split attention kernel reads this
        layer's entries in place (`tnd.kernels.v4_sparse_attn_split.sparse_attn_2src`
        ``t2_page``): the lane is FP8 pages on CUDA with Triton, and the query
        (``dtype``, None = not checked) is bf16 -- the page tile decodes to bf16 and
        the kernel's dot takes one dtype. Else None, and the caller unpacks into the
        query's dtype (the packed-lane read)."""
        lane = self.packed
        if lane is None or lane.format != "fp8_page" or not lane.data.is_cuda:
            return None
        if dtype is not None and dtype != torch.bfloat16:
            return None
        from tnd.kernels.v4_sparse_attn_split import HAVE_TRITON
        if not HAVE_TRITON:
            return None
        return lane.data[layer_row], lane.entries_per_block, lane.rope

    def planned_flat_ids(self, plan: dict, masked: bool = True):
        """``(ids [B, Kc], valid [B, Kc])`` for the planned (padded) entry gather.

        ``masked`` also keeps ``plan["flat_ids_masked"]``, the split attention
        kernel's list. The indexer lane's plan is never attended: pass False."""
        if not plan["Kc"]:
            B = plan["j"].shape[0]
            z = torch.zeros(B, 0, dtype=torch.long, device=plan["j"].device)
            return z, z.bool()
        # Computed once per step and kept on the plan: every layer of this
        # ratio asks for the same lists.
        if "flat_ids" not in plan:
            plan["flat_ids"] = plan["ent_blocks"] * self.entries_per_block + plan["ent_offs"]
        if masked and "flat_ids_masked" not in plan:
            ids = plan["flat_ids"]
            # int32: the split attention kernel's index type, so its cast is a no-op.
            plan["flat_ids_masked"] = torch.where(
                plan["ent_valid"], ids, torch.full_like(ids, -1)).to(torch.int32)
        return plan["flat_ids"], plan["ent_valid"]

    def selected_flat_ids(self, block_table: torch.Tensor, sel: torch.Tensor):
        """``(ids [B, k], valid [B, k])`` for a selection of entry ids (``-1`` = none)."""
        valid = sel >= 0
        j = sel.clamp(min=0)
        bi = (j * self.ratio) // self.block_size
        blocks = torch.gather(block_table.long(), 1, bi)
        return blocks * self.entries_per_block + j % self.entries_per_block, valid

    def read_flat(self, layer_row: int, ids: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Gather ``[B, K, width]`` by flat ids, invalid rows zeroed."""
        ent = self.entries_flat(layer_row)[ids.clamp(min=0)]
        return ent * valid.unsqueeze(-1).to(ent.dtype)

    def read_planned(self, layer_row: int, plan: dict) -> torch.Tensor:
        """Gather this layer's closed entries using the plan. ``[B, Kc, w]``.

        With ``kmax_comp`` set, Kc is ALWAYS kmax_comp -- padding rows are
        gathered from block 0 and zeroed by the valid mask, so the shape is
        static across steps and CUDA-graph capture can replay it. With Kc == 0
        the gather is empty and the cat in decode_step_paged is a no-op.
        """
        if not plan["Kc"]:
            return self.entries.new_zeros((plan["j"].shape[0], 0, self.width))
        ent = self.entries[layer_row, plan["ent_blocks"], plan["ent_offs"]]
        return ent * plan["ent_valid"].unsqueeze(-1).to(ent.dtype)

    def feed_batched(self, layer_row: int, block_table: torch.Tensor,
                     positions: torch.Tensor, kv_t: torch.Tensor,
                     score_t: torch.Tensor, ape: torch.Tensor):
        """Feed one token for every sequence. Same arithmetic as ``feed``.

        Args:
            block_table: ``[B, n_blocks]``
            positions: ``[B]`` absolute position of each sequence's token.
            kv_t / score_t: ``[B, coff * width]``, fp32.

        Returns:
            ``(closed [B] bool, entry [B, width], j [B])``. ``entry`` is only
            meaningful where ``closed``; the rest is the still-open accumulator
            and must not be stored.
        """
        r, d = self.ratio, self.width
        slot = positions % r
        j = positions // r
        sc = score_t + ape[slot]                       # [B, coff*width]
        blk = self.token_block_batched(block_table, positions)

        # A sequence crossing into a new block carries its open accumulators
        # with it -- the ring is addressed by the CURRENT token's block.
        cross = (positions > 0) & (positions % self.block_size == 0)
        if bool(cross.any()):
            src = self.token_block_batched(block_table, (positions - 1).clamp(min=0))
            for b in torch.nonzero(cross).flatten().tolist():
                self.carry_across(layer_row, int(src[b]), int(blk[b]))
        blk = self._ra(blk)         # from here `blk` addresses the ring only

        first = slot == 0
        if self.overlap:
            # Entry j was opened by window j-1's first token; only entry 0 has
            # no predecessor, so only entry 0 opens on its own window.
            self._reset_batched(layer_row, blk, j, first & (j == 0))
            self._absorb_batched(layer_row, blk, j, kv_t[:, d:], sc[:, d:])
            self._reset_batched(layer_row, blk, j + 1, first)
            self._absorb_batched(layer_row, blk, j + 1, kv_t[:, :d], sc[:, :d])
        else:
            self._reset_batched(layer_row, blk, j, first)
            self._absorb_batched(layer_row, blk, j, kv_t, sc)

        closed = ((positions + 1) % r) == 0
        vec = self._close_batched(layer_row, blk, j)
        self._reset_batched(layer_row, blk, j, closed)   # CLEAR ON CLOSE, see `feed_planned`
        return closed, vec, j

    def write_entries_batched(self, layer_row: int, block_table: torch.Tensor,
                              entries: torch.Tensor, vecs: torch.Tensor,
                              mask: torch.Tensor) -> None:
        """Store finished entries for the rows where ``mask``."""
        if not bool(mask.any()):
            return
        idx = torch.nonzero(mask).flatten()
        bi = (entries[idx] * self.ratio) // self.block_size
        if int(bi.max()) >= block_table.shape[1]:
            raise IndexError(
                f"entry {int(entries[idx].max())} needs block index "
                f"{int(bi.max())}, block table has {block_table.shape[1]}")
        blocks = torch.gather(block_table.long()[idx], 1, bi.view(-1, 1)).squeeze(1)
        offs = entries[idx] % self.entries_per_block
        self.entries[layer_row, blocks, offs] = vecs[idx].to(self.entries.dtype)
        self._mark_indexer_keyed(blocks)

    def n_entries_at_batched(self, positions: torch.Tensor) -> torch.Tensor:
        """How many entries each sequence has closed. ``[B]``."""
        return (positions + 1) // self.ratio

    def read_entries_batched(self, layer_row: int, block_table: torch.Tensor,
                             n: torch.Tensor):
        """Entries ``0..n[b]-1`` for every sequence. ``[B, K, width]`` + valid.

        Padded on the right like the window read, because sequences at different
        positions have closed different numbers of entries.
        """
        B = n.shape[0]
        K = int(n.max())
        if K == 0:
            return (self.entries.new_zeros((B, 0, self.width)),
                    torch.zeros((B, 0), dtype=torch.bool, device=n.device))
        j = torch.arange(K, device=n.device).view(1, K).expand(B, K)
        valid = j < n.view(B, 1)
        bi = (j * self.ratio) // self.block_size
        if int(bi.max()) >= block_table.shape[1]:
            raise IndexError(
                f"{K} entries at ratio {self.ratio} need block index "
                f"{int(bi.max())}, block table has {block_table.shape[1]}")
        blocks = torch.gather(block_table.long(), 1, bi)
        ent = self.entries[layer_row, blocks, j % self.entries_per_block]
        return ent * valid.unsqueeze(-1).to(ent.dtype), valid

    # ---- seeding from a batched prefill -------------------------------------

    def _absorb_many(self, layer_row: int, block: int, entry: int,
                     kv: torch.Tensor, score: torch.Tensor,
                     reset: bool) -> None:
        """Absorb n slots at once. ``kv``/``score`` are ``[n, width]`` fp32.

        The same online softmax as `_update`, but the reduction over n is done
        in one pass instead of n passes -- which is the whole point of a batched
        prefill. Replaying the tail token by token would cost 127 sequential
        updates per HCA layer.
        """
        r = entry % self.coff
        idx = (layer_row, block, r)
        if kv.shape[0] == 0:
            if reset:
                self.m[idx] = _NEG_INF
                self.l[idx] = 0.0
                self.acc[idx] = 0.0
            return
        m_new = score.max(dim=0).values                       # [width]
        w = torch.exp(score - m_new)                          # [n, width]
        l_new = w.sum(dim=0)
        acc_new = (kv * w).sum(dim=0)
        if reset:
            self.m[idx] = m_new
            self.l[idx] = l_new
            self.acc[idx] = acc_new
            return
        # merge with what is already there, same recurrence as `_update`
        m0 = self.m[idx]
        mm = torch.maximum(m0, m_new)
        finite = torch.isfinite(mm)
        z = torch.zeros_like(mm)
        a0 = torch.where(finite, torch.exp(torch.where(finite, m0 - mm, mm)), z)
        a1 = torch.where(finite, torch.exp(torch.where(finite, m_new - mm, mm)), z)
        self.l[idx] = self.l[idx] * a0 + l_new * a1
        self.acc[idx] = self.acc[idx] * a0 + acc_new * a1
        self.m[idx] = mm

    def seed_prefill(self, layer_row: int, block_table_row: torch.Tensor,
                     kv: torch.Tensor, score: torch.Tensor,
                     ape: torch.Tensor, s: int,
                     start_pos: int = 0) -> None:
        """Leave the accumulators exactly where feeding ``s`` tokens would.

        `kv`/`score` are ``[s, coff*width]`` fp32 -- `wkv_c(x)` and `wgate(x)`
        for the whole prompt, which the batched prefill already computed.

        ``start_pos`` is the ABSOLUTE position of ``kv[0]``: a prefix-cache
        suffix prefill seeds only its own tail, and its open windows continue
        the cached prefix's accumulators. 0 keeps the whole-prompt contract.

        WHICH ENTRIES ARE STILL OPEN after positions 0..s-1. A token at position
        p contributes to entry `p // ratio` (its second-half dims) and, when
        overlapping, to entry `p // ratio + 1` (its first-half dims). Entry j
        closes on the last token of window j, so entries 0..s//ratio-1 are done
        and at most two remain open:

            j     = s // ratio        gets window j-1's `:d` and window j's `d:`
            j + 1 = s // ratio + 1    gets window j's `:d`      (overlap only)

        Getting this wrong is invisible until the first decode step after a
        prefill, which then pools a window with a piece missing.
        """
        r, d = self.ratio, self.width
        cutoff = (s // r) * r
        # Absolute entry index of the still-open window: a suffix prefill's
        # local token s // r continues the cached prefix's accumulators, so the
        # open entry is start_pos // r + s // r, not the local j alone (the
        # runner guards ratio alignment, so start_pos // r is exact).
        j = (int(start_pos) // r) + (s // r)
        slot = (torch.arange(s, device=kv.device) + int(start_pos)) % r
        sc = score + ape[slot]                                # [s, coff*width]
        blk = self.token_block_batched(block_table_row.view(1, -1),
                                       torch.full((1,), max(start_pos + s - 1, 0),
                                                  dtype=torch.long, device=kv.device))[0].item()
        if not self.overlap:
            self._absorb_many(layer_row, self._ra(blk), j, kv[cutoff:s],
                              sc[cutoff:s], reset=True)
            return
        if start_pos and cutoff == 0:
            # s < ratio on a prefix-cache suffix: entry j straddles the cut
            # and STAYS open. Its accumulator already holds the prefix
            # window's first-half dims, so this partial window's second half
            # MERGES (reset would throw the prefix away); entry j+1 opens
            # fresh with this window's first half, as usual. The seed then
            # matches a one-shot prefill of the whole sequence, whose own
            # seed absorbs the same tail into the same open entry.
            #
            # NON-DESTRUCTIVE CARRY (2026-09-11, PR #766 finding 4): src is
            # the LAST SHARED PREFIX block under prefix caching. Resetting its
            # ring consumed the carried state the prefix owner and every
            # other sharer still need; a second suffix (or the owner's own
            # decode) then carried a zeroed ring. The carry COPIES src -> blk
            # and leaves src exactly as the per-block seeding below wrote it:
            # every sharer converges byte-identical carried state. src is
            # never cleared on reuse (no block-free hook) -- safety rests on
            # content-addressing, not on clear-on-reuse.
            src = self.token_block(block_table_row.view(-1),
                                   int(start_pos) - 1)
            if src != blk:
                self._assert_carried_state(layer_row, src, j)
                self.carry_across(layer_row, src, blk)
            rb = self._ra(blk)      # from here the ring address (W6: the block's plane)
            self._absorb_many(layer_row, rb, j, kv[:s, d:], sc[:s, d:],
                              reset=False)
            self._absorb_many(layer_row, rb, j + 1, kv[:s, :d], sc[:s, :d],
                              reset=True)
            return
        # PER-BLOCK SEED (2026-09-11, PR #766 finding 4, part B): a batched
        # prefill longer than one block previously seeded ONLY its last
        # block, leaving interior blocks' rings empty -- so a suffix starting
        # at an interior cut carried an EMPTY accumulator and entry j0 missed
        # window j0-1's first-half dims (silently wrong attention on exactly
        # the 75M agentic shared-prefix shape). Seed a fresh open accumulator
        # for entry e//ratio from window [e-ratio, e)'s FIRST-half dims into
        # every block end e strictly inside the span: a block's ring slot for
        # the entry opened at that block's end is then a pure function of that
        # block's own tokens (content-addressed), which is what any cache hit
        # at e reads, and the batched path agrees with the token-by-token
        # oracle for interior blocks.
        row_v = block_table_row.view(-1)
        # e is an ABSOLUTE position (a multiple of block_size); the suffix's
        # tokens cover [start_pos, start_pos+s) and kv/sc are LOCAL, so the
        # window [e-ratio, e) maps to local [e-ratio-start_pos, e-start_pos).
        e = ((int(start_pos) + self.block_size - 1)
             // self.block_size) * self.block_size
        end = int(start_pos) + s
        while e < end:
            # lo < 0 means the window [e-ratio, e) straddles the cut and
            # belongs to the PREFIX's seed (or close_straddling_entry); the
            # span's LAST block is excluded because e only reaches block
            # ends strictly below end, and the j/j+1 logic owns the last one.
            lo = e - self.ratio - int(start_pos)
            hi = e - int(start_pos)
            if lo >= 0 and hi <= s and hi - lo == self.ratio:
                blk_b = self._ra(self.token_block(row_v, e - 1))
                self._absorb_many(layer_row, blk_b, e // self.ratio,
                                  kv[lo:hi, :d], sc[lo:hi, :d],
                                  reset=True)
            e += self.block_size
        # entry j: window j-1's first-half dims, then window j's second-half
        prev_lo = max(cutoff - r, 0)
        rb = self._ra(blk)          # the ring address (W6: the block's plane)
        self._absorb_many(layer_row, rb, j,
                          kv[prev_lo:cutoff, :d], sc[prev_lo:cutoff, :d],
                          reset=True)
        self._absorb_many(layer_row, rb, j,
                          kv[cutoff:s, d:], sc[cutoff:s, d:], reset=False)
        # entry j+1: window j's first-half dims so far
        self._absorb_many(layer_row, rb, j + 1,
                          kv[cutoff:s, :d], sc[cutoff:s, :d], reset=True)

    # A block nothing reads, for rows a batched write must discard. The runner
    # sizes every arena with one extra block and names it here; None means "no
    # trash block", and the batched prefill writes fall back to the per-sequence loop.
    trash_block: int | None = None

    def write_entries_prefill_batched(self, layer_row: int, block_table: torch.Tensor,
                                      entries: torch.Tensor, n_entries: torch.Tensor) -> None:
        """`write_entries_prefill` for a RAGGED BATCH in one pass, no host read.

        ``entries`` ``[B, K, width]`` (the pooled tensor of the padded batch),
        ``n_entries`` ``[B]`` = how many leading entries of each row are complete
        (``lengths // ratio``); the rest go to the trash block.
        """
        if self.trash_block is None:
            raise RuntimeError("write_entries_prefill_batched needs trash_block")
        B, K, W = entries.shape
        if K == 0:
            return
        dev = entries.device
        e = torch.arange(K, device=dev).view(1, K).expand(B, K)
        valid = e < n_entries.view(B, 1)
        bi = ((e * self.ratio) // self.block_size).clamp(max=block_table.shape[1] - 1)
        blocks = torch.gather(block_table.long(), 1, bi)
        blocks = torch.where(valid, blocks, torch.full_like(blocks, self.trash_block))
        offs = e % self.entries_per_block
        self.entries[layer_row, blocks.reshape(-1), offs.reshape(-1)] = \
            entries.reshape(B * K, W).to(self.entries.dtype)
        # Key coverage for the read guard (`indexer_coverage`). The pad rows'
        # ids were redirected to the trash block above, so marking every row
        # is one device store with no host read; the trash block is never in
        # a block table, so its bit is never consulted.
        self._mark_indexer_keyed(blocks.reshape(-1))

    def seed_prefill_batched(self, layer_row: int, block_table: torch.Tensor,
                             kv: torch.Tensor, score: torch.Tensor,
                             ape: torch.Tensor, lengths: torch.Tensor) -> None:
        """`seed_prefill` (whole prompt, ``start_pos == 0``) for a RAGGED BATCH
        in one pass, no host read.

        ``kv``/``score`` ``[B, S, coff*width]`` fp32 for the padded batch,
        ``lengths`` ``[B]``. The still-open entries of sequence b are seeded from
        its own tokens: the same (token, half) sets `seed_prefill` feeds
        `_absorb_many`, pooled here as ONE masked online softmax per entry
        (mathematically the reset-then-merge of the sequential form). Two sets:

          * the block of token L-1: entry j = L // ratio (window j-1's first
            half, then window j's second half) and, with overlap, entry j+1
            (window j's first half so far);
          * with overlap, every INTERIOR block end e (a multiple of block_size,
            0 < e < L): entry e // ratio, holding window [e-ratio, e)'s first
            half and nothing else, in the block of token e-1. This is
            `seed_prefill`'s per-block seed (PR #766 finding 4, part B): a
            prefix-cache suffix starting at e carries that ring, and it makes
            the block's ring a pure function of the block's own tokens. Before
            2026-09-16 this path seeded only the last block.
        """
        B, S, _ = kv.shape
        r, d = self.ratio, self.width
        dev = kv.device
        L = lengths.to(dev).long().view(B, 1)
        p = torch.arange(S, device=dev).view(1, S)
        cutoff = (L // r) * r                                     # [B, 1]
        j = (L // r).view(B)                                      # the open entry
        sc = score + ape[(p % r).view(-1)].to(score.dtype)        # [B, S, coff*d]
        last = (L.view(B) - 1).clamp(min=0)
        bi = (last // self.block_size).clamp(max=block_table.shape[1] - 1)
        blk = torch.gather(block_table.long(), 1, bi.view(B, 1)).view(B)

        def pool(items_kv, items_sc, mask):
            """Online-softmax pool of the masked items: ``[B, N, d]`` -> m, l, acc ``[B, d]``."""
            mk = mask.unsqueeze(-1)
            m = torch.where(mk, items_sc, torch.full_like(items_sc, _NEG_INF)).amax(dim=1)
            fin = torch.isfinite(m).unsqueeze(1)
            w = torch.where(mk & fin, torch.exp(items_sc - m.unsqueeze(1)), torch.zeros_like(items_sc))
            # Zero the masked items' kv too: a pad row's kv can be inf (garbage by
            # design), and inf * 0 is NaN -- which then sits in `acc` for the open
            # window (found 2026-09-14 by the fused-prefill end-to-end test).
            kvz = torch.where(mk, items_kv, torch.zeros_like(items_kv))
            return m, w.sum(dim=1), (kvz * w).sum(dim=1)

        if not self.overlap:
            m, l, acc = pool(kv, sc, (p >= cutoff) & (p < L))
            ring = j % self.coff
            rb = self._ra(blk)
            self.m[layer_row, rb, ring] = m
            self.l[layer_row, rb, ring] = l
            self.acc[layer_row, rb, ring] = acc
            return
        # Interior block ends. K is a Python int from the PADDED shape, so every
        # tensor below has a static shape; a block end at or past a sequence's
        # own length pools nothing and its write lands in the trash block.
        bs = self.block_size
        K = (S - 1) // bs                                          # e = bs, 2bs, ..., K*bs < S
        if K > 0:
            e = torch.arange(1, K + 1, device=dev) * bs                        # [K]
            ok = (e.view(1, K) < L) & (e.view(1, K) >= r)                      # [B, K]
            tok = e.view(K, 1) - r + torch.arange(r, device=dev).view(1, r)    # [K, r]: window [e-r, e)
            gi = tok.clamp(min=0).reshape(1, K * r, 1).expand(B, K * r, d)
            wkv = torch.gather(kv[..., :d], 1, gi).reshape(B * K, r, d)
            wsc = torch.gather(sc[..., :d], 1, gi).reshape(B * K, r, d)
            m, l, acc = pool(wkv, wsc, ok.reshape(B * K, 1).expand(B * K, r))
            col = (e // bs - 1).clamp(max=block_table.shape[1] - 1)            # the block of token e-1
            blk_e = torch.gather(block_table.long(), 1, col.view(1, K).expand(B, K))
            ring = ((e // r) % self.coff).view(1, K).expand(B, K)
            if self.trash_block is not None:
                blk_e = torch.where(ok, blk_e, torch.full_like(blk_e, self.trash_block))
                blk_e = self._ra(blk_e)        # ring addresses (W6: planes; no plane -> trash row)
                self.m[layer_row, blk_e, ring] = m.view(B, K, d)
                self.l[layer_row, blk_e, ring] = l.view(B, K, d)
                self.acc[layer_row, blk_e, ring] = acc.view(B, K, d)
            else:
                keep = ok.reshape(-1)          # one host sync; the batched callers pass a trash block
                be, rg = self._ra(blk_e.reshape(-1)[keep]), ring.reshape(-1)[keep]
                self.m[layer_row, be, rg] = m[keep]
                self.l[layer_row, be, rg] = l[keep]
                self.acc[layer_row, be, rg] = acc[keep]
        # items: (token, first half) then (token, second half)
        ikv = torch.cat([kv[..., :d], kv[..., d:]], dim=1)          # [B, 2S, d]
        isc = torch.cat([sc[..., :d], sc[..., d:]], dim=1)
        in_win = (p >= cutoff) & (p < L)                           # window j's tokens
        prev_win = (p >= cutoff - r) & (p < cutoff)                # window j-1's tokens
        zero = torch.zeros_like(in_win)
        # entry j: window j-1 through the first half, window j through the second
        m, l, acc = pool(ikv, isc, torch.cat([prev_win, in_win], dim=1))
        rj = j % self.coff
        blk = self._ra(blk)        # the ring address of each row's last block (W6: its plane)
        self.m[layer_row, blk, rj] = m
        self.l[layer_row, blk, rj] = l
        self.acc[layer_row, blk, rj] = acc
        # entry j+1: window j through the first half so far
        m, l, acc = pool(ikv, isc, torch.cat([in_win, zero], dim=1))
        rn = (j + 1) % self.coff
        self.m[layer_row, blk, rn] = m
        self.l[layer_row, blk, rn] = l
        self.acc[layer_row, blk, rn] = acc

    def close_straddling_entry(self, layer_row: int,
                               block_table_row: torch.Tensor,
                               start_pos: int, kv: torch.Tensor,
                               score: torch.Tensor,
                               ape: torch.Tensor) -> torch.Tensor:
        """Close the one overlap entry that straddles a prefix-cache cut.

        Entry ``j0 = start_pos // ratio`` pools window ``j0 - 1``'s FIRST-half
        dims -- already pooled into the open accumulator by the request that
        cached the prefix -- with window ``j0``'s SECOND-half dims, the first
        ``ratio`` tokens of the suffix. A batch pooling of the suffix alone
        has no predecessor window for its local entry 0, so it pools those
        dims from ``ratio`` slots where the full sequence pools ``2 * ratio``
        -- a different entry. Close the carried accumulator instead.
        The ring is left CONTENT-ADDRESSED (2026-09-11, PR #766 finding 4):
        dst is closed then reset as before, but src RETAINS entry j0's
        carried accumulator -- seed_prefill's per-block seeding wrote it as a
        pure function of the prefix's own tokens, so every sharer of the
        prefix copies the same state and the owner's later decode carries
        from an intact ring. src is never cleared on reuse (no block-free
        hook); safety rests on content-addressing, not clear-on-reuse.
        """
        if not self.overlap:
            raise ValueError(
                "only an overlap (coff=2) entry straddles a prefix-cache cut; "
                f"a ratio-{self.ratio} entry pools a single window, entirely "
                "on one side of it")
        if start_pos <= 0 or start_pos % self.ratio:
            raise ValueError(
                f"a straddling entry needs a positive ratio-aligned start, "
                f"got {start_pos} at ratio {self.ratio}")
        r, d = self.ratio, self.width
        if kv.shape[0] < r:
            raise ValueError(
                f"entry {start_pos // r} cannot close from {kv.shape[0]} "
                f"suffix tokens (< ratio {r}); it stays open and is "
                f"seed_prefill's to continue")
        j0 = start_pos // r
        row1 = block_table_row.view(-1)
        src = self.token_block(row1, start_pos - 1)
        dst = self.token_block(row1, start_pos)
        if src != dst:
            # NON-DESTRUCTIVE CARRY: copy the shared prefix block's ring into
            # dst; src keeps its state for the next sharer and the owner.
            self._assert_carried_state(layer_row, src, j0)
            self.carry_across(layer_row, src, dst)
        dst = self._ra(dst)         # from here the ring address (W6: dst's plane)
        # The cut is ratio-aligned, so these tokens take slots 0..r-1 of the
        # positional bias, second-half dims only -- window j0's own tokens.
        self._absorb_many(layer_row, dst, j0, kv[:r, d:],
                          score[:r, d:] + ape[:, d:], reset=False)
        ent = self.close(layer_row, dst, j0)
        self.reset_slot(layer_row, dst, j0)
        return ent

    def write_entries_prefill(self, layer_row: int,
                              block_table_row: torch.Tensor,
                              entries: torch.Tensor,
                              entry_offset: int = 0) -> None:
        """Store ``[n, width]`` finished entries, starting at ``entry_offset``.

        ``entry_offset`` is the ABSOLUTE entry index of ``entries[0]`` — a
        prefix-cache suffix prefill starts at
        ``start_pos // ratio`` (the runner guards ratio alignment), and its
        blocks were written by the request that cached the prefix. Default 0
        keeps the whole-prompt contract byte-identical.
        """
        n = entries.shape[0]
        if n == 0:
            return
        e = torch.arange(n, device=entries.device) + int(entry_offset)
        bi = (e * self.ratio) // self.block_size
        if int(bi.max()) >= block_table_row.numel():
            raise IndexError(
                f"{n} entries (offset {entry_offset}) at ratio {self.ratio} "
                f"need block index {int(bi.max())}, row has "
                f"{block_table_row.numel()}")
        blocks = block_table_row.long()[bi]
        self.entries[layer_row, blocks, e % self.entries_per_block] = \
            entries.to(self.entries.dtype)
        self._mark_indexer_keyed(blocks)

    def feed_chunk(self, layer_row: int, block_table_row: torch.Tensor,
                   start_pos: int, kv: torch.Tensor, score: torch.Tensor,
                   ape: torch.Tensor, p_dev: torch.Tensor | None = None):
        """Feed tokens ``start_pos .. start_pos + s - 1`` of ONE sequence whose
        arenas already hold everything before ``start_pos`` -- the compressor
        half of a prefill that starts mid-sequence (chunk 2+ of a chunked
        prefill, a prefix-cache suffix, the replay after a preempt).

        Two forms, same arithmetic, same result (``tests/test_v4_chunk_feed_batched.py``
        pins the entries and every touched block's ring to the serial form):

        * `_feed_chunk_batched` -- every entry that opens AND closes inside the
          chunk is one batched online-softmax over its rows, all entries at
          once; only the entry carried across ``start_pos`` and the ring state
          each block is left with are handled by name. ~20 tensor ops per call.
        * `_feed_chunk_serial` -- the original block-by-block, entry-by-entry
          loop. It is the reference, and the path for the shapes the batched
          form does not take (``start_pos`` not a multiple of ``ratio``, a chunk
          shorter than one window, ``start_pos == 0``).

        WHY. The serial form closed ~512 entries per layer per lane for a
        2,048-token chunk of a ratio-4 layer, each 15-25 small launches, so a
        chunk cost ~6.6 s on a B300 (~300 tok/s) whatever the context length
        (measured 2026-10-04: 509 / 341 / 291 / 287 tok/s at 4k / 8k / 16k /
        60k). Every agent turn past the first 2,048 tokens of a conversation
        went through it. ``TND_V4_CHUNK_FEED_BATCHED=0`` selects the serial form.
        """
        batched = self._chunk_batched_ok(start_pos, int(kv.shape[0]))
        if _FEED_LOG:
            _note_feed_path(batched, int(start_pos), int(kv.shape[0]), self.ratio)
        if batched:
            return self._feed_chunk_batched(layer_row, block_table_row, start_pos,
                                            kv, score, ape, p_dev=p_dev)
        if p_dev is not None:
            raise ValueError("a device start position needs the batched feed "
                             f"(start {start_pos}, {int(kv.shape[0])} rows, ratio {self.ratio})")
        return self._feed_chunk_serial(layer_row, block_table_row, start_pos,
                                       kv, score, ape)

    def _chunk_batched_ok(self, start_pos: int, s: int) -> bool:
        """The batched form's preconditions: ``start_pos > 0``, at least one
        window's worth of rows in the chunk, and windows that never straddle a
        block boundary (``ratio | block_size``, true for every V4 arena).

        The chunk start need NOT be window-aligned (2026-10-11): the scheduler's
        shared prefill budget leaves most chunks of a shared step starting
        mid-window, and before this every such chunk took the serial loop
        #830 replaced. The partial first window is the "head" handled by name
        in `_feed_chunk_batched`."""
        r = self.ratio
        return (_chunk_feed_batched_on() and int(start_pos) > 0
                and s >= r and self.block_size % r == 0)

    def _feed_chunk_batched(self, layer_row: int, block_table_row: torch.Tensor,
                            start_pos: int, kv: torch.Tensor, score: torch.Tensor,
                            ape: torch.Tensor, p_dev: torch.Tensor | None = None):
        """`feed_chunk` with every in-chunk entry pooled at once.

        Notation: ``p`` = start_pos, ``end`` = p + s, windows ``w`` are
        ``[w*ratio, (w+1)*ratio)``; ``w0 = p // ratio`` is the first window in
        the chunk and ``n_w = s // ratio`` windows lie fully inside it.

        Entries. Without overlap, entry ``j`` pools window ``j``. With overlap,
        entry ``j`` pools window ``j-1``'s FIRST-half projection (``kv[:, :d]``)
        together with window ``j``'s SECOND-half projection (``kv[:, d:]``) into
        one accumulator -- `_feed_segment` absorbs those two row sets one after
        the other; here each half is a per-window reduction and the two are
        merged with the same two-state online-softmax rule `_absorb_many` uses.
        The entries that close in the chunk are ``w0 .. w0 + n_w - 1``. Entry
        ``w0``'s first half is window ``w0 - 1``, before the chunk: that half is
        the accumulator the earlier tokens left in the ring (read from the
        block of token ``p - 1``), merged with the fresh second half.

        Ring state. The serial form leaves every block the chunk crosses with
        the open accumulators as of its last token (`feed_chunk`'s BLOCK BY
        BLOCK note). With ``ratio | block_size`` and ``p`` aligned, a block
        ending at ``q`` has: entry ``q/ratio - 1`` just closed (its slot reset)
        and, with overlap, entry ``q/ratio`` open with window ``q/ratio - 1``'s
        first half absorbed. The last block holds the open entries
        ``j_o = end // ratio`` (first half = last full window, second half =
        the tail rows past the last full window) and, with overlap and a
        non-empty tail, ``j_o + 1`` (the tail's first half). Those states are
        written directly; nothing else in the ring changes.

        ``p_dev`` (CUDA-graph capture of chunk 2+, `V4ForCausalLM._ChunkGraphs`):
        the start position as a 0-d device tensor. Every index into the block
        table and every entry id is then computed from it, so a captured feed
        replays at any start. ``start_pos`` is still passed -- a representative
        start -- and drives the Python-side shape of the computation, which
        must therefore not depend on the start: the chunk has to start and end
        on a block boundary (no head window, no tail, and every ring-slot
        parity a constant). That is checked here.
        """
        r, d, bs, coff = self.ratio, self.width, self.block_size, self.coff
        p, s = int(start_pos), int(kv.shape[0])
        if p_dev is not None and (p % bs or s % bs or bs % (r * coff)):
            raise ValueError(
                f"a device start position needs a block-aligned chunk; got start {p}, "
                f"{s} rows, block size {bs}")
        # where block/entry indices come from: the device position when captured
        p_off = p_dev if p_dev is not None else p
        end = p + s
        dev = kv.device
        row1 = block_table_row.view(-1)
        sc = score + ape[(torch.arange(s, device=dev) + p) % r]          # [s, coff*d]

        # HEAD (2026-10-11): a chunk starting mid-window. ``off`` tokens of
        # window ``w0`` were fed before the chunk and sit in the ring; the
        # chunk's first ``h = r - off`` rows complete that window. With ``off
        # == 0`` there is no head and ``w0`` is the first full window, the
        # original arithmetic. ``w1 = w0 + nh`` is the first FULL window in the
        # chunk; ``m_w[k]`` is window ``w1 + k``.
        w0 = p // r
        off = p % r
        h = (r - off) if off else 0
        nh = 1 if h else 0
        w1 = w0 + nh
        if h:
            kvh = kv[:h].view(h, coff, d)
            sch = sc[:h].view(h, coff, d)
            m_h = sch.amax(dim=0)
            e_h = torch.exp(sch - m_h)
            l_h = e_h.sum(dim=0)
            acc_h = (kvh * e_h).sum(dim=0)                                  # [coff, d]

        n_w = (s - h) // r
        full = n_w * r
        # Per-window, per-half stats of the full windows: [n_w, coff, d].
        kvw = kv[h:h + full].view(n_w, r, coff, d)
        scw = sc[h:h + full].view(n_w, r, coff, d)
        m_w = scw.amax(dim=1)
        e_w = torch.exp(scw - m_w.unsqueeze(1))
        l_w = e_w.sum(dim=1)
        acc_w = (kvw * e_w).sum(dim=1)
        tail = s - h - full
        if tail:
            kvt = kv[h + full:].view(tail, coff, d)
            sct = sc[h + full:].view(tail, coff, d)
            m_t = sct.amax(dim=0)
            e_t = torch.exp(sct - m_t)
            l_t = e_t.sum(dim=0)
            acc_t = (kvt * e_t).sum(dim=0)                                  # [coff, d]

        neg = torch.full((d,), _NEG_INF, device=dev, dtype=kv.dtype)
        zero = torch.zeros((d,), device=dev, dtype=kv.dtype)

        def merge(m0, l0, a0, m1, l1, a1):
            """Two accumulators -> one; `_absorb_many`'s non-reset rule."""
            mm = torch.maximum(m0, m1)
            finite = torch.isfinite(mm)
            z = torch.zeros_like(mm)
            s0 = torch.where(finite, torch.exp(torch.where(finite, m0 - mm, mm)), z)
            s1 = torch.where(finite, torch.exp(torch.where(finite, m1 - mm, mm)), z)
            return mm, l0 * s0 + l1 * s1, a0 * s0 + a1 * s1

        def closed_vec(l, acc):
            """`close`'s formula."""
            return torch.where(l > 0, acc / torch.where(l > 0, l, torch.ones_like(l)),
                               torch.zeros_like(acc))

        # Every index below is a 1-element tensor, not a Python int and not a
        # 0-d tensor: a 0-d tensor index is read back to the host (`__index__`),
        # one device sync per use. The block-table bound is checked here, on
        # host ints, once.
        if (end - 1) // bs >= row1.numel():
            raise IndexError(
                f"position {end - 1} needs block index {(end - 1) // bs} but the "
                f"block table row has {row1.numel()} entries")

        def ring_at(src, slot):
            return (self.m[layer_row, src, slot][0], self.l[layer_row, src, slot][0],
                    self.acc[layer_row, src, slot][0])

        # The block holding token p-1 carries the accumulators open at p.
        if (self.plane_of is not None and p_dev is None
                and not self._has_plane(int(row1[(p - 1) // bs]))):
            # W6, eager only (a captured chunk cannot read the host): the state the
            # chunk continues is on that block's plane, and it has none.
            raise ValueError(
                f"chunk at {p}: block {int(row1[(p - 1) // bs])} of token {p - 1} holds no "
                f"window plane, so the open accumulators it carries are gone")
        src = self._ra(row1.long()[(p_off - 1) // bs
                                   + torch.zeros(1, dtype=torch.long, device=dev)])
        # A(w0): window w0's FIRST-half accumulator (overlap lanes only). With a
        # head it is the ring's open slot for entry w0+1 (window w0's first
        # half as fed before p) merged with the head rows' first half.
        A0 = None
        if coff > 1 and h:
            A0 = merge(*ring_at(src, (w0 + 1) % coff), m_h[0], l_h[0], acc_h[0])

        js = torch.arange(nh + n_w, device=dev, dtype=torch.long) + p_off // r
        if coff == 1:
            parts = []
            if h:
                # entry w0 closes with the head: carried rows + head rows
                mm0, ll0, aa0 = merge(*ring_at(src, w0 % coff), m_h[0], l_h[0], acc_h[0])
                parts.append(closed_vec(ll0, aa0).unsqueeze(0))
            if n_w:
                parts.append(closed_vec(l_w[:, 0], acc_w[:, 0]))              # [n_w, d]
            vecs = torch.cat(parts, dim=0)
        else:
            parts = []
            # entry w0: the ring's open slot for it (A of window w0-1 and the
            # second half of window w0's rows fed before p) + B of the rest of
            # window w0 (head rows, or the first full window when aligned)
            if h:
                mB, lB, aB = m_h[1], l_h[1], acc_h[1]
            else:
                mB, lB, aB = m_w[0, 1], l_w[0, 1], acc_w[0, 1]
            mm0, ll0, aa0 = merge(*ring_at(src, w0 % coff), mB, lB, aB)
            parts.append(closed_vec(ll0, aa0).unsqueeze(0))
            # entries w1 .. w1+n_w-1 (head) / w0+1 .. w0+n_w-1 (aligned):
            # merge(A of the window before, B of this window)
            if h and n_w:
                mA = torch.cat([A0[0].unsqueeze(0), m_w[:-1, 0]], dim=0)
                lA = torch.cat([A0[1].unsqueeze(0), l_w[:-1, 0]], dim=0)
                aA = torch.cat([A0[2].unsqueeze(0), acc_w[:-1, 0]], dim=0)
                mm, ll, aa = merge(mA, lA, aA, m_w[:, 1], l_w[:, 1], acc_w[:, 1])
                parts.append(closed_vec(ll, aa))                              # [n_w, d]
            elif n_w > 1:
                mm, ll, aa = merge(m_w[:-1, 0], l_w[:-1, 0], acc_w[:-1, 0],
                                   m_w[1:, 1], l_w[1:, 1], acc_w[1:, 1])
                parts.append(closed_vec(ll, aa))                              # [n_w-1, d]
            vecs = torch.cat(parts, dim=0)

        def A_of(j):
            """Window ``j``'s first-half accumulator, ``w0 <= j < w1 + n_w``."""
            if j == w0 and h:
                return A0
            k = j - w1
            return m_w[k, 0], l_w[k, 0], acc_w[k, 0]

        # ---- ring state of every block the chunk touches -------------------
        # Built on the device: `torch.tensor(list, device=cuda)` is a pageable
        # host->device copy, i.e. a sync, on every feed.
        n_st = 1 + len(range((p // bs + 1) * bs, end, bs))
        # (ring addresses. Per request, every block of the chunk is bound to
        # the request's bank, so the per-block writes below leave the bank with
        # the state at the chunk's end: the last block's write comes last.)
        blocks = self._ra(row1.long()[p_off // bs + torch.arange(n_st, device=dev)])
        last = blocks[-1:]
        if n_st > 1:
            inner = blocks[:-1]                                              # blocks ending inside the chunk
            q = (p_off // bs + 1 + torch.arange(n_st - 1, device=dev)) * bs  # each block's end position
            jq = q // r                                                      # entry open at that boundary
            # the slot of the entry that just closed: reset
            self.m[layer_row, inner, (jq - 1) % coff] = neg
            self.l[layer_row, inner, (jq - 1) % coff] = zero
            self.acc[layer_row, inner, (jq - 1) % coff] = zero
            if coff > 1:
                # the open entry jq holds window jq-1's first half. Block ends
                # are window-aligned (ratio | block_size) and past the head, so
                # jq-1 >= w0; it is w0 itself only when the head ends on a
                # block boundary, which is the A0 case.
                k = jq - 1 - (p_off // r + nh)                               # index into m_w; -1 = A0
                if n_w:
                    kk = k.clamp(min=0)
                    mA, lA, aA = m_w[kk, 0], l_w[kk, 0], acc_w[kk, 0]
                    if h:
                        is_head = (k < 0).unsqueeze(-1)
                        mA = torch.where(is_head, A0[0].unsqueeze(0), mA)
                        lA = torch.where(is_head, A0[1].unsqueeze(0), lA)
                        aA = torch.where(is_head, A0[2].unsqueeze(0), aA)
                else:
                    # No full window in the chunk: a head and a tail only
                    # (``r <= s < 2r - off``), and the chunk still crosses a
                    # block boundary. ``m_w`` is empty, and gathering from it
                    # raised "index is out of bounds for dimension with size
                    # 0" (2026-10-12, DeepSeek-V4-Flash served under the
                    # prefill-admission cap: a 4-6 token chunk of a ratio-4
                    # lane starting mid-window at the end of a block). The one
                    # block end inside such a chunk is the head's window end
                    # (``q == w1 * r``, so ``k == -1`` for every inner block):
                    # the entry open there is A0.
                    n_in = int(inner.numel())
                    mA = A0[0].unsqueeze(0).expand(n_in, -1)
                    lA = A0[1].unsqueeze(0).expand(n_in, -1)
                    aA = A0[2].unsqueeze(0).expand(n_in, -1)
                self.m[layer_row, inner, jq % coff] = mA
                self.l[layer_row, inner, jq % coff] = lA
                self.acc[layer_row, inner, jq % coff] = aA
        j_o = w1 + n_w                                                       # the entry open at the end
        if coff == 1:
            if tail:
                self.m[layer_row, last, 0] = m_t[0]
                self.l[layer_row, last, 0] = l_t[0]
                self.acc[layer_row, last, 0] = acc_t[0]
            else:
                self.m[layer_row, last, 0] = neg
                self.l[layer_row, last, 0] = zero
                self.acc[layer_row, last, 0] = zero
        else:
            mA, lA, aA = A_of(j_o - 1)
            if tail:
                mA, lA, aA = merge(mA, lA, aA, m_t[1], l_t[1], acc_t[1])
            self.m[layer_row, last, j_o % coff] = mA
            self.l[layer_row, last, j_o % coff] = lA
            self.acc[layer_row, last, j_o % coff] = aA
            nxt = (j_o + 1) % coff
            if tail:
                self.m[layer_row, last, nxt] = m_t[0]
                self.l[layer_row, last, nxt] = l_t[0]
                self.acc[layer_row, last, nxt] = acc_t[0]
            else:
                self.m[layer_row, last, nxt] = neg
                self.l[layer_row, last, nxt] = zero
                self.acc[layer_row, last, nxt] = zero
        return js, vecs

    def _feed_chunk_serial(self, layer_row: int, block_table_row: torch.Tensor,
                           start_pos: int, kv: torch.Tensor, score: torch.Tensor,
                           ape: torch.Tensor):
        """Feed tokens ``start_pos .. start_pos + s - 1`` of ONE sequence whose
        arenas already hold everything before ``start_pos``.

        This is the compressor half of a prefill that starts mid-sequence: the
        output replay after a preempt/resume, chunk 2+ of a chunked prefill, or
        a prefix-cache suffix. `seed_prefill` assumes the sequence starts at 0
        and resets every accumulator; here the entries still open at
        ``start_pos`` (entry ``start_pos // ratio``, and with overlap the next
        one) keep what the earlier tokens put in them and the chunk's tokens
        are merged in.

        Same arithmetic as `feed`, one entry at a time instead of one token at
        a time: each entry the chunk touches gets its rows absorbed in one
        online-softmax pass (`_absorb_many`), so a 64-token replay costs
        ``64 / ratio + 2`` small updates per layer instead of 64 full steps.

        BLOCK BY BLOCK (2026-09-16). The chunk is fed one block segment at a
        time, and the open accumulators are carried at every block boundary it
        crosses -- exactly where `feed` carries them. Each block the chunk
        leaves therefore holds the open accumulators as of its last token:
        entry ``e // ratio`` with window ``e - ratio .. e - 1``'s first-half
        dims and a cleared slot beside it, the per-block seed that
        `seed_prefill` writes and that a prefix-cache sharer starting at ``e``
        carries (PR #766 finding 4). Carrying once, straight to the chunk's
        last block, left every interior block with its PRE-chunk ring -- a
        sharer cutting there carried the wrong open entry.

        ``kv``/``score`` are ``[s, coff * width]`` fp32 -- `wkv_c(x)` and
        `wgate(x)` for the chunk, ``score`` WITHOUT ``ape``.

        Returns ``(js, entries)``: the indices of the entries that CLOSED inside
        the chunk (``[n]`` long) and their raw ``acc / l`` vectors
        (``[n, width]`` fp32, before norm and RoPE). The still-open
        accumulators are left where the next `feed` at ``start_pos + s``
        expects them: in the block of the chunk's last token.
        """
        r, d = self.ratio, self.width
        p, s = int(start_pos), int(kv.shape[0])
        dev = kv.device
        if s <= 0:
            return (torch.zeros(0, dtype=torch.long, device=dev),
                    kv.new_zeros((0, d)))
        end = p + s
        sc = score + ape[(torch.arange(s, device=dev) + p) % r]
        js, closed = [], []
        lo = p
        while lo < end:
            hi = min(end, (lo // self.block_size + 1) * self.block_size)
            self._feed_segment(layer_row, block_table_row, lo, hi,
                               kv[lo - p:hi - p], sc[lo - p:hi - p], js, closed)
            lo = hi
        if not js:
            return (torch.zeros(0, dtype=torch.long, device=dev),
                    kv.new_zeros((0, d)))
        from tnd.models.deepseek_v4_attention import _to_device
        return _to_device(torch.tensor(js, dtype=torch.long), dev), torch.stack(closed)

    def _feed_segment(self, layer_row: int, block_table_row: torch.Tensor,
                      p: int, end: int, kv: torch.Tensor, sc: torch.Tensor,
                      js: list, closed: list) -> None:
        """`feed_chunk`'s body for tokens ``p .. end - 1``, all in ONE block.

        ``kv``/``sc`` are the segment's rows (``sc`` with ``ape`` added). The
        entries that close inside the segment are appended to ``js``/``closed``.
        """
        r, d = self.ratio, self.width
        # WHERE THE ACCUMULATORS LIVE: the block of the token being fed (see
        # `token_block`); every update and close below addresses it. The
        # segment's first token may be the first of its block, in which case
        # the open accumulators are carried in from the previous block first --
        # a copy, so the block left behind keeps them as its per-block seed.
        blk = self.token_block(block_table_row, end - 1)
        if p > 0:
            prev = self.token_block(block_table_row, p - 1)
            if prev != blk:
                self.carry_across(layer_row, prev, blk)
        blk = self._ra(blk)         # from here `blk` addresses the ring only

        def rows(lo, hi, cols):
            lo, hi = max(lo, p), min(hi, end)
            if hi <= lo:
                return None
            return kv[lo - p:hi - p, cols], sc[lo - p:hi - p, cols]

        j_lo = p // r
        j_hi = (end - 1) // r + (1 if self.overlap else 0)
        for j in range(j_lo, j_hi + 1):
            if self.overlap:
                # Entry j is OPENED by window j-1's first token (entry 0 by
                # its own) and takes window j-1's first-half dims and window
                # j's second-half dims -- exactly `feed`'s bookkeeping.
                opening = (j - 1) * r if j > 0 else 0
                reset = p <= opening < end
                a = rows((j - 1) * r, j * r, slice(0, d)) if j > 0 else None
                b = rows(j * r, (j + 1) * r, slice(d, 2 * d))
                if reset or a is not None:
                    ka, sa = a if a is not None else (kv.new_zeros((0, d)),
                                                      sc.new_zeros((0, d)))
                    self._absorb_many(layer_row, blk, j, ka, sa, reset=reset)
                    reset = False
                if b is not None:
                    self._absorb_many(layer_row, blk, j, b[0], b[1], reset=reset)
            else:
                reset = p <= j * r < end
                a = rows(j * r, (j + 1) * r, slice(0, d))
                if reset or a is not None:
                    ka, sa = a if a is not None else (kv.new_zeros((0, d)),
                                                      sc.new_zeros((0, d)))
                    self._absorb_many(layer_row, blk, j, ka, sa, reset=reset)
            if (j + 1) * r <= end:
                # closes on the last token of window j, which is in the segment
                js.append(j)
                closed.append(self.close(layer_row, blk, j))
                self.reset_slot(layer_row, blk, j)   # CLEAR ON CLOSE, see `feed_planned`

    def feed_chunk_pooled(self, layer_row: int, block_table_row: torch.Tensor,
                          start_pos: int, kv: torch.Tensor, score: torch.Tensor,
                          ape: torch.Tensor):
        """`feed_chunk` with the chunk pooled in one pass. Same arguments, same
        return value ``(js, entries)``, same arena state afterwards.

        `feed_chunk` walks the chunk one compressed entry at a time: about
        ``s / ratio`` Python iterations per call, several small kernels each.
        This pools every entry the chunk closes with the prefill's own pooling
        (`compress_prefill`), then fixes the two places where a chunk differs
        from a prompt that starts at 0 -- the same three steps the prefix-cache
        suffix prefill of #765 took:

          * the entry that STRADDLES the start (ratio 4 only): entry
            ``start // ratio`` already holds the previous window's first-half
            dims in the arena's open accumulator, which a pooling of the chunk
            alone cannot see. `close_straddling_entry` closes that accumulator
            and its result replaces the pooled entry 0;
          * the open accumulators the chunk leaves, in the block of its last
            token and at every interior block end: `seed_prefill(start_pos)`.

        Pooling needs the chunk to start on a window boundary (its slots and
        the positional bias `ape` are taken from the window's start). A chunk
        that starts inside a window feeds the tokens up to the next boundary
        through `feed_chunk` -- at most ``ratio - 1`` of them -- and pools the
        rest.
        """
        r = self.ratio
        p, s = int(start_pos), int(kv.shape[0])
        dev = kv.device
        if s <= 0:
            return (torch.zeros(0, dtype=torch.long, device=dev),
                    kv.new_zeros((0, self.width)))
        head = min((-p) % r, s)
        js_parts, ent_parts = [], []
        if head:
            js_h, ent_h = self.feed_chunk(layer_row, block_table_row, p,
                                          kv[:head], score[:head], ape)
            js_parts.append(js_h)
            ent_parts.append(ent_h)
        if head < s:
            a = p + head                                  # a window boundary
            kv_a, sc_a = kv[head:], score[head:]
            pooled, _, _, cutoff = compress_prefill(
                kv_a.unsqueeze(0), sc_a.unsqueeze(0), ape, r, self.width)
            if pooled is not None:
                ent = pooled[0]                           # [cutoff // r, width]
                if self.overlap and a > 0:
                    # Local entry 0 pooled window j0's second half alone; the
                    # real entry j0 also holds window j0-1's first half, in the
                    # open accumulator the earlier tokens left.
                    raw0 = self.close_straddling_entry(layer_row, block_table_row,
                                                       a, kv_a, sc_a, ape)
                    ent = torch.cat([raw0.view(1, -1).to(ent.dtype), ent[1:]])
                js_parts.append(torch.arange(cutoff // r, device=dev,
                                             dtype=torch.long) + a // r)
                ent_parts.append(ent)
            self.seed_prefill(layer_row, block_table_row, kv_a, sc_a, ape,
                              s - head, start_pos=a)
        if not js_parts:
            return (torch.zeros(0, dtype=torch.long, device=dev),
                    kv.new_zeros((0, self.width)))
        return torch.cat(js_parts), torch.cat(ent_parts)

    def write_entries_at(self, layer_row: int, block_table_row: torch.Tensor,
                         js: torch.Tensor, vecs: torch.Tensor,
                         max_entry: int | None = None) -> None:
        """Store finished entries ``js`` (``[n]``) of one sequence, ``vecs``
        ``[n, width]``, where attention will look for them.

        ``max_entry``: a host-side upper bound on ``js`` (a chunk's caller knows
        it from its start and length). Given, the block-table bound is checked
        on host ints instead of reading ``js.max()`` back from the device."""
        n = int(js.numel())
        if n == 0:
            return
        bi = (js * self.ratio) // self.block_size
        if max_entry is not None:
            if (max_entry * self.ratio) // self.block_size >= block_table_row.numel():
                raise IndexError(
                    f"entry {max_entry} at ratio {self.ratio} needs block index "
                    f"{(max_entry * self.ratio) // self.block_size}, row has "
                    f"{block_table_row.numel()}")
        elif int(bi.max()) >= block_table_row.numel():
            raise IndexError(
                f"entry {int(js.max())} at ratio {self.ratio} needs block index "
                f"{int(bi.max())}, row has {block_table_row.numel()}")
        blocks = block_table_row.long()[bi]
        self.entries[layer_row, blocks, js % self.entries_per_block] = \
            vecs.to(self.entries.dtype)
        self._mark_indexer_keyed(blocks)

    # ---- the whole-sequence path -------------------------------------------

    def feed_prefill(self, layer_row: int, block_table_row: torch.Tensor,
                     kv: torch.Tensor, score: torch.Tensor,
                     ape: torch.Tensor, start_pos: int = 0):
        """Feed a run of tokens. ``kv``/``score`` are ``[s, coff * width]``.

        Same recurrence, one token at a time, so prefill and decode cannot drift
        apart: there is only one implementation of the arithmetic.
        """
        out = []
        for i in range(kv.shape[0]):
            r = self.feed(layer_row, block_table_row, start_pos + i,
                          kv[i], score[i], ape)
            if r is not None:
                out.append(r)
        return out
