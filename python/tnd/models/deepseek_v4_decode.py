"""Decode state for DeepSeek-V4: the per-layer caches a token-at-a-time run needs.

PREFILL AND DECODE ARE DIFFERENT SHAPES, not the same code with seqlen=1.

    prefill  attends cat([kv, kv_compressed]); window ids are raw token
             positions and compressed ids start at `seqlen`.
    decode   attends a PERSISTENT buffer; window ids are ring slots and
             compressed ids start at `window_size`.

So the same compressed block has different ids in the two phases, and a decode
step that reuses the prefill offset reads window KV as if it were compressed --
finite, plausible, wrong.

WHAT EACH LAYER CARRIES:

    window      a ring of `window_size` uncompressed entries. Slot
                `pos % window_size`, overwritten as it wraps.
    compressed  the entries the compressor has emitted so far, appended.
    comp_state  the compressor's rolling window (2d's CompressorState): a
                compressed entry only exists every `ratio` tokens, and the
                tokens in between live here rather than being dropped.
    idx_state   the same for the INDEXER's own compressor on CSA layers. It is
                a separate compressor at index_head_dim with its own rolling
                window, so sharing one state between them would corrupt both.

WHY THE COMPRESSOR STATE IS THE WHOLE POINT. Without it, decode can only emit an
entry when a window happens to align with a step boundary, and the ratio-4
overlap -- which needs the PREVIOUS window's first-half dims -- has nowhere to
come from. `seed_from_prefill` hands the prefill leftovers across that boundary,
which is what makes a prefill-then-decode sequence agree with a single prefill of
the same tokens.
"""
from __future__ import annotations

import torch

from tnd.kernels.v4_compress import CompressorState, coff_for_ratio

__all__ = ["LayerDecodeState", "V4DecodeState"]


class LayerDecodeState:
    """One layer's decode caches."""

    def __init__(self, batch: int, window_size: int, head_dim: int,
                 max_compressed: int, ratio: int, index_head_dim: int | None,
                 device="cpu", dtype=torch.bfloat16):
        self.ratio = ratio
        self.window_size = window_size
        self.head_dim = head_dim
        self.window = torch.zeros(batch, window_size, head_dim,
                                  device=device, dtype=dtype)
        self.window_filled = 0
        self.compressed = torch.zeros(batch, max_compressed, head_dim,
                                      device=device, dtype=dtype)
        self.n_compressed = 0
        self.comp_state = None
        self.idx_state = None
        if ratio:
            self.comp_state = CompressorState(batch, ratio, head_dim,
                                              device=device, dtype=torch.float32)
            if index_head_dim is not None:
                self.idx_state = CompressorState(batch, ratio, index_head_dim,
                                                 device=device,
                                                 dtype=torch.float32)
            self.index_compressed = torch.zeros(
                batch, max_compressed, index_head_dim or head_dim,
                device=device, dtype=dtype)

    def write_window(self, pos: int, kv: torch.Tensor) -> None:
        """Store this token's KV in the ring at ``pos % window_size``."""
        self.window[:, pos % self.window_size] = kv
        self.window_filled = min(self.window_filled + 1, self.window_size)

    def append_compressed(self, entry: torch.Tensor) -> None:
        if self.n_compressed >= self.compressed.shape[1]:
            raise RuntimeError(
                f"compressed cache full ({self.n_compressed} entries). "
                f"max_compressed was sized from max_seq_len // ratio; a longer "
                f"sequence needs a bigger budget, and silently dropping entries "
                f"would drop context.")
        self.compressed[:, self.n_compressed] = entry.squeeze(1)
        self.n_compressed += 1

    def cache(self) -> torch.Tensor:
        """``cat([window, compressed_so_far])`` -- the buffer decode attends.

        The window occupies ``[0, window_size)`` and compressed entries follow,
        so a compressed id is ``window_size + block``. That offset is the decode
        convention and differs from prefill's.
        """
        return torch.cat([self.window, self.compressed[:, : self.n_compressed]],
                         dim=1)


class PagedLayerDecodeState(LayerDecodeState):
    """A layer's decode state whose COMPRESSED entries live in a paged pool.

    The split is deliberate and follows what actually grows:

        window ring   fixed 128 entries on every layer -- 5.375 MiB per
                      sequence on V4-Flash (43 layers x 128 x 512 x 2 B;
                      the entry width is head_dim itself -- the 64 rope dims
                      are inside it), and at max_num_seqs=256 that is 1.34
                      GiB in total. Bounded, so it stays a per-sequence
                      tensor. Paging a fixed-size resource buys nothing and
                      costs an indirection per step.
        compressed    grows with sequence length, so it needs block
                      management, and it is now allocated from
                      BlockManager's blocks via the block table. On
                      V4-Flash the ALLOCATED pools cost 5.41 KiB/token
                      across the stack ({4:21, 128:20} at width 512, bf16),
                      i.e. 5.41 GiB for a 1M-token sequence.

    Entries are WRITTEN into the pool at the slot `entry_slots` computes, and
    READ back by gathering the sequence's own slots. Attention still sees
    ``cat([window, compressed])`` -- the same contiguous view as before -- so the
    index space the attention builds does not change. Only the storage does.

    The gather is not a copy of the arena: it materialises this sequence's
    ``n_compressed`` entries, the same size the per-sequence tensor used to be.
    """

    def __init__(self, paged_cache, layer_idx: int, batch: int, window_size: int,
                 head_dim: int, ratio: int, index_head_dim: int | None,
                 block_ids, device="cpu", dtype=torch.bfloat16):
        # Build the window and the compressor state; the dense `compressed`
        # tensor the base class would allocate is replaced below.
        super().__init__(batch, window_size, head_dim, max_compressed=0,
                         ratio=ratio, index_head_dim=index_head_dim,
                         device=device, dtype=dtype)
        self.paged = paged_cache
        self.layer_idx = layer_idx
        self.block_ids = block_ids
        self._pool_ratio, self._pool_row = paged_cache.layer_slot[layer_idx]
        self.compressed = None            # storage is the pool now

    def _flat(self):
        return self.paged.flat_pool(self._pool_ratio)[self._pool_row]

    def append_compressed(self, entry: torch.Tensor) -> None:
        if not self.ratio:
            raise RuntimeError("a ratio-0 layer has no compressed entries")
        slot = self.paged.entry_slots(self._pool_ratio, self.block_ids,
                                      self.n_compressed + 1,
                                      device=entry.device)[-1]
        self._flat()[slot] = entry.squeeze(1)[0].to(self._flat().dtype)
        self.n_compressed += 1

    def compressed_view(self) -> torch.Tensor:
        """``[b, n_compressed, width]`` gathered from this sequence's slots."""
        if not self.ratio or self.n_compressed == 0:
            return self.window.new_zeros(self.window.shape[0], 0,
                                         self.window.shape[-1])
        slots = self.paged.entry_slots(self._pool_ratio, self.block_ids,
                                       self.n_compressed,
                                       device=self.window.device)
        return self._flat()[slots].unsqueeze(0).to(self.window.dtype)

    def cache(self) -> torch.Tensor:
        return torch.cat([self.window, self.compressed_view()], dim=1)


class V4DecodeState:
    """Decode caches for every layer, plus the position counter."""

    def __init__(self, stack, batch: int, max_seq_len: int, device="cuda",
                 dtype=torch.bfloat16, paged_cache=None, block_ids=None):
        """
        ``paged_cache`` / ``block_ids``: when given, COMPRESSED entries are
        stored in the paged pools at slots derived from the block table, so
        V4's growing KV is allocated by BlockManager. The window ring stays a
        per-sequence tensor either way -- it is fixed at 128 entries per layer
        (5.375 MiB/seq on Flash, 1.34 GiB at max_num_seqs=256), so paging it
        buys nothing and costs an indirection on every step.
        """
        self.stack = stack
        self.batch = batch
        self.max_seq_len = max_seq_len
        self.pos = 0
        self.paged = paged_cache is not None
        self.layers: list[LayerDecodeState] = []
        for li, blk in enumerate(stack.blocks):
            attn = blk.attn
            ratio = attn.compress_ratio
            idx_dim = (attn.indexer.head_dim if attn.indexer is not None else None)
            if paged_cache is not None:
                self.layers.append(PagedLayerDecodeState(
                    paged_cache, li, batch, attn.window_size, attn.head_dim,
                    ratio, idx_dim, block_ids, device=device, dtype=dtype))
            else:
                self.layers.append(LayerDecodeState(
                    batch, attn.window_size, attn.head_dim,
                    max_compressed=(max_seq_len // ratio + 2) if ratio else 0,
                    ratio=ratio, index_head_dim=idx_dim,
                    device=device, dtype=dtype))

    def __len__(self) -> int:
        return len(self.layers)
