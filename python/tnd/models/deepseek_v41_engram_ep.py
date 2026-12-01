"""DeepSeek-V4.1 Engram lookups when each EP rank has its own tokens.

Under DEP (data-parallel attention, experts split over the ranks), each GPU
serves different requests, and each holds 1/world of every Engram table's rows
(``EngramTable(shard=(rank, world))``). A token's rows mostly live on other
ranks. So a lookup is an exchange, not the reference's all-reduce: the
reference's all-reduce sums every shard's lookup of the SAME tokens, which only
works when all ranks see one batch.

One lookup, per Engram layer and forward:

1. route: group this rank's row ids by the rank that owns them
   (``id // rows_per_shard``).
2. exchange: send each owner the ids it owns.
3. serve: each owner reads its rows as stored, FP8 payload plus E8M0 scales
   (264 bytes a row on V4.1-Flash), with ``EngramTable.read_rows``.
4. exchange: send the rows back.
5. gather: put each row back in its place and dequantise. The arithmetic is
   ``EngramTable.forward``'s, so the result equals a whole-table lookup bit for
   bit.

Both exchanges are collectives. Every rank must make them on every forward,
including the attention-free forwards a rank runs under the EP convoy's
lockstep, with empty lists then (``EngramExchange.dummy``).

The exchange itself is the model-agnostic ``tnd.models.row_exchange.RowShardExchange``:
fixed-capacity segments, ids deduplicated, no host sync, both all-to-alls on
every call. Its transport is ``row_exchange.NcclTransport`` on a GPU (the EP
dispatcher's NCCL communicator, ``torch.ops.tnd_ep.all_to_all_bytes``) or
``ThreadTransport`` here for CPU tests (``exchange(list) -> list``, adapted).

Part of the V4.1-Flash 8x B300 placement work, Phase 2.
"""

from __future__ import annotations

import threading
from typing import Protocol

import torch

from tnd.models.deepseek_v41_layers import EngramTable
from tnd.models.row_exchange import RowShardExchange

# Ids one lookup may carry on one rank when the caller gives no capacity: CPU
# tests. A serving rank passes its step's token budget x n_hash_cols, which no
# call can exceed.
DEFAULT_CAPACITY = 4096

__all__ = ["EngramExchange", "ThreadTransport", "Transport"]


class Transport(Protocol):
    world: int
    rank: int

    def exchange(self, send: list[torch.Tensor]) -> list[torch.Tensor]: ...


class EngramExchange:
    """``lookup`` for one row-sharded Engram table under DEP. Call it with this
    rank's ``hash_ids`` ``[..., cols]``; returns ``[..., cols, head_dim]`` bf16.

    The table serves its rows as stored (FP8 + E8M0 per 32, ``read_rows``) and the
    asker decodes them with ``dequant_rows``: the result equals a whole-table
    lookup bit for bit. ``capacity`` bounds the ids of one call on any rank and
    must be the same on every rank (the segments are fixed-size)."""

    def __init__(self, transport, table: EngramTable, capacity: int | None = None):
        self.table = table
        self.x = RowShardExchange(
            transport, num_rows=table.num_embeddings, part=table.part,
            capacity=capacity or DEFAULT_CAPACITY,
            serve=table.read_rows, decode=table.dequant_rows,
            row_bytes=table.head_dim + table.head_dim // 32)
        self.x.ledger_unit = self
        self.t = self.x.t

    @property
    def calls(self) -> int:
        return self.x.calls

    def __call__(self, hash_ids: torch.Tensor) -> torch.Tensor:
        return self.x(hash_ids).reshape(*hash_ids.shape, self.table.head_dim)

    def dummy(self) -> None:
        """This rank's part of a lookup it has no tokens for: both exchanges,
        nothing asked."""
        self.x.dummy(device=self.table.lookup_device)

    def ep_dummy_exchange(self, pad: int) -> None:
        """`dummy`, for `tnd._ep_ledger.drain`. The exchange is fixed capacity, so
        the forward's pad rows do not change it."""
        self.dummy()


class ThreadTransport:
    """``world`` ranks in one process, one thread each. ``exchange`` blocks until
    every rank has called it, then hands each rank what the others addressed to it.

    A rank that skips an exchange leaves the others waiting. After ``timeout``
    seconds every waiting rank raises ``threading.BrokenBarrierError``, so a
    lockstep bug fails a test instead of hanging it."""

    class _Shared:
        def __init__(self, world: int, timeout: float):
            self.world = world
            self.barrier = threading.Barrier(world, timeout=timeout)
            self.box: list = [None] * world

    def __init__(self, shared: "ThreadTransport._Shared", rank: int):
        self.s, self.world, self.rank = shared, shared.world, rank

    @classmethod
    def group(cls, world: int, timeout: float = 60.0) -> list["ThreadTransport"]:
        shared = cls._Shared(world, timeout)
        return [cls(shared, r) for r in range(world)]

    def exchange(self, send: list[torch.Tensor]) -> list[torch.Tensor]:
        if len(send) != self.world:
            raise ValueError(f"exchange needs one tensor per rank ({self.world}), got {len(send)}")
        self.s.box[self.rank] = send
        self.s.barrier.wait()
        recv = [self.s.box[j][self.rank] for j in range(self.world)]
        self.s.barrier.wait()                  # nobody overwrites a box still being read
        return recv
