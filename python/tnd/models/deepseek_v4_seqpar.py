"""Sequence parallelism for DeepSeek-V4 under tensor parallelism (step T2
of the V4 TP sequence-parallel work).

Under TP every rank holds 1/N of the query heads and the experts, and runs
the per-token work between them -- the mHC mixing (`hc_pre` / `hc_post`),
the Sinkhorn step, the two norms -- on EVERY token. The census of one B200
(a benchmark run, eager, 43 layers, 2,048-token prefill) puts
that at 23 % of a step, so a rank's step is at best ~0.6 of one GPU's and
per-GPU throughput at most ~45 % of one GPU's.

Here the mHC stream lives ROW-SHARDED between the layers: rank ``r`` holds
rows ``[r·T/N, (r+1)·T/N)`` of the step's ``T`` tokens (``T`` = every row of
the batch, flattened). The per-token work runs on those rows. Around the
two sharded sub-layers the rows are exchanged:

    x_local [T/N, d]  --all_gather_rows-->  x [T, d]  --attn / MoE-->  y [T, d] (partial)
                                                       --reduce_scatter_sum-->  y_local [T/N, d]

One reduce-scatter plus one all-gather moves the bytes of the one all-reduce
they replace (`_o_out`, `V4MoE.forward`), so the collective traffic per layer
is unchanged and the per-token work shrinks N-fold. The stream is gathered
once per step when the layer loop returns (the head and the MTP block read
every row).

``T`` is padded to a multiple of ``N`` with zero rows; the pad rows never
reach the attention or the MoE (sliced off after the gather) and come back
as zeros from the reduce-scatter. A step with ``T < N`` still pads to ``N``.
"""
from __future__ import annotations

import torch


class _Identity:
    """No sequence parallelism: every method returns its argument. The loops
    read the same with or without TP."""

    local = None
    active = False
    dpa = False

    def __init__(self, stream=None):
        self.local = stream

    def gather_x(self, x):
        return x

    def scatter_y(self, y):
        return y

    def attn_y(self, y):
        return y

    def span(self):
        return None

    def gather_stream(self, stream):
        return stream


class ShardCtx:
    """One step's shard of the stream. ``shape`` is the full stream's
    ``[..., hc, d]``; ``rows`` its row count; ``rows_pad`` the padded one."""

    active = True

    def __init__(self, sp: "SeqPar", stream: torch.Tensor):
        self.sp = sp
        self.dpa = bool(getattr(sp, "dp_attention", False))
        self.shape = tuple(stream.shape)
        hc, d = self.shape[-2], self.shape[-1]
        self.rows = int(stream.numel() // (hc * d))
        n = sp.world
        self.rows_pad = ((self.rows + n - 1) // n) * n
        flat = stream.reshape(self.rows, hc, d)
        if self.rows_pad != self.rows:
            flat = torch.cat([flat, flat.new_zeros(self.rows_pad - self.rows, hc, d)], 0)
        per = self.rows_pad // n
        self.local = flat[sp.rank * per:(sp.rank + 1) * per].contiguous()   # [T/N, hc, d]

    def gather_x(self, x_local: torch.Tensor) -> torch.Tensor:
        """``[T/N, d]`` (any leading dims of T/N rows) -> the full ``[..., d]``
        the attention or the MoE consumes, pad rows dropped."""
        d = x_local.shape[-1]
        full = self.sp.all_gather_rows(self.sp.group, x_local.reshape(-1, d).contiguous())
        return full[:self.rows].reshape(*self.shape[:-2], d)

    def scatter_y(self, y: torch.Tensor) -> torch.Tensor:
        """The sub-layer's ``[..., d]`` partial sum -> this rank's ``[T/N, d]``
        of the total, pad rows zero."""
        d = y.shape[-1]
        flat = y.reshape(-1, d)
        if self.rows_pad != self.rows:
            flat = torch.cat([flat, flat.new_zeros(self.rows_pad - self.rows, d)], 0)
        return self.sp.reduce_scatter_sum(self.sp.group, flat.contiguous())

    def gather_stream(self, stream_local: torch.Tensor) -> torch.Tensor:
        """``[T/N, hc, d]`` -> the full ``[..., hc, d]`` stream (once per step)."""
        hc, d = self.shape[-2], self.shape[-1]
        full = self.sp.all_gather_rows(self.sp.group, stream_local.reshape(-1, hc, d).contiguous())
        return full[:self.rows].reshape(self.shape)

    # ---- data-parallel attention (step A1 of the V4 TP work) ----

    def span(self) -> tuple[int, int] | None:
        """Under DPA, this rank's REAL rows ``[lo, hi)`` of the step's flat
        rows: the rank-major piece of the padded row count, clipped to the real
        rows (the same split as `v4_index_prefill.RowSpan`). The attention
        computes exactly these rows. None when the attention is head-sharded
        (it then runs every row)."""
        if not self.dpa:
            return None
        return _span(self.rows, self.rows_pad, self.sp.world, self.sp.rank)

    def attn_y(self, y: torch.Tensor) -> torch.Tensor:
        """The attention's output -> this rank's ``[T/N, d]`` of the stream:
        under DPA ``y`` is complete for the rank's rows and is only padded
        (`pad_local`, no collective); else it is a partial over the rank's heads
        and `scatter_y` reduce-scatters it."""
        return self.pad_local(y) if self.dpa else self.scatter_y(y)

    def pad_local(self, y_rows: torch.Tensor) -> torch.Tensor:
        """A sub-layer's output for this rank's real rows, ``[..., n, d]`` with
        ``n = hi - lo``, -> ``[T/N, d]``: the padded piece the stream expects,
        pad rows zero (they never reach the attention or the MoE and are dropped
        at the stream gather)."""
        d = y_rows.shape[-1]
        flat = y_rows.reshape(-1, d)
        per = self.rows_pad // self.sp.world
        if flat.shape[0] == per:
            return flat
        return torch.cat([flat, flat.new_zeros(per - flat.shape[0], d)], 0)


class AllReduceCtx:
    """The all-reduce form of a step under TP (D1 of
    the V4 TP prefill/decode schedule): the stream stays whole on
    every rank and each sub-layer's partial sum is completed by ONE all-reduce,
    two collectives per layer instead of sequence parallelism's four.

    Built for the DECODE loops. At 64 rows the per-token work sequence
    parallelism shards (mHC, norms) is tiny, and v114 measured its two extra
    collectives per layer as +0.9 ms on the decode step's intercept
    (14.2 -> 15.1 ms). The prefill loops keep `ShardCtx`, where the sharded
    work is a quarter of the step."""

    active = False          # not sequence parallel: no row shard, no padding

    def __init__(self, sp: "SeqPar", stream: torch.Tensor):
        self.sp = sp
        self.local = stream
        self.dpa = bool(getattr(sp, "dp_attention", False))
        self.shape = tuple(stream.shape)
        hc, d = self.shape[-2], self.shape[-1]
        self.rows = int(stream.numel() // (hc * d))
        n = sp.world
        self.rows_pad = ((self.rows + n - 1) // n) * n

    def gather_x(self, x):
        return x

    def scatter_y(self, y: torch.Tensor) -> torch.Tensor:
        return self.sp.all_reduce(self.sp.group, y.contiguous())

    def span(self) -> tuple[int, int] | None:
        """Under DPA this rank's rows of the step (as `ShardCtx.span`); the
        attention computes them while the stream stays whole. None otherwise."""
        if not self.dpa:
            return None
        return _span(self.rows, self.rows_pad, self.sp.world, self.sp.rank)

    def attn_y(self, y: torch.Tensor) -> torch.Tensor:
        """The attention's output -> the full ``[..., d]`` every rank holds:
        under DPA the rank's complete rows are padded to ``T/N`` and
        all-gathered (one collective of ``[T, d]``, the same bytes an
        all-gather of the stream's rows moves); else the partial sum over the
        rank's heads is all-reduced."""
        if not self.dpa:
            return self.scatter_y(y)
        d = y.shape[-1]
        flat = y.reshape(-1, d)
        per = self.rows_pad // self.sp.world
        if flat.shape[0] != per:
            flat = torch.cat([flat, flat.new_zeros(per - flat.shape[0], d)], 0)
        full = self.sp.all_gather_rows(self.sp.group, flat.contiguous())
        return full[:self.rows].reshape(*self.shape[:-2], d)

    def gather_stream(self, stream):
        return stream


def _span(rows: int, rows_pad: int, world: int, rank: int) -> tuple[int, int]:
    per = rows_pad // world
    lo = min(rows, rank * per)
    return lo, min(rows, lo + per)


class SeqPar:
    """The stack's handle: the TP group and its collectives (`tnd._tp_ops`
    `reduce_scatter_sum` / `all_gather_rows` / `all_reduce_sum`, or a rig's
    twins). ``all_reduce`` is what the decode loops' `AllReduceCtx` calls; None
    (an older caller) leaves the decode loops on `ShardCtx`."""

    def __init__(self, group, reduce_scatter_sum, all_gather_rows, world: int, rank: int,
                 all_reduce=None, dp_attention: bool = False):
        self.group = group
        self.reduce_scatter_sum = reduce_scatter_sum
        self.all_gather_rows = all_gather_rows
        self.all_reduce = all_reduce
        self.world = int(world)
        self.rank = int(rank)
        # Data-parallel attention (step A1 of the V4 TP work): the
        # attention is whole on every rank and runs on the rank's rows
        # (`ShardCtx.span`); its output is complete, so the loops pad it
        # (`ShardCtx.attn_y`) or all-gather it (`AllReduceCtx.attn_y`) instead
        # of reduce-scattering or all-reducing a partial.
        self.dp_attention = bool(dp_attention)

    def ctx(self, stream: torch.Tensor) -> ShardCtx:
        return ShardCtx(self, stream)

    def decode_ctx(self, stream: torch.Tensor):
        """The decode loops' context: `AllReduceCtx` by default (D1),
        `ShardCtx` under ``TND_V4_TP_DECODE_SP=1`` (the A/B) or when no
        all-reduce was bound."""
        if self.all_reduce is None or decode_sequence_parallel():
            return ShardCtx(self, stream)
        return AllReduceCtx(self, stream)


def decode_sequence_parallel() -> bool:
    """``TND_V4_TP_DECODE_SP=1``: run the decode loops sequence-parallel (the
    v114 form, four collectives per layer). Default off since 2026-10-26 (D1)."""
    import os
    return os.environ.get("TND_V4_TP_DECODE_SP", "0") == "1"


IDENTITY = _Identity()


def ctx_for(sp: "SeqPar | None", stream: torch.Tensor, kind: str = "prefill"):
    """`ShardCtx` under sequence parallelism (``kind="prefill"``), the
    decode form for ``kind="decode"`` (`SeqPar.decode_ctx`), else an identity
    whose ``local`` is the stream itself."""
    if sp is None:
        return _Identity(stream)
    return sp.decode_ctx(stream) if kind == "decode" else sp.ctx(stream)
