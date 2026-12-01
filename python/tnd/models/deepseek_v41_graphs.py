"""DeepSeek-V4.1 decode CUDA graphs: one captured decode step per (batch bucket,
context bucket), replayed in place of the eager step.

Part of running V4.1 on V4's kernels, step D.

WHY. The eager V4.1 decode step is ~30,000 PyTorch launches at ~8 µs each
(236 ms on a 4x B200, 2026-10-21, the same at 1 row and at 4 rows per rank:
the GPU waits for the CPU). A captured graph replays the step with one launch.

WHAT IS CAPTURED. ``V41PagedRunner._decode_at``: the tokens-arena write and one
``_pass`` over ``Bb`` one-token rows at a fixed context bucket. The bucket fixes
every shape the eager step took from the host ``max_seq_len``: each indexer's
gather width is ``bucket // ratio`` (`_decode_width`), rows with fewer entries
mask the rest (`_select_decode`). Static inputs per key, as V4's
``_SelectGraphs``: ``ids / pos / sl [Bb]`` and ``bt [Bb, cols]``; rows past the
real B are dummies (slot -1, block table = the trash block), so every write
they make lands where nothing reads (`_steer_pads`).

WHEN A STEP REPLAYS (`V41PagedRunner.forward`). A pure-decode step (every row
one token) whose context fits a captured bucket. Under expert parallelism the
convoy has already padded the batch to a graph bucket (T_group,
``csrc/distributed/convoy_coordinator.h``), so ``Bb == B`` and every rank's
replay dispatches the rows every other rank's does; a step that does not fit
runs eagerly, as before. Steps where any rank prefills run eagerly (the runner's
gate, `tnd._ep_runner.group_prefills`).

WHEN THEY ARE CAPTURED. At load, every key in the same order on every rank
(`V41ServeModel.capture_select_graphs`, called by the model runner after its
own decode graphs): a capture's two warm-ups enter the MoE all-to-all and the
Engram exchange, and under EP the other ranks must be in the same collective.
No lazy capture under EP. The model runner's own decode graphs (contexts up to
``graph_ctx_limit`` = the smallest bucket) are captured by it through the same
`_decode_at` at that bucket.

Env: ``TND_V41_DECODE_GRAPHS=0`` turns the family off (default on);
``TND_V41_GRAPH_CTX`` the context buckets (default ``4096,8192,16384,32768``).

`can_replay`, `_warm`, `_record` and `_replay` are the CUDA steps; the CPU tests
replace them with eager runs over the same static buffers
(``tests/test_deepseek_v41_decode_graphs.py``), as V4's do.
"""

from __future__ import annotations

import logging
import os
import time

import torch

from tnd._ep_ledger import LEDGER as _LEDGER

__all__ = ["V41ChunkGraphs", "V41DecodeGraphs", "bucket_for", "chunk_dec_buckets",
           "chunk_graphs_on", "chunk_row_buckets", "ctx_bucket_for", "ctx_buckets", "graphs_on"]

logger = logging.getLogger(__name__)

ENV = "TND_V41_DECODE_GRAPHS"
CTX_ENV = "TND_V41_GRAPH_CTX"
DEFAULT_CTX = "4096,8192,16384,32768"
CHUNK_ENV = "TND_V41_CHUNK_GRAPHS"
CHUNK_ROWS_ENV = "TND_V41_CHUNK_GRAPH_ROWS"
DEFAULT_CHUNK_ROWS = "512,1024,2048"
CHUNK_DEC_ENV = "TND_V41_CHUNK_GRAPH_DEC"
DEFAULT_CHUNK_DEC = "8,32"


def graphs_on() -> bool:
    """``TND_V41_DECODE_GRAPHS`` (default on)."""
    v = os.environ.get(ENV, "1")
    if v not in ("0", "1"):
        raise ValueError(f"{ENV}={v!r}; expected '0' or '1'")
    return v == "1"


def ctx_buckets() -> tuple[int, ...]:
    """The context buckets (tokens) a decode graph is captured for, ascending.
    Every bucket must be a multiple of every compression ratio (2 on V4.1-Flash),
    so a bucket's entry width is whole. Read per call so a test can set the env."""
    raw = os.environ.get(CTX_ENV, DEFAULT_CTX)
    out = tuple(sorted({int(v) for v in raw.split(",") if v.strip()}))
    for b in out:
        if b <= 0 or b % 2:
            raise ValueError(f"{CTX_ENV}: bucket {b} is not a positive even number")
    if not out:
        raise ValueError(f"{CTX_ENV} names no bucket")
    return out


def _on(env: str) -> bool:
    v = os.environ.get(env, "1")
    if v not in ("0", "1"):
        raise ValueError(f"{env}={v!r}; expected '0' or '1'")
    return v == "1"


def _ints(env: str, default: str) -> tuple[int, ...]:
    out = tuple(sorted({int(v) for v in os.environ.get(env, default).split(",") if v.strip()}))
    if not out or min(out) <= 0:
        raise ValueError(f"{env}: expected positive integers, got {os.environ.get(env, default)!r}")
    return out


def chunk_graphs_on() -> bool:
    """``TND_V41_CHUNK_GRAPHS`` (default on): captured prefill-bearing convoy steps."""
    return _on(CHUNK_ENV)


def chunk_row_buckets() -> tuple[int, ...]:
    """The chunk-row token buckets a chunk graph is captured for (default 512,
    1024, 2048: a row of S tokens pads up to the smallest that holds it)."""
    return _ints(CHUNK_ROWS_ENV, DEFAULT_CHUNK_ROWS)


def chunk_dec_buckets() -> tuple[int, ...]:
    """The decode-row buckets packed with a chunk (default 8, 32): the
    prompt-reading rank's own 1-token rows, padded up with dummies."""
    return _ints(CHUNK_DEC_ENV, DEFAULT_CHUNK_DEC)


def ctx_bucket_for(max_seq_len: int, buckets) -> int | None:
    """The smallest bucket that holds a context of ``max_seq_len`` tokens, or None."""
    n = int(max_seq_len)
    for b in buckets:
        if b >= n:
            return int(b)
    return None


def bucket_for(B: int, buckets) -> int | None:
    """The smallest batch bucket that holds ``B`` rows, or None."""
    for b in buckets:
        if b >= B:
            return int(b)
    return None


class V41DecodeGraphs:
    """The bank of captured decode steps of one `V41PagedRunner` (module docstring)."""

    def __init__(self, runner, batch_buckets, ctx_buckets_):
        self.r = runner
        self.buckets = sorted({int(b) for b in batch_buckets})
        self.ctx = tuple(sorted({int(c) for c in ctx_buckets_}))
        self._graphs: dict[tuple, object] = {}
        self._buf: dict[tuple, dict] = {}
        self._pool = None
        self._stream = None
        self.replays = 0
        self.capture_ms_at: dict = {}
        self.warm_ms_at: dict = {}
        self.bytes_at: dict = {}

    # ---- keys ------------------------------------------------------------------
    def keys(self, cols: int, block_size: int) -> list:
        """Every ``(Bb, ctx)`` this bank captures for a block table of ``cols``
        blocks, largest first: the context buckets up to the first that holds
        ``cols * block_size`` tokens (a wider one is unreachable). Pure arithmetic
        over static values, so every EP rank computes the same list."""
        max_ctx = int(cols) * int(block_size)
        ctxs = []
        for c in self.ctx:
            ctxs.append(c)
            if c >= max_ctx:
                break
        return [(Bb, c) for Bb in sorted(self.buckets, reverse=True)
                for c in sorted(ctxs, reverse=True)]

    @staticmethod
    def key(Bb: int, ctx: int, bt: torch.Tensor) -> tuple:
        return (int(Bb), int(ctx), int(bt.shape[1]), bt.dtype)

    def has(self, key) -> bool:
        return key in self._graphs

    def select(self, B: int, max_seq_len: int, bt: torch.Tensor, ep: bool):
        """The key a step of ``B`` one-token rows at ``max_seq_len`` replays, or
        ``(None, why)``. Under EP the batch is already the convoy's bucket, and a
        replay must dispatch exactly its rows (``Bb == B``)."""
        if int(max_seq_len) <= 0:
            return None, "no max_seq_len"
        Bb = bucket_for(int(B), self.buckets)
        if Bb is None:
            return None, "batch past the largest bucket"
        if ep and Bb != int(B):
            return None, "EP: batch is not a graph bucket"
        c = ctx_bucket_for(max_seq_len, self.ctx)
        if c is None:
            return None, "context past the largest bucket"
        key = self.key(Bb, c, bt)
        if key not in self._graphs:
            return None, "key not captured"
        return key, ""

    # ---- the CUDA steps (the CPU tests override these) ---------------------------
    @staticmethod
    def can_replay(ids: torch.Tensor) -> bool:
        """A graph replays on a CUDA batch outside another capture. The device
        check comes first: the capture query raises on a CPU-only build."""
        return ids.is_cuda and not torch.cuda.is_current_stream_capturing()

    def _alloc(self, Bb: int, cols: int, bt_dtype, device) -> dict:
        return {
            "ids": torch.zeros(Bb, dtype=torch.long, device=device),
            "pos": torch.zeros(Bb, dtype=torch.long, device=device),
            "sl": torch.full((Bb,), -1, dtype=torch.long, device=device),
            "bt": torch.full((Bb, cols), self.r.trash_block, dtype=bt_dtype, device=device),
        }

    def _run_static(self, buf: dict, ctx: int) -> torch.Tensor:
        """The captured region: the decode step over the static buffers."""
        return self.r._decode_at(buf["ids"], buf["pos"], buf["sl"], buf["bt"], int(ctx))

    def _warm(self, buf: dict, ctx: int) -> None:
        """Two eager runs on the capture stream, so JIT and allocation happen
        before the capture. Under EP each enters the collectives, which the
        other ranks' warm-ups of the same key join."""
        if self._pool is None:
            self._pool = torch.cuda.graph_pool_handle()
        if self._stream is None:
            self._stream = torch.cuda.Stream()
        stream = self._stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):              # dummies only: every write lands in the trash
                self._run_static(buf, ctx)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

    def _record(self, key, buf: dict, ctx: int) -> None:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self._pool, stream=self._stream):
            buf["out"] = self._run_static(buf, ctx)
        self._graphs[key] = g

    def _replay(self, key) -> None:
        self._graphs[key].replay()
        _LEDGER.replayed()      # one pass's exchanges, all at once

    # ---- capture and replay ------------------------------------------------------
    def _capture(self, key, Bb: int, ctx: int, like_bt: torch.Tensor) -> None:
        t0 = time.perf_counter()
        dev = like_bt.device
        r0 = torch.cuda.memory_reserved(dev) if like_bt.is_cuda else 0
        buf = self._alloc(Bb, int(like_bt.shape[1]), like_bt.dtype, dev)
        self._warm(buf, ctx)
        t1 = time.perf_counter()
        self._record(key, buf, ctx)
        self._buf[key] = buf
        self.capture_ms_at[key] = (time.perf_counter() - t0) * 1e3
        self.warm_ms_at[key] = (t1 - t0) * 1e3
        if like_bt.is_cuda:
            self.bytes_at[key] = max(0, torch.cuda.memory_reserved(dev) - r0)
        logger.info("DeepSeek-V4.1 decode graph captured: batch %d, context <= %d, block table "
                    "%s, %.0f ms (%.0f warm-up), %.0f MB", Bb, ctx, tuple(buf["bt"].shape),
                    self.capture_ms_at[key], self.warm_ms_at[key],
                    self.bytes_at.get(key, 0) / 2**20)

    def capture_all(self, keys, like_bt: torch.Tensor) -> None:
        """Capture every ``(Bb, ctx)`` of ``keys`` in the order given. Under EP every
        rank passes the same list (`keys`), so one key's warm-ups meet in the
        collectives on every rank."""
        t0 = time.perf_counter()
        n = 0
        for Bb, c in keys:
            key = self.key(Bb, c, like_bt)
            if key not in self._graphs:
                self._capture(key, int(Bb), int(c), like_bt)
                n += 1
        if like_bt.is_cuda:
            torch.cuda.empty_cache()
        logger.info("DeepSeek-V4.1 decode graphs captured at load: %d in %.1f s -- batch "
                    "buckets %s, context buckets %s, block table [%d] %s, %.0f MB", n,
                    time.perf_counter() - t0, sorted({int(b) for b, _ in keys}),
                    sorted({int(c) for _, c in keys}), int(like_bt.shape[1]), like_bt.dtype,
                    sum(self.bytes_at.values()) / 2**20)

    def run(self, key, B: int, ids, pos, sl, bt) -> torch.Tensor:
        """Replay ``key`` for ``B`` real rows: the real rows into the static
        buffers, the tail reset to dummies, one replay, the logits ``[B, vocab]``."""
        buf = self._buf[key]
        Bb = key[0]
        buf["ids"][:B].copy_(ids.view(-1))
        buf["pos"][:B].copy_(pos.view(-1))
        buf["sl"][:B].copy_(sl.view(-1))
        buf["bt"][:B].copy_(bt)
        if Bb > B:
            buf["ids"][B:].zero_()
            buf["pos"][B:].zero_()
            buf["sl"][B:].fill_(-1)
            buf["bt"][B:].fill_(self.r.trash_block)
        self._replay(key)
        self.replays += 1
        # A copy: the next replay of this key overwrites `out` in place.
        return buf["out"][:B].clone()


class V41ChunkGraphs:
    """Captured prefill-bearing convoy steps of the prompt-reading rank: one
    chunk row of ``S_b`` tokens packed with ``D_b`` one-token rows, at a context
    bucket, with the MoE exchange's row bound baked in.

    On such a step the rank reading the prompt is the convoy's critical path
    (2026-10-25: 417 ms a step against 26 ms for a pure decode, ~10% of steps and
    ~60% of the time at c32). Its packed pass (`V41PagedRunner._pass_packed`:
    the decode rows as one group, the chunk as another) is captured here as
    `V41PagedRunner._chunk_at` at fixed shapes: ``(D_b, S_b, ctx)``. A real step
    with ``D <= D_b`` decode rows and a chunk of ``S <= S_b`` tokens pads up:
    dummy decode rows (slot -1, trash block) and pad tokens at the end of the
    chunk (slot -1; the row's real length ``n`` is a device scalar the pass reads,
    so no pad token writes an entry or a key, and the row's logits come from
    token ``n - 1``). Every rank's exchange on such a step is bounded by one
    value (`V41PagedRunner._ep_bound`), replay or eager, so the convoy agrees.

    Same CUDA steps and CPU test seams as `V41DecodeGraphs`.
    """

    def __init__(self, runner, dec_buckets, row_buckets, ctx_buckets_):
        self.r = runner
        self.dec = tuple(sorted({int(b) for b in dec_buckets}))
        self.rows = tuple(sorted({int(b) for b in row_buckets}))
        self.ctx = tuple(sorted({int(c) for c in ctx_buckets_}))
        self._graphs: dict[tuple, object] = {}
        self._buf: dict[tuple, dict] = {}
        self._pool = None
        self._stream = None
        self.replays = 0
        self.capture_ms_at: dict = {}
        self.bytes_at: dict = {}

    def keys(self, cols: int, block_size: int) -> list:
        """Every ``(D_b, S_b, ctx)`` for a block table of ``cols`` blocks, largest
        first; context buckets up to the first that holds ``cols * block_size``."""
        max_ctx = int(cols) * int(block_size)
        ctxs = []
        for c in self.ctx:
            ctxs.append(c)
            if c >= max_ctx:
                break
        return [(d, s_, c) for d in sorted(self.dec, reverse=True)
                for s_ in sorted(self.rows, reverse=True) for c in sorted(ctxs, reverse=True)]

    @staticmethod
    def key(D_b: int, S_b: int, ctx: int, bt: torch.Tensor) -> tuple:
        return (int(D_b), int(S_b), int(ctx), int(bt.shape[1]), bt.dtype)

    def has(self, key) -> bool:
        return key in self._graphs

    def select(self, D: int, S: int, max_seq_len: int, bt: torch.Tensor):
        """The key a step with ``D`` decode rows and one chunk of ``S`` tokens at
        ``max_seq_len`` replays, or ``(None, why)``."""
        if int(max_seq_len) <= 0:
            return None, "no max_seq_len"
        if int(S) < self.r.cfg.window_size:
            return None, "chunk shorter than the window"
        D_b = bucket_for(int(D), self.dec)
        if D_b is None:
            return None, "decode rows past the largest bucket"
        S_b = bucket_for(int(S), self.rows)
        if S_b is None:
            return None, "chunk past the largest bucket"
        c = ctx_bucket_for(max_seq_len, self.ctx)
        if c is None:
            return None, "context past the largest bucket"
        key = self.key(D_b, S_b, c, bt)
        if key not in self._graphs:
            return None, "key not captured"
        return key, ""

    # ---- the CUDA steps (the CPU tests override these) ---------------------------
    can_replay = staticmethod(V41DecodeGraphs.can_replay)

    def _alloc(self, D_b: int, S_b: int, cols: int, bt_dtype, device) -> dict:
        T = D_b + S_b
        return {
            "ids": torch.zeros(T, dtype=torch.long, device=device),
            "pos": torch.zeros(T, dtype=torch.long, device=device),
            "sl": torch.full((T,), -1, dtype=torch.long, device=device),
            "bt": torch.full((D_b + 1, cols), self.r.trash_block, dtype=bt_dtype, device=device),
            "n": torch.full((), S_b, dtype=torch.long, device=device),
        }

    def _run_static(self, buf: dict, key) -> tuple:
        D_b, S_b, ctx = key[0], key[1], key[2]
        return self.r._chunk_at(buf["ids"], buf["pos"], buf["sl"], buf["bt"], D_b, S_b,
                                buf["n"], ctx)

    def _warm(self, buf: dict, key) -> None:
        if self._pool is None:
            self._pool = torch.cuda.graph_pool_handle()
        if self._stream is None:
            self._stream = torch.cuda.Stream()
        stream = self._stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._run_static(buf, key)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

    def _record(self, key, buf: dict) -> None:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self._pool, stream=self._stream):
            buf["out"] = self._run_static(buf, key)
        self._graphs[key] = g

    def _replay(self, key) -> None:
        self._graphs[key].replay()
        _LEDGER.replayed()      # one pass's exchanges, all at once

    def _capture(self, key, like_bt: torch.Tensor) -> None:
        t0 = time.perf_counter()
        dev = like_bt.device
        r0 = torch.cuda.memory_reserved(dev) if like_bt.is_cuda else 0
        buf = self._alloc(key[0], key[1], int(like_bt.shape[1]), like_bt.dtype, dev)
        self._warm(buf, key)
        self._record(key, buf)
        self._buf[key] = buf
        self.capture_ms_at[key] = (time.perf_counter() - t0) * 1e3
        if like_bt.is_cuda:
            self.bytes_at[key] = max(0, torch.cuda.memory_reserved(dev) - r0)
        logger.info("DeepSeek-V4.1 chunk graph captured: %d decode rows + a %d-token chunk, "
                    "context <= %d, %.0f ms, %.0f MB", key[0], key[1], key[2],
                    self.capture_ms_at[key], self.bytes_at.get(key, 0) / 2**20)

    def capture_all(self, keys, like_bt: torch.Tensor) -> None:
        t0 = time.perf_counter()
        n = 0
        for D_b, S_b, c in keys:
            key = self.key(D_b, S_b, c, like_bt)
            if key not in self._graphs:
                self._capture(key, like_bt)
                n += 1
        if like_bt.is_cuda:
            torch.cuda.empty_cache()
        logger.info("DeepSeek-V4.1 chunk graphs captured at load: %d in %.1f s -- decode-row "
                    "buckets %s, chunk buckets %s, context buckets %s, %.0f MB", n,
                    time.perf_counter() - t0, self.dec, self.rows,
                    sorted({int(c) for _, _, c in keys}), sum(self.bytes_at.values()) / 2**20)

    def run(self, key, dec, chunk) -> tuple:
        """Replay ``key`` for ``dec = (ids [D], pos [D], sl [D], bt [D, cols])`` and
        ``chunk = (ids [S], pos [S], sl [S], bt [1, cols])``. Returns the decode
        rows' logits ``[D, vocab]`` and the chunk's ``[1, vocab]``."""
        D_b, S_b = key[0], key[1]
        buf = self._buf[key]
        ids_d, pos_d, sl_d, bt_d = dec
        ids_c, pos_c, sl_c, bt_c = chunk
        D, S = int(ids_d.shape[0]), int(ids_c.shape[0])
        buf["ids"][:D].copy_(ids_d); buf["pos"][:D].copy_(pos_d); buf["sl"][:D].copy_(sl_d)
        buf["bt"][:D].copy_(bt_d)
        if D_b > D:
            buf["ids"][D:D_b].zero_(); buf["pos"][D:D_b].zero_(); buf["sl"][D:D_b].fill_(-1)
            buf["bt"][D:D_b].fill_(self.r.trash_block)
        buf["ids"][D_b:D_b + S].copy_(ids_c)
        buf["sl"][D_b:D_b + S].copy_(sl_c)
        # positions continue past the real tokens: the pads sit after the row
        buf["pos"][D_b:] = pos_c[0] + torch.arange(S_b, device=pos_c.device)
        if S_b > S:
            buf["ids"][D_b + S:].zero_(); buf["sl"][D_b + S:].fill_(-1)
        buf["bt"][D_b].copy_(bt_c[0])
        buf["n"].fill_(S)
        self._replay(key)
        self.replays += 1
        out_d, out_c = buf["out"]
        return out_d[:D].clone(), out_c.clone()
