"""The route of a mixed step, chosen per step from a price measured at load.

A mixed step carries decode rows and prompt rows. The model runner can run it two ways:

* **whole**: one call of the model with every row (`ModelRunner._forward_impl`). DeepSeek-V4
  runs it as one ragged forward from 4,096 prompt tokens (`V4ForCausalLM.merges_mixed_step`),
  per kind below that; any other model per its own forward.
* **split**: the L1-C two-stream split (`ModelRunner._forward_overlap`): the decode rows and
  the prompt rows as two forwards at once on two CUDA streams.

Neither wins everywhere. On 1x B200, DeepSeek-V4-Flash, splitting every mixed step against
the static rule measured +0.6 % on `j4` and -4.4 % on `q_nc` c32
.

WHY A PRICE AT LOAD. The chooser before this one learnt both routes online and explored: one
decision in 32 took the other route. Its picks then differed between starts and between
replicas: on 4x B300 (TND as 4 replicas, `q_nc4` c512) three runs of near-identical trees split
73 %, 53 % and 54 % of their mixed steps and served 4,377, 5,095 and 5,227 gen tok/s
.

THE TABLE (`RoutePrice`). For each context bucket C (`ctx_grid`), the ms from launch to last
kernel of a dummy mixed step of P prompt tokens (`prompt_grid`) and D decode rows
(`decode_grid`; under DeepSeek-V4 MTP each an MTP pair of two positions, as every served
decode row is) by each route, on an idle GPU with the host's launch and the step's own device
waits included (`tnd.gpu_timing.eager_ms`: a V4 step waits on the device inside its launch, so
no timing of it is GPU-bound), timed at load on live KV
(`GenerationModelRunner.price_mixed_routes`, the dummy step `price_batch`) and kept in the
startup cache. A step takes the nearest bucket (log scale) and
each route's price bilinear in (P, D) over that bucket's grid, clamped at its edges.

THE CHOICE (`MixedRouteChooser.choose`). The cheaper price, with a 3 % margin toward the static
rule (the model's `merges_mixed_step`, else split), so a near-tie keeps one answer. No table
(pricing off or failed, tensor parallelism, a model that keeps its own rule): the static rule.
A served step never takes the route its prices call dearer by more than the margin.

WHEN A ROUTE IS RUNNABLE. `choose` does not ask: the runner calls it only for a step that
can take either route (`ModelRunner._forward_routed`: the split on, decode and prompt rows, verify
rows that can be cut; `_mixed_route`: the model's `mixed_route_free`). A model with one runnable
route never reaches it, and a chooser with no table never samples.

THE SAMPLING OF A TIED CELL. The online correction below needs `MIN_SAMPLES` served steps of
both routes in a cell. Where the table's choice never takes the other route, that never
happens: on 1x H200, Qwen3.6-35B-A3B every mixed step took the static
split, so no cell was ever corrected. So a step whose two prices are within `MARGIN` of each
other (the table cannot separate them) takes the route the table did not pick, one in
`MIN_SAMPLES` of its cell's tied steps (spread out, never back to back), until the other route
has `MIN_SAMPLES` residuals in that cell or `MIN_SAMPLES` such steps were taken there. The cost
is at most `MIN_SAMPLES` steps per cell, each priced within `MARGIN` of the step it replaces.
Nothing else samples: a step whose prices differ by more than the margin, a cell the
correction has already moved, and a step with no price for one of the routes (a residual
against the table needs a price, `observe`) all keep their choice. The spacing equals `MIN_SAMPLES`,
not a measured value (UNMEASURED: it sets how late in a cell the first sample is taken).

THE ONLINE CORRECTION. Every step the table decided is timed (CUDA events on the step's main
stream, read without a host wait at a later launch, `poll`). Its log residual against the table
price goes to its cell (context bucket, nearest prompt point) and route. When both routes in a
cell have `MIN_SAMPLES` residuals and their means differ by more than `Z` standard errors and
`MIN_EFFECT`, the whole route's price in that cell is scaled by the difference, clipped to
x[1/`MAX_FACTOR`, `MAX_FACTOR`]; every change is logged. One route alone is no evidence: the
common excess of a served step over its load-time price (the sampler, a previous step still on
the GPU) cancels between the routes.

Pure Python and numpy: tests/test_mixed_route.py runs it on a CPU with injected times.
"""
from __future__ import annotations

import bisect
import logging
import math
import os

import numpy as np

logger = logging.getLogger(__name__)

ROUTES = ("whole", "split")

#: the context buckets (tokens): ×4 apart, from a no-cache prompt to a 200k-token session
CTX_GRID = (4096, 16384, 65536, 262144)
#: prompt points below the budget ladder's powers of two: a follow-up turn, one rung
PROMPT_SMALL = (256, 2048)


def mixed_route_mode(env=None) -> str:
    """``TND_MIXED_ROUTE``: ``auto`` (default: the load-time price), ``static`` (the model's
    rule: V4 merges from 4,096 prompt tokens), ``whole`` or ``split`` (every mixed step)."""
    v = str((os.environ if env is None else env).get("TND_MIXED_ROUTE", "auto")).strip().lower()
    return v if v in ("auto", "static", "whole", "split") else "auto"


# ---------------------------------------------------------------------------------------------
# the grid


def prompt_grid(budget: int, block_size: int, rung: int = 2048) -> list:
    """Prompt-token points of the table: `PROMPT_SMALL`, every power-of-two rung of the budget
    ladder (`kv_growth.budget_ladder`, rungs of ``rung``) up to ``budget``, and ``budget``.
    Each a multiple of ``block_size`` (a later chunk of the dummy step starts on a block).
    1x B200, V4-Flash (budget 16,384): 256, 2,048, 4,096, 8,192, 16,384."""
    bs, top = max(1, int(block_size)), int(budget)
    pts = {p for p in PROMPT_SMALL if p <= top}
    r = 2 * int(rung)
    while r < top:
        pts.add(r)
        r *= 2
    pts.add(top)
    return sorted({max(bs, p // bs * bs) for p in pts})


def decode_grid(max_rows: int) -> list:
    """Decode-row points: 2, 8, 32, ... (×4) below ``max_rows``, and ``max_rows``."""
    top = max(1, int(max_rows))
    pts, d = {top}, 2
    while d < top:
        pts.add(d)
        d *= 4
    return sorted(pts)


def ctx_grid(max_ctx: int, block_size: int) -> list:
    """Context buckets: `CTX_GRID` up to ``max_ctx`` (each a multiple of ``block_size``); a
    server whose longest sequence is shorter than the first bucket gets one at its length."""
    bs = max(1, int(block_size))
    got = [c for c in CTX_GRID if c <= int(max_ctx)]
    return got or [max(bs, int(max_ctx) // bs * bs)]


def blocks_needed(c_max: int, p_max: int, d_max: int, block_size: int) -> int:
    """Pool blocks the dummy steps of a grid use (`price_batch`): the walked prefix, one block
    per decode row (a pair's two positions share it), the prompt part's own blocks."""
    bs = int(block_size)
    return -(-int(c_max) // bs) + int(d_max) + -(-int(p_max) // bs)


def shape_rows(C: int, P: int, D: int, max_rows: int, token_cap: int,
               decode_tokens: int = 1) -> tuple:
    """``(decode rows, prompt rows)`` of the dummy step of (C, P, D): the prompt part is one
    later chunk when P <= C, else ceil(P / C) fresh prompts; the decode rows are cut so every
    row fits ``max_rows`` and every token ``token_cap``, as the scheduler cuts a step.
    ``decode_tokens``: the tokens of one decode row (2 for an MTP pair)."""
    n_pr = 1 if P <= C else -(-int(P) // int(C))
    d = min(int(D), int(max_rows) - n_pr,
            (int(token_cap) - int(P)) // max(1, int(decode_tokens)))
    return max(0, d), n_pr


def shape_parts(C: int, P: int, D: int) -> tuple:
    """``(decode rows, prompt row lengths, prompt rows that continue a state)`` of the dummy
    step of (C, P, D) (`price_batch`): one later chunk of P tokens from position C - P when
    P <= C (it continues a state when C > P), else fresh prompts of at most C tokens."""
    C, P = int(C), int(P)
    if P <= C:
        return int(D), [P], int(C > P)
    lens, left = [], P
    while left > 0:
        lens.append(min(C, left))
        left -= lens[-1]
    return int(D), lens, 0


def shape_bytes(step_bytes, C: int, P: int, D: int) -> dict:
    """The transient bytes of the dummy step of (C, P, D), from the model's own count
    ``step_bytes(decode_rows, prefill_lens, continuing_prefills)``
    (`TndQwen3XMoeForCausalLM.step_transient_bytes`). ``whole``: one forward of every row.
    ``split``: the decode forward and the prompt forward at once on two streams, so both
    live together. ``need``: what the price asks of free memory, timing both routes back to
    back without emptying the cache: the prompt half runs on the main stream, where the
    whole route ran (`overlap_prefill_on_main`), and the decode half on its own stream,
    whose cached blocks the main stream cannot reuse, so ``max(whole, prompt half) +
    decode half``."""
    d, lens, cont = shape_parts(C, P, D)
    whole = int(step_bytes(d, lens, cont))
    dec, pre = int(step_bytes(d, [], 0)), int(step_bytes(0, lens, cont))
    return {"whole": whole, "split": dec + pre, "need": max(whole, pre) + dec}


def walk_rows(step_bytes, rows: int, walked: int, avail: int, block_size: int) -> int:
    """The most prompt rows, at most ``rows``, a block multiple (or ``rows`` itself), whose
    walk chunk from position ``walked`` fits in ``avail`` free bytes; 0 when not even one
    block fits. The walk only fills the KV the shapes read, so a smaller chunk walks the same
    prefix in more steps. The need grows with the rows, so the answer is found by bisection."""
    rows, bs = int(rows), max(1, int(block_size))
    cont = int(walked > 0)

    def fits(n):
        return int(step_bytes(0, [n], cont)) <= int(avail)
    if rows <= 0:
        return 0
    if fits(rows):
        return rows
    lo, hi = 0, rows // bs           # block counts: 0 always "fits", find the largest that does
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if fits(mid * bs):
            lo = mid
        else:
            hi = mid - 1
    return lo * bs


def price_batch(C: int, P: int, D: int, block_size: int, max_blocks_per_seq: int,
                vocab_size: int, dec_base: int, pp_base: int, pairs: bool = False) -> dict:
    """One dummy mixed step on live KV, as the C++ BatchAssembler publishes it (decode rows
    first, `memory_probe._row_batch`). Blocks ``0 .. C/bs - 1`` hold a walked prefix of C
    tokens (live KV).

    * ``D`` decode rows: each reads the prefix and writes its token at position C, the first
      slot of its own block ``dec_base + r`` (a block boundary: V4's HCA accumulator of the
      row's request slot starts empty, as at an admission). Request slots ``0 .. D - 1``.
      With ``pairs`` (MTP) each row is a pair: it also writes its draft at C + 1, in the
      same block.
    * The prompt part, ``P`` tokens: when ``P <= C`` one later chunk from position ``C - P``
      that reads prefix blocks ``0 .. (C - P)/bs - 1`` and writes blocks ``pp_base ..``; else
      ceil(P / C) fresh prompts of at most C tokens from position 0 in blocks ``pp_base ..``.
      The prefix the decode rows read is never written. Request slots ``D ..``.

    C and P must be multiples of the block size."""
    from tnd.memory_probe import _row_batch
    bs = int(block_size)
    C, P, D = int(C), int(P), int(D)
    if C % bs or P % bs:
        raise ValueError(f"price_batch: C={C} and P={P} must be multiples of the block size {bs}")
    k_pre = C // bs
    if k_pre + 1 > int(max_blocks_per_seq):
        raise ValueError(f"price_batch: a decode row at {C} tokens needs {k_pre + 1} blocks, the "
                         f"table holds {max_blocks_per_seq}")
    rows = [(C, 1, list(range(k_pre)) + [dec_base + r]) for r in range(D)]  # (start, tokens, blocks)
    if P <= C:
        start = C - P
        rows.append((start, P, list(range(start // bs)) + list(range(pp_base, pp_base + P // bs))))
    else:
        nxt, left = pp_base, P
        while left > 0:
            n = min(C, left)
            rows.append((0, n, list(range(nxt, nxt + n // bs))))
            nxt += n // bs
            left -= n
    return _row_batch(rows, D, bs, int(max_blocks_per_seq), vocab_size, pairs=pairs,
                      first_req_id=0)


def window_plane_table(batch: dict, block_size: int, plane_of: dict, n_planes: int) -> np.ndarray:
    """The window-plane table a step carries for a model that keeps its sliding window in
    planes (DeepSeek-V4-Flash, `bind_window_planes`), built the way the C++ engine builds it
    (`BlockManager::sync_window_planes` and its hold rule): per row, a plane for each block the
    row's window reads (the ``block_size`` tokens before its first position) and for the block
    of its last token. The blocks between (a long prompt's middle blocks) stay -1: the model
    gives them stage planes for the step.

    ``plane_of`` maps a block to its plane across steps (a new block takes the next id below
    ``n_planes``; past that -1, the store's trash row), so a block keeps the window its earlier
    step wrote. Without a table every window read and write of the step goes to the trash row:
    1x B200, 2026-11-23, a dummy split step then faulted ("illegal memory access") in 4 of 4
    starts, and in none of 59 shapes with the planes off."""
    bs = int(block_size)
    bt = np.asarray(batch["block_table"])
    qsl = np.asarray(batch["query_start_loc"])
    pos = np.asarray(batch["positions"])
    out = np.full(bt.shape, -1, dtype=np.int32)
    for r in range(int(batch["num_reqs"])):
        first, last = int(pos[qsl[r]]), int(pos[qsl[r + 1] - 1])
        cols = set(range(max(0, first - bs) // bs, (first - 1) // bs + 1)) if first > 0 else set()
        cols.add(last // bs)
        for j in sorted(cols):
            b = int(bt[r, j])
            pid = plane_of.get(b)
            if pid is None and len(plane_of) < int(n_planes):
                pid = plane_of[b] = len(plane_of)
            if pid is not None:
                out[r, j] = pid
    return out


# ---------------------------------------------------------------------------------------------
# the table


def _bracket(grid, v: float) -> tuple:
    """``(i, j, t)``: ``v`` between ``grid[i]`` and ``grid[j]`` at fraction ``t``, clamped."""
    if v <= grid[0]:
        return 0, 0, 0.0
    if v >= grid[-1]:
        n = len(grid) - 1
        return n, n, 0.0
    j = bisect.bisect_right(grid, v)
    i = j - 1
    return i, j, (v - grid[i]) / float(grid[j] - grid[i])


class RoutePrice:
    """The load-time price of both routes. ``buckets``: ``{C: {"P": [...], "D": [...],
    "ms": {"whole": [[ms per D] per P], "split": ...}, "enq_ms": {...}, "d_used": [[...]]}}``;
    an entry is None where no step of that shape can exist. One bucket is one startup-cache
    entry (`GenerationModelRunner.price_mixed_routes`)."""

    def __init__(self, buckets: dict):
        self.buckets = {int(c): b for c, b in buckets.items()}
        self.ctx = sorted(self.buckets)

    def bucket(self, ctx: int) -> int:
        """The context bucket of a step whose longest row holds ``ctx`` tokens: the nearest
        on a log scale."""
        lc = math.log2(max(1, int(ctx)))
        return min(self.ctx, key=lambda c: (abs(math.log2(c) - lc), c))

    def cell(self, p: int, ctx: int) -> tuple:
        """``(C, P point)``: the online correction's cell of a step (the nearest prompt point
        on a log scale)."""
        c = self.bucket(ctx)
        lp = math.log2(max(1, int(p)))
        pp = min(self.buckets[c]["P"], key=lambda x: (abs(math.log2(x) - lp), x))
        return c, int(pp)

    def price(self, route: str, p: int, d: int, ctx: int) -> float:
        """The route's ms for (p, d) in the bucket of ``ctx``: bilinear over the bucket's
        (P, D) grid, clamped at its edges; a missing grid entry takes its nearest present
        neighbour on the same P row. A row or column that carries no weight (the step sits on
        a grid point) is not read: with no price in the next P row, a step of exactly 4,096
        tokens was NaN, because NaN x 0 is NaN (ctx 4096: P4096 priced
        P8192 empty)."""
        b = self.buckets[self.bucket(ctx)]
        P, D, ms = b["P"], b["D"], b["ms"][route]
        i0, i1, tp = _bracket(P, p)
        j0, j1, td = _bracket(D, d)

        def at(i, j):
            row = ms[i]
            if row[j] is not None:
                return float(row[j])
            for k in sorted(range(len(row)), key=lambda k: abs(k - j)):
                if row[k] is not None:
                    return float(row[k])
            return float("nan")

        def along_d(i):
            a = at(i, j0)
            return a if td == 0.0 else a * (1 - td) + at(i, j1) * td
        lo = along_d(i0)
        return lo if tp == 0.0 else lo * (1 - tp) + along_d(i1) * tp

    def encode(self) -> dict:
        return {str(c): b for c, b in self.buckets.items()}

    @classmethod
    def decode(cls, js: dict) -> "RoutePrice":
        return cls({int(c): b for c, b in js.items()})

    def lines(self) -> list:
        """One log line per bucket: per (P, D) the two prices and the cheaper route."""
        out = []
        for c in self.ctx:
            b = self.buckets[c]
            parts = []
            for i, p in enumerate(b["P"]):
                cells = []
                for j, d in enumerate(b["D"]):
                    w, s = b["ms"]["whole"][i][j], b["ms"]["split"][i][j]
                    if w is None or s is None:
                        continue
                    cells.append(f"D{d} {w:.1f}/{s:.1f} {'W' if w <= s else 'S'}")
                parts.append(f"P{p} [{', '.join(cells)}]")
            out.append(f"ctx {c} (ms whole/split, W or S the cheaper): " + " ".join(parts))
        return out


def prompt_step_ms(table: RoutePrice):
    """``step_ms(p)`` for `kv_growth.priced_floor_rows`, from the load-time price table: the ms
    of a mixed step with ``p`` prompt tokens beside the table's smallest decode-row point (a
    step that is nearly all prompt, the kind a chunk size changes).

    Per context bucket it takes the cheaper of the whole and the split route, which the
    chooser runs within its 3 % margin (`MixedRouteChooser.choose`); across buckets it takes
    the median. Past a bucket's largest prompt point the price scales linearly with ``p``
    (the same time per token).

    Every ``p`` is priced over the same buckets: those with a price at their largest prompt
    point. ``priced_floor_rows`` divides the price of a lower rung by the price of the top
    rung, so the two medians must come from the same contexts. A bucket missing its top price
    (the shape did not fit beside the pool) would otherwise sit in the lower rung's median
    only, and a long, slow context would make the lower rung look slower than it is. None
    where no bucket has a top price, or where one of those buckets has no price at ``p``: the
    floor walk stops there, as at any unpriced rung."""
    import statistics

    def cheaper(c, p):
        grid = table.buckets[c]
        q = min(int(p), int(grid["P"][-1]))
        if q <= 0:
            return None
        prices = [table.price(r, q, int(grid["D"][0]), c) for r in ROUTES]
        prices = [x * int(p) / q for x in prices if math.isfinite(x) and x > 0]
        return min(prices) if prices else None

    same = [c for c in table.ctx if cheaper(c, table.buckets[c]["P"][-1]) is not None]

    def step_ms(p):
        got = [cheaper(c, p) for c in same]
        if not got or any(x is None for x in got):
            return None
        return statistics.median(got)
    return step_ms


# ---------------------------------------------------------------------------------------------
# the chooser


class _Stat:
    """Welford mean and variance of log residuals."""

    __slots__ = ("n", "mean", "m2")

    def __init__(self):
        self.n, self.mean, self.m2 = 0, 0.0, 0.0

    def add(self, x: float) -> None:
        self.n += 1
        dx = x - self.mean
        self.mean += dx / self.n
        self.m2 += dx * (x - self.mean)

    @property
    def var(self) -> float:
        return self.m2 / (self.n - 1) if self.n > 1 else float("inf")


class MixedRouteChooser:
    MARGIN = 0.03
    #: residuals per route in a cell before a correction may form; it also bounds the sampling
    #: of a tied cell (`_sample_other`): its spacing and its number of steps
    MIN_SAMPLES = 8
    #: standard errors the two routes' mean residuals must differ by (99 %, two-sided)
    Z = 2.58
    #: the smallest difference acted on
    MIN_EFFECT = 0.02
    #: the bound of a correction: the whole route's price moves at most this factor
    MAX_FACTOR = 1.15
    #: decisions between two summary lines (the per-cell counts of a benchmark come from them)
    LOG_EVERY = 10

    def __init__(self, table: RoutePrice | None = None):
        self.table = table
        self.cells: dict = {}       # (C, P point) -> {"whole": _Stat, "split": _Stat, "k": float}
        self.pending: list = []
        self.decided = {r: 0 for r in ROUTES}
        self.n = 0
        self.priced = 0             # decisions the table made
        self.flipped = 0            # of those, decisions a correction changed
        self.corrections = 0        # factor changes logged
        self.explored = 0           # decisions that took the other route of a tied cell

    def set_table(self, table: RoutePrice | None) -> None:
        self.table = table
        self.cells = {}

    @property
    def timed(self) -> bool:
        """Whether the runner times a decided step for the correction (only with a table)."""
        return self.table is not None

    def _pick(self, tw: float, ts: float, static_whole: bool) -> bool:
        if static_whole:
            return tw <= ts * (1 + self.MARGIN)
        return tw * (1 + self.MARGIN) < ts

    def _tied(self, tw: float, ts: float) -> bool:
        """The table cannot separate the routes here: each price is within `MARGIN` of the
        other (the case `_pick` answers with the static rule). Needs a positive price for
        both, as `observe` does."""
        return min(tw, ts) > 0 and tw <= ts * (1 + self.MARGIN) and ts <= tw * (1 + self.MARGIN)

    def _cell(self, key) -> dict:
        cell = self.cells.get(key)
        if cell is None:
            cell = self.cells[key] = {"whole": _Stat(), "split": _Stat(), "k": 1.0,
                                      "tied": 0, "explored": 0, "reported": False}
        return cell

    def _sample_other(self, key, p: int, d: int, tw: float, ts: float, whole: bool) -> bool:
        """The route of a tied step (`_tied`) in a cell the correction has not moved: ``whole``
        (the table's pick), or its opposite on every `MIN_SAMPLES`-th such step of the cell
        while the other route has fewer than `MIN_SAMPLES` residuals there and fewer than
        `MIN_SAMPLES` steps took it. Each taken step is timed like any decided step (`record`)
        and its residual against its own price reaches `_correct` through `observe`."""
        cell = self._cell(key)
        other = "split" if whole else "whole"
        if cell[other].n >= self.MIN_SAMPLES or cell["explored"] >= self.MIN_SAMPLES:
            return whole
        cell["tied"] += 1
        if cell["tied"] % self.MIN_SAMPLES:
            return whole
        cell["explored"] += 1
        self.explored += 1
        if cell["explored"] == 1:
            logger.info("mixed route chooser: cell ctx %d / P %d: the routes are priced within "
                        "%.0f %% (whole %.1f ms, split %.1f ms at P %d, D %d); sampling the %s "
                        "route on one in %d of the cell's tied steps, at most %d times, until "
                        "the correction has %d samples of it", key[0], key[1],
                        100 * self.MARGIN, tw, ts, p, d, other, self.MIN_SAMPLES,
                        self.MIN_SAMPLES, self.MIN_SAMPLES)
        return not whole

    def choose(self, p: int, d: int, ctx: int, static_whole: bool) -> str:
        """``"whole"`` or ``"split"`` for a mixed step of ``p`` prompt tokens and ``d`` decode
        rows whose longest row holds ``ctx`` tokens. ``static_whole``: the static rule."""
        self.n += 1
        t = self.table
        if t is None:
            whole = bool(static_whole)
        else:
            tw, ts = t.price("whole", p, d, ctx), t.price("split", p, d, ctx)
        if t is not None and not (math.isfinite(tw) and math.isfinite(ts)):
            whole = bool(static_whole)          # a bucket with no price at this shape
        elif t is not None:
            key = t.cell(p, ctx)
            cell = self.cells.get(key)
            k = cell["k"] if cell is not None else 1.0
            base = self._pick(tw, ts, static_whole)
            whole = self._pick(tw * k, ts, static_whole) if k != 1.0 else base
            self.priced += 1
            self.flipped += int(whole != base)
            if k == 1.0 and self._tied(tw, ts):
                whole = self._sample_other(key, p, d, tw, ts, whole)
        route = "whole" if whole else "split"
        self.decided[route] += 1
        if self.n % self.LOG_EVERY == 0:
            self.log()
        return route

    def record(self, start, end, route: str, p: int, d: int, ctx: int) -> None:
        """A launched step's events, read later by `poll`."""
        self.pending.append((start, end, route, int(p), int(d), int(ctx)))

    def poll(self) -> None:
        """Fold every finished step's time into its cell, without a host wait."""
        keep = []
        for item in self.pending:
            start, end, route, p, d, ctx = item
            if end.query():
                self.observe(route, p, d, ctx, start.elapsed_time(end))
            else:
                keep.append(item)
        self.pending = keep

    def observe(self, route: str, p: int, d: int, ctx: int, ms: float) -> None:
        """One served step's time: its log residual against the table, then the cell's
        correction (`_correct`)."""
        t = self.table
        if t is None or not ms > 0:
            return
        price = t.price(route, p, d, ctx)
        if not price > 0:
            return
        key = t.cell(p, ctx)
        cell = self._cell(key)
        cell[route].add(math.log(float(ms) / price))
        self._correct(key, cell)

    def _correct(self, key, cell) -> None:
        w, s = cell["whole"], cell["split"]
        k = 1.0
        if w.n >= self.MIN_SAMPLES and s.n >= self.MIN_SAMPLES:
            diff = w.mean - s.mean
            se = math.sqrt(w.var / w.n + s.var / s.n)
            if abs(diff) > self.Z * se and abs(diff) > math.log1p(self.MIN_EFFECT):
                lim = math.log(self.MAX_FACTOR)
                k = math.exp(max(-lim, min(lim, diff)))
        old = cell["k"]
        if abs(k / old - 1.0) > 0.01:
            cell["k"] = k
            self.corrections += 1
            logger.info("mixed route chooser: cell ctx %d / P %d: the whole route's price x%.3f "
                        "(served over priced, whole %.3f from %d steps, split %.3f from %d)",
                        key[0], key[1], k, math.exp(w.mean), w.n, math.exp(s.mean), s.n)
        elif k == 1.0 and old != 1.0:
            cell["k"] = 1.0
        if cell["explored"] and not cell["reported"] and min(w.n, s.n) >= self.MIN_SAMPLES:
            cell["reported"] = True
            logger.info("mixed route chooser: cell ctx %d / P %d: sampling done after %d steps "
                        "took the other route: whole %d and split %d samples, the whole route's "
                        "price x%.3f", key[0], key[1], cell["explored"], w.n, s.n, cell["k"])

    def summary(self) -> str:
        src = (f"table {self.priced}, a correction flipped {self.flipped}, "
               f"{len([c for c in self.cells.values() if c['k'] != 1.0])} cells corrected, "
               f"{self.explored} steps took the other route in "
               f"{len([c for c in self.cells.values() if c['explored']])} tied cells"
               if self.table is not None else "no table: the static rule")
        return (f"{self.n} mixed steps: whole {self.decided['whole']}, split "
                f"{self.decided['split']} ({src})")

    def log(self) -> None:
        logger.info("mixed route chooser: %s", self.summary())
