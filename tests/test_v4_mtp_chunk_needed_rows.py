"""DeepSeek-V4 MTP: a later prompt chunk runs the MTP block on its needed rows only
(step 1 of the MTP chunk needed-rows work).

TERMS. The *MTP block* is V4's extra decoder block. On a prompt chunk it writes
one window K/V entry per row and drafts one token from the chunk's last row (the
*kept row*). A *plane* is the window K/V of one block, every layer; with window
planes on, the C++ block manager decides which block holds one. A *later chunk*
``[c, e)`` is a piece of a prompt from position ``c > 0`` to ``e - 1``. The
*needed set* is the rows of a chunk whose MTP entry a later read can reach
(`mtp_needed_rows`). ``TND_V4_MTP_CHUNK_ROWS=needed`` makes `_mtp_chunk` hand the
MTP block those rows only; ``all`` (the default) hands it every row. The *draft
logits* are what the MTP block returns for the kept row; the draft is their
argmax.

What is pinned, on the CPU:

1. `NeededSetTest`: the needed set holds every row a later step can read. A
   brute force simulates the C++ plane rule over every way to cut small prompts
   into chunks, and every read a later step can make. No model.
2. `SameDraftTest`: the tiny model with planes on (block size = window = 128),
   a prompt in 2, 5 and 10 chunks with block-aligned and unaligned bounds. Flag
   ``needed`` against flag ``all``: after every chunk the draft and the draft
   logits are equal, every MTP entry in the needed set is equal, and the MTP
   block writes no row outside the needed set. The cases cover both forms of
   the narrowed call: one run of rows (a slice) and a head plus a tail (a
   gather).
3. `CacheHitTest`: request A is prefilled in chunks; request B reuses A up to
   each block boundary that holds a plane, then adds 1, 127 or 300 tokens of its
   own. Flag ``needed`` against ``all``: B's draft, its draft logits and the MTP
   entries B's kept row reads are equal.
4. `MergedStepTest`: the same comparison for a later chunk inside the ragged MTP
   step (``TND_V4_RAGGED=1``), beside a verify row.
5. `GateTest`: planes off, the flag at ``all``, a block size other than the MTP
   window, or a needed set as large as the chunk: `decode_rows` gets every row
   and ``chunk_start``, as before. A bad flag value raises, and building a model
   with an MTP block reads it. And: the narrowed call drops ``chunk_start``; on
   the CPU that changes no bit (checked on the full chunk).

THE CPU GEMM ROUNDS BY ROW COUNT. The narrowed call runs the MTP block's
projections over fewer rows, and a CPU fp32 GEMM does not give the same bits for
the same row at another row count. Measured 2026-11-17 (torch 2.10, CPU):
``h_proj`` over 384 rows and over their last 128 differ by up to 5e-7 with 6
threads; ``wkv`` differs by 3.6e-7 with 1 thread. So the model tests compare
bit for bit with `_row_linear` in place of ``nn.Linear`` (it rounds every row
the same way at any row count), and `SameDraftTest` also runs the real
``nn.Linear`` and compares the entries and draft logits to 1e-5, the bound the
M1b keep tests use for the same reason. Drafts are compared exactly everywhere.

NOT COVERED HERE (needs a GPU): the fused window write (`norm_rope_write`) and the
side streams the narrowed call turns on (no ``chunk_start``) on a CUDA bf16 path;
whether cuBLAS rounds the needed rows the same at the two row counts.

    cd tests && python -m unittest test_v4_mtp_chunk_needed_rows -v
"""
from __future__ import annotations

import copy
import os
import random
import sys
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))
sys.path.insert(0, _HERE)

import torch  # noqa: E402

torch.set_grad_enabled(False)

import test_v4_window_planes as WP  # noqa: E402
import tnd.models.deepseek_v4_runner as R  # noqa: E402
from tnd.models.deepseek_v4_mtp import V4MTPBlock  # noqa: E402
from tnd.models.deepseek_v4_paged_window import V4PagedWindow  # noqa: E402
from tnd.models.deepseek_v4_stack import mtp_chunk_rows, mtp_needed_rows  # noqa: E402


def needed(c: int, e: int, w: int) -> set:
    """The needed set of ``[c, e)`` as a set of positions."""
    head, tail = mtp_needed_rows(c, e, w)
    return {p for p in range(c, e) if p < head or p >= tail}


# ---- 1. the needed set, by brute force ---------------------------------------

class PlaneRule:
    """The C++ plane rule (csrc/core/block_manager.cpp), with what it leaves out.

    `sync` follows `BlockManager::sync_window_planes` (:357-420): before a step
    that computes ``[c, e)``, a request holds a plane on every block that overlaps
    ``[c - W + 1, c - 1]`` (read now; :367-371) or ``[e - W + 1, e - 1]``
    (written now, read next step; :372). A block it held before and wants no more
    is released (:404-417): its plane is kept for a later hit when the block lies
    wholly before ``c`` (``(i + 1) * bs <= c``, :415), and freed otherwise. A
    freed plane loses its rows; taking a block's plane again reuses the kept one
    (`hold_plane`, :321-327).

    `hit_starts` follows `BlockManager::window_plane_advance` (:422-434), as the
    scheduler's cache hit calls it (csrc/core/scheduler_core.cpp:786-817): a hit
    may start at a block boundary ``a`` only when block ``a / bs - 1`` still has
    a plane.

    LEFT OUT, and why that is safe. Each omission keeps a plane the C++ would drop
    or admits a hit the C++ would refuse, so the simulation allows at least the
    hits the C++ allows and every read they make:
    - the pool is unbounded: no LRU eviction (`take_plane`, :294-307);
    - no taint bit (:333-336, :347): a tainted plane is freed on release;
    - no `free_request` (:545-553): a finished request frees the plane of a block
      with no content hash;
    - no hash check in `window_plane_advance` (:429): a boundary whose block was
      reused for other tokens is not a hit there.

    ``rows[plane]`` records which positions of the block were written while the
    block held that plane: those are the rows a later step can read."""

    def __init__(self, w: int):
        self.w = self.bs = w
        self.plane_of, self.holds, self.rows = {}, {}, {}
        self.held = {}
        self.free, self.next = [], 0
        self.misses = 0

    def _range(self, x: int, n_blocks: int) -> range:
        """The block indices that overlap ``[x - W + 1, x - 1]`` (C++ ``range``)."""
        if x <= 0:
            return range(0)
        return range(max(0, x - self.w + 1) // self.bs, min((x - 1) // self.bs, n_blocks - 1) + 1)

    def _hold(self, b: int, must_exist: bool) -> None:
        p = self.plane_of.get(b)
        if p is not None:
            self.holds[p] += 1
            return
        p = self.free.pop() if self.free else self._new()
        if must_exist:
            self.misses += 1
        self.plane_of[b], self.holds[p], self.rows[p] = p, 1, set()

    def _new(self) -> int:
        self.next += 1
        return self.next - 1

    def _release(self, b: int, keep: bool) -> None:
        p = self.plane_of.get(b)
        if p is None or self.holds[p] == 0:
            return
        self.holds[p] -= 1
        if self.holds[p] or keep:
            return
        del self.plane_of[b]
        self.rows.pop(p)
        self.free.append(p)

    def sync(self, req, blocks: list, span: tuple) -> None:
        """`sync_window_planes` for request ``req`` before it computes ``span =
        (c, e)``: take the holds the step needs, then release the rest."""
        c, e = span
        read, write = self._range(c, len(blocks)), self._range(e, len(blocks))
        held = self.held.setdefault(req, [])
        for i in sorted(set(read) | set(write)):
            if blocks[i] not in held:
                self._hold(blocks[i], must_exist=i in read)
                held.append(blocks[i])
        self.held[req] = [b for b in held if self._still_wanted(blocks, b, (read, write, c))]

    def _still_wanted(self, blocks: list, b: int, ctx: tuple) -> bool:
        """True when block ``b`` is in this step's ranges; otherwise its hold is
        released (C++ :404-417). ``ctx = (read range, write range, c)``."""
        read, write, c = ctx
        i = blocks.index(b) if b in blocks else -1
        if i in read or i in write:
            return True
        self._release(b, keep=i >= 0 and (i + 1) * self.bs <= c)
        return False

    def commit(self, blocks: list, written) -> None:
        """The rows a step wrote stay readable where their block holds a plane."""
        for p in written:
            plane = self.plane_of.get(blocks[p // self.bs])
            if plane is not None:
                self.rows[plane].add(p)

    def readable(self, blocks: list, p: int) -> bool:
        plane = self.plane_of.get(blocks[p // self.bs])
        return plane is not None and p in self.rows[plane]

    def hit_starts(self, blocks: list, computed: int) -> list:
        """Every block boundary a hit on this prompt can start at."""
        return [a for a in range(self.bs, computed + 1, self.bs)
                if blocks[a // self.bs - 1] in self.plane_of]

    def table(self, blocks: list, width: int) -> list:
        return [self.plane_of.get(b, -1) for b in blocks] + [-1] * (width - len(blocks))


def _reads_of_row(p: int, w: int) -> range:
    """The MTP window a row at position ``p`` reads: ``p - w + 1 .. p``."""
    return range(max(0, p - w + 1), p + 1)


def _hit_reads(a: int, w: int) -> list:
    """The positions below ``a`` that a hit at ``a`` reads: the kept row of a
    prompt of 1 .. 2w + 1 own tokens, then ``w`` decode rows. Those rows sit at
    ``a .. a + 3w - 1``."""
    return sorted({p for row in range(a, a + 3 * w) for p in _reads_of_row(row, w) if p < a})


class _Sim:
    """One prompt prefilled in chunks, then decoded, under `PlaneRule`; every
    read a later step makes is checked against the rows it can find."""

    def __init__(self, cuts: list, w: int, narrow: bool):
        self.rule, self.w, self.narrow = PlaneRule(w), w, narrow
        self.end = cuts[-1][1]
        self.steps = list(cuts) + [(p, p + 1) for p in range(self.end, self.end + w + 1)]
        self.blocks = list(range(100, 100 + (self.steps[-1][1] - 1) // w + 1))
        self.reads, self.bad = [], []

    def run(self):
        for c, e in self.steps:
            self._step(c, e)
        return self.reads, self.bad, self.rule.misses

    def _step(self, c: int, e: int) -> None:
        self.rule.sync("A", self.blocks, (c, e))
        own = needed(c, e, self.w) if self.narrow else set(range(c, e))
        self._kept_row(c, e, own)
        self.rule.commit(self.blocks, own)
        for a in self.rule.hit_starts(self.blocks, min(e, self.end)):
            for p in _hit_reads(a, self.w):
                self._read(f"hit at {a}", p)

    def _kept_row(self, c: int, e: int, own: set) -> None:
        """The step's last row reads its window: rows before ``c`` from planes,
        its own chunk's rows from this step's writes."""
        what = f"kept row of [{c}, {e})"
        for p in _reads_of_row(e - 1, self.w):
            if p < c:
                self._read(what, p)
            elif p not in own:
                self.bad.append((f"{what}, its own chunk", p))

    def _read(self, what: str, p: int) -> None:
        self.reads.append((what, p))
        if not self.rule.readable(self.blocks, p):
            self.bad.append((what, p))


def simulate(cuts: list, w: int, narrow: bool):
    """Prefill one prompt in the chunks ``cuts`` (``[(c, e), ...]``), then decode
    ``w + 1`` tokens, under the plane rule. ``narrow``: each chunk writes its
    needed set only; otherwise every row. Returns ``(reads, bad, misses)``:
    every earlier-step position a read reaches, as ``(what, position)``; the
    reads that found no row; the rule's coverage misses.

    The reads: each chunk's kept row and each decode row (its own step's rows
    are read from this step's writes); and after every step, a hit at every
    block boundary that holds a plane, followed by a prompt of 1 .. 2w + 1
    tokens and ``w`` decode rows, reading the prompt below the boundary."""
    return _Sim(cuts, w, narrow).run()


def compositions(n: int):
    """Every way to cut ``[0, n)`` into chunks."""
    for mask in range(1 << (n - 1)):
        bounds = [0] + [i for i in range(1, n) if mask >> (i - 1) & 1] + [n]
        yield list(zip(bounds, bounds[1:]))


class NeededSetTest(unittest.TestCase):
    """The needed set holds every row a later step can read (plan §7 item 1)."""

    def _check(self, cuts, w):
        reads, bad, misses = simulate(cuts, w, narrow=False)
        self.assertEqual(0, misses, f"{cuts}: the plane rule found a read block without a plane")
        self.assertEqual([], bad, f"{cuts}: with every row written, every read finds its row")
        for what, p in reads:
            if p >= cuts[-1][1]:
                continue                    # a decode row's position, not a prompt chunk's
            c, e = next((c, e) for c, e in cuts if c <= p < e)
            self.assertIn(p, needed(c, e, w),
                          f"W={w}, chunks {cuts}: {what} reads {p} of [{c}, {e})")
        _, bad, _ = simulate(cuts, w, narrow=True)
        self.assertEqual([], bad, f"W={w}, chunks {cuts}: with the needed rows only")

    def test_every_cut_of_small_prompts(self):
        for w, longest in ((2, 9), (3, 10), (4, 12)):
            for n in range(1, longest + 1):
                for cuts in compositions(n):
                    self._check(cuts, w)

    def test_random_cuts_of_longer_prompts(self):
        rnd = random.Random(5)
        for w in (5, 8):
            for _ in range(150):
                n = rnd.randint(1, 6 * w)
                bounds = sorted(set(rnd.sample(range(1, n), min(n - 1, rnd.randint(0, 6)))))
                bounds = [0] + bounds + [n]
                self._check(list(zip(bounds, bounds[1:])), w)

    def test_the_sizes_the_plan_names(self):
        w = 128

        def size(c, e):
            head, tail = mtp_needed_rows(c, e, w)
            return (head - c) + (e - tail)
        self.assertEqual(128, size(16384, 32768), "both bounds on a block edge")
        self.assertEqual((16384, 32640), mtp_needed_rows(16384, 32768, w))
        worst = max(size(c, e) for c in range(16384, 16384 + w)
                    for e in range(32768, 32768 + w))
        self.assertEqual(381, worst, "127 head rows and 254 tail rows")
        self.assertEqual(381, size(16385, 32768 + 126))
        self.assertEqual((300, 300), mtp_needed_rows(300, 500, w), "the parts meet: every row")


# ---- the tiny model with window planes on ------------------------------------

BS = WP.BS                              # 128: block size = window, as planes need
CFG = {**WP.CFG, "num_nextn_predict_layers": 1}
PLANES, STAGES = 96, 8
MAX_REQS = 4
WIDTH = 10                              # block-table columns
SPLIT = {"TND_V4_RAGGED": "0"}
MERGED = {"TND_V4_RAGGED": "1"}


class _Cache:
    num_blocks, block_size = 64, BS


def mtp_model(planes: int = PLANES, env: dict = SPLIT):
    with mock.patch.dict(os.environ, {"TND_V4_MTP": "1", "TND_V4_STACKED_EXPERTS": "1",
                                      "TND_V4_WINDOW_PLANES": "0", **env}):
        torch.manual_seed(0)
        m = R.V4ForCausalLM(types.SimpleNamespace(**CFG), max_seq_len=2048, dtype=torch.float32)
    if planes:
        m.set_window_planes(planes, STAGES)
    m.set_spec_slot_space(MAX_REQS)
    return m


def _no_clear(self, *args) -> None:
    """`_clear_admitted_reject` off, as tests/test_v4_mtp_prefill_graphs.py `step`."""


def _row_linear(self, x):
    """`nn.Linear.forward` whose rounding does not depend on the row count: a
    product and a sum over the last dim, row by row."""
    y = (x.unsqueeze(-2) * self.weight).sum(-1)
    return y if self.bias is None else y + self.bias


def row_linear():
    """`_row_linear` in place of ``nn.Linear.forward`` for the block."""
    return mock.patch.object(torch.nn.Linear, "forward", _row_linear)


def slots_of(blocks: list, ps) -> list:
    return [blocks[p // BS] * BS + p % BS for p in ps]


def req(slot: int, blocks: list):
    """A request: its draft-store slot and its blocks."""
    return types.SimpleNamespace(slot=slot, blocks=list(blocks))


class Run:
    """One model under one flag value, with the plane rule that builds its plane
    tables (None with planes off)."""

    def __init__(self, m, flag: str, env: dict = SPLIT):
        self.m, self.flag, self.env = m, flag, env
        self.rule = PlaneRule(BS) if m.window_planes else None

    def step(self, rq, toks: list, p0: int) -> int:
        """One prompt chunk of ``rq``; the draft the step stored for it."""
        self.forward([(rq, toks, p0)])
        return int(self.m._spec_draft[rq.slot])

    def forward(self, rows: list, verify=()) -> None:
        """One step of ``rows`` (``(request, tokens, first position)`` each); the
        requests whose slot is in ``verify`` are verify rows."""
        kw = self._batch(rows)
        if verify:
            kw["spec_verify_mask"] = torch.tensor([rq.slot in verify for rq, _, _ in rows])
            kw["num_verify"] = len(verify)
        with mock.patch.dict(os.environ, self.env), \
                mock.patch.object(self.m.stack, "mtp_chunk_rows_mode", self.flag), \
                mock.patch.object(R.V4ForCausalLM, "_clear_admitted_reject", _no_clear):
            self.m(**kw)
        for rq, toks, p0 in rows:
            if self.rule is not None:
                self.rule.commit(rq.blocks, range(p0, p0 + len(toks)))

    def _batch(self, rows: list) -> dict:
        """The forward's arguments for ``rows``, as the model runner lays them out."""
        t, ids, pos, sm, qsl = torch.tensor, [], [], [], [0]
        for rq, toks, p0 in rows:
            ids += toks
            pos += range(p0, p0 + len(toks))
            sm += slots_of(rq.blocks, range(p0, p0 + len(toks)))
            qsl.append(qsl[-1] + len(toks))
        kw = {"token_ids": t(ids), "positions": t(pos), "kv_cache": _Cache(),
              "slot_mapping": t(sm), "query_start_loc": t(qsl), "num_prefills": len(rows),
              "num_decodes": 0, "max_seq_len": max(p0 + len(x) for _, x, p0 in rows),
              "block_table": t([rq.blocks + [0] * (WIDTH - len(rq.blocks)) for rq, _, _ in rows],
                               dtype=torch.int32),
              "spec_slots": t([rq.slot for rq, _, _ in rows], dtype=torch.int32)}
        if self.rule is not None:
            kw["window_plane_table"] = t(self._plane_rows(rows), dtype=torch.int32)
        return kw

    def _plane_rows(self, rows: list) -> list:
        """Each row's plane table, after the rule took the step's holds."""
        out = []
        for rq, toks, p0 in rows:
            self.rule.sync(rq.slot, rq.blocks, (p0, p0 + len(toks)))
            out.append(self.rule.table(rq.blocks, WIDTH))
        return out


def mtp_entries(m, blocks: list, ps) -> torch.Tensor:
    """The MTP block's window entries at positions ``ps``, through the step's map."""
    layer = len(m.stack.blocks)
    rows = m._win.store_slots(torch.tensor(slots_of(blocks, ps)))
    return m._win.pool[layer, rows].clone()


def tokens(n: int, seed: int) -> list:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, CFG["vocab_size"], (n,), generator=g).tolist()


class _Spy:
    """Records, per `V4MTPBlock.decode_rows` call, the rows it receives with its
    ``chunk_start`` (``calls``) and the logits of its last returned row
    (``logits``); and the slots the MTP block writes into the window."""

    def __init__(self, layer: int):
        self.layer, self.calls, self.logits, self.writes = layer, [], [], []

    def __enter__(self):
        real_rows, real_write = V4MTPBlock.decode_rows, V4PagedWindow.write
        spy = self

        def decode_rows(blk, stream, *a, **kw):
            spy.calls.append((stream.shape[0], kw.get("chunk_start")))
            out = real_rows(blk, stream, *a, **kw)
            spy.logits.append(out[-1].clone())
            return out

        def write(win, layer, slots, kv):
            if layer == spy.layer:
                spy.writes += slots.reshape(-1).tolist()
            return real_write(win, layer, slots, kv)
        self._p = [mock.patch.object(V4MTPBlock, "decode_rows", decode_rows),
                   mock.patch.object(V4PagedWindow, "write", write)]
        for p in self._p:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in self._p:
            p.stop()


def same(case: unittest.TestCase, pair: tuple, exact: bool, what: str) -> None:
    """``pair = (a, b)``: ``a`` equals ``b``, bit for bit when ``exact``, else to 1e-5."""
    a, b = pair
    if exact:
        case.assertTrue(torch.equal(a, b), f"{what}: max diff {float((a - b).abs().max())}")
    else:
        torch.testing.assert_close(b, a, rtol=1e-5, atol=1e-5, msg=what)


# ---- 2. same draft, same needed entries --------------------------------------

class SameDraftTest(unittest.TestCase):
    """Flag ``needed`` against ``all``, window planes on (plan §7 item 2). Each
    case runs with the real ``nn.Linear`` (to 1e-5) and with `_row_linear` (bit
    for bit); the module docstring says why."""

    A = req(0, [3, 5, 8, 2, 9, 11, 13, 15, 17, 19])   # blocks out of order on purpose

    def _run(self, bounds):
        """The prompt ``[0, bounds[-1])`` in the chunks ``bounds`` cuts, both flags,
        both GEMMs. Returns how many chunks the flag narrowed."""
        narrowed = self._compare(bounds, exact=False)
        with row_linear():
            self.assertEqual(narrowed, self._compare(bounds, exact=True))
        return narrowed

    def _compare(self, bounds, exact: bool) -> int:
        prompt = tokens(bounds[-1], 3)
        base = mtp_model()
        runs = [Run(copy.deepcopy(base), f) for f in ("all", "needed")]
        chunks = list(zip(bounds, bounds[1:]))
        return sum(self._chunk(runs, (c, e, prompt[c:e]), exact) for c, e in chunks)

    def _chunk(self, runs, chunk, exact: bool) -> bool:
        """One chunk on both runs, compared; True when the flag narrowed it."""
        c, e, toks = chunk
        what = f"chunk [{c}, {e}), exact={exact}"
        got = []
        for run in runs:
            with _Spy(len(run.m.stack.blocks)) as spy:
                got.append((run.step(self.A, toks, c), spy))
            self.assertEqual(0, int(run.m._win.stage_overflow), f"{what}: out of stages")
        (d_all, s_all), (d_need, s_need) = got
        self.assertEqual(d_all, d_need, f"{what}: the draft")
        same(self, (s_all.logits[-1], s_need.logits[-1]), exact, f"{what}: the draft logits")
        keep = sorted(needed(c, e, BS)) if c else list(range(c, e))
        same(self, (mtp_entries(runs[0].m, self.A.blocks, keep),
                    mtp_entries(runs[1].m, self.A.blocks, keep)), exact, f"{what}: the needed entries")
        self.assertEqual(slots_of(self.A.blocks, range(c, e)), s_all.writes, f"{what}: flag all")
        self.assertEqual(slots_of(self.A.blocks, keep), s_need.writes,
                         f"{what}: the MTP block writes the needed rows and no other")
        return len(keep) < e - c

    def test_two_chunks(self):
        self.assertEqual(1, self._run([0, 256, 640]), "aligned: one run of rows, a slice")
        self.assertEqual(1, self._run([0, 200, 640]), "unaligned: a head and a tail, a gather")

    def test_five_chunks(self):
        self.assertEqual(0, self._run([0, 128, 256, 384, 512, 640]),
                         "aligned 128-row chunks: the needed set is the whole chunk")
        self.assertEqual(2, self._run([0, 100, 230, 520, 600, 1000]),
                         "unaligned: [230, 520) and [600, 1000)")

    def test_ten_chunks(self):
        # a chunk is narrowed only when it is long enough that its tail starts
        # past its head, so these prompts are 1,270 and 1,280 tokens
        self.assertEqual(2, self._run([0, 50, 100, 383, 390, 800, 810, 1000, 1010, 1100, 1270]),
                         "unaligned: [100, 383) and [390, 800)")
        self.assertEqual(1, self._run([0, 128, 256, 300, 640, 768, 900, 1024, 1100, 1152, 1280]),
                         "mostly aligned: [300, 640)")


# ---- 3. a cache hit at every allowed cut point -------------------------------

def _same_hit(x: tuple, y: tuple) -> bool:
    """Two hit results ``(draft, logits, entries)`` are equal, bit for bit."""
    return x[0] == y[0] and all(torch.equal(a, b) for a, b in zip(x[1:], y[1:]))


class CacheHitTest(unittest.TestCase):
    """B after a hit on A, flag ``needed`` against ``all``, bit for bit under
    `_row_linear` (plan §7 item 3). A is cut so that both of its later chunks get
    narrowed sets ([200, 520): 192 of 320 rows; [520, 1000): 352 of 480). Per
    hit compared: B's draft, its draft logits, and the MTP entries its kept row
    reads (``e_B - W .. e_B - 1``), A's rows below the cut point among them."""

    A = req(0, [3, 5, 8, 2, 9, 11, 13, 15])
    CUTS = [0, 200, 520, 1000]
    OWN = (1, 127, 300)

    def hits(self, flag: str) -> dict:
        """``{"starts": [...], (a, n): (draft, logits, entries)}`` for every hit
        start ``a`` and own length ``n``."""
        prompt = tokens(self.CUTS[-1], 4)
        run = Run(mtp_model(), flag)
        with row_linear(), _Spy(len(run.m.stack.blocks)) as spy:
            for c, e in zip(self.CUTS, self.CUTS[1:]):
                run.step(self.A, prompt[c:e], c)
        if flag == "needed":
            self.assertEqual([200, 192, 352], [n for n, _ in spy.calls], "A's rows")
        out = {"starts": run.rule.hit_starts(self.A.blocks, self.CUTS[-1])}
        for a in out["starts"]:
            for n in self.OWN:
                out[(a, n)] = self._b(run, prompt[:a], n)
        return out

    def _b(self, run, shared: list, n: int):
        """B: A's first ``a = len(shared)`` tokens from the cache, ``n`` of its own."""
        a = len(shared)
        rb = copy.deepcopy(run)
        b = req(1, (self.A.blocks[:a // BS] + list(range(20, 30)))[:(a + n - 1) // BS + 1])
        with row_linear(), _Spy(len(rb.m.stack.blocks)) as spy:
            draft = rb.step(b, tokens(n, 1000 + a + n), a)
        self.assertEqual(0, rb.rule.misses, f"hit at {a}: its block had a plane")
        reads = range(a + n - BS, a + n)
        return draft, spy.logits[-1], mtp_entries(rb.m, b.blocks, reads)

    def differences(self, ref: dict, got: dict) -> list:
        """The hits where ``got`` departs from ``ref``, as text."""
        return [f"hit at {key[0]}, {key[1]} own tokens" for key in ref
                if key != "starts" and not _same_hit(ref[key], got[key])]

    def test_b_after_a_hit_at_each_cut_point(self):
        ref, got = self.hits("all"), self.hits("needed")
        # blocks 2 and 5 (positions 256..383, 640..767) were written in the middle
        # of a chunk and hold no plane, so no hit starts at 384 or 768
        self.assertEqual([128, 256, 512, 640, 896], ref["starts"])
        self.assertEqual(ref["starts"], got["starts"])
        self.assertEqual([], self.differences(ref, got))


# ---- 4. the ragged MTP step --------------------------------------------------

class MergedStepTest(unittest.TestCase):
    """A later chunk inside the ragged MTP step (``TND_V4_RAGGED=1``,
    `_ragged_spec_rows` -> `_seed_segments` -> `_mtp_one_pass`), beside a verify
    row: flag ``needed`` against ``all``, bit for bit under `_row_linear`. The step
    makes ONE MTP call, the verify row's two rows first, then the chunk's rows."""

    A = req(0, [3, 5, 8, 2])
    X = req(1, [20, 21])

    def _run(self, flag: str):
        prompt, other = tokens(400, 6), tokens(20, 7)
        run = Run(mtp_model(env=MERGED), flag, env=MERGED)
        with row_linear():
            run.step(self.X, other, 0)
            run.step(self.A, prompt[:100], 0)
            tok = int(run.m._spec_draft[self.X.slot])
            merged = mock.patch.object(R.V4ForCausalLM, "_ragged_spec_rows", autospec=True,
                                       side_effect=R.V4ForCausalLM._ragged_spec_rows)
            with merged as fm, _Spy(len(run.m.stack.blocks)) as spy:
                run.forward([(self.X, [tok, 0], 20), (self.A, prompt[100:400], 100)],
                            verify=(self.X.slot,))
        self.assertEqual(1, fm.call_count, "the step ran merged")
        drafts = run.m._spec_draft[:2].clone()
        return spy, drafts, mtp_entries(run.m, self.A.blocks, sorted(needed(100, 400, BS)))

    def test_a_later_chunk_in_a_merged_step(self):
        (s_all, d_all, e_all), (s_need, d_need, e_need) = self._run("all"), self._run("needed")
        self.assertEqual([(2 + 300, None)], s_all.calls, "flag all: the chunk's every row")
        self.assertEqual([(2 + 28 + 144, None)], s_need.calls,
                         "flag needed: the chunk's needed rows")
        self.assertEqual(len(s_all.logits), len(s_need.logits))
        for k, (a, b) in enumerate(zip(s_all.logits, s_need.logits)):
            same(self, (a, b), True, f"decode_rows call {k}: the draft logits")
        self.assertTrue(torch.equal(d_all, d_need), "the draft store")
        same(self, (e_all, e_need), True, "the needed entries of the chunk")


# ---- 5. the gate --------------------------------------------------------------

class GateTest(unittest.TestCase):
    """When the narrowed call runs and when today's call runs (plan §7 item 4)."""

    A = req(0, [3, 5, 8, 2])

    def _later_chunk(self, planes, flag, bounds=(0, 100, 400)):
        """``bounds`` cut into chunks; the rows and ``chunk_start`` `decode_rows`
        got for the last chunk."""
        prompt = tokens(bounds[-1], 6)
        run = Run(mtp_model(planes), flag)
        for c, e in zip(bounds[:-2], bounds[1:-1]):
            run.step(self.A, prompt[c:e], c)
        c, e = bounds[-2:]
        with _Spy(len(run.m.stack.blocks)) as spy:
            run.step(self.A, prompt[c:e], c)
        return spy.calls

    def test_the_narrowed_call(self):
        # [100, 400): head 100..127 (28 rows), tail 256..399 (144 rows)
        self.assertEqual([(28 + 144, None)], self._later_chunk(PLANES, "needed"))

    def test_flag_all_is_todays_call(self):
        self.assertEqual([(300, 100)], self._later_chunk(PLANES, "all"))

    def test_planes_off_is_todays_call(self):
        self.assertEqual([(300, 100)], self._later_chunk(0, "needed"))

    def test_a_needed_set_as_large_as_the_chunk_is_todays_call(self):
        self.assertEqual([(100, 200)], self._later_chunk(PLANES, "needed", (0, 200, 300)))

    def test_a_block_size_other_than_the_window_is_todays_call(self):
        stack = mtp_model(0).stack
        w = int(stack.mtp.attn.window_size)
        win = types.SimpleNamespace(planes=PLANES, block_size=2 * w)
        with mock.patch.object(stack, "mtp_chunk_rows_mode", "needed"):
            self.assertIsNone(stack._mtp_rows_to_run(win, 100, 300))
            win.block_size = w
            self.assertEqual((28, 156), stack._mtp_rows_to_run(win, 100, 300))

    def test_the_flag_values(self):
        for v in ("all", "needed"):
            with mock.patch.dict(os.environ, {"TND_V4_MTP_CHUNK_ROWS": v}):
                self.assertEqual(v, mtp_chunk_rows())
        with mock.patch.dict(os.environ, {}):
            os.environ.pop("TND_V4_MTP_CHUNK_ROWS", None)
            self.assertEqual("needed", mtp_chunk_rows(), "the default")
        with mock.patch.dict(os.environ, {"TND_V4_MTP_CHUNK_ROWS": "last"}), \
                self.assertRaisesRegex(ValueError, "'all' and 'needed'"):
            mtp_chunk_rows()

    def test_the_flag_is_read_once_when_the_model_is_built(self):
        """A chunk graph records the form it was captured with. A flag read per
        call could give the eager call one form and a replay the other."""
        with mock.patch.dict(os.environ, {"TND_V4_MTP_CHUNK_ROWS": "needed"}):
            stack = mtp_model(PLANES).stack
        w = int(stack.mtp.attn.window_size)
        win = types.SimpleNamespace(planes=PLANES, block_size=w)
        self.assertEqual("needed", stack.mtp_chunk_rows_mode)
        with mock.patch.dict(os.environ, {"TND_V4_MTP_CHUNK_ROWS": "all"}):
            self.assertTrue(stack._mtp_may_narrow(win), "a later change of the flag is not read")
        with mock.patch.dict(os.environ, {}):
            os.environ.pop("TND_V4_MTP_CHUNK_ROWS", None)
            self.assertEqual("needed", mtp_model(PLANES).stack.mtp_chunk_rows_mode, "the default")

    def test_a_bad_flag_value_fails_when_the_model_is_built(self):
        with mock.patch.dict(os.environ, {"TND_V4_MTP_CHUNK_ROWS": "last"}), \
                self.assertRaisesRegex(ValueError, "TND_V4_MTP_CHUNK_ROWS"):
            mtp_model(0)

    def test_dropping_chunk_start_changes_no_bit(self):
        """The narrowed call passes per-row positions and no ``chunk_start``. On the
        full chunk, the call with ``chunk_start`` and the call without it give the
        same draft logits and the same MTP window, bit for bit."""
        prompt = tokens(300, 8)
        run = Run(mtp_model(), "all")
        run.step(self.A, prompt[:100], 0)
        blocks = self.A.blocks
        run.rule.sync(0, blocks, (100, 300))
        run.m._win.bind_planes(torch.tensor([blocks]), torch.tensor([run.rule.table(blocks, 4)]),
                               torch.tensor(slots_of(blocks, range(100, 300))))
        S, start = 200, 100
        stream = torch.randn(S, 1, run.m.stack.hc_mult, run.m.stack.dim,
                             generator=torch.Generator().manual_seed(9))
        outs = []
        for chunk_start in (start, None):
            m = copy.deepcopy(run.m)
            outs.append((m, m.stack.mtp.decode_rows(
                stream, torch.tensor(prompt[start:start + S]), embed=m.stack.embed,
                lm_head=m.stack.lm_head, freqs_cis=m.stack.mtp_freqs(), window=m._win,
                block_table=torch.tensor(blocks).view(1, -1).expand(S, -1),
                positions=torch.arange(start, start + S),
                slots=torch.tensor(slots_of(blocks, range(start, start + S))),
                chunk_start=chunk_start, keep=torch.tensor([S - 1]))))
        (m_a, a), (m_b, b) = outs
        self.assertTrue(torch.equal(a, b), "draft logits")
        self.assertTrue(torch.equal(m_a._win.pool, m_b._win.pool), "every window entry")


if __name__ == "__main__":
    unittest.main(verbosity=2)
