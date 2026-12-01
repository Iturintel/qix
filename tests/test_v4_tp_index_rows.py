"""T4 of the V4 TP sequence-parallel work: a prefill
indexer selection splits its QUERY ROWS over the TP group instead of
all-reducing the whole ``[T, K]`` score on every rank.

The contract is "same answer, less work": reduce-scattering the partial scores
and taking the top-k on this rank's ``T/N`` rows must select exactly what
all-reducing and taking the top-k on every row selects. These tests run the two
forms side by side over a real N-rank exchange (`_RowGroup`, one process, every
rank's tensor really summed) and compare the ids.
"""
from __future__ import annotations

import os
import sys
import threading

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from tnd.dsa_index import topk_low_index                      # noqa: E402
from tnd.kernels.v4_index_prefill import _select_rows_parallel  # noqa: E402


class _RowGroup:
    """An N-rank group in one process, one thread per rank. `reduce_scatter_sum`
    really sums every rank's partial and hands each rank its own slice;
    `all_gather_rows` really concatenates what the N ranks computed. A rank that
    returned its own partial, or its own slice, fails every parity below."""

    def __init__(self, world: int):
        self.world = world
        self.group = object()
        self.slots = [None] * world
        self.out = [None] * world
        self.barrier = threading.Barrier(world, timeout=60)
        self.rs_calls = 0
        self.ag_calls = 0
        self.lock = threading.Lock()

    # The runner binds these as bound methods on a per-rank view; here the rank
    # travels in `rows.rank`, which `_select_rows_parallel` never reads -- it
    # only calls the two collectives -- so each thread carries its own view.
    def view(self, rank: int):
        return _RankView(self, rank)

    def _exchange(self, rank, x, combine):
        self.slots[rank] = x
        self.barrier.wait()
        if rank == 0:
            for r in range(self.world):
                self.out[r] = combine(r)
        self.barrier.wait()
        got = self.out[rank]
        self.barrier.wait()
        return got

    def reduce_scatter_sum(self, rank, x):
        with self.lock:
            self.rs_calls += 1

        def combine(r):
            total = sum(s.float() for s in self.slots).to(x.dtype)
            per = total.shape[0] // self.world
            return total[r * per:(r + 1) * per].contiguous()
        return self._exchange(rank, x, combine)

    def all_gather_rows(self, rank, x):
        with self.lock:
            self.ag_calls += 1
        return self._exchange(rank, x, lambda r: torch.cat(list(self.slots), 0))


class _RankView:
    """What `_select_rows_parallel` sees: `world`, `group` and the two
    collectives, exactly `deepseek_v4_seqpar.SeqPar`'s surface."""

    def __init__(self, g: _RowGroup, rank: int):
        self.world = g.world
        self.rank = rank
        self.group = g.group
        self.reduce_scatter_sum = lambda _grp, x: g.reduce_scatter_sum(rank, x)
        self.all_gather_rows = lambda _grp, x: g.all_gather_rows(rank, x)


def _reference(partials, k, offset, b, s):
    """What the all-reduce form returns: sum every rank's partial, one top-k
    over all rows."""
    scores = sum(partials)
    vals, idxs = topk_low_index(scores, k)
    out = torch.where(torch.isinf(vals), torch.full_like(idxs, -1), idxs + offset)
    return out.view(b, s, k)


def _row_parallel(partials, k, offset, b, s):
    """Every rank runs the real `_select_rows_parallel` on its own thread.
    Returns the N answers; all of them must equal the reference."""
    g = _RowGroup(len(partials))
    got: list = [None] * g.world
    errs: list = []

    def run(r):
        try:
            got[r] = _select_rows_parallel(partials[r], g.view(r), k, offset, b, s)
        except BaseException as exc:          # noqa: BLE001 - re-raised below
            errs.append(exc)
            g.barrier.abort()

    threads = [threading.Thread(target=run, args=(r,)) for r in range(g.world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errs:
        raise errs[0]
    return got, g


@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("b,s,K,k", [(1, 8, 16, 4), (1, 12, 32, 8), (2, 6, 24, 5)])
def test_row_parallel_selects_what_the_all_reduce_selects(world, b, s, K, k):
    torch.manual_seed(1234 + world * 100 + s)
    partials = [torch.randn(b * s, K) for _ in range(world)]
    ref = _reference(partials, k, offset=7, b=b, s=s)
    got, g = _row_parallel(partials, k, offset=7, b=b, s=s)
    for r, g_r in enumerate(got):
        assert torch.equal(ref, g_r), f"rank {r} selected something else"
    # one reduce-scatter and one all-gather per rank, and no all-reduce
    assert g.rs_calls == world and g.ag_calls == world


@pytest.mark.parametrize("world", [4])
def test_masked_rows_keep_the_sentinel(world):
    """A row every rank masked to ``-inf`` must still come back as ``-1``: the
    reduce-scatter sums ``-inf`` to ``-inf``, exactly as the all-reduce does."""
    b, s, K, k = 1, 8, 16, 4
    partials = [torch.randn(b * s, K) for _ in range(world)]
    for p in partials:
        p[3] = float("-inf")
    ref = _reference(partials, k, offset=0, b=b, s=s)
    got, _ = _row_parallel(partials, k, offset=0, b=b, s=s)
    for g_r in got:
        assert torch.equal(ref, g_r)
    assert torch.all(got[0][0, 3] == -1)


def test_rows_not_divisible_by_the_world_pad_and_slice():
    """``T`` that is not a multiple of ``N`` pads with zero rows; the pad rows
    are sliced off and never reach the caller."""
    world, b, s, K, k = 4, 1, 7, 16, 4     # 7 rows over 4 ranks -> pads to 8
    torch.manual_seed(99)
    partials = [torch.randn(b * s, K) for _ in range(world)]
    ref = _reference(partials, k, offset=0, b=b, s=s)
    got, _ = _row_parallel(partials, k, offset=0, b=b, s=s)
    for g_r in got:
        assert g_r.shape == (b, s, k)
        assert torch.equal(ref, g_r)


def test_ids_fit_int32():
    """The gather carries int32 ids. A block id plus the offset must fit, or
    the narrowing silently wraps."""
    b, s, K, k = 1, 4, 8, 3
    partials = [torch.randn(b * s, K) for _ in range(2)]
    got, _ = _row_parallel(partials, k, offset=2_000_000, b=b, s=s)
    assert got[0].max() < 2 ** 31 - 1
    assert got[0].dtype == torch.int64       # int32 on the wire, int64 to the caller


def test_gate_default_on_and_switchable(monkeypatch):
    from tnd.models.deepseek_v4_stack import tp_index_rows
    monkeypatch.delenv("TND_V4_TP_INDEX_ROWS", raising=False)
    assert tp_index_rows() is True
    monkeypatch.setenv("TND_V4_TP_INDEX_ROWS", "0")
    assert tp_index_rows() is False
    monkeypatch.setenv("TND_V4_TP_INDEX_ROWS", "1")
    assert tp_index_rows() is True


# ---- P1 of plan-2026-10-26: the indexer whole on every rank, its ROWS split ----
#
# No score crosses the group: each rank scores its `RowSpan` of the rows with
# every head and only the int32 ids are gathered. These pin the torch twin of
# that path (`index_select_rows_torch`, what the CPU rig runs) and the chunk
# road's form (`select_rows_shared_keys`) to the whole-batch answer, over the
# same N-rank exchange.

from tnd.dsa_index import build_dsa_index, select_blocks_shared_keys  # noqa: E402
from tnd.kernels.v4_index_prefill import (  # noqa: E402
    RowSpan, gather_rows_local, index_select_rows_torch, select_rows_shared_keys)


def _run_ranks(world, fn):
    """Run `fn(view)` on one thread per rank over a real `_RowGroup`; return
    the N answers and the group (for its collective counts)."""
    g = _RowGroup(world)
    got: list = [None] * world
    errs: list = []

    def run(r):
        try:
            got[r] = fn(g.view(r))
        except BaseException as exc:          # noqa: BLE001 - re-raised below
            errs.append(exc)
            g.barrier.abort()

    threads = [threading.Thread(target=run, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errs:
        raise errs[0]
    return got, g


class TestRowSpan:

    def test_equal_pieces_rank_major_last_may_be_short_or_empty(self):
        spans = [RowSpan(11, 4, r) for r in range(4)]
        assert [(s.lo, s.hi, s.n) for s in spans] == [(0, 3, 3), (3, 6, 3), (6, 9, 3), (9, 11, 2)]
        assert all(s.per == 3 for s in spans)
        spans = [RowSpan(5, 4, r) for r in range(4)]      # per 2: rank 3 is empty
        assert [(s.lo, s.hi, s.n) for s in spans] == [(0, 2, 2), (2, 4, 2), (4, 5, 1), (5, 5, 0)]
        s1 = RowSpan(7, 1, 0)
        assert (s1.lo, s1.hi, s1.per) == (0, 7, 7)

    def test_gather_pads_with_minus_one_and_slices(self):
        world, M, k = 4, 5, 3
        rows = [torch.arange(k) + 10 * i for i in range(M)]

        def fn(view):
            span = RowSpan(M, world, view.rank)
            local = torch.stack(rows[span.lo:span.hi]) if span.n else None
            return gather_rows_local(view, span, local, k)
        got, g = _run_ranks(world, fn)
        want = torch.stack(rows)
        for r in range(world):
            assert got[r].dtype == torch.int64 and got[r].shape == (M, k)
            assert torch.equal(got[r], want), f"rank {r}"
        assert g.ag_calls == world and g.rs_calls == 0


@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("b,s,K,k,lengths", [
    (1, 8, 4, 2, None), (2, 6, 5, 3, [6, 4]), (1, 7, 6, 4, None), (2, 5, 3, 3, [5, 2]),
])
def test_rows_torch_selects_what_build_dsa_index_selects(world, b, s, K, k, lengths):
    """Every rank scores only its rows with all the heads; the gathered ids
    equal the whole-batch `build_dsa_index` on every rank, with one gather per
    rank and no reduce-scatter."""
    torch.manual_seed(7 + world + s)
    H, d, ratio, offset = 4, 8, 2, 3
    q = torch.randn(b, s, H, d)
    kv = torch.randn(b, K, d)
    hw = torch.rand(b, s, H)
    lens = torch.tensor(lengths) if lengths is not None else None
    want = build_dsa_index(q, kv, hw, k, ratio, offset=offset, lengths=lens)

    def fn(view):
        span = RowSpan(b * s, world, view.rank)
        qf = q.reshape(b * s, H, d)[span.lo:span.hi]
        hf = hw.reshape(b * s, H)[span.lo:span.hi]
        return index_select_rows_torch(qf, kv, hf, k, ratio, offset, lens, span, view, s)
    got, g = _run_ranks(world, fn)
    for r in range(world):
        assert torch.equal(want, got[r]), f"rank {r} selected something else"
    assert g.ag_calls == world and g.rs_calls == 0


@pytest.mark.parametrize("world", [2, 3])
def test_shared_keys_rows_match_the_whole_batch(world):
    """The chunk road: rows that score one key set. Each rank's `RowSpan`,
    gathered, equals the whole-batch call, ids and arena rows alike."""
    torch.manual_seed(11 + world)
    B, H, d, Kc, topk = 7, 4, 8, 10, 4
    q = torch.randn(B, 1, H, d)
    keys = torch.randn(Kc, d)
    hw = torch.rand(B, 1, H)
    valid = torch.rand(B, Kc) < 0.7
    flat = torch.arange(Kc) * 5 + 2
    want_sel, want_ent = select_blocks_shared_keys(q, keys, hw, valid, topk, flat=flat)
    want_only = select_blocks_shared_keys(q, keys, hw, valid, topk)
    got, g = _run_ranks(world, lambda v: select_rows_shared_keys(v, q, keys, hw, valid, topk, flat=flat))
    for r in range(world):
        sel, ent = got[r]
        assert torch.equal(want_sel, sel) and torch.equal(want_ent, ent), f"rank {r}"
    assert g.ag_calls == 2 * world, "one gather for the ids, one for the arena rows, per rank"
    got2, _ = _run_ranks(world, lambda v: select_rows_shared_keys(v, q, keys, hw, valid, topk))
    for r in range(world):
        assert torch.equal(want_only, got2[r])


def test_shared_keys_rows_with_an_empty_piece():
    """B < world * per leaves the last rank empty: it scores nothing and
    still contributes its pad rows to the gather."""
    world, B, H, d, Kc, topk = 4, 5, 2, 4, 6, 3
    torch.manual_seed(3)
    q = torch.randn(B, 1, H, d); keys = torch.randn(Kc, d); hw = torch.rand(B, 1, H)
    valid = torch.ones(B, Kc, dtype=torch.bool)
    want = select_blocks_shared_keys(q, keys, hw, valid, topk)
    got, _ = _run_ranks(world, lambda v: select_rows_shared_keys(v, q, keys, hw, valid, topk))
    assert RowSpan(B, world, 3).n == 0
    for r in range(world):
        assert torch.equal(want, got[r])
