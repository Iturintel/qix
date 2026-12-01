"""DeepSeek-V4's prefill graphs under the EP convoy (CPU).

. Under the convoy every rank
must make the same dispatches (LOCKSTEP-M, ``csrc/distributed/ep_dispatcher.h``);
a captured forward bakes its MoE pad count in, so a replayable step pads every
dispatch to ``T_pad`` -- the grid value above the agreed ``T_group`` -- and a
fresh prompt row replays its ``(1, S, T_pad)`` graph. What these tests hold is
the invariant the design rests on: whether a rank replays, runs eagerly, or
lost its bank, the group's dispatch sequence is identical.

The harness is `tests/test_ep_v4_lockstep.py`'s (the real ``V4MoE`` layers at
toy scale, attention stubbed, an EP=1 model of the two ops recording every M);
only the toy stack's ``prefill_paged`` grows ``last_only`` here.
"""
from __future__ import annotations

import os
import sys

import pytest

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "..", "python"))
sys.path.insert(0, _HERE)
torch = pytest.importorskip("torch")

from tnd._ep_runner import EpLockstepPlan  # noqa: E402
from test_ep_v4_lockstep import (  # noqa: E402
    _K, _LAYERS, _V, _Recorder, _Stack, _batch, _runner)


class _GStack(_Stack):
    """The toy stack with the `last_only` form the graph bank replays."""

    def prefill_paged(self, token_ids, window, block_row, slots, comps=None,
                      lengths=None, start_pos=0, with_mtp=False, last_only=False):
        B, S = token_ids.shape
        full = self.run(token_ids).view(B, S, _V)
        if not last_only:
            return full
        last = ((torch.as_tensor(lengths).reshape(-1).long() - 1).clamp(min=0)
                if lengths is not None else torch.full((B,), S - 1, dtype=torch.long))
        return full[torch.arange(B), last]                       # [B, V]


class _BoundedDispatcher:
    """A dispatcher that publishes its bound, as the real EpDispatcher does."""

    def __init__(self, max_tokens, world=3):
        self._m, self._w = max_tokens, world

    def max_tokens(self):
        return self._m

    def world_size(self):
        return self._w


def _eager_bank(model, shapes):
    """`_PrefillGraphs` whose replay is an eager run of the static buffers."""
    from tnd.models.deepseek_v4_runner import _PrefillGraphs

    class _Bank(_PrefillGraphs):
        def _capture(self, model, Bb, Sb, dev, pad=None):
            self._buf[(Bb, Sb, pad)] = self._alloc(model, Bb, Sb, dev)
            self._graphs[(Bb, Sb, pad)] = None

        def _replay(self, model, key):
            with torch.no_grad():
                self._buf[key]["logits"] = self._run(model, self._buf[key])

    bank = _Bank([], 4, torch.int32, lockstep_shapes=shapes)
    for Bb, Sb, pad in shapes:
        bank._capture(model, Bb, Sb, torch.device("cpu"), pad=pad)
    return bank


@pytest.fixture
def rec(monkeypatch):
    monkeypatch.delenv("TND_EP_WORLD_SIZE", raising=False)
    from tnd import _ep_ops
    r = _Recorder()
    monkeypatch.setattr(_ep_ops, "ep_dispatch", r.ep_dispatch)
    monkeypatch.setattr(_ep_ops, "ep_combine", r.ep_combine)
    return r


@pytest.fixture
def grid(monkeypatch):
    import tnd.models.deepseek_v4_runner as R
    monkeypatch.setenv("TND_V4_PREFILL_GRAPH_S_BUCKETS", "4,8")
    monkeypatch.setenv("TND_V4_PREFILL_GRAPHS", "1")
    return R


def _bounded_runner(bound=8):
    stack = _GStack()
    d = _BoundedDispatcher(bound)
    for blk in stack.blocks:
        blk.ffn._ep_dispatcher = d
    m = _runner(stack)
    m._trash_block = 0
    return m


# T_group = 6, NOT a grid value: with the graphs on every rank pads to T_pad = 8.
# Rank 0: a context row (start_pos > 0 -> eager at any rate). Rank 1: a fresh
# 3-token prompt, two decodes, a pad row. Rank 2: two fresh 2-token prompts and
# a pad row. Grid (4, 8), bound 8 -> graphs (1,8,8), (1,4,8), (1,4,4).
_STEP = [
    [(6, 16, False)],
    [(3, 0, False), (1, 5, False), (1, 9, False), (1, 0, True)],
    [(2, 0, False), (2, 0, False), (2, 0, True)],
]
_T = 6


def _run_step(rec, runner, banks):
    """``banks[rank]``: the rank's graph bank or None (its capture failed)."""
    multi = max(sum(1 for n, _, pad in r if n > 1 and not pad) for r in _STEP)
    single = any(n == 1 and not pad for r in _STEP for n, _, pad in r)
    outs = []
    for rank, rows in enumerate(_STEP):
        rec.rank = rank
        runner._pf_graphs = banks[rank]
        tok, pos, slots, bt, qsl, pads = _batch(rows, _T)
        runner.set_ep_lockstep(EpLockstepPlan(_T, multi, single, True, pads))
        outs.append(runner._forward_paged(tok, pos, slots, bt, qsl, len(qsl) - 1,
                                          torch.device("cpu"), torch.float32))
    return outs


class TestLockstepGraphReplay:
    def test_replaying_and_eager_ranks_make_the_same_dispatches(self, rec, grid):
        """Whether a rank replays a graph, runs eagerly, or lost its bank, every
        rank's M sequence is identical: T_pad * top_k on every call, T_pad the
        grid value above T_group."""
        runner = _bounded_runner()
        shapes = grid.lockstep_graph_shapes(8)
        banks = [None, _eager_bank(runner, shapes), _eager_bank(runner, shapes)]
        _run_step(rec, runner, banks)
        seqs = [rec.calls[r] for r in range(len(_STEP))]
        want = [8 * _K] * (3 * _LAYERS)             # 2 multi forwards + 1 single, T_pad = 8
        assert seqs == [want] * 3, seqs
        assert banks[1].replays == 1 and banks[2].replays == 2

    def test_the_replayed_rows_match_the_eager_lockstep_forward(self, rec, grid):
        runner = _bounded_runner()
        shapes = grid.lockstep_graph_shapes(8)
        eager = _run_step(rec, runner, [None, None, None])
        graphs = _run_step(rec, runner, [None, _eager_bank(runner, shapes), _eager_bank(runner, shapes)])
        for rank, rows in enumerate(_STEP):
            lo = 0
            for n, p, pad in rows:
                if not pad and n > 1 and p == 0:      # a replayed row: its last position
                    torch.testing.assert_close(graphs[rank][lo + n - 1], eager[rank][lo + n - 1],
                                               rtol=0, atol=2e-2)
                    assert torch.count_nonzero(graphs[rank][lo:lo + n - 1]) == 0
                elif not pad:                         # eager either way
                    # a context row (p > 0) is headed at its last position only
                    first = lo + n - 1 if (n > 1 and p > 0) else lo
                    torch.testing.assert_close(graphs[rank][first:lo + n], eager[rank][first:lo + n],
                                               rtol=0, atol=2e-2)
                lo += n

    def test_context_rows_stay_eager(self, rec, grid):
        runner = _bounded_runner()
        bank = _eager_bank(runner, grid.lockstep_graph_shapes(8))
        _run_step(rec, runner, [bank, None, None])    # rank 0 holds only a start_pos > 0 row
        assert bank.replays == 0

    def test_a_row_longer_than_the_grid_stays_eager(self, rec, grid):
        """T_group above the bound: T_pad is T_group itself (the C++ capacity
        check is the one that speaks on a real dispatcher) and no key matches."""
        runner = _bounded_runner()
        bank = _eager_bank(runner, grid.lockstep_graph_shapes(8))
        rec.rank = 0
        runner._pf_graphs = bank
        tok, pos, slots, bt, qsl, pads = _batch([(6, 0, False), (3, 0, True)], 9)
        runner.set_ep_lockstep(EpLockstepPlan(9, 1, False, True, pads))
        runner._forward_paged(tok, pos, slots, bt, qsl, len(qsl) - 1,
                              torch.device("cpu"), torch.float32)
        assert bank.replays == 0
        assert rec.calls[0] == [9 * _K] * _LAYERS

    def test_with_the_flag_off_the_pad_target_is_t_group(self, rec, grid, monkeypatch):
        monkeypatch.setenv("TND_V4_PREFILL_GRAPHS", "0")
        runner = _bounded_runner()
        bank = _eager_bank(runner, grid.lockstep_graph_shapes(8))
        _run_step(rec, runner, [bank, bank, bank])
        seqs = [rec.calls[r] for r in range(len(_STEP))]
        assert seqs == [[_T * _K] * (3 * _LAYERS)] * 3, seqs
        assert bank.replays == 0

    def test_a_dispatcher_without_a_bound_keeps_t_group(self, rec, grid):
        runner = _runner(_GStack())                   # attach_ep_dispatcher(object())
        _run_step(rec, runner, [None, None, None])
        seqs = [rec.calls[r] for r in range(len(_STEP))]
        assert seqs == [[_T * _K] * (3 * _LAYERS)] * 3, seqs

    def test_pad_target_is_cleared_after_the_step(self, rec, grid):
        runner = _bounded_runner()
        _run_step(rec, runner, [None, _eager_bank(runner, grid.lockstep_graph_shapes(8)), None])
        assert all(b.ffn._ep_pad_rows is None for b in runner.stack.blocks)


def _chunk_bank(pads):
    """`_ChunkGraphs` whose replay is an eager chunk forward under the step's pad.
    Rank 0's context row (6 tokens at position 16) lands in bucket 24 of 8-token
    blocks; the toy has no indexer lanes, so every block counts as keyed."""
    from tnd.models.deepseek_v4_runner import _ChunkGraphs

    class _Bank(_ChunkGraphs):
        def covered(self, model, bt_row, p):
            return True

        def run(self, model, C, ids, slots, bt_row, p, pad=None):
            assert self.has(C, pad), (C, pad)
            self.replays += 1
            self.seen.append((C, pad))
            out = model.stack.prefill_paged(ids.view(1, -1), None, bt_row, slots,
                                            start_pos=p, last_only=True)
            return out[0]

    bank = _Bank(6, [24, 32], 4, torch.int32, 8, pads=pads)
    bank.seen = []
    for C in bank.buckets:
        for pad in bank.pads:
            bank._graphs[bank.key(C, pad)] = None
    return bank


class TestLockstepChunkGraphReplay:
    """Chunk 2+ under the convoy replays the graph captured at the step's T_pad.
    The replay exchanges exactly what the eager forward does, so a rank that
    replays and ranks that run eagerly stay in lockstep."""

    def test_a_replayed_chunk_makes_the_same_dispatches(self, rec, grid):
        runner = _bounded_runner()
        runner._chunk_graphs = _chunk_bank(pads=(8,))
        _run_step(rec, runner, [None, None, None])
        seqs = [rec.calls[r] for r in range(len(_STEP))]
        assert seqs == [[8 * _K] * (3 * _LAYERS)] * 3, seqs
        assert runner._chunk_graphs.seen == [(24, 8)]

    def test_the_replayed_chunk_matches_the_eager_row(self, rec, grid):
        eager = _run_step(rec, _bounded_runner(), [None, None, None])
        runner = _bounded_runner()
        runner._chunk_graphs = _chunk_bank(pads=(8,))
        got = _run_step(rec, runner, [None, None, None])
        torch.testing.assert_close(got[0][5], eager[0][5], rtol=0, atol=2e-2)

    def test_a_graph_at_another_pad_stays_eager(self, rec, grid):
        runner = _bounded_runner()
        runner._chunk_graphs = _chunk_bank(pads=(16,))
        _run_step(rec, runner, [None, None, None])
        assert runner._chunk_graphs.replays == 0
