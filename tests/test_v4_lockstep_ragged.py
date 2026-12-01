"""One ragged forward per EP convoy step (P6 under the convoy, CPU).

`lockstep_ragged_wanted`: on a convoy step that prefills, is wider than
`prefill_graph_max_step_tokens` and would cost two forwards or more on the per-kind
route, every rank runs ONE forward -- `prefill_ragged` over its real rows, an eager
decode over its 1-token rows, or a dummy -- so every rank makes one forward's
dispatches at T_group. The harness is `tests/test_ep_v4_lockstep.py`'s: the real
``V4MoE`` at toy scale, an EP=1 model of the two ops recording every M per rank.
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
from test_ep_v4_lockstep import _K, _LAYERS, _Recorder, _Stack, _batch, _runner  # noqa: E402


class _RaggedStack(_Stack):
    def prefill_ragged(self, token_ids, positions, window, block_rows, slots, segs,
                       comps=None, trash_block=None):
        # the real call's contract: segments tile 0..T in order, one block row each
        T = int(token_ids.shape[0])
        assert [lo for lo, _, _ in segs] == [0] + [hi for _, hi, _ in segs[:-1]]
        assert segs[-1][1] == T and block_rows.shape[0] == len(segs)
        rows = torch.tensor([hi - 1 for _, hi, _ in segs])
        return self.run(token_ids)[rows], rows       # one pass per layer


@pytest.fixture
def rec(monkeypatch):
    monkeypatch.delenv("TND_EP_WORLD_SIZE", raising=False)
    monkeypatch.setenv("TND_V4_RAGGED", "1")
    monkeypatch.setenv("TND_V4_FEED_FUSED", "1")
    from tnd import _ep_ops
    from tnd.models import deepseek_v4_runner as r4
    monkeypatch.setenv("TND_V4_PREFILL_GRAPH_MAX_STEP_TOKENS", "4")  # T_group 8 is "wide"
    r = _Recorder()
    monkeypatch.setattr(_ep_ops, "ep_dispatch", r.ep_dispatch)
    monkeypatch.setattr(_ep_ops, "ep_combine", r.ep_combine)
    return r


# T_group = 8: a context row; a prompt + two decodes + pad; two prompts + pad;
# two decodes only + pad; idle (all pad). group_multi_rows = 2, has_single.
_STEP = [
    [(8, 16, False)],
    [(3, 0, False), (1, 5, False), (1, 9, False), (3, 0, True)],
    [(2, 0, False), (2, 0, False), (4, 0, True)],
    [(1, 7, False), (1, 3, False), (6, 0, True)],
    [(8, 0, True)],
]
_T = 8


def _run_step(rec, runner, step=_STEP, T=_T):
    multi = max(sum(1 for n, _, pad in r if n > 1 and not pad) for r in step)
    single = any(n == 1 and not pad for r in step for n, _, pad in r)
    outs = []
    for rank, rows in enumerate(step):
        rec.rank = rank
        tok, pos, slots, bt, qsl, pads = _batch(rows, T)
        runner.set_ep_lockstep(EpLockstepPlan(T, multi, single, True, pads))
        outs.append(runner._forward_paged(tok, pos, slots, bt, qsl, len(qsl) - 1,
                                          torch.device("cpu"), torch.float32))
    return outs, [rec.calls.get(r, []) for r in range(len(step))]


def test_every_rank_runs_one_forward_at_t_group(rec):
    _, seqs = _run_step(rec, _runner(_RaggedStack()))
    assert seqs == [[_T * _K] * _LAYERS] * len(_STEP), seqs


def test_narrow_steps_keep_the_per_kind_route(rec, monkeypatch):
    from tnd.models import deepseek_v4_runner as r4
    monkeypatch.setenv("TND_V4_PREFILL_GRAPH_MAX_STEP_TOKENS", str(_T))
    _, seqs = _run_step(rec, _runner(_RaggedStack()))
    # two multi-token forwards + the 1-token forward, as before
    assert seqs == [[_T * _K] * (3 * _LAYERS)] * len(_STEP), seqs


def test_sampled_rows_match_the_per_kind_route(rec, monkeypatch):
    """The rows the sampler reads -- a multi-token row's last row, every decode row --
    equal the per-kind route's; pad rows are zero."""
    got, _ = _run_step(rec, _runner(_RaggedStack()))
    monkeypatch.setenv("TND_V4_RAGGED", "0")
    rec.calls.clear()
    base, _ = _run_step(rec, _runner(_RaggedStack()))
    for rank, rows in enumerate(_STEP):
        lo = 0
        for n, _, pad in rows:
            if pad:
                assert torch.count_nonzero(got[rank][lo:lo + n]) == 0
            else:
                torch.testing.assert_close(got[rank][lo + n - 1], base[rank][lo + n - 1],
                                           rtol=0, atol=2e-2)
            lo += n


def test_the_rule_reads_only_group_data():
    from tnd.models.deepseek_v4_runner import lockstep_ragged_wanted
    from tnd.models.deepseek_v4_runner import prefill_graph_max_step_tokens
    cap = prefill_graph_max_step_tokens()
    wide = cap + 1
    P = lambda t, m, s, p=True: EpLockstepPlan(t, m, s, p, frozenset())  # noqa: E731
    assert lockstep_ragged_wanted(P(wide, 1, True))
    assert lockstep_ragged_wanted(P(wide, 2, False))
    assert not lockstep_ragged_wanted(P(wide, 1, False))       # one forward already
    assert not lockstep_ragged_wanted(P(cap, 2, True))         # narrow: keep the graphs
    assert not lockstep_ragged_wanted(P(wide, 2, True, False))  # decode-only step
    assert not lockstep_ragged_wanted(None)


def test_the_ragged_threshold_moves_without_the_graph_threshold(monkeypatch):
    """The ragged gate and the prefill-graph fall-back read separate env vars.

    They shared `prefill_graph_max_step_tokens` until 2026-11-08, so lowering the
    threshold to fire the ragged route also disabled prefill graphs: an A/B of the
    route moved two things at once and could not say which one paid. These
    assertions are that confound staying gone.
    """
    from tnd.models.deepseek_v4_runner import (
        lockstep_ragged_max_step_tokens, lockstep_ragged_wanted,
        prefill_graph_max_step_tokens)
    P = lambda t, m, s, p=True: EpLockstepPlan(t, m, s, p, frozenset())  # noqa: E731

    monkeypatch.delenv("TND_V4_LOCKSTEP_RAGGED_MAX_STEP_TOKENS", raising=False)
    graph_cap = prefill_graph_max_step_tokens()
    # Unset: the old reader, so an untouched deployment behaves as before.
    assert lockstep_ragged_max_step_tokens() == graph_cap
    narrow = graph_cap // 2
    assert not lockstep_ragged_wanted(P(narrow, 2, True))

    # Set low: the ragged route fires on a step that kept the per-kind route, and
    # the graph fall-back does NOT move with it.
    monkeypatch.setenv("TND_V4_LOCKSTEP_RAGGED_MAX_STEP_TOKENS", str(narrow - 1))
    assert lockstep_ragged_max_step_tokens() == narrow - 1
    assert lockstep_ragged_wanted(P(narrow, 2, True))
    assert prefill_graph_max_step_tokens() == graph_cap

    # Set high: the gate closes on a step the shared reader would have passed.
    monkeypatch.setenv("TND_V4_LOCKSTEP_RAGGED_MAX_STEP_TOKENS", str(graph_cap * 4))
    assert not lockstep_ragged_wanted(P(graph_cap + 1, 2, True))
    assert prefill_graph_max_step_tokens() == graph_cap

    # The other clauses still gate it: one forward, or no prefill, stays per-kind.
    monkeypatch.setenv("TND_V4_LOCKSTEP_RAGGED_MAX_STEP_TOKENS", "0")
    assert not lockstep_ragged_wanted(P(narrow, 1, False))
    assert not lockstep_ragged_wanted(P(narrow, 2, True, False))


def test_pad_target_is_cleared_after_the_step(rec):
    runner = _runner(_RaggedStack())
    _run_step(rec, runner)
    assert all(b.ffn._ep_pad_rows is None for b in runner.stack.blocks)
