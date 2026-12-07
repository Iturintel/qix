"""DeepSeek-V4 under the EP convoy returns only the rows the sampler reads (CPU).

, row 1. On one GPU the forward returns ``[n_seqs, vocab]``
when the model runner sets `sampled_rows_only` (change 2).
The convoy paths (`_forward_paged_lockstep`, `_lockstep_ragged`) kept ``[T_group, vocab]``
on every rank: 3.97 GiB at a 16,512-row step on V4-Flash, in the prompt-step transient,
and the startup probe (which runs off the convoy) never measured it.

Pinned here on the toy EP rig of `tests/test_ep_v4_lockstep.py` (the real `V4MoE`
layers, an EP=1 model of the exchange that records every dispatch per rank):

* the compact output equals the full output at the sampled rows, pads zero, on the
  per-kind route and on the ragged route;
* the dispatch sequence of every rank is the one the full layout makes;
* a rank with no real row (all pad) returns one zero row per batch row.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "..", "python"))
sys.path.insert(0, _HERE)
torch = pytest.importorskip("torch")

from tnd._ep_runner import EpLockstepPlan  # noqa: E402
from tnd.model_runner import select_sampled_logits  # noqa: E402
from test_ep_v4_lockstep import _V, _Recorder, _Stack, _batch, _runner  # noqa: E402
from test_v4_lockstep_ragged import _RaggedStack  # noqa: E402

# T_group = 8 on every rank: a context row; a prompt, two decodes and a pad; two
# prompts and a pad; two decodes and a pad; all pad.
_STEP = [
    [(8, 16, False)],
    [(3, 0, False), (1, 5, False), (1, 9, False), (3, 0, True)],
    [(2, 0, False), (2, 0, False), (4, 0, True)],
    [(1, 7, False), (1, 3, False), (6, 0, True)],
    [(8, 0, True)],
]
_T = 8


@pytest.fixture
def rec(monkeypatch):
    monkeypatch.delenv("TND_EP_WORLD_SIZE", raising=False)
    monkeypatch.setenv("TND_V4_FEED_FUSED", "1")
    from tnd import _ep_ops
    r = _Recorder()
    monkeypatch.setattr(_ep_ops, "ep_dispatch", r.ep_dispatch)
    monkeypatch.setattr(_ep_ops, "ep_combine", r.ep_combine)
    return r


def _run(rec, compact: bool, ragged: bool, monkeypatch, host_rows: bool = False):
    monkeypatch.setenv("TND_V4_RAGGED", "1" if ragged else "0")
    # T_group 8 is "wide" for the ragged gate, or never wide for the per-kind route
    monkeypatch.setenv("TND_V4_PREFILL_GRAPH_MAX_STEP_TOKENS", "4" if ragged else str(_T))
    multi = max(sum(1 for n, _, pad in r if n > 1 and not pad) for r in _STEP)
    single = any(n == 1 and not pad for r in _STEP for n, _, pad in r)
    rec.calls.clear()
    outs, qsls = [], []
    for rank, rows in enumerate(_STEP):
        rec.rank = rank
        runner = _runner(_RaggedStack() if ragged else _Stack())
        runner.sampled_rows_only = compact
        tok, pos, slots, bt, qsl, pads = _batch(rows, _T)
        if host_rows:
            # what the model runner hands over (`_hand_host_inputs`): the lockstep roads
            # read first positions from it (`_first_positions`), not from the device
            runner._host_rows = (np.asarray(qsl), pos.numpy())
        runner.set_ep_lockstep(EpLockstepPlan(_T, multi, single, True, pads))
        outs.append(runner._forward_paged(tok, pos, slots, bt, qsl, len(qsl) - 1,
                                          torch.device("cpu"), torch.float32))
        qsls.append(qsl)
    return outs, qsls, [list(rec.calls.get(r, [])) for r in range(len(_STEP))]


@pytest.mark.parametrize("ragged", [False, True], ids=["per_kind", "ragged"])
def test_compact_rows_equal_the_full_rows_the_sampler_reads(rec, monkeypatch, ragged):
    full, qsls, seq_full = _run(rec, False, ragged, monkeypatch)
    comp, _, seq_comp = _run(rec, True, ragged, monkeypatch)
    # the head follows every MoE layer: the exchanges do not change
    assert seq_comp == seq_full, (seq_comp, seq_full)
    # the runner's host rows (`_first_positions`' host branch): the same step, the same
    # result and exchanges as the device read gives
    from tnd.models import deepseek_v4_runner as v4
    real, used = v4.host_rows_for, []

    def host_rows_for(host, qsl, n):
        got = real(host, qsl, n)
        used.append(got is not None)
        return got
    monkeypatch.setattr(v4, "host_rows_for", host_rows_for)
    host, _, seq_host = _run(rec, True, ragged, monkeypatch, host_rows=True)
    assert any(used), "no lockstep road read the host rows"
    assert seq_host == seq_comp, (seq_host, seq_comp)
    for rank in range(len(_STEP)):
        assert torch.equal(host[rank], comp[rank]), rank
    for rank, rows in enumerate(_STEP):
        n_seqs = len(rows)
        assert tuple(comp[rank].shape) == (n_seqs, _V), (rank, comp[rank].shape)
        idx = torch.tensor([qsls[rank][i + 1] - 1 for i in range(n_seqs)])
        # what the model runner hands the sampler from each layout
        want = select_sampled_logits(full[rank], idx, _T, n_seqs, False)
        got = select_sampled_logits(comp[rank], idx, _T, n_seqs, True)
        for i, (_, _, pad) in enumerate(rows):
            if pad:
                assert torch.count_nonzero(got[i]) == 0, (rank, i)
            else:
                torch.testing.assert_close(got[i], want[i], rtol=0, atol=2e-2,
                                           msg=lambda m: f"rank {rank} row {i}: {m}")


@pytest.mark.parametrize("ragged", [False, True], ids=["per_kind", "ragged"])
def test_an_all_pad_rank_returns_one_zero_row_per_batch_row(rec, monkeypatch, ragged):
    """Boundary: the rank with no real row still makes the group's exchanges (a dummy
    forward) and hands the sampler a zero row per batch row, never ``T_group`` rows."""
    comp, _, seqs = _run(rec, True, ragged, monkeypatch)
    last = comp[-1]
    assert tuple(last.shape) == (1, _V)
    assert torch.count_nonzero(last) == 0
    assert seqs[-1] == seqs[0], seqs


def test_compact_layout_stays_below_t_group_rows(rec, monkeypatch):
    """The transient the change removes: on the widest rank the output was one row per
    token of T_group; compact it is one row per batch row."""
    full, _, _ = _run(rec, False, True, monkeypatch)
    comp, _, _ = _run(rec, True, True, monkeypatch)
    assert all(f.shape[0] == _T for f in full)
    assert all(c.shape[0] == len(rows) for c, rows in zip(comp, _STEP))
    assert all(c.shape[0] < _T for c in comp)
