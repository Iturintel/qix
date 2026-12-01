"""The 1-token forward of a prefill-bearing EP convoy step pads to the decode bound (CPU).

Step 1 of the V4 convoy prefill-stall fix.

Under the EP convoy, a step where any rank prefills runs `_forward_paged_lockstep`
on every rank: one forward per multi-token row, dummies up to the group's count,
then ONE forward for all 1-token (decode) rows. Every dispatch of the step was
padded to T_pad, the prefill-sized row count (2,176 on the SWE-bench contract).
So the decode forward sent 2,176 x top_k rows to every peer and ran the experts
on them, to carry at most `max_num_seqs` real rows.

The decode forward now pads to min(T_pad, max_num_seqs). `max_num_seqs` is the
scheduler's per-step bound on 1-token rows and the same on every rank; the model
runner hands it to V4 through `set_spec_slot_space` (`model_runner.py`). Every
rank still makes the same dispatches: the multi-token forwards at T_pad, then the
1-token forward (real or dummy) at the decode pad.

The harness is `tests/test_ep_v4_lockstep.py`'s: the real ``V4MoE`` at toy scale,
an EP=1 model of the two ops recording every M per simulated rank.
"""
from __future__ import annotations

import os
import sys

import pytest

@pytest.fixture(autouse=True)
def _per_kind_route(monkeypatch):
    """The toy stack has no `prefill_ragged`: pin the per-kind route (P6's ragged
    route is default ON since 2026-10-13)."""
    monkeypatch.setenv("TND_V4_RAGGED", "0")


_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "..", "python"))
sys.path.insert(0, _HERE)
torch = pytest.importorskip("torch")

from tnd._ep_runner import EpLockstepPlan  # noqa: E402
from test_ep_v4_lockstep import (  # noqa: E402
    _K, _LAYERS, _Recorder, _Stack, _batch, _runner)


@pytest.fixture
def rec(monkeypatch):
    monkeypatch.delenv("TND_EP_WORLD_SIZE", raising=False)
    from tnd import _ep_ops
    r = _Recorder()
    monkeypatch.setattr(_ep_ops, "ep_dispatch", r.ep_dispatch)
    monkeypatch.setattr(_ep_ops, "ep_combine", r.ep_combine)
    return r


# T_group = 8. Rank 0: a context row (chunk 2 of a prompt). Rank 1: a fresh
# 3-token prompt, two decodes and a prefill-shaped pad row. Rank 2: two fresh
# prompts and a pad row. group_multi_rows = 2, has_single = True.
_STEP = [
    [(8, 16, False)],
    [(3, 0, False), (1, 5, False), (1, 9, False), (3, 0, True)],
    [(2, 0, False), (2, 0, False), (4, 0, True)],
]
_T = 8


def _run_step(rec, runner, bound, step=_STEP, T=_T):
    runner._spec_slot_space = bound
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


class TestDecodeForwardPad:
    def test_the_one_token_forward_dispatches_at_the_decode_bound(self, rec):
        """Two multi-token forwards at T_group, then the 1-token forward at the
        bound -- the real one on rank 1, a dummy on ranks 0 and 2."""
        _, seqs = _run_step(rec, _runner(_Stack()), bound=4)
        want = [_T * _K] * (2 * _LAYERS) + [4 * _K] * _LAYERS
        assert seqs == [want] * len(_STEP), seqs

    def test_without_a_bound_it_pads_to_t_group_as_before(self, rec):
        _, seqs = _run_step(rec, _runner(_Stack()), bound=0)
        assert seqs == [[_T * _K] * (3 * _LAYERS)] * len(_STEP), seqs

    def test_a_bound_above_t_group_changes_nothing(self, rec):
        _, seqs = _run_step(rec, _runner(_Stack()), bound=128)
        assert seqs == [[_T * _K] * (3 * _LAYERS)] * len(_STEP), seqs

    def test_padding_changes_no_real_row(self, rec):
        """The decode rows' outputs are what the unshrunk step produced; skipped
        pad rows stay zero."""
        base, _ = _run_step(rec, _runner(_Stack()), bound=0)
        rec.calls.clear()
        got, _ = _run_step(rec, _runner(_Stack()), bound=4)
        for rank, rows in enumerate(_STEP):
            lo = 0
            for n, p, pad in rows:
                if pad:
                    assert torch.count_nonzero(got[rank][lo:lo + n]) == 0
                else:
                    # a context row (p > 0) is headed at its last position only
                    first = lo + n - 1 if (n > 1 and p > 0) else lo
                    torch.testing.assert_close(got[rank][first:lo + n], base[rank][first:lo + n],
                                               rtol=0, atol=2e-2)
                lo += n

    def test_more_decode_rows_than_the_bound_is_refused_loudly(self, rec):
        """The scheduler never puts more than max_num_seqs 1-token rows in a step.
        If one ever did, the pad must refuse, not truncate."""
        step = [[(3, 0, False)] + [(1, 5 + i, False) for i in range(5)]]
        with pytest.raises(RuntimeError, match="T_group=4"):
            _run_step(rec, _runner(_Stack()), bound=4, step=step)

    def test_pad_target_is_cleared_after_the_step(self, rec):
        runner = _runner(_Stack())
        _run_step(rec, runner, bound=4)
        assert all(b.ffn._ep_pad_rows is None for b in runner.stack.blocks)
