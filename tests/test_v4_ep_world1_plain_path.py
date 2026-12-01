"""DeepSeek-V4 at EP world 1: the step takes the plain path, never the exchange (CPU).

With one rank the EpDispatcher is attached but has no peer, so `V4MoE._forward_ep`
runs the experts in place and `V4ForCausalLM._ep_moes()` lists no layer. Every EP
decision keys off that list, so the convoy step goes through the plain
`_forward_paged`: prompts grouped, the decode rows in one call. Before this, the
same step ran the lockstep forward and a loopback exchange: 72 ms of a 416 ms
mixed step on a B300 (2026-10-13).

The convoy can still append inert pad rows (no request, slot -1, block-table row
0). On a prefilling step they must not run on the plain path -- a prefill pad
would feed the compressor through block 0 -- and their logits are zeroed for the
sampler, as the lockstep path does.

The model is the toy stack of `test_ep_v4_lockstep.py` (real V4MoE layers,
stubbed attention); its MoEs force the exchange for the multi-rank rig, so the
tests here switch that off to get serving's world-1 behaviour.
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
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "..", "python"))

torch = pytest.importorskip("torch")

from tnd._ep_runner import EpLockstepPlan  # noqa: E402
from test_ep_v4_lockstep import _batch, _runner, _Stack, rec  # noqa: E402,F401


# One rank's convoy step: a fresh 3-token prompt, two decode rows, and a 3-token
# prefill-shaped pad row the assembler appended to reach T_group = 8.
_ROWS = [(3, 0, False), (1, 5, False), (1, 9, False), (3, 0, True)]
_T = 8


def _world1_stack():
    stack = _Stack()
    for blk in stack.blocks:
        blk.ffn._ep_force_exchange = False        # serving: no loopback rig
    return stack


def _forward(runner, plan):
    tok, pos, slots, bt, qsl, pads = _batch(_ROWS, _T)
    runner.set_ep_lockstep(plan(pads) if plan else None)
    return runner._forward_paged(tok, pos, slots, bt, qsl, len(qsl) - 1,
                                 torch.device("cpu"), torch.float32)


def _plan(pads):
    return EpLockstepPlan(_T, 1, True, True, pads)


def test_no_layer_exchanges_at_world_one():
    runner = _runner(_world1_stack())
    assert runner._ep_moes() == []


def test_the_rig_still_lists_its_layers():
    assert len(_runner(_Stack())._ep_moes()) == len(_Stack().blocks)


def test_world_one_step_never_dispatches(rec):
    _forward(_runner(_world1_stack()), _plan)
    assert all(not calls for calls in rec.calls.values()), rec.calls


def test_real_rows_match_the_plain_step_and_pads_are_zero(rec):
    """The prompt's last row and both decode rows equal the step run with no
    convoy at all (the pad row then a plain prompt); the pad row is zeros."""
    got = _forward(_runner(_world1_stack()), _plan)
    ref = _forward(_runner(_world1_stack()), None)
    torch.testing.assert_close(got[:5], ref[:5], rtol=0, atol=0)
    assert torch.count_nonzero(got[5:8]) == 0


def test_a_prefill_pad_row_is_never_computed(rec):
    """Only the real prompt reaches `prefill_paged`: a pad would feed the
    compressor arena through block-table row 0."""
    stack = _world1_stack()
    seen = []
    real = stack.prefill_paged

    def spy(token_ids, *a, **k):
        seen.append(tuple(token_ids.shape))
        return real(token_ids, *a, **k)

    stack.prefill_paged = spy
    _forward(_runner(stack), _plan)
    assert seen and all(shape[-1] == 3 for shape in seen) and len(seen) == 1, seen
