"""DeepSeek-V4 under the EP convoy: every rank makes the same dispatches (CPU).

LOCKSTEP-M (``csrc/distributed/ep_dispatcher.h``): every rank must call
``ep_dispatch`` the same number of times per step with the same M = T*top_k;
``route_plan.cu`` traps otherwise. V4's ``_forward_paged`` runs one forward per
prompt group, one per context row and one for the decodes, so a rank's
dispatch sequence depended on its own requests. 2026-09-24, V4-Flash EP8 on
8xH200:

    [tnd_ep] FATAL: dispatch M mismatch across ranks: my M=12288, source
    rank 5 dispatched M=414

These tests drive the real ``V4MoE`` layers (toy scale, a faithful EP=1 model of
the two ops recording every dispatch) through the real V4 runner on simulated
ranks. The stack's attention is stubbed: it has no collectives, so it cannot
change the dispatch sequence, and what these tests guard is that sequence.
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

torch = pytest.importorskip("torch")

from tnd._ep_runner import (  # noqa: E402
    EpLockstepPlan, context_bands, plan_from_batch, schedule)

_DIM, _INTER, _E, _K, _V, _LAYERS = 32, 32, 8, 2, 11, 3


# ----------------------------------------------------------------------
# schedule(): the pure agreement arithmetic
# ----------------------------------------------------------------------
def _forwards(s) -> int:
    return (len(s.multi) + len(s.context) + s.dummy_multi
            + (s.single_forward != "none"))


class TestSchedule:
    def test_every_rank_runs_the_same_number_of_forwards(self):
        # rank 0: one context row (chunk 2 of a prompt); rank 1: a prompt and
        # two decodes; rank 2: idle, all pad. The group prefills.
        ranks = [
            dict(lens=[8], first=[16], pads=set()),
            dict(lens=[3, 1, 1, 3], first=[0, 5, 9, 0], pads={3}),
            dict(lens=[8], first=[0], pads={0}),
        ]
        plan_for = lambda pads: EpLockstepPlan(8, 1, True, True, frozenset(pads))
        got = [schedule(r["lens"], r["first"], plan_for(r["pads"])) for r in ranks]
        assert [_forwards(s) for s in got] == [2, 2, 2]
        assert got[0].multi == [(0, 16)] and got[0].single_forward == "dummy"
        assert got[1].multi == [(0, 0)] and got[1].singles == [1, 2]
        assert got[1].skipped == [3]
        assert got[2].multi == [] and got[2].dummy_multi == 1
        assert got[2].single_forward == "dummy" and got[2].skipped == [0]

    def test_decode_only_step_keeps_pad_rows_as_one_token_rows(self):
        # !has_prefill: pads are 1-token rows on the captured T_group bucket;
        # skipping them would shrink this rank's forward below T_group.
        s = schedule([1, 1, 1, 1], [0, 0, 0, 0],
                     EpLockstepPlan(4, 0, True, False, frozenset({2, 3})))
        assert s.singles == [0, 1, 2, 3] and s.skipped == []
        assert _forwards(s) == 1

    def test_more_multi_rows_than_agreed_is_refused(self):
        with pytest.raises(RuntimeError, match="group maximum of 1"):
            schedule([3, 4], [0, 0], EpLockstepPlan(7, 1, False, True, frozenset()))

    def test_single_rows_the_group_never_reported_are_refused(self):
        with pytest.raises(RuntimeError, match="reported none"):
            schedule([1], [3], EpLockstepPlan(1, 0, False, False, frozenset()))

    # TND_V4_CONTEXT_BATCH: every context row (first position > 0) of a rank
    # runs in ONE forward, and the C++ convoy counts it once
    # (csrc/server/ep_row_shape.h), so the group owes fewer dummies.
    def test_merged_context_rows_count_as_one_forward(self):
        s = schedule([8, 6, 3, 1], [16, 40, 0, 7],
                     EpLockstepPlan(18, 2, True, True, frozenset()), merge_context=True)
        assert s.multi == [(2, 0)]
        # ends 46 and 24: 2 x 24 is not < 46, so one band, longest first
        assert s.context == (((1, 40), (0, 16)),)
        assert s.dummy_multi == 0 and s.singles == [3]
        assert _forwards(s) == 3

    def test_without_the_flag_each_context_row_is_its_own_forward(self):
        s = schedule([8, 6, 3], [16, 40, 0],
                     EpLockstepPlan(17, 3, False, True, frozenset()))
        assert s.multi == [(0, 16), (1, 40), (2, 0)] and s.context == ()
        with pytest.raises(RuntimeError, match="group maximum of 2"):
            schedule([8, 6, 3], [16, 40, 0], EpLockstepPlan(17, 2, False, True, frozenset()))

    def test_context_rows_far_apart_in_length_are_separate_forwards(self):
        # a 2-token replay ending at 64,000 and a 2,048-token chunk ending at
        # 6,048: batching them would gather the 64k history for 2,050 rows
        s = schedule([2, 2048], [63998, 4000],
                     EpLockstepPlan(2050, 2, False, True, frozenset()), merge_context=True)
        assert s.context == (((0, 63998),), ((1, 4000),))
        assert _forwards(s) == 2 and s.dummy_multi == 0

    def test_band_boundary_is_half_the_longest_end(self):
        # the same numbers as the C++ EpRowShape.BandBoundaryIsHalfTheLongestEnd
        bands = context_bands([(0, 990, 10), (1, 490, 10), (2, 489, 10)])
        assert bands == [[(0, 990), (1, 490)], [(2, 489)]]
        assert len(context_bands([(0, 990, 10), (1, 490, 10)])) == 1
        assert context_bands([]) == []

    def test_merging_against_a_per_row_count_only_owes_more_dummies(self):
        # The convoy counted per row (3); this rank merged its two context rows.
        s = schedule([8, 6, 3], [16, 40, 0],
                     EpLockstepPlan(17, 3, False, True, frozenset()), merge_context=True)
        assert _forwards(s) == 3 and s.dummy_multi == 1


class TestPlanFromBatch:
    def test_absent_off_the_convoy(self):
        assert plan_from_batch({"req_indices": [0, 1]}) is None
        assert plan_from_batch({"ep_lockstep": None}) is None

    def test_pads_are_the_minus_one_req_indices(self):
        import numpy as np
        plan = plan_from_batch({"ep_lockstep": (12, 2, 1, 1),
                                "req_indices": np.array([4, -1, 7, -1], np.int32)})
        assert plan == EpLockstepPlan(12, 2, True, True, frozenset({1, 3}))


# ----------------------------------------------------------------------
# The real V4MoE and V4 runner on simulated ranks
# ----------------------------------------------------------------------
class _Recorder:
    """EP=1 model of ep_dispatch/ep_combine that logs M per call, per rank."""

    def __init__(self):
        self.rank = 0
        self.calls: dict[int, list[int]] = {}
        self._stack = []

    def ep_dispatch(self, dispatcher, hidden, topk_ids, topk_w):
        T, k = topk_ids.shape
        self.calls.setdefault(self.rank, []).append(T * k)
        self._stack.append((T, k, topk_w.reshape(-1)))
        rows = hidden.repeat_interleave(k, dim=0)
        return rows, topk_w.reshape(-1).clone(), topk_ids.reshape(-1).to(torch.int32)

    def ep_combine(self, dispatcher, packet_out):
        T, k, w = self._stack.pop()
        out = (packet_out.float() * w.unsqueeze(-1)).reshape(T, k, -1).sum(1)
        return out.to(torch.bfloat16)


class _Experts(torch.nn.Module):
    """Stand-in for V4StackedExperts: expert e scales its row by (e + 1)."""

    def __init__(self):
        super().__init__()
        self.n_experts = _E

    def forward(self, x, ids, w):
        return (x.float() * (ids[:, 0].float() + 1).unsqueeze(-1)
                * w[:, 0].float().unsqueeze(-1))


@pytest.fixture
def rec(monkeypatch):
    monkeypatch.delenv("TND_EP_WORLD_SIZE", raising=False)
    from tnd import _ep_ops
    r = _Recorder()
    monkeypatch.setattr(_ep_ops, "ep_dispatch", r.ep_dispatch)
    monkeypatch.setattr(_ep_ops, "ep_combine", r.ep_combine)
    return r


def _moe(layer_id):
    from tnd.models.deepseek_v4_moe import V4MoE
    torch.manual_seed(layer_id)
    m = V4MoE(layer_id=layer_id, dim=_DIM, moe_inter_dim=_INTER,
              n_routed_experts=_E, n_activated_experts=_K, vocab_size=32,
              num_hash_layers=0, dtype=torch.bfloat16, packed_experts=True,
              stacked_experts=True)
    with torch.no_grad():
        m.gate.weight.normal_()
    m.experts_stacked = _Experts()
    m.attach_ep_dispatcher(object())
    # One process stands in for every rank: run the exchange at EP=1 so the
    # rig sees each rank's dispatches (serving skips it there, `_forward_ep`).
    m._ep_force_exchange = True
    return m


class _Block(torch.nn.Module):
    def __init__(self, i):
        super().__init__()
        self.ffn = _moe(i)


class _Stack(torch.nn.Module):
    """Attention stubbed out; every forward runs each block's real V4MoE once,
    exactly as prefill_paged / decode_step_paged do (one pass per layer)."""

    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList(_Block(i) for i in range(_LAYERS))
        self.mtp = None
        self.lm_head = torch.nn.Linear(1, 1, bias=False)   # forward() reads its dtype

    def run(self, token_ids):
        ids = token_ids.reshape(-1).long()
        x = torch.stack([torch.full((_DIM,), float(t % 7) / 7 + 0.1) for t in ids.tolist()]
                        ).to(torch.bfloat16)
        for blk in self.blocks:
            x = blk.ffn(x)
        return x.float()[:, :_V]

    def prefill_paged(self, token_ids, window, block_row, slots, comps=None,
                      lengths=None, start_pos=0, with_mtp=False, last_only=False):
        # every row runs every layer (the same dispatches); `last_only` keeps
        # the last row's logits, [B, V], as the real stack's head does
        B, S = token_ids.shape
        out = self.run(token_ids).view(B, S, _V)
        return out[:, -1] if last_only else out

    def prefill_context_paged(self, token_ids, window, block_rows, slots, starts,
                              lens, comps=None, last_only=False):
        # the batched context route (TND_V4_CONTEXT_BATCH=1): one pass per layer;
        # `last_only` keeps each sequence's last row, [N, V], as the real stack does
        out = self.run(token_ids)
        if not last_only:
            return out
        ends = torch.cumsum(torch.tensor([int(n) for n in lens]), 0) - 1
        return out[ends]


def _runner(stack):
    from tnd.models.deepseek_v4_runner import V4ForCausalLM
    m = V4ForCausalLM.__new__(V4ForCausalLM)
    torch.nn.Module.__init__(m)
    m.stack = stack
    m.vocab_size = _V
    m._win, m._comps, m._ep_plan = None, {}, None
    # `**kw` on purpose: the real `_decode_paged` grows keyword-only knobs
    # (`spec_slots`, `select_kmax`) that say nothing about EP dispatch. A stub
    # that pins the old signature fails the moment one is added, which is a
    # report about the stub, not about lockstep.
    m._decode_paged = lambda ids, pos, slots, bt, max_seq_len=0, **kw: stack.run(ids)
    m._window = lambda kv_cache, dev, dtype: None
    return m


def _batch(rows, T):
    """One rank's padded batch: rows = [(n_tokens, first_pos, is_pad)]."""
    toks, pos, slots, qsl = [], [], [], [0]
    for r, (n, p, pad) in enumerate(rows):
        toks += [(r * 13 + j) % 97 for j in range(n)]
        pos += list(range(p, p + n))
        slots += [-1 if pad else 100 * r + j for j in range(n)]
        qsl.append(qsl[-1] + n)
    assert qsl[-1] == T, f"rank batch has {qsl[-1]} tokens, want T_group={T}"
    pads = frozenset(i for i, (_, _, pad) in enumerate(rows) if pad)
    return (torch.tensor(toks), torch.tensor(pos), torch.tensor(slots),
            torch.zeros(len(rows), 4, dtype=torch.int32), qsl, pads)


# The 2026-09-24 shape at toy scale: rank 0 holds a context row (chunk 2 of a
# prompt, start_pos > 0), rank 1 a fresh prompt and two decodes, rank 2 two
# small prompts; the convoy padded every rank to T_group = 8.
_STEP = [
    [(8, 16, False)],
    [(3, 0, False), (1, 5, False), (1, 9, False), (3, 0, True)],
    [(2, 0, False), (2, 0, False), (4, 0, True)],
]
_T_GROUP = 8


def _run_step(rec, runner, lockstep):
    multi = [sum(1 for n, _, pad in r if n > 1 and not pad) for r in _STEP]
    single = any(n == 1 and not pad for r in _STEP for n, _, pad in r)
    outs = []
    for rank, rows in enumerate(_STEP):
        rec.rank = rank
        tok, pos, slots, bt, qsl, pads = _batch(rows, _T_GROUP)
        runner.set_ep_lockstep(
            EpLockstepPlan(_T_GROUP, max(multi), single, True, pads)
            if lockstep else None)
        outs.append(runner._forward_paged(tok, pos, slots, bt, qsl, len(qsl) - 1,
                                          torch.device("cpu"), torch.float32))
    return outs


class TestLockstepRunner:
    def test_without_the_agreement_ranks_dispatch_differently(self, rec):
        """The bug, reproduced: the old per-rank grouping gives each rank its
        own dispatch count and its own M on every call."""
        runner = _runner(_Stack())
        _run_step(rec, runner, lockstep=False)
        seqs = [rec.calls[r] for r in range(len(_STEP))]
        assert len({tuple(s) for s in seqs}) > 1, seqs

    def test_with_the_agreement_every_rank_dispatches_identically(self, rec):
        runner = _runner(_Stack())
        _run_step(rec, runner, lockstep=True)
        seqs = [rec.calls[r] for r in range(len(_STEP))]
        # group_multi_rows = 2 (rank 2) + one 1-token forward (rank 1 has
        # decodes) = 3 forwards x 3 MoE layers, every one at T_group * top_k.
        want = [_T_GROUP * _K] * (3 * _LAYERS)
        assert seqs == [want] * len(_STEP), seqs

    def test_padding_changes_no_real_row(self, rec):
        """Pad rows carry zero routing weight, so every real row's output is
        what the unpadded forward produces; skipped pad rows are zeros. Off
        the convoy a context row (first position > 0) keeps only its last
        row's logits, the one the sampler reads
        (`sample_indices[row] = end - 1`, csrc/core/batch_assembler.cpp), so
        that is the row compared."""
        base = _run_step(rec, _runner(_Stack()), lockstep=False)
        lock = _run_step(rec, _runner(_Stack()), lockstep=True)
        for rank, rows in enumerate(_STEP):
            lo = 0
            for n, p, pad in rows:
                got = lock[rank][lo:lo + n]
                if pad:
                    assert torch.count_nonzero(got) == 0
                else:
                    first = lo + n - 1 if (n > 1 and p > 0) else lo
                    torch.testing.assert_close(lock[rank][first:lo + n],
                                               base[rank][first:lo + n],
                                               rtol=0, atol=2e-2)
                lo += n

    def test_pad_target_is_cleared_after_the_step(self, rec):
        runner = _runner(_Stack())
        _run_step(rec, runner, lockstep=True)
        assert all(b.ffn._ep_pad_rows is None for b in runner.stack.blocks)

    def test_mtp_is_refused_under_lockstep(self, rec, monkeypatch):
        """MTP with pad mode off. Since the last E3b piece of
        the model's pad-mode predicate holds under EP with peers whenever MTP is loaded
        (the MTP convoy step runs: tests/test_v4_ragged_spec.py, `ConvoyMtpStepTest`).
        The raise stays as the guard of an inconsistent start (a TP group beside it,
        which tnd.serve refuses): with the predicate False the step raises before any
        exchange, as before E3b."""
        from tnd.models.deepseek_v4_runner import V4ForCausalLM
        stack = _Stack()
        stack.mtp = object()
        runner = _runner(stack)
        assert runner.spec_active and runner.mtp_skips_load_decode_graphs()
        assert runner._mtp_convoy_on()
        monkeypatch.setattr(V4ForCausalLM, "mtp_skips_load_decode_graphs", lambda self: False)
        assert not runner._mtp_convoy_on()
        with pytest.raises(RuntimeError, match="EP lockstep does not cover MTP drafting"):
            _run_step(rec, runner, lockstep=True)
        assert rec.calls == {}


# A decode-only rank already at T_group gets no pad rows, so its own batch says
# num_prefills == 0 while another rank prefills. Rank 0: eight decodes (T_r = 8
# = T_group). Rank 1: a 3-token prompt plus one prefill-shaped pad row.
_DECODE_AT_T_GROUP = [
    [(1, 5 + i, False) for i in range(8)],
    [(3, 0, False), (5, 0, True)],
]


def _run_forward(rec, runner, step, has_prefill):
    """Each rank through `V4ForCausalLM.forward`, the runner's real entry point,
    with the num_decodes / num_prefills its own assembled batch would carry."""
    multi = max(sum(1 for n, _, pad in r if n > 1 and not pad) for r in step)
    single = any(n == 1 and not pad for r in step for n, _, pad in r)
    for rank, rows in enumerate(step):
        rec.rank = rank
        tok, pos, slots, bt, qsl, pads = _batch(rows, _T_GROUP)
        n_dec = sum(1 for n, _, pad in rows if n == 1 and not pad)
        runner.set_ep_lockstep(EpLockstepPlan(_T_GROUP, multi, single, has_prefill, pads))
        runner.forward(tok, pos, kv_cache=None, slot_mapping=slots, block_table=bt,
                       query_start_loc=torch.tensor(qsl), num_decodes=n_dec,
                       num_prefills=len(rows) - n_dec)
    return [rec.calls[r] for r in range(len(step))]


class _CtxStack(_Stack):
    """The stub stack plus the batched context route, counting its calls."""

    def __init__(self):
        super().__init__()
        self.ctx_calls = []

    def prefill_context_paged(self, token_ids, window, block_rows, slots, starts,
                              lens, comps=None, last_only=False):
        self.ctx_calls.append(list(starts))
        return super().prefill_context_paged(token_ids, window, block_rows, slots,
                                             starts, lens, comps, last_only=last_only)


# Rank 0 holds two context rows (two agents' turn-2 suffixes), rank 1 a fresh
# prompt and a decode, rank 2 is all pad. Merged, the group's multi-token
# forward count is max(1, 1, 0) = 1 instead of max(2, 1, 0) = 2.
_CTX_STEP = [
    [(4, 16, False), (4, 30, False)],
    [(3, 0, False), (1, 5, False), (4, 0, True)],
    [(8, 0, True)],
]


class TestMergedContextRows:
    def _run(self, rec, monkeypatch, merge):
        monkeypatch.setenv("TND_V4_CONTEXT_BATCH", "1" if merge else "0")
        stacks, outs = [], []
        # what the C++ convoy reports per rank (csrc/server/ep_row_shape.h)
        per_rank = []
        for rows in _CTX_STEP:
            fresh = sum(1 for n, p, pad in rows if n > 1 and not pad and p == 0)
            ctx = sum(1 for n, p, pad in rows if n > 1 and not pad and p > 0)
            per_rank.append(fresh + (min(ctx, 1) if merge else ctx))
        single = any(n == 1 and not pad for r in _CTX_STEP for n, _, pad in r)
        for rank, rows in enumerate(_CTX_STEP):
            rec.rank = rank
            stack = _CtxStack()
            runner = _runner(stack)
            tok, pos, slots, bt, qsl, pads = _batch(rows, _T_GROUP)
            runner.set_ep_lockstep(EpLockstepPlan(_T_GROUP, max(per_rank), single, True, pads))
            outs.append(runner._forward_paged(tok, pos, slots, bt, qsl, len(qsl) - 1,
                                              torch.device("cpu"), torch.float32))
            stacks.append(stack)
        return stacks, outs, max(per_rank)

    def test_every_rank_dispatches_identically_and_fewer_times(self, rec, monkeypatch):
        stacks, _, multi = self._run(rec, monkeypatch, merge=True)
        assert multi == 1
        seqs = [rec.calls[r] for r in range(len(_CTX_STEP))]
        # one multi-token forward + one 1-token forward, x 3 MoE layers
        assert seqs == [[_T_GROUP * _K] * (2 * _LAYERS)] * len(_CTX_STEP), seqs
        assert stacks[0].ctx_calls == [[30, 16]]     # one band, longest context first
        assert stacks[1].ctx_calls == [] and stacks[2].ctx_calls == []

    def test_per_row_route_is_unchanged_without_the_flag(self, rec, monkeypatch):
        stacks, _, multi = self._run(rec, monkeypatch, merge=False)
        assert multi == 2
        seqs = [rec.calls[r] for r in range(len(_CTX_STEP))]
        assert seqs == [[_T_GROUP * _K] * (3 * _LAYERS)] * len(_CTX_STEP), seqs
        assert all(s.ctx_calls == [] for s in stacks)

    def test_merging_changes_no_real_row(self, rec, monkeypatch):
        _, base, _ = self._run(rec, monkeypatch, merge=False)
        _, got, _ = self._run(rec, monkeypatch, merge=True)
        for rank, rows in enumerate(_CTX_STEP):
            lo = 0
            for n, p, pad in rows:
                if not pad:
                    # a context row is sampled at its last position only, and
                    # only that row's head runs (`last_only`)
                    first = lo + n - 1 if (n > 1 and p > 0) else lo
                    torch.testing.assert_close(got[rank][first:lo + n], base[rank][first:lo + n],
                                               rtol=0, atol=2e-2)
                lo += n


class TestDecodeOnlyRankAtTGroup:
    def test_the_decode_only_rank_runs_the_lockstep_forwards(self, rec):
        """Without the fix rank 0 took the pure-decode shortcut: one forward (3
        dispatches) against rank 1's prompt forward + dummy 1-token forward (6)."""
        seqs = _run_forward(rec, _runner(_Stack()), _DECODE_AT_T_GROUP, has_prefill=True)
        want = [_T_GROUP * _K] * (2 * _LAYERS)
        assert seqs == [want, want], seqs

    def test_a_decode_only_group_keeps_the_one_forward_shortcut(self, rec):
        step = [[(1, 5 + i, False) for i in range(8)],
                [(1, 3, False)] * 6 + [(1, 0, True)] * 2]
        seqs = _run_forward(rec, _runner(_Stack()), step, has_prefill=False)
        want = [_T_GROUP * _K] * _LAYERS
        assert seqs == [want, want], seqs


class TestGroupPrefills:
    """The rule the model runner's decode-graph gate (`use_graph`) and the V4
    pure-decode shortcut both read."""

    def test_off_the_convoy(self):
        from tnd._ep_runner import group_prefills
        assert not group_prefills(None)

    def test_a_prefilling_group_forbids_the_decode_graph_on_every_rank(self):
        from tnd._ep_runner import group_prefills
        # this rank has no pads and no prefills of its own
        assert group_prefills(EpLockstepPlan(8, 1, True, True, frozenset()))

    def test_a_decode_only_group_allows_it(self):
        from tnd._ep_runner import group_prefills
        assert not group_prefills(EpLockstepPlan(8, 0, True, False, frozenset()))


class TestPadDispatchRows:
    def test_shape_ids_and_zero_weight(self):
        from tnd.models.deepseek_v4_moe import ep_pad_dispatch_rows
        x = torch.ones(3, _DIM, dtype=torch.bfloat16)
        ids = torch.tensor([[0, 1], [2, 3], [4, 5]], dtype=torch.int32)
        w = torch.full((3, _K), 0.5)
        px, pids, pw = ep_pad_dispatch_rows(x, ids, w, 7, _E)
        assert px.shape == (7, _DIM) and pids.shape == (7, _K) and pw.shape == (7, _K)
        assert torch.equal(px[:3], x) and torch.count_nonzero(px[3:]) == 0
        assert torch.count_nonzero(pw[3:]) == 0
        assert all(len(set(r)) == _K for r in pids[3:].tolist())
        assert int(pids.max()) < _E and int(pids.min()) >= 0

    def test_more_tokens_than_the_group_agreed_is_refused(self):
        from tnd.models.deepseek_v4_moe import ep_pad_dispatch_rows
        with pytest.raises(RuntimeError, match="T_group=2"):
            ep_pad_dispatch_rows(torch.zeros(3, _DIM), torch.zeros(3, _K, dtype=torch.int32),
                                 torch.zeros(3, _K), 2, _E)


class TestOverlapIsOffUnderEp:
    """V4-Flash EP8 logged "L1-C dual-stream overlap ENABLED" on the run that
    trapped: the split's graphed decode and eager prefill are two dispatch
    sequences no other rank shares."""

    _ON = dict(use_cuda_graph=True, has_graph_runner=True, has_mla_runner=False)

    def test_allowed_without_ep(self, monkeypatch):
        from tnd.model_runner import overlap_mode_allowed
        monkeypatch.delenv("TND_EP_WORLD_SIZE", raising=False)
        monkeypatch.delenv("TND_OVERLAP_MODE", raising=False)
        assert overlap_mode_allowed(**self._ON)

    def test_refused_when_ep_is_wired(self, monkeypatch):
        from tnd.model_runner import overlap_mode_allowed
        monkeypatch.setenv("TND_EP_WORLD_SIZE", "8")
        monkeypatch.delenv("TND_OVERLAP_MODE", raising=False)
        assert not overlap_mode_allowed(**self._ON)

    def test_allowed_at_ep_world_one(self, monkeypatch):
        """No peer, no exchange (`V4MoE._forward_ep`): nothing to stay in
        step with, so the split runs as it does without EP."""
        from tnd.model_runner import overlap_mode_allowed
        monkeypatch.setenv("TND_EP_WORLD_SIZE", "1")
        monkeypatch.delenv("TND_OVERLAP_MODE", raising=False)
        assert overlap_mode_allowed(**self._ON)

    def test_the_prefill_slice_keeps_the_convoy_pads(self):
        """A split mixed step hands the prefill half the convoy agreement; its
        pad rows are found in the half's own `req_indices`."""
        import numpy as np
        from tnd._ep_runner import plan_from_batch
        from tnd.model_runner import GenerationModelRunner
        # 2 decode rows, 1 prompt of 3 tokens, 1 pad row of 3 tokens
        batch = {
            "num_decodes": 2, "num_reqs": 4, "num_tokens": 8,
            "token_ids": np.arange(8), "positions": np.arange(8),
            "slot_mapping": np.arange(8), "block_table": np.zeros((4, 2)),
            "seq_lens": np.array([5, 9, 3, 3]),
            "query_start_loc": np.array([0, 1, 2, 5, 8]),
            "req_ids": np.arange(4), "req_indices": np.array([0, 1, 2, -1]),
            "ep_lockstep": (8, 1, 1, 1),
        }
        sub = GenerationModelRunner._batch_slice_prefill_only(None, batch)
        plan = plan_from_batch(sub)
        assert plan is not None and plan.pad_rows == frozenset({1})
