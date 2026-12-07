#!/usr/bin/env python3
"""A rank whose forward runs out of memory under the EP convoy finishes the
step's exchanges for its peers (the round-2-under-EP design §3.1).

- `tnd._ep_ledger.ExchangeLedger` counts the step's exchanges: the plan's
  ``planned``, ``done`` and ``open``; what `remaining` hands back, in order,
  each with its forward's pad rows.
- `tnd._ep_ledger.drain` issues exactly the remaining exchanges as dummies. Two
  simulated ranks, one of which fails between two exchanges, end the step with
  the same exchange sequence. It refuses when an exchange is open, when a unit
  has no dummy exchange, when nothing was planned, and when a dummy fails twice.
- The real DeepSeek-V4 MoE layers and lockstep runner (toy scale, attention
  stubbed): the plan the model gives (`V4ForCausalLM.ep_exchange_plan`) and the
  drain make the failing rank's dispatches equal a healthy rank's, at every
  failure point of the step.
- `tnd.serve.make_forward_cb`: an out-of-memory under the convoy raises
  `ForwardOutOfMemory` with ``lockstep_kept`` True when the drain finished, False
  when it refused or off the convoy; the async ``launch`` does the same. The
  speculative callback still stops the server (a crash, counted), on and off EP.
- A count that goes wrong logs one ``[TND-OOM] EP exchange ledger`` line at once,
  and the forward callback's ``degraded_stats()`` carries the reason.

CPU only: fake layers and fake runners stand in for the GPU.
"""
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))

from tnd._ep_ledger import (BROKEN, COMPLETE, IDLE, LEDGER, PLANNED, UNPLANNED,  # noqa: E402
                            ExchangeLedger, drain)


class OutOfMemoryError(Exception):
    """Named like ``torch.OutOfMemoryError``: the drain and the callback match by name."""


@pytest.fixture(autouse=True)
def _fresh_ledger():
    LEDGER.reset()
    yield
    LEDGER.reset()


# ----------------------------------------------------------------------
# Fake exchange units on simulated ranks
# ----------------------------------------------------------------------
class FakeLayer:
    """One MoE layer of one rank. Every exchange (real or dummy) is appended to
    the rank's ``wire`` as ``(layer, pad_rows)``: what its peers would see."""

    def __init__(self, idx, ledger, wire):
        self.idx, self.ledger, self.wire = idx, ledger, wire
        self.fail_inside = False      # raise between dispatch and combine
        self.dummy_failures = 0       # dummy calls that raise before the dispatch

    def exchange(self, pad):
        self.ledger.opened(self)
        self.wire.append((self.idx, pad))
        if self.fail_inside:
            raise OutOfMemoryError("CUDA out of memory (inside the exchange)")
        self.ledger.closed(self)

    def ep_dummy_exchange(self, pad):
        if self.dummy_failures:
            self.dummy_failures -= 1
            raise OutOfMemoryError("CUDA out of memory (dummy, before its dispatch)")
        self.exchange(pad)


def run_step(layers, segments, fail_before=None):
    """One step: each forward runs every layer's exchange at its segment's pad.
    ``fail_before``: raise OutOfMemoryError just before exchange k (0-based)."""
    k = 0
    for forwards, pad in segments:
        for _ in range(forwards):
            for layer in layers:
                if k == fail_before:
                    raise OutOfMemoryError("CUDA out of memory (between exchanges)")
                layer.exchange(pad)
                k += 1


def make_rank(n_layers=3):
    led, wire = ExchangeLedger(), []
    return led, wire, [FakeLayer(i, led, wire) for i in range(n_layers)]


SEGMENTS = [(2, 8), (1, 4)]     # two multi-token forwards at 8 rows, the 1-token one at 4


class TestLedgerArithmetic:
    def test_plan_counts_forwards_times_units(self):
        led, _, layers = make_rank()
        led.step_begin(True)
        assert led.state == UNPLANNED
        led.plan(layers, SEGMENTS)
        assert led.state == PLANNED and led.planned == 9 and led.done == 0

    def test_remaining_after_four_exchanges(self):
        led, _, layers = make_rank()
        led.step_begin(True)
        led.plan(layers, SEGMENTS)
        for layer in layers + layers[:1]:
            layer.exchange(8)
        assert led.done == 4 and not led.open
        got = [(u.idx, pad) for u, pad in led.remaining()]
        assert got == [(1, 8), (2, 8), (0, 4), (1, 4), (2, 4)]

    def test_a_segment_may_give_one_pad_per_unit(self, caplog):
        """A forward whose units pad to two widths (DeepSeek-V4 MTP under the convoy:
        the main layers at T_group, the MTP FFN at W_mtp): the segment's pad is a tuple,
        one per unit, and `remaining` hands each unit its own. A tuple of the wrong
        length is a malformed plan: the count breaks, no drain is trusted again in the
        process, and one ``[TND-OOM] EP exchange ledger`` error line says so at once."""
        import logging
        led, _, layers = make_rank()
        led.step_begin(True)
        led.plan(layers, [(1, (8, 8, 5))])
        assert led.state == PLANNED and led.planned == 3
        layers[0].exchange(8)
        assert [(u.idx, pad) for u, pad in led.remaining()] == [(1, 8), (2, 5)]
        led.step_begin(True)
        with caplog.at_level(logging.ERROR, logger="tnd._ep_ledger"):
            led.plan(layers, [(1, (8, 5))])
        assert led.state == BROKEN and led.remaining() is None
        assert "2 pads for 3 units" in led.distrust
        lines = [r.getMessage() for r in caplog.records
                 if "[TND-OOM] EP exchange ledger" in r.getMessage()]
        assert len(lines) == 1 and "the model's plan is malformed" in lines[0]

    def test_a_replay_counts_one_whole_forward(self):
        led, _, layers = make_rank()
        led.step_begin(True)
        led.plan(layers, SEGMENTS)
        led.replayed()
        assert led.done == 3
        layers[0].exchange(8)
        led.replayed()               # in the middle of a forward: the count is not trusted
        assert led.state == BROKEN and led.remaining() is None

    def test_off_the_convoy_nothing_is_counted(self):
        led, _, layers = make_rank()
        led.step_begin(False)
        led.plan(layers, SEGMENTS)
        layers[0].exchange(8)
        assert led.state == IDLE and led.done == 0
        assert drain(led).kept is False

    def test_a_step_with_no_exchange_owes_nothing(self):
        led = ExchangeLedger()
        led.step_begin(True)
        led.plan((), [(1, 8)])
        assert led.state == COMPLETE
        led.opened(object())         # a kernel that only looks like an exchange
        assert led.state == COMPLETE
        res = drain(led)
        assert res.kept and res.drained == 0

    def test_more_exchanges_than_planned_breaks_the_count(self):
        led, _, layers = make_rank(1)
        led.step_begin(True)
        led.plan(layers, [(1, 8)])
        layers[0].exchange(8)
        layers[0].exchange(8)
        assert led.state == BROKEN

    def test_another_unit_than_the_plans_breaks_the_count(self):
        led, _, layers = make_rank(2)
        led.step_begin(True)
        led.plan(layers, [(1, 8)])
        layers[1].exchange(8)
        assert led.state == BROKEN

    def test_a_model_that_returns_short_of_its_plan_stops_every_later_drain(self):
        led, _, layers = make_rank(2)
        led.step_begin(True)
        led.plan(layers, [(1, 8)])
        layers[0].exchange(8)
        led.complete()               # the model made one exchange of the two planned
        assert led.distrust
        led.step_begin(True)
        led.plan(layers, [(1, 8)])
        res = drain(led)
        assert not res.kept and "earlier step" in res.why


class TestDrain:
    @pytest.mark.parametrize("fail_before", range(9))
    def test_both_ranks_end_the_step_with_the_same_exchanges(self, fail_before):
        led0, wire0, layers0 = make_rank()
        led1, wire1, layers1 = make_rank()
        for led, layers in ((led0, layers0), (led1, layers1)):
            led.step_begin(True)
            led.plan(layers, SEGMENTS)
        run_step(layers0, SEGMENTS)                                  # the healthy peer
        with pytest.raises(OutOfMemoryError):
            run_step(layers1, SEGMENTS, fail_before=fail_before)    # fails before exchange i
        res = drain(led1)
        assert res.kept, res.why
        assert res.drained == 9 - fail_before
        assert wire1 == wire0
        assert led1.state == COMPLETE

    def test_an_open_exchange_refuses_and_issues_nothing(self):
        led, wire, layers = make_rank()
        led.step_begin(True)
        led.plan(layers, SEGMENTS)
        layers[1].fail_inside = True
        with pytest.raises(OutOfMemoryError):
            run_step(layers, SEGMENTS)
        before = list(wire)
        res = drain(led)
        assert not res.kept and res.drained == 0
        assert "inside an exchange" in res.why
        assert wire == before

    def test_a_unit_without_a_dummy_refuses_before_any_exchange(self):
        class NoDummy:
            pass

        led, wire, layers = make_rank(2)
        units = [layers[0], NoDummy()]
        led.step_begin(True)
        led.plan(units, [(1, 8)])
        res = drain(led)
        assert not res.kept and "NoDummy has no dummy exchange" in res.why
        assert wire == []

    def test_no_plan_refuses(self):
        led = ExchangeLedger()
        led.step_begin(True)
        res = drain(led)
        assert not res.kept and "no exchange plan" in res.why

    def test_a_dummy_that_fails_once_is_retried_after_freeing(self):
        led0, wire0, layers0 = make_rank()
        led1, wire1, layers1 = make_rank()
        for led, layers in ((led0, layers0), (led1, layers1)):
            led.step_begin(True)
            led.plan(layers, SEGMENTS)
        run_step(layers0, SEGMENTS)
        with pytest.raises(OutOfMemoryError):
            run_step(layers1, SEGMENTS, fail_before=4)
        layers1[2].dummy_failures = 1
        freed = []
        res = drain(led1, free_memory=lambda: freed.append(1))
        assert res.kept and freed == [1]
        assert wire1 == wire0

    def test_a_dummy_that_fails_twice_stops_the_drain(self):
        led, wire, layers = make_rank()
        led.step_begin(True)
        led.plan(layers, SEGMENTS)
        with pytest.raises(OutOfMemoryError):
            run_step(layers, SEGMENTS, fail_before=4)
        layers[2].dummy_failures = 2
        res = drain(led, free_memory=lambda: None)
        assert not res.kept and res.drained == 1
        assert led.state == BROKEN

    def test_a_dummy_that_fails_inside_its_exchange_is_not_retried(self):
        led, wire, layers = make_rank()
        led.step_begin(True)
        led.plan(layers, SEGMENTS)
        with pytest.raises(OutOfMemoryError):
            run_step(layers, SEGMENTS, fail_before=4)
        layers[1].fail_inside = True
        freed = []
        res = drain(led, free_memory=lambda: freed.append(1))
        assert not res.kept and freed == [] and "inside its exchange" in res.why

    def test_after_the_model_returned_nothing_is_owed(self):
        led, wire, layers = make_rank()
        led.step_begin(True)
        led.plan(layers, SEGMENTS)
        run_step(layers, SEGMENTS)
        led.complete()
        res = drain(led)
        assert res.kept and res.drained == 0


# ----------------------------------------------------------------------
# The real V4MoE layers and V4 lockstep runner (toy scale)
# ----------------------------------------------------------------------
torch = pytest.importorskip("torch")

_DIM, _INTER, _E, _K, _V, _LAYERS = 32, 32, 8, 2, 11, 3


class _Recorder:
    """EP=1 model of ep_dispatch/ep_combine that logs M per call, per rank."""

    def __init__(self):
        self.rank = 0
        self.calls = {}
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
    def __init__(self):
        super().__init__()
        self.n_experts = _E

    def forward(self, x, ids, w):
        return x.float() * (ids[:, 0].float() + 1).unsqueeze(-1) * w[:, 0].float().unsqueeze(-1)


def _moe(layer_id):
    from tnd.models.deepseek_v4_moe import V4MoE
    torch.manual_seed(layer_id)
    m = V4MoE(layer_id=layer_id, dim=_DIM, moe_inter_dim=_INTER, n_routed_experts=_E,
              n_activated_experts=_K, vocab_size=32, num_hash_layers=0, dtype=torch.bfloat16,
              packed_experts=True, stacked_experts=True)
    with torch.no_grad():
        m.gate.weight.normal_()
    m.experts_stacked = _Experts()
    m.attach_ep_dispatcher(object())
    m._ep_force_exchange = True       # one process stands in for every rank
    return m


class _Block(torch.nn.Module):
    def __init__(self, i):
        super().__init__()
        self.ffn = _moe(i)


class _Stack(torch.nn.Module):
    """Attention stubbed; every forward runs each block's real V4MoE once.
    ``fail_at``: the step's k-th MoE call (0-based) raises an out-of-memory
    first, between two exchanges."""

    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList(_Block(i) for i in range(_LAYERS))
        self.mtp = None
        self.lm_head = torch.nn.Linear(1, 1, bias=False)
        self.fail_at = None
        self.moe_calls = 0

    def run(self, token_ids):
        ids = token_ids.reshape(-1).long()
        x = torch.stack([torch.full((_DIM,), float(t % 7) / 7 + 0.1) for t in ids.tolist()]
                        ).to(torch.bfloat16)
        for blk in self.blocks:
            if self.moe_calls == self.fail_at:
                raise torch.OutOfMemoryError("CUDA out of memory (toy, between exchanges)")
            self.moe_calls += 1
            x = blk.ffn(x)
        return x.float()[:, :_V]

    def prefill_paged(self, token_ids, window, block_row, slots, comps=None, lengths=None,
                      start_pos=0, with_mtp=False, last_only=False):
        B, S = token_ids.shape
        out = self.run(token_ids).view(B, S, _V)
        return out[:, -1] if last_only else out


def _runner(stack):
    from tnd.models.deepseek_v4_runner import V4ForCausalLM
    m = V4ForCausalLM.__new__(V4ForCausalLM)
    torch.nn.Module.__init__(m)
    m.stack = stack
    m.vocab_size = _V
    m._win, m._comps, m._ep_plan = None, {}, None
    m._decode_paged = lambda ids, pos, slots, bt, max_seq_len=0, **kw: stack.run(ids)
    m._window = lambda kv_cache, dev, dtype: None
    return m


def _batch(rows, T):
    toks, pos, slots, qsl = [], [], [], [0]
    for r, (n, p, pad) in enumerate(rows):
        toks += [(r * 13 + j) % 97 for j in range(n)]
        pos += list(range(p, p + n))
        slots += [-1 if pad else 100 * r + j for j in range(n)]
        qsl.append(qsl[-1] + n)
    assert qsl[-1] == T
    pads = frozenset(i for i, (_, _, pad) in enumerate(rows) if pad)
    return (torch.tensor(toks), torch.tensor(pos), torch.tensor(slots),
            torch.zeros(len(rows), 4, dtype=torch.int32), qsl, pads)


# rank 0: a context row; rank 1: a prompt and two decodes; rank 2: two prompts.
_STEP = [
    [(8, 16, False)],
    [(3, 0, False), (1, 5, False), (1, 9, False), (3, 0, True)],
    [(2, 0, False), (2, 0, False), (4, 0, True)],
]
_T_GROUP = 8


@pytest.fixture
def rec(monkeypatch):
    monkeypatch.delenv("TND_EP_WORLD_SIZE", raising=False)
    monkeypatch.setenv("TND_V4_RAGGED", "0")        # the toy stack has no ragged forward
    from tnd import _ep_ops
    r = _Recorder()
    monkeypatch.setattr(_ep_ops, "ep_dispatch", r.ep_dispatch)
    monkeypatch.setattr(_ep_ops, "ep_combine", r.ep_combine)
    return r


def _lockstep_step(rec, fail_rank=None, fail_at=None):
    """Every rank runs the convoy step with the plan the model gives the
    ledger; ``fail_rank`` fails before its ``fail_at``-th MoE call and drains."""
    from tnd._ep_runner import EpLockstepPlan
    multi = [sum(1 for n, _, pad in r if n > 1 and not pad) for r in _STEP]
    single = any(n == 1 and not pad for r in _STEP for n, _, pad in r)
    results = []
    for rank, rows in enumerate(_STEP):
        rec.rank = rank
        stack = _Stack()
        runner = _runner(stack)
        tok, pos, slots, bt, qsl, pads = _batch(rows, _T_GROUP)
        plan = EpLockstepPlan(_T_GROUP, max(multi), single, True, pads)
        runner.set_ep_lockstep(plan)
        n_pref = sum(1 for n, _, pad in rows if n > 1)
        meta = {"num_tokens": _T_GROUP, "num_prefills": n_pref,
                "num_decodes": len(rows) - n_pref}
        LEDGER.step_begin(True)
        LEDGER.plan(*runner.ep_exchange_plan(plan, meta))
        if rank == fail_rank:
            stack.fail_at = fail_at
            with pytest.raises(torch.OutOfMemoryError):
                runner._forward_paged(tok, pos, slots, bt, qsl, len(qsl) - 1,
                                      torch.device("cpu"), torch.float32)
            results.append(drain())
        else:
            runner._forward_paged(tok, pos, slots, bt, qsl, len(qsl) - 1,
                                  torch.device("cpu"), torch.float32)
            LEDGER.complete()
            results.append(None)
    return results


class TestV4Lockstep:
    def test_the_plan_matches_what_every_rank_runs(self, rec):
        _lockstep_step(rec)
        want = [_T_GROUP * _K] * (3 * _LAYERS)          # 2 multi + 1 single forward
        assert [rec.calls[r] for r in range(3)] == [want] * 3
        assert not LEDGER.distrust, LEDGER.distrust

    # ``fail_at`` counts the MoE calls of the rank's REAL forwards (the stub
    # stack's), not the step's exchanges: rank 0 runs one real forward (its
    # context row) then two dummies; rank 1 a prompt, a dummy, then its decodes
    # (so call 4 fails after a dummy forward); rank 2 two prompts, then a dummy.
    @pytest.mark.parametrize("fail_rank,fail_at,drained",
                             [(0, 0, 9), (0, 2, 7), (1, 1, 8), (1, 4, 2), (2, 3, 6),
                              (2, 5, 4)])
    def test_a_rank_that_fails_between_exchanges_drains_to_the_same_dispatches(
            self, rec, fail_rank, fail_at, drained):
        res = _lockstep_step(rec, fail_rank, fail_at)
        d = res[fail_rank]
        assert d.kept, d.why
        assert d.drained == drained
        seqs = [rec.calls[r] for r in range(3)]
        assert len(seqs[fail_rank]) == 3 * _LAYERS
        assert seqs[fail_rank] == seqs[(fail_rank + 1) % 3], seqs

    def test_a_decode_only_step_is_one_forward_of_t_group_rows(self, rec):
        from tnd._ep_runner import EpLockstepPlan
        runner = _runner(_Stack())
        moes, segs = runner.ep_exchange_plan(
            EpLockstepPlan(4, 0, True, False, frozenset({3})),
            {"num_tokens": 4, "num_prefills": 0, "num_decodes": 4})
        assert len(moes) == _LAYERS and segs == [(1, 4)]

    def test_mtp_refuses(self, rec, monkeypatch):
        """MTP with pad mode off: no plan, the same refusal as before E3b of
        . Since the last E3b piece the predicate holds under
        EP with peers whenever MTP is loaded, and the plan holds the MTP FFN at ``W_mtp``
        (tests/test_v4_ragged_spec.py, `ConvoyMtpStepTest`); pad mode off is then only an
        inconsistent start (a TP group beside it), forced here."""
        from tnd._ep_runner import EpLockstepPlan
        from tnd.models.deepseek_v4_runner import V4ForCausalLM
        monkeypatch.setattr(V4ForCausalLM, "spec_active", property(lambda self: True))
        runner = _runner(_Stack())
        assert runner.mtp_skips_load_decode_graphs()
        monkeypatch.setattr(V4ForCausalLM, "mtp_skips_load_decode_graphs", lambda self: False)
        LEDGER.step_begin(True)
        got = runner.ep_exchange_plan(EpLockstepPlan(8, 1, True, True, frozenset()),
                                      {"num_tokens": 8, "num_prefills": 1, "num_decodes": 0})
        assert got is None
        assert LEDGER.why == "DeepSeek-V4 MTP under EP: its exchanges are not in the plan"


# ----------------------------------------------------------------------
# The forward callback
# ----------------------------------------------------------------------
OOM_MSG = ("CUDA out of memory. Tried to allocate 512.00 MiB. GPU 0 has a total capacity of "
           "178.34 GiB of which 322.00 MiB is free.")


class LedgerRunner:
    """A runner whose forward plans the process ledger with three fake layers
    and runs them, failing before exchange ``fail_before`` (or inside layer 1
    with ``inside``)."""

    def __init__(self, fail_before=None, inside=False):
        self.wire = []
        self.layers = [FakeLayer(i, LEDGER, self.wire) for i in range(3)]
        self.fail_before, self.inside = fail_before, inside
        self.launched = {}

    def _run(self, batch):
        if batch.get("ep_lockstep") is not None:
            LEDGER.plan(self.layers, [(1, int(batch["num_tokens"]))])
        self.layers[1].fail_inside = self.inside
        try:
            for k, layer in enumerate(self.layers):
                if k == self.fail_before:
                    raise torch.OutOfMemoryError(OOM_MSG)
                layer.exchange(int(batch["num_tokens"]))
        except OutOfMemoryError:
            raise torch.OutOfMemoryError(OOM_MSG)
        LEDGER.complete()

    def forward(self, batch, sp, oti):
        self._run(batch)
        n = int(batch["num_reqs"])
        return {"req_ids": np.asarray(batch["req_ids"][:n]), "tokens": np.full(n, 5, np.int32),
                "finished": np.zeros(n, bool)}

    def forward_launch(self, batch, sp, oti, slot):
        self._run(batch)

    def forward_collect(self, slot):
        return {"req_ids": np.zeros(0, np.uint64), "tokens": np.zeros(0, np.int32),
                "finished": np.zeros(0, bool)}

    def recover_after_oom(self):
        pass


def _batch_cb(convoy=True, n=2):
    b = {"num_reqs": n, "num_tokens": 4, "num_prefills": 1, "num_decodes": n - 1,
         "max_seq_len": 64, "req_ids": np.arange(1, n + 1, dtype=np.uint64),
         "query_start_loc": np.array([0, 3, 4][: n + 1], np.int32)}
    if convoy:
        b["ep_lockstep"] = (4, 1, 1, 1)
    return b


@pytest.fixture
def serve_mod(monkeypatch):
    from tnd import serve
    monkeypatch.setattr(serve, "make_sampling_params", lambda **kw: None)
    monkeypatch.delenv("TND_TEST_FORWARD_OOM", raising=False)
    monkeypatch.setenv("TND_ASYNC_SCHED", "1")
    return serve


class TestForwardCallback:
    def test_a_drained_step_keeps_the_lockstep(self, serve_mod):
        r = LedgerRunner(fail_before=1)
        cb = serve_mod.make_forward_cb(r, eos_token_ids=2)
        with pytest.raises(serve_mod.ForwardOutOfMemory) as ei:
            cb(_batch_cb(), {}, None)
        e = ei.value
        assert e.lockstep_kept is True and e.drained_exchanges == 2
        assert e.drain_ms >= 0.0
        assert r.wire == [(0, 4), (1, 4), (2, 4)]
        assert "EP lockstep kept" in str(e)

    def test_an_open_exchange_does_not_keep_it(self, serve_mod):
        r = LedgerRunner(inside=True)
        cb = serve_mod.make_forward_cb(r, eos_token_ids=2)
        with pytest.raises(serve_mod.ForwardOutOfMemory) as ei:
            cb(_batch_cb(), {}, None)
        assert ei.value.lockstep_kept is False and ei.value.drained_exchanges == 0
        assert "EP drain refused" in str(ei.value)

    def test_off_the_convoy_nothing_is_drained(self, serve_mod):
        r = LedgerRunner(fail_before=1)
        cb = serve_mod.make_forward_cb(r, eos_token_ids=2)
        with pytest.raises(serve_mod.ForwardOutOfMemory) as ei:
            cb(_batch_cb(convoy=False), {}, None)
        assert ei.value.lockstep_kept is False
        assert r.wire == [(0, 4)]
        assert "EP" not in str(ei.value)

    def test_a_stale_complete_step_never_hides_a_new_one(self, serve_mod):
        """The step before succeeded (state complete); the next one fails before
        its model planned anything. Each crossing starts a new count, so it is
        refused, not taken as already complete."""
        r = LedgerRunner()
        cb = serve_mod.make_forward_cb(r, eos_token_ids=2)
        cb(_batch_cb(), {}, None)
        assert LEDGER.state == COMPLETE

        class EarlyOom(LedgerRunner):
            def forward(self, batch, sp, oti):
                raise torch.OutOfMemoryError(OOM_MSG)    # before the model plans

        cb2 = serve_mod.make_forward_cb(EarlyOom(), eos_token_ids=2)
        with pytest.raises(serve_mod.ForwardOutOfMemory) as ei:
            cb2(_batch_cb(), {}, None)
        assert ei.value.lockstep_kept is False

    def test_async_launch_drains_too(self, serve_mod):
        r = LedgerRunner(fail_before=2)
        cb = serve_mod.make_forward_cb(r, eos_token_ids=2)
        assert hasattr(cb, "launch")
        with pytest.raises(serve_mod.ForwardOutOfMemory) as ei:
            cb.launch(_batch_cb(), {}, 0)
        assert ei.value.lockstep_kept is True and ei.value.drained_exchanges == 1

    @pytest.mark.parametrize("convoy", [False, True], ids=["off-EP", "EP"])
    def test_the_speculative_callback_still_stops_the_server(self, serve_mod, convoy):
        """An out-of-memory in the speculative callback is a crash, as before
        (see the comment on `forward_cb_spec`): it propagates as itself, never
        as ForwardOutOfMemory, and is counted, on and off EP."""
        class Proposer:
            def propose(self, ctxs, rids):
                return [[1] for _ in ctxs]

        r = LedgerRunner(fail_before=0)
        cb = serve_mod.make_forward_cb(r, proposer=Proposer(), num_spec_tokens=1,
                                       eos_token_ids=2)
        b = _batch_cb(convoy=convoy)
        b.update(seq_lens=np.array([3, 9], np.int32), token_ids=np.array([1, 2, 3, 4]))
        with pytest.raises(torch.OutOfMemoryError) as ei:
            cb(b, {}, None)
        assert not isinstance(ei.value, serve_mod.ForwardOutOfMemory)
        assert cb.degraded_stats()["batches"] == 1
        assert r.wire == []                              # nothing was drained


# ----------------------------------------------------------------------
# The other models' plans
# ----------------------------------------------------------------------
class _FakeFfn:
    def __init__(self, exchanges=True):
        self._ep_dispatcher = object()
        self._ex = exchanges

    def ep_exchanges(self):
        return self._ex


class _FakeLookup:
    pass


class TestOtherModelPlans:
    def _v41(self, monkeypatch, one_forward):
        import types
        from tnd.models import deepseek_v41_paged as p
        monkeypatch.setattr(p, "_one_forward", lambda: one_forward)
        lookups = {1: _FakeLookup()}
        layers = [types.SimpleNamespace(engram=None, role=types.SimpleNamespace(layer=0),
                                        ffn=_FakeFfn()),
                  types.SimpleNamespace(engram=object(), role=types.SimpleNamespace(layer=1),
                                        ffn=_FakeFfn()),
                  types.SimpleNamespace(engram=None, role=types.SimpleNamespace(layer=2),
                                        ffn=_FakeFfn(exchanges=False))]
        r = p.V41PagedRunner.__new__(p.V41PagedRunner)
        r.model = types.SimpleNamespace(layers=layers, engram_lookup=lookups)
        r._ep_bound = 64
        return r, layers, lookups

    def test_v41_units_put_each_engram_lookup_before_its_moe(self, monkeypatch):
        from tnd._ep_runner import EpLockstepPlan
        r, layers, lookups = self._v41(monkeypatch, one_forward=False)
        units, segs = r.ep_exchange_plan(EpLockstepPlan(8, 2, True, True, frozenset()), {})
        # layer 2's MoE holds every expert (no exchange) and is left out
        assert units == [layers[0].ffn, lookups[1], layers[1].ffn]
        assert segs == [(3, 8)]

    def test_v41_one_forward_is_bounded_by_the_dispatcher_when_the_group_prefills(
            self, monkeypatch):
        from tnd._ep_runner import EpLockstepPlan
        r, _, _ = self._v41(monkeypatch, one_forward=True)
        assert r.ep_exchange_plan(EpLockstepPlan(8, 2, True, True, frozenset()), {})[1] == [(1, 64)]
        assert r.ep_exchange_plan(EpLockstepPlan(8, 0, True, False, frozenset()), {})[1] == [(1, 8)]

    def test_v41_serve_model_without_a_bound_runner_refuses(self):
        from tnd._ep_runner import EpLockstepPlan
        from tnd.models.deepseek_v41_serve import V41ServeModel
        m = V41ServeModel.__new__(V41ServeModel)
        m._runner = None
        LEDGER.step_begin(True)
        assert m.ep_exchange_plan(EpLockstepPlan(8, 1, True, True, frozenset()), {}) is None
        assert "not bound" in LEDGER.why

    def test_deepseek_v2_is_one_forward_and_refuses_the_tp_hybrid(self):
        import types
        from tnd._ep_runner import EpLockstepPlan
        from tnd.models.deepseek import DeepseekMoE, TndDeepseekV2ForCausalLM

        def moe(hybrid=False):
            u = DeepseekMoE.__new__(DeepseekMoE)
            u.__dict__.update(_ep_dispatcher=object(), _ep_hybrid=hybrid, _use_fused=True,
                              _int4_resident=False)
            return u

        dense = types.SimpleNamespace(mlp=types.SimpleNamespace())
        a, b = moe(), moe()
        m = TndDeepseekV2ForCausalLM.__new__(TndDeepseekV2ForCausalLM)
        m.__dict__["layers"] = [dense, types.SimpleNamespace(mlp=a), types.SimpleNamespace(mlp=b)]
        plan = EpLockstepPlan(16, 1, True, True, frozenset())
        assert m.ep_exchange_plan(plan, {}) == ([a, b], [(1, 16)])
        assert callable(getattr(a, "ep_dummy_exchange", None))
        b._ep_hybrid = True
        LEDGER.step_begin(True)
        assert m.ep_exchange_plan(plan, {}) is None
        assert "hybrid" in LEDGER.why


# ----------------------------------------------------------------------
# The ledger's distrust is visible when it trips
# ----------------------------------------------------------------------
class TestDistrustIsVisible:
    def test_a_mismatch_logs_once_and_degraded_stats_carries_it(self, serve_mod, caplog):
        import logging
        layers = [FakeLayer(i, LEDGER, []) for i in range(2)]
        cb = serve_mod.make_forward_cb(LedgerRunner(), eos_token_ids=2)
        assert cb.degraded_stats()["ep_ledger_distrust"] is None
        with caplog.at_level(logging.ERROR, logger="tnd._ep_ledger"):
            for _ in range(2):                       # two short steps: one line
                LEDGER.step_begin(True)
                LEDGER.plan(layers, [(1, 8)])
                layers[0].exchange(8)
                LEDGER.complete()
        lines = [r.getMessage() for r in caplog.records
                 if "[TND-OOM] EP exchange ledger" in r.getMessage()]
        assert len(lines) == 1
        assert "planned 2 exchanges and 1 ran" in lines[0] and "from now on" in lines[0]
        why = cb.degraded_stats()["ep_ledger_distrust"]
        assert why and "returned after 1 of 2" in why
