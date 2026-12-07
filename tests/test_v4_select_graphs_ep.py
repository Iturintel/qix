"""DeepSeek-V4's selecting decode graphs under the EP convoy (CPU).

Part of the V4 selecting graphs under EP. Past
`graph_ctx_limit` (2,051 tokens on V4-Flash) a decode step replays a
`_SelectGraphs` graph on one GPU. Under expert parallelism (EP) it ran eagerly,
because two things were unverified:

* a lazy capture runs two eager warm-ups inside the step, and each enters the
  EP all-to-all while the other ranks are not running the same step;
* a replay pads its batch to its bucket, so every dispatch inside carries
  ``bucket * top_k`` rows (LOCKSTEP-M, ``csrc/distributed/ep_dispatcher.h``).

These tests hold the rules that make it safe: every rank captures the same keys
in the same order at load; a replay happens only for a captured key whose
bucket equals the batch's row count; whatever route each rank takes, the
step's dispatch sequence is identical on every rank.

The harness is `tests/test_ep_v4_lockstep.py`'s: the real ``V4MoE`` layers at
toy scale, attention stubbed, an EP=1 model of the two ops recording every M.
The bank's three CUDA steps (warm-up stream, capture, replay) are replaced by
eager runs of the same static buffers -- the seam `_PrefillGraphs._replay`
gives the prefill family's tests.
"""
from __future__ import annotations

import logging
import os
import sys
import types

import pytest

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "..", "python"))
sys.path.insert(0, _HERE)
torch = pytest.importorskip("torch")

from tnd._ep_runner import EpLockstepPlan  # noqa: E402
from test_ep_v4_lockstep import _K, _LAYERS, _Recorder, _Stack, _batch, _runner  # noqa: E402

_BUCKETS = [1, 2, 4, 8]
_LIMIT = 2051            # V4-Flash: (index_topk + 1) * 4 - 1
_COLS, _BS = 256, 128    # the SWE-bench contract: 256 blocks of 128 = 32,768 tokens
_CTX = 13_000            # a SWE-bench-sized context: bucket 16,384, lane width 4,096


@pytest.fixture
def rec(monkeypatch):
    monkeypatch.delenv("TND_EP_WORLD_SIZE", raising=False)
    from tnd import _ep_ops
    r = _Recorder()
    monkeypatch.setattr(_ep_ops, "ep_dispatch", r.ep_dispatch)
    monkeypatch.setattr(_ep_ops, "ep_combine", r.ep_combine)
    return r


@pytest.fixture
def v4(monkeypatch):
    """The selecting family on, and the two model facts the toy stack has no
    attention modules to report: the context limit and the indexed ratio."""
    import tnd.models.deepseek_v4_runner as R
    monkeypatch.setenv("TND_V4_SELECT_GRAPHS", "1")
    monkeypatch.delenv("TND_V4_SELECT_GRAPH_CTX", raising=False)
    monkeypatch.setattr(R.V4ForCausalLM, "graph_ctx_limit", property(lambda self: _LIMIT))
    monkeypatch.setattr(R.V4ForCausalLM, "_indexed_ratio", lambda self: 4)
    return R


def _bank(R, buckets=_BUCKETS):
    class _CpuBank(R._SelectGraphs):
        """`_SelectGraphs` with eager stand-ins for its CUDA steps."""

        def __init__(self, b):
            super().__init__(b)
            self.captured = []

        def can_replay(self, ids):
            return True

        def _warm(self, model, buf, kmax, warm=0):
            for _ in range(1 if warm else 2):
                model._decode_paged(buf["ids"], buf["pos"], buf["sl"], buf["bt"], 0,
                                    select_kmax=kmax)

        def _record(self, model, key, buf, kmax):
            # a capture records kernels; it dispatches nothing
            self._graphs[key] = None
            self.captured.append(key)

        def _replay(self, model, key):
            buf = self._buf[key]
            buf["out"] = model._decode_paged(buf["ids"], buf["pos"], buf["sl"], buf["bt"], 0,
                                             select_kmax=key[1])

    return _CpuBank(buckets)


def _model(R, ep=True, mtp=False):
    stack = _Stack()
    if not ep:
        for blk in stack.blocks:
            blk.ffn._ep_dispatcher = None
    if mtp:
        # what `spec_active` and `supports_cuda_graph` read of an MTP block
        stack.mtp = types.SimpleNamespace(ffn=types.SimpleNamespace(stacked=True))
    m = _runner(stack)
    m._trash_block = 0
    m._comps = {"index": object()}
    m._win = types.SimpleNamespace(block_size=_BS)
    m._bt_like = (_COLS, torch.int32)
    m._queue_select_faults = lambda: None      # pinned host memory: a CUDA build only
    m._select_graphs = _bank(R)
    return m


def _with_keys(rec, m, keys):
    """A bank holding `keys`, captured on a scratch rank so the step under test
    starts with an empty dispatch log."""
    like = torch.zeros(1, 4, dtype=torch.int32)
    rec.rank = -1
    m._select_graphs.capture_all(m, keys, like)
    rec.calls.clear()
    return m._select_graphs


def _decode_step(rec, models, rows_per_rank, T, ctx=_CTX):
    """One decode-only convoy step through `V4ForCausalLM.forward`, the runner's
    entry point, on every simulated rank."""
    single = any(n == 1 and not pad for rows in rows_per_rank for n, _, pad in rows)
    for rank, (m, rows) in enumerate(zip(models, rows_per_rank)):
        rec.rank = rank
        tok, pos, slots, bt, qsl, pads = _batch(rows, T)
        n_dec = sum(1 for n, _, pad in rows if n == 1 and not pad)
        m.set_ep_lockstep(EpLockstepPlan(T, 0, single, False, pads))
        m.forward(tok, pos, kv_cache=None, slot_mapping=slots, block_table=bt,
                  query_start_loc=torch.tensor(qsl), num_decodes=n_dec + len(pads),
                  num_prefills=0, max_seq_len=ctx)
    return [rec.calls.get(r, []) for r in range(len(models))]


_KEY_8 = (8, 16384 // 4)            # (batch bucket, lane width) for 8 rows at 13k


class TestReplayUnderEp:
    def test_a_replaying_rank_and_an_eager_rank_dispatch_identically(self, rec, v4):
        """Rank 0 holds the key and replays; rank 1's bank lacks it and runs
        eagerly. Both dispatch T_group * top_k once per MoE layer."""
        a, b = _model(v4), _model(v4)
        bank_a = _with_keys(rec, a, [_KEY_8])
        rows = [[(1, 13_000 - i, False) for i in range(8)],
                [(1, 12_000 - i, False) for i in range(6)] + [(1, 0, True)] * 2]
        seqs = _decode_step(rec, [a, b], rows, T=8)
        assert seqs == [[8 * _K] * _LAYERS] * 2, seqs
        assert bank_a.replays == 1
        assert b._select_graphs.replays == 0 and b._select_graphs.captured == []

    def test_the_replay_equals_the_eager_step(self, rec, v4):
        a, b = _model(v4), _model(v4)
        _with_keys(rec, a, [_KEY_8])
        tok, pos, slots, bt, qsl, _ = _batch([(1, 13_000 - i, False) for i in range(8)], 8)
        a.set_ep_lockstep(EpLockstepPlan(8, 0, True, False, frozenset()))
        got = a._decode_step(tok, pos, slots, bt, _CTX)
        want = b._decode_paged(tok, pos, slots, bt, _CTX)
        torch.testing.assert_close(got, want, rtol=0, atol=0)

    def test_a_batch_that_is_not_its_bucket_runs_eager(self, rec, v4):
        """A replay of bucket 8 would dispatch 8 * top_k while a peer at
        T_group = 6 dispatches 6 * top_k. The convoy makes T_group a bucket on
        decode-only steps; the check makes the replay depend on it."""
        a = _model(v4)
        bank = _with_keys(rec, a, [_KEY_8])
        seqs = _decode_step(rec, [a], [[(1, 13_000 - i, False) for i in range(6)]], T=6)
        assert seqs == [[6 * _K] * _LAYERS], seqs
        assert bank.replays == 0

    def test_a_missing_key_is_never_captured_inside_a_step(self, rec, v4):
        a = _model(v4)
        seqs = _decode_step(rec, [a], [[(1, 13_000 - i, False) for i in range(8)]], T=8)
        assert seqs == [[8 * _K] * _LAYERS], seqs
        assert a._select_graphs.captured == [] and a._select_graphs.replays == 0

    def test_run_refuses_a_lazy_capture_under_ep(self, rec, v4):
        a = _model(v4)
        tok, pos, slots, bt, _, _ = _batch([(1, 13_000 - i, False) for i in range(8)], 8)
        with pytest.raises(RuntimeError, match="lazy"):
            a._select_graphs.run(a, 8, _KEY_8[1], tok, pos, slots, bt)
        assert rec.calls == {}, "the refusal must come before any warm-up dispatch"

    def test_mtp_under_ep_stays_eager(self, rec, v4):
        """A decode-only convoy round of 1-token rows with MTP loaded. Since the last E3b
        piece of pad mode is on under EP with MTP, so every
        round with a real row is prefill-class and this round cannot come from the
        convoy: the step stops before any exchange (`_refuse_mtp_decode_round`), and the
        bank never replays."""
        a = _model(v4, mtp=True)
        bank = _with_keys(rec, a, [_KEY_8])
        with pytest.raises(RuntimeError, match="where no rank prefills"):
            _decode_step(rec, [a], [[(1, 13_000 - i, False) for i in range(8)]], T=8)
        assert bank.replays == 0 and rec.calls == {}

    def test_off_ep_a_missing_key_is_still_captured_on_first_use(self, rec, v4):
        a = _model(v4, ep=False)
        tok, pos, slots, bt, _, _ = _batch([(1, 13_000 - i, False) for i in range(8)], 8)
        a._decode_step(tok, pos, slots, bt, _CTX)
        assert a._select_graphs.captured == [(8, _KEY_8[1], 4, torch.int32)]
        assert a._select_graphs.replays == 1


def _expected_keys():
    # the non-selecting lane (None) at every bucket first, then per bucket the 32k, 16k
    # and 8k lanes (64k is unreachable)
    bbs = sorted(_BUCKETS, reverse=True)
    return [(b, None) for b in bbs] + [(b, w) for b in bbs for w in (8192, 4096, 2048)]


class TestCaptureAtLoad:
    def test_every_rank_captures_the_same_keys_in_the_same_order(self, rec, v4):
        models = [_model(v4), _model(v4)]
        for rank, m in enumerate(models):
            rec.rank = rank
            m.capture_select_graphs()
        want = [(b, w, _COLS, torch.int32) for b, w in _expected_keys()]
        assert [m._select_graphs.captured for m in models] == [want, want]

    def test_the_warm_ups_dispatch_identically_on_every_rank(self, rec, v4):
        """Two warm-ups per key, each one dispatch per MoE layer at Bb * top_k.
        Same sequence on every rank, so the warm-ups meet in the collective."""
        models = [_model(v4), _model(v4)]
        for rank, m in enumerate(models):
            rec.rank = rank
            m.capture_select_graphs()
        want = [b * _K for b, _ in _expected_keys() for _ in range(2 * _LAYERS)]
        assert rec.calls[0] == want and rec.calls[1] == want

    def test_off_ep_every_key_is_captured_at_load(self, rec, v4):
        # One GPU captures at load too: a key captured on first use stalls the server.
        m = _model(v4, ep=False)
        m.capture_select_graphs()
        assert m._select_graphs.captured == [(b, w, _COLS, torch.int32) for b, w in _expected_keys()]

    def test_off_ep_a_step_after_load_replays_without_capturing(self, rec, v4):
        a = _model(v4, ep=False)
        a.capture_select_graphs()
        n = len(a._select_graphs.captured)
        tok, pos, slots, bt, _, _ = _batch([(1, 13_000 - i, False) for i in range(8)], 8)
        wide = torch.zeros(bt.shape[0], _COLS, dtype=torch.int32)   # the server's table width
        wide[:, :bt.shape[1]] = bt
        a._decode_step(tok, pos, slots, wide, _CTX)
        assert len(a._select_graphs.captured) == n and a._select_graphs.replays == 1

    def test_off_ep_a_plain_key_failed_at_load_takes_the_next_bucket_up(self, rec, v4):
        # The no-plan route skips a non-selecting key that failed at load and replays the
        # next bucket up; it never captures the failed key while serving.
        a = _model(v4, ep=False)
        bank = _with_keys(rec, a, [(8, None)])
        failed = bank.key(4, None, torch.zeros(1, 4, dtype=torch.int32))
        bank.failed.add(failed)
        n = len(bank.captured)
        tok, pos, slots, bt, _, _ = _batch([(1, 1000 - i, False) for i in range(3)], 3)
        a._decode_step(tok, pos, slots, bt, 1000)
        assert failed not in bank._graphs and len(bank.captured) == n
        assert bank.replays == 1

    def test_off_ep_mtp_captures_nothing_and_keeps_the_verify_keys(self, rec, v4):
        # Under MTP only 1-token rows use this family (0 of 88,186 decode-only steps on
        # K = 1 traffic, 2026-11-27); a key is captured on first use. The verify family
        # still lists every selecting lane width.
        m = _model(v4, ep=False, mtp=True)
        m._verify_graphs = v4._VerifyGraphs(_BUCKETS)
        m.capture_select_graphs()
        assert m._select_graphs.captured == []
        widths = [8192, 4096, 2048]
        assert m.verify_graph_keys(_COLS, _BS) == [
            (b, w) for b in sorted(_BUCKETS, reverse=True) for w in [None] + widths]

    def test_off_ep_mtp_a_1_token_row_past_the_limit_is_captured_on_first_use(self, rec, v4):
        a = _model(v4, ep=False, mtp=True)
        a.capture_select_graphs()
        tok, pos, slots, bt, _, _ = _batch([(1, 13_000 - i, False) for i in range(8)], 8)
        a._decode_step(tok, pos, slots, bt, _CTX)
        assert a._select_graphs.captured == [(8, _KEY_8[1], 4, torch.int32)]
        assert a._select_graphs.replays == 1

    @pytest.mark.parametrize("world,priced_calls", [(1, 1), (2, 0)])
    def test_price_replays_run_only_off_the_collective(self, monkeypatch, world, priced_calls):
        """A price replay enters the MoE all-to-all and its count depends on local host
        timing (`gpu_timing.gpu_ms` retries), so under EP ranks replay different counts and
        the DeepGEMM NVLink barrier times out (2x B200)."""
        from tnd import config
        from tnd.models.deepseek_v4_runner import _LaneFamily
        monkeypatch.setattr(config, "ep_world_size", lambda: world)
        monkeypatch.setattr(config, "tp_world_size", lambda: 1)
        calls = []
        lane = object.__new__(_LaneFamily)
        lane.graphs = types.SimpleNamespace(
            failed=set(), prices=lambda model, key: calls.append(key) or (1.5, 2.5))
        lane.model = types.SimpleNamespace(
            stack=types.SimpleNamespace(lm_head=types.SimpleNamespace(
                weight=types.SimpleNamespace(is_cuda=True))),
            _comps=None, _select_faults_host=None)
        lane.w = (4096, _COLS, torch.int32)
        lane.capture = lambda slot, rows, warm: (1.0, 1.0, 0, 0.0, 0.0)
        out = lane.capture_at_load(0, 128, 2, True)
        assert len(calls) == priced_calls
        assert out[3:] == ((1.5, 2.5) if priced_calls else (0.0, 0.0))

    def test_with_the_family_off_capture_is_a_no_op(self, rec, v4):
        m = _model(v4)
        m._select_graphs = None
        m.capture_select_graphs()
        assert rec.calls == {}

    def test_mtp_under_ep_refuses_and_says_why(self, rec, v4, caplog):
        m = _model(v4, mtp=True)
        with caplog.at_level(logging.WARNING):
            m.capture_select_graphs()
        assert m._select_graphs.captured == []
        assert "MTP" in caplog.text

    def test_unbound_arenas_refuse_and_say_why(self, rec, v4, caplog):
        m = _model(v4)
        m._win = None
        with caplog.at_level(logging.WARNING):
            m.capture_select_graphs()
        assert m._select_graphs.captured == []
        assert "arenas" in caplog.text


class TestSelectGraphKeys:
    def test_stops_at_the_bucket_that_holds_the_context(self, rec, v4):
        m = _model(v4)
        assert m.select_graph_keys(_COLS, _BS) == _expected_keys()

    def test_a_longer_context_reaches_the_next_bucket(self, rec, v4):
        m = _model(v4)
        widths = [w for _, w in m.select_graph_keys(320, _BS) if w is not None]   # 40,960 tokens
        assert sorted(set(widths), reverse=True) == [16384, 8192, 4096, 2048]

    def test_buckets_under_the_limit_are_skipped(self, rec, v4, monkeypatch):
        monkeypatch.setenv("TND_V4_SELECT_GRAPH_CTX", "2048,8192")
        m = _model(v4)
        assert {w for _, w in m.select_graph_keys(_COLS, _BS)} == {2048, None}


class TestModelRunnerHook:
    """`capture_model_owned_graphs`: the model runner's one call after its own
    decode graphs, for every graph family a model owns."""

    def _model(self, calls, fail=()):
        def make(name):
            def f():
                calls.append(name)
                if name in fail:
                    raise RuntimeError(f"{name} failed")
            return f
        return types.SimpleNamespace(capture_prefill_graphs=make("prefill"),
                                     capture_select_graphs=make("select"))

    def test_prefill_then_select(self):
        from tnd.model_runner import capture_model_owned_graphs
        calls = []
        capture_model_owned_graphs(self._model(calls))
        assert calls == ["prefill", "select"]

    def test_a_failed_family_does_not_stop_the_next(self, caplog):
        from tnd.model_runner import capture_model_owned_graphs
        calls = []
        with caplog.at_level(logging.WARNING):
            capture_model_owned_graphs(self._model(calls, fail={"prefill"}))
        assert calls == ["prefill", "select"]
        assert "model-owned prefill graph capture failed" in caplog.text

    def test_a_model_without_the_methods_is_untouched(self):
        from tnd.model_runner import capture_model_owned_graphs
        capture_model_owned_graphs(types.SimpleNamespace())


class TestLockstepRefusalSaysWhy:
    """`_lockstep_single_graph` names the condition that keeps a prefill-bearing
    step's 1-token forward eager, once per reason, with its values.

    On 4xB300 (one benchmark run) all 350 prefill-bearing steps ran
    that forward eagerly, while the same step on this CPU harness replays. The
    log line is how serving says which input differs."""

    _MSG = "V4 lockstep 1-token forward runs eagerly"

    def _setup(self, rec, R, slot_space=8, keys=True):
        m = _model(R)
        m.set_spec_slot_space(slot_space)
        if keys:
            _with_keys(rec, m, [(b, w) for b in _BUCKETS for w in (2048, 4096, 8192)])
        return m

    @staticmethod
    def _ask(m, max_seq_len=_CTX, B=3, T_pad=8):
        ids = torch.zeros(B, dtype=torch.long)
        bt = torch.zeros(B, 4, dtype=torch.int32)
        return m._lockstep_single_graph(ids, B, m._decode_pad(T_pad), max_seq_len, bt)

    def test_a_replayable_step_logs_nothing(self, rec, v4, caplog):
        m = self._setup(rec, v4)
        with caplog.at_level(logging.INFO):
            assert self._ask(m) == (8, 4096)
        assert self._MSG not in caplog.text
        assert m._lockstep_refusals is None

    def test_no_max_seq_len_is_named_once_with_its_values(self, rec, v4, caplog):
        m = self._setup(rec, v4)
        with caplog.at_level(logging.INFO):
            assert self._ask(m, max_seq_len=0) is None
            assert self._ask(m, max_seq_len=0) is None
        lines = [r.getMessage() for r in caplog.records if self._MSG in r.getMessage()]
        assert len(lines) == 1, lines
        assert "max_seq_len not given" in lines[0]
        assert "B=3, pad=8, slot space=8, max_seq_len=0" in lines[0]
        assert m._lockstep_refusals == {"max_seq_len not given": 2}

    def test_a_pad_off_the_bucket_grid_is_named(self, rec, v4, caplog):
        m = self._setup(rec, v4, slot_space=6)     # pad = min(8, 6) = 6, not a bucket
        with caplog.at_level(logging.INFO):
            assert self._ask(m) is None
        assert "the pad is not a batch bucket" in caplog.text
        assert "pad=6, slot space=6" in caplog.text

    def test_an_uncaptured_key_is_named_with_the_key_and_the_captured_ones(self, rec, v4, caplog):
        m = self._setup(rec, v4)
        m._select_graphs._graphs = {k: g for k, g in m._select_graphs._graphs.items()
                                    if k[1] != 4096}
        with caplog.at_level(logging.INFO):
            assert self._ask(m) is None
        msg = next(r.getMessage() for r in caplog.records if self._MSG in r.getMessage())
        assert "key not captured at load" in msg
        assert "key=(8, 4096, 4, torch.int32)" in msg
        assert "(8, 2048, 4, torch.int32)" in msg and "(8, 8192, 4, torch.int32)" in msg

    def test_mtp_is_named(self, rec, v4, caplog):
        m = self._setup(rec, v4)
        m.stack.mtp = types.SimpleNamespace(ffn=types.SimpleNamespace(stacked=True))
        with caplog.at_level(logging.INFO):
            assert self._ask(m) is None
        assert "MTP is active" in caplog.text


class TestEagerPricesUnderMtp:
    """`_SelectGraphs.eager_prices` (the graph planner's eager seeds for a lane
    width) under MTP. The model keys its draft state by request slot, so a
    forward without ``spec_slots`` raises (`_need_spec_slots`); the price runs
    catch every exception and leave the size without a point. The eager runs must
    pass the trash slots, as `measure` does, or the planner gets no eager seed."""

    _W = (4096, _COLS, torch.int32)    # (lane width, block-table width, dtype)

    def _prices(self, v4, monkeypatch):
        import tnd.graph_fit as gf
        m = _model(v4, ep=False, mtp=True)
        m.set_spec_slot_space(8)
        seen = []

        def decode(ids, pos, sl, bt, msl=0, select_kmax=None, spec_slots=None, **kw):
            # the real `_decode_paged`'s first use of the slots under MTP
            seen.append(m._spec_key(bt, spec_slots))
            return torch.zeros(ids.shape[0], 1)

        m._decode_paged = decode
        monkeypatch.setattr(gf, "time_replays", lambda fn, reps=3: (fn(), 1.0)[1])
        monkeypatch.setattr(v4._SelectGraphs, "price_position",
                            staticmethod(lambda model, kmax, cols: 0))
        return m._select_graphs.eager_prices(m, self._W, (1, 8)), seen

    def test_every_size_gets_an_eager_point(self, rec, v4, monkeypatch):
        points, _ = self._prices(v4, monkeypatch)
        assert points == [(1, 1.0), (8, 1.0)], "a size lost its eager seed under MTP"

    def test_the_dummy_rows_take_the_trash_slot(self, rec, v4, monkeypatch):
        _, seen = self._prices(v4, monkeypatch)
        assert seen and all(k.tolist() == [8] * k.numel() for k in seen)
