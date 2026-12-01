"""Expert load across the EP group: ``tnd._ep_runner.ExpertLoadStats`` (CPU-only).

``moe_lb`` is DeepInfer's number: the sum over (step, MoE layer) of the busiest
rank's load, divided by the same sum of the mean rank load. A rank's load in
one layer of one step is the count of (token, expert) slots that land on its
experts. These tests pin:

  * the arithmetic, on loads computed by hand;
  * the step and window bookkeeping (warmup counts dropped, partial windows
    not counted, decode-only and prefill steps filed apart);
  * that two ranks running in lockstep compute the same numbers;
  * the byte-level ring exchange over the dispatcher's all-to-all;
  * the attach rules and the V4MoE hook that feeds the counter.

Design: the DeepInfer extraction notes, P2.
"""
from __future__ import annotations

import json
import os
import sys
import threading

import pytest

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "..", "python"))

torch = pytest.importorskip("torch")

from tnd import _ep_runner  # noqa: E402
from tnd._ep_runner import ExpertLoadStats, moe_lb  # noqa: E402


def _ids(*rows):
    return torch.tensor(rows, dtype=torch.int64)


def _stats(exchange, *, n_layers=1, n_experts=4, world=2, rank=0, window=2,
           max_slots=64):
    return ExpertLoadStats(n_layers=n_layers, n_experts=n_experts, world=world,
                           rank=rank, window=window, max_slots=max_slots,
                           device="cpu", exchange=exchange)


# Two ranks, four experts: rank 0 owns experts {0, 1}, rank 1 owns {2, 3}.
#
# Rank 0, step A (decode-only): ids [[0, 2], [1, 0]] -> 3 slots to rank 0, 1 to rank 1.
# Rank 0, step B (prefill):     ids [[3, 2]]         -> 0 slots to rank 0, 2 to rank 1.
# Rank 1 (fixed peer ring):     step A [1, 1], step B [2, 0].
#
# Group loads: step A = [3+1, 1+1] = [4, 2] -> max 4, mean 3.
#              step B = [0+2, 2+0] = [2, 2] -> max 2, mean 2.
# moe_lb = (4 + 2) / (3 + 2) = 1.2; decode-only 4/3; prefill 2/2.
_STEP_A = _ids([0, 2], [1, 0])
_STEP_B = _ids([3, 2])
_PEER_RING = torch.tensor([[[1, 1]], [[2, 0]]], dtype=torch.int32)
_OWN_RING = torch.tensor([[[3, 1]], [[0, 2]]], dtype=torch.int32)


class _FixedPeer:
    """Exchange for one rank in-process: rank 0's own ring plus a fixed peer."""

    def __init__(self, peer):
        self.peer = peer
        self.sent = []

    def __call__(self, ring):
        self.sent.append(ring.clone())
        return torch.stack([ring, self.peer])


def _run_reference_script(stats):
    stats.begin_step(False)
    stats.record(0, _STEP_A)
    stats.begin_step(True)
    stats.record(0, _STEP_B)
    stats.begin_step(False)      # closes step B: the window is full and folds


class TestArithmetic:
    def test_moe_lb_is_world_times_max_over_load(self):
        assert moe_lb(6.0, 8.0, 2) == pytest.approx(1.5)
        assert moe_lb(4.0, 16.0, 4) == pytest.approx(1.0)

    def test_moe_lb_is_undefined_without_load(self):
        assert moe_lb(0.0, 0.0, 2) is None

    def test_hand_computed_window(self):
        ex = _FixedPeer(_PEER_RING)
        s = _stats(ex)
        _run_reference_script(s)
        assert len(ex.sent) == 1
        assert torch.equal(ex.sent[0], _OWN_RING)
        got = s.summary()
        assert got["steps"] == 2
        assert got["steps_decode"] == 1
        assert got["steps_prefill"] == 1
        assert got["moe_lb"] == pytest.approx(1.2)
        assert got["moe_lb_decode"] == pytest.approx(4 / 3, abs=1e-4)
        assert got["moe_lb_prefill"] == pytest.approx(1.0)
        assert got["moe_lb_per_layer"] == [pytest.approx(1.2)]

    def test_per_layer_values_are_kept_apart(self):
        # Layer 0 carries the reference loads; layer 1 is perfectly balanced
        # (one slot to each rank on both ranks, every step).
        peer = torch.tensor([[[1, 1], [1, 1]], [[2, 0], [1, 1]]], dtype=torch.int32)
        s = _stats(_FixedPeer(peer), n_layers=2)
        s.begin_step(False)
        s.record(0, _STEP_A)
        s.record(1, _ids([0, 3]))
        s.begin_step(True)
        s.record(0, _STEP_B)
        s.record(1, _ids([1, 2]))
        s.begin_step(False)
        got = s.summary()
        assert got["moe_lb_per_layer"] == [pytest.approx(1.2), pytest.approx(1.0)]
        # Overall: max sums 6 + 4 = 10, mean sums 5 + 4 = 9.
        assert got["moe_lb"] == pytest.approx(10 / 9, abs=1e-4)


class TestBookkeeping:
    def test_counts_before_the_first_step_are_dropped(self):
        ex = _FixedPeer(_PEER_RING)
        s = _stats(ex)
        s.record(0, _ids([0, 0], [0, 0]))     # a warmup forward
        _run_reference_script(s)
        assert torch.equal(ex.sent[0], _OWN_RING)
        assert s.summary()["moe_lb"] == pytest.approx(1.2)

    def test_a_partial_window_is_not_counted(self):
        ex = _FixedPeer(_PEER_RING)
        s = _stats(ex)
        _run_reference_script(s)
        s.record(0, _ids([2, 3]))
        s.begin_step(False)                    # closes one step of window 2
        assert len(ex.sent) == 1
        assert s.summary()["steps"] == 2
        assert s.summary()["moe_lb"] == pytest.approx(1.2)

    def test_an_empty_forward_records_nothing(self):
        s = _stats(_FixedPeer(_PEER_RING))
        s.begin_step(False)
        s.record(0, torch.zeros(0, 2, dtype=torch.int64))
        assert int(s.counts.sum()) == 0

    def test_more_slots_than_the_dispatcher_holds_is_refused(self):
        s = _stats(_FixedPeer(_PEER_RING), max_slots=3)
        s.begin_step(False)
        with pytest.raises(RuntimeError, match="sized for"):
            s.record(0, _ids([0, 1], [2, 3]))

    def test_int32_ids_count_like_int64(self):
        s = _stats(_FixedPeer(_PEER_RING))
        s.begin_step(False)
        s.record(0, _STEP_A.to(torch.int32))
        assert s.counts[0].tolist() == [2, 1, 1, 0]

    @pytest.mark.parametrize("kw, match", [
        (dict(world=1), "world >= 2"),
        (dict(window=0), "window=0"),
        (dict(n_experts=6, world=4), "do not split"),
    ])
    def test_bad_geometry_is_refused(self, kw, match):
        with pytest.raises(ValueError, match=match):
            _stats(_FixedPeer(_PEER_RING), **kw)


class TestReport:
    def test_window_line_then_json_line(self, capsys):
        s = _stats(_FixedPeer(_PEER_RING))
        _run_reference_script(s)
        assert capsys.readouterr().out == ""   # the window line prints one window late
        s.report()
        out = capsys.readouterr().out.strip().splitlines()
        assert out[0] == ("[TND_EP_LOAD] rank=0 steps=2 world=2 window=2 "
                          "window_moe_lb=1.2000 moe_lb=1.2000")
        assert out[1].startswith("[TND_EP_LOAD_JSON] ")
        payload = json.loads(out[1].split(" ", 1)[1])
        assert payload["moe_lb"] == pytest.approx(1.2)
        assert payload["steps"] == 2

    def test_report_with_no_complete_window(self, capsys):
        s = _stats(_FixedPeer(_PEER_RING))
        s.begin_step(False)
        s.report()
        out = capsys.readouterr().out.strip().splitlines()
        assert len(out) == 1
        payload = json.loads(out[0].split(" ", 1)[1])
        assert payload["steps"] == 0 and payload["moe_lb"] is None


class _LockstepGroup:
    """An in-process EP group: ``exchange`` blocks until every rank has sent,
    then hands each rank every ring in rank order, like the all-to-all."""

    def __init__(self, world):
        self.world = world
        self.slots = [None] * world
        self.barrier = threading.Barrier(world)

    def exchange_for(self, rank):
        def exchange(ring):
            self.slots[rank] = ring.clone()
            self.barrier.wait()
            out = torch.stack(self.slots)
            self.barrier.wait()            # nobody overwrites a slot before all read
            return out
        return exchange


def _reference_moe_lb(scripts, world, n_experts):
    """moe_lb straight from the definition, over every rank's routed ids."""
    per_rank = n_experts // world
    sum_max = sum_mean = 0.0
    for step in range(len(scripts[0])):
        load = [0] * world
        for script in scripts:
            for e in script[step].reshape(-1).tolist():
                load[e // per_rank] += 1
        sum_max += max(load)
        sum_mean += sum(load) / world
    return sum_max / sum_mean


class TestLockstep:
    def test_every_rank_computes_the_same_numbers(self):
        world, n_experts, window = 2, 4, 2
        torch.manual_seed(0)
        scripts = [[torch.randint(0, n_experts, (int(torch.randint(1, 6, ())), 2))
                    for _ in range(2 * window)] for _ in range(world)]
        group = _LockstepGroup(world)
        results = [None] * world

        def run(rank):
            s = _stats(group.exchange_for(rank), rank=rank, window=window)
            for step, ids in enumerate(scripts[rank]):
                s.begin_step(step % 2 == 1)
                s.record(0, ids)
            s.begin_step(False)
            results[rank] = s.summary()

        threads = [threading.Thread(target=run, args=(r,)) for r in range(world)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        assert all(r is not None for r in results)
        a, b = ({k: v for k, v in r.items() if k != "rank"} for r in results)
        assert a == b
        assert a["steps"] == 2 * window
        assert a["moe_lb"] == pytest.approx(
            _reference_moe_lb(scripts, world, n_experts), abs=1e-4)


class _FakeDispatcher:
    def __init__(self, world=2, rank=0, capacity=64):
        self._world, self._rank, self._capacity = world, rank, capacity

    def world_size(self):
        return self._world

    def rank(self):
        return self._rank

    def capacity(self):
        return self._capacity


class TestDispatcherExchange:
    def test_rings_ride_the_byte_all_to_all(self, monkeypatch):
        from tnd import _ep_ops
        seen = {}

        def fake_all_to_all_bytes(dispatcher, send, recv):
            # Rank 0 of two: segment 0 comes back from itself, segment 1 is
            # what rank 1 sent (its ring, as bytes).
            seg = send.numel() // 2
            seen["send"] = send.clone()
            recv[:seg].copy_(send[:seg])
            recv[seg:].copy_(_PEER_RING.contiguous().view(torch.uint8).reshape(-1))

        monkeypatch.setattr(_ep_ops, "all_to_all_bytes", fake_all_to_all_bytes)
        exchange = _ep_runner._dispatcher_exchange(_FakeDispatcher(), 2)
        got = exchange(_OWN_RING)
        seg = seen["send"].numel() // 2
        assert torch.equal(seen["send"][:seg], seen["send"][seg:]), \
            "every peer must receive the same ring"
        assert got.shape == (2,) + tuple(_OWN_RING.shape)
        assert torch.equal(got[0], _OWN_RING)
        assert torch.equal(got[1], _PEER_RING)

    @pytest.mark.parametrize("values", [
        [7],                                          # `PlannerGroup.minimum`: one value
        [1, 2, 4, 8, 16, 32, 64, 128],                # a recording set
        [85_000_000_000, -1, 2**40, 0, 3, 5, 6, 9],   # room bytes past int32
    ])
    def test_the_graph_planner_gather_gets_its_int64_values_back(self, monkeypatch, values):
        # `tnd.planner_group` sends int64 through this exchange. Read back as int32,
        # every value became two and the reshape raised: run 20261120022458 (2x B200,
        # EP 2) logged "shape '[2, 1]' is invalid for input of size 4" and "shape
        # '[2, 8]' is invalid for input of size 32". Only the byte all-to-all is faked.
        from tnd import _ep_ops, planner_group
        peer = [v + 1 for v in values]

        def fake_all_to_all_bytes(dispatcher, send, recv):
            # Rank 0 of two: segment 0 comes back from itself, segment 1 is rank 1's,
            # which holds each of rank 0's int64 values plus one.
            seg = send.numel() // 2
            recv[:seg].copy_(send[:seg])
            recv[seg:].copy_((send[:seg].view(torch.int64) + 1).view(torch.uint8))

        monkeypatch.setattr(_ep_ops, "all_to_all_bytes", fake_all_to_all_bytes)
        group = planner_group.PlannerGroup(0, 2, planner_group._dispatcher_gather(
            _FakeDispatcher(), 2, torch.device("cpu")))
        assert group.gather(values) == [values, peer]
        assert group.from_lead(values) == values
        assert group.minimum(values[0]) == values[0]


_DIM, _INTER, _E, _K = 64, 64, 4, 2


def _make_moe(layer_id=5):
    from tnd.models.deepseek_v4_moe import V4MoE
    return V4MoE(layer_id=layer_id, dim=_DIM, moe_inter_dim=_INTER,
                 n_routed_experts=_E, n_activated_experts=_K, vocab_size=32,
                 num_hash_layers=0, dtype=torch.bfloat16, packed_experts=True,
                 stacked_experts=True)


class _ExpertStub(torch.nn.Module):
    """Stands in for ``V4StackedExperts``: ``(x, ids, w) -> x``, shape only."""

    def forward(self, x, ids, w):
        return x.float()


def _setting(on, window):
    """One rank's counter setting as the startup check sends it."""
    return torch.tensor([on, window], dtype=torch.int32)


class TestAttach:
    def test_off_unless_asked(self, monkeypatch):
        monkeypatch.delenv("TND_EP_LOAD_STATS", raising=False)
        moe = _make_moe()
        peer = _FixedPeer(_setting(0, 0))
        assert _ep_runner.maybe_attach_expert_load(
            moe, _FakeDispatcher(), exchange=peer) is None
        assert moe._expert_load is None
        # A rank with the counter off still joins the startup check: its peers
        # cannot know it is off unless it says so.
        assert [t.tolist() for t in peer.sent] == [[0, 0]]

    def test_ranks_that_disagree_refuse_to_start(self, monkeypatch):
        # This rank counts and its peer does not. The counter's window exchange
        # would find no partner and hang the EP exchange, so both refuse first.
        monkeypatch.setenv("TND_EP_LOAD_STATS", "1")
        monkeypatch.delenv("TND_EP_LOAD_WINDOW", raising=False)
        with pytest.raises(RuntimeError, match="disagree"):
            _ep_runner.maybe_attach_expert_load(
                _make_moe(), _FakeDispatcher(), exchange=_FixedPeer(_setting(0, 0)))

    def test_ranks_with_other_windows_refuse_to_start(self, monkeypatch):
        monkeypatch.setenv("TND_EP_LOAD_STATS", "1")
        monkeypatch.delenv("TND_EP_LOAD_WINDOW", raising=False)    # 128 here
        with pytest.raises(RuntimeError, match="TND_EP_LOAD_WINDOW=64"):
            _ep_runner.maybe_attach_expert_load(
                _make_moe(), _FakeDispatcher(), exchange=_FixedPeer(_setting(1, 64)))

    def test_a_model_that_records_no_load_skips_the_check(self, monkeypatch):
        monkeypatch.setenv("TND_EP_LOAD_STATS", "1")
        peer = _FixedPeer(_setting(1, 128))
        assert _ep_runner.maybe_attach_expert_load(
            torch.nn.Linear(2, 2), _FakeDispatcher(), exchange=peer) is None
        assert peer.sent == []

    def test_no_dispatcher_or_one_rank_is_off(self, monkeypatch):
        monkeypatch.setenv("TND_EP_LOAD_STATS", "1")
        moe = _make_moe()
        assert _ep_runner.maybe_attach_expert_load(moe, None) is None
        assert _ep_runner.maybe_attach_expert_load(moe, _FakeDispatcher(world=1)) is None
        assert moe._expert_load is None

    def test_every_v4_layer_gets_its_row(self, monkeypatch):
        monkeypatch.setenv("TND_EP_LOAD_STATS", "1")
        monkeypatch.setenv("TND_EP_LOAD_WINDOW", "4")
        stack = torch.nn.ModuleList([_make_moe(layer_id=i) for i in range(3)])
        stats = _ep_runner.maybe_attach_expert_load(
            stack, _FakeDispatcher(capacity=40), exchange=_FixedPeer(_setting(1, 4)))
        assert stats is not None
        assert (stats.n_layers, stats.n_experts, stats.world, stats.window) == (3, _E, 2, 4)
        assert stats._ones.numel() == 40
        assert [m._expert_load for m in stack] == [stats] * 3
        assert [m._expert_load_layer for m in stack] == [0, 1, 2]

    def test_window_below_one_is_refused(self, monkeypatch):
        # Every rank reads the same bad value, so all of them refuse it together.
        monkeypatch.setenv("TND_EP_LOAD_STATS", "1")
        monkeypatch.setenv("TND_EP_LOAD_WINDOW", "0")
        with pytest.raises(ValueError, match="TND_EP_LOAD_WINDOW"):
            _ep_runner.maybe_attach_expert_load(
                _make_moe(), _FakeDispatcher(), exchange=_FixedPeer(_setting(1, 0)))


class TestRankAgreement:
    def test_both_ranks_refuse_and_neither_hangs(self):
        # Rank 0 counts, rank 1 does not. Both reach the check, both see both
        # settings, both raise: the group stops at startup instead of hanging.
        group = _LockstepGroup(2)
        settings = [(1, 128), (0, 0)]
        errors = [None, None]

        def run(rank):
            try:
                _ep_runner._agree_load_setting(group.exchange_for(rank),
                                               settings[rank], "cpu")
            except RuntimeError as exc:
                errors[rank] = str(exc)

        threads = [threading.Thread(target=run, args=(r,)) for r in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        assert not any(t.is_alive() for t in threads)
        for e in errors:
            assert e is not None
            assert "rank 0: TND_EP_LOAD_STATS=1 TND_EP_LOAD_WINDOW=128" in e
            assert "rank 1: TND_EP_LOAD_STATS=0" in e

    def test_agreeing_ranks_pass(self):
        group = _LockstepGroup(2)
        done = []

        def run(rank):
            _ep_runner._agree_load_setting(group.exchange_for(rank), (1, 128), "cpu")
            done.append(rank)

        threads = [threading.Thread(target=run, args=(r,)) for r in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        assert sorted(done) == [0, 1]


class TestV4MoEHook:
    def test_forward_records_the_gates_ids(self):
        torch.manual_seed(0)
        moe = _make_moe()
        moe.experts_stacked = _ExpertStub()
        stats = _stats(_FixedPeer(None), n_experts=_E)
        moe._expert_load, moe._expert_load_layer = stats, 0
        stats.begin_step(False)
        x = torch.randn(3, _DIM, dtype=torch.bfloat16)
        _, indices = moe.gate(x)
        moe(x)
        expected = torch.bincount(indices.reshape(-1), minlength=_E)
        assert stats.counts[0].tolist() == expected.tolist()
        assert int(stats.counts.sum()) == 3 * _K

    def test_unattached_forward_counts_nothing(self):
        moe = _make_moe()
        moe.experts_stacked = _ExpertStub()
        assert moe._expert_load is None
        moe(torch.randn(2, _DIM, dtype=torch.bfloat16))      # must not raise


class TestTeardownReport:
    def test_teardown_prints_the_json_line(self, capsys):
        stats = _stats(_FixedPeer(_PEER_RING))
        _run_reference_script(stats)

        class _Runner:
            _ep_dispatcher = object()
            _ep_load_stats = stats
            model = None

        _ep_runner.teardown_ep_dispatcher(_Runner())
        out = capsys.readouterr().out
        assert "[TND_EP_LOAD_JSON] " in out
        assert '"moe_lb": 1.2' in out
