"""DeepSeek-V4.1's MoE exchange through DeepEP (`V4MoE._forward_deepep`, ``TND_EP_A2A=deepep``), CPU-only.

Plan: the DeepEP exchange design (steps 1 and 2). An in-process
group of threads stands in for DeepEP's ``EPBuffer`` with the contract the layer relies on, read
from DeepEP at DeepInfer's pin (``tests/ep/test_ep.py``, ``deep_ep/buffers/ep.py``):

  * a received row carries the token's top-k with LOCAL expert ids and -1 for other ranks' slots;
  * without a CPU sync the outputs are sized to the capacity, and the rows past the received count
    (``handle.psum_num_recv_tokens_per_scaleup_rank[-1]``) hold stale data. The fake fills them
    with NaN activations and valid-looking ids, so a missing mask shows up as a wrong number;
  * ``cumulative_local_expert_recv_stats`` gains each local expert's received slots;
  * the combine sums each token's rows back on its own rank.

The GPU half of the contract is step 0 (a DeepEP feasibility run on 4x B200, 2026-10-26).
"""
from __future__ import annotations

import os
import sys
import threading
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

torch = pytest.importorskip("torch")

from tnd import _ep_runner  # noqa: E402
from tnd._ep_runner import ExpertLoadStats  # noqa: E402
from tnd.models.deepseek_v4_moe import V4MoE  # noqa: E402

_E, _K, _DIM = 8, 3, 128   # FP8 mode packs 4 scale bytes (one per 32 values) per int32


@pytest.fixture(autouse=True)
def _fake_deep_ep(monkeypatch):
    monkeypatch.setitem(sys.modules, "deep_ep", types.SimpleNamespace(topk_idx_t=torch.int64))


class _Handle:
    def __init__(self, count, origin, n_tokens):
        self.psum_num_recv_tokens_per_scaleup_rank = torch.tensor([count], dtype=torch.int32)
        self.origin = origin
        self.n_tokens = n_tokens


class _FakeGroup:
    """In-process EP group: dispatch and combine block until every rank has called."""

    def __init__(self, world):
        self.world = world
        self.barrier = threading.Barrier(world)
        self.sent = [None] * world
        self.back = [None] * world


class _FakeEPBuffer:
    def __init__(self, group, rank):
        self.group, self.rank = group, rank
        self.calls = []

    def dispatch(self, x, topk_idx, topk_weights, cumulative_local_expert_recv_stats,
                 num_experts, num_max_tokens_per_rank, do_cpu_sync, num_sms=0):
        assert do_cpu_sync is False, "the layer must not wait on the host"
        self.calls.append(dict(x=x, num_sms=num_sms))
        # FP8 mode: (data, scales) travel together, one row of each per token. DeepEP takes FP32
        # scales or packed UE8M0x4: 4 bytes an element.
        data, sf = x if isinstance(x, tuple) else (x, None)
        if sf is not None:
            assert sf.dtype == torch.int32 and sf.shape[0] == data.shape[0]
        g, W = self.group, self.group.world
        g.sent[self.rank] = (data, sf, topk_idx, topk_weights, num_max_tokens_per_rank)
        g.barrier.wait()
        assert len({s[4] for s in g.sent}) == 1, "every rank must pass the same bound"
        assert len({s[1] is None for s in g.sent}) == 1, "every rank must send the same format"
        loc = num_experts // W
        lo, hi = self.rank * loc, (self.rank + 1) * loc
        rows, origin = [], []
        for s in range(W):
            xs, sfs, ids, ws, _ = g.sent[s]
            for t in range(xs.shape[0]):
                sel = (ids[t] >= lo) & (ids[t] < hi)
                if bool(sel.any()):
                    rows.append((xs[t], None if sfs is None else sfs[t],
                                 torch.where(sel, ids[t] - lo, torch.full_like(ids[t], -1)), ws[t]))
                    origin.append((s, t))
        g.barrier.wait()
        cap, k, dim = num_max_tokens_per_rank * W, topk_idx.shape[1], data.shape[1]
        recv_x = torch.full((cap, dim), float("nan"), dtype=data.dtype)
        recv_sf = None if sf is None else torch.full((cap, sf.shape[1]), 7, dtype=sf.dtype)
        recv_ids = torch.zeros(cap, k, dtype=topk_idx.dtype)        # stale: looks like expert 0
        recv_w = torch.ones(cap, k, dtype=torch.float32)
        for i, (rx, rs, ri, rw) in enumerate(rows):
            recv_x[i], recv_ids[i], recv_w[i] = rx, ri, rw
            if recv_sf is not None:
                recv_sf[i] = rs
        if cumulative_local_expert_recv_stats is not None and rows:
            got = torch.stack([ri for _, _, ri, _ in rows]).flatten()
            got = got[got >= 0]
            cumulative_local_expert_recv_stats += torch.bincount(got, minlength=loc).to(torch.int32)
        recv = recv_x if recv_sf is None else (recv_x, recv_sf)
        return recv, recv_ids, recv_w, _Handle(len(origin), origin, data.shape[0]), None

    def combine(self, y, handle):
        g, W = self.group, self.group.world
        g.back[self.rank] = (y, handle.origin)
        g.barrier.wait()
        out = torch.zeros(handle.n_tokens, y.shape[1], dtype=torch.float32)
        for s in range(W):
            ys, origin = g.back[s]
            for row, (src, t) in enumerate(origin):
                if src == self.rank:
                    out[t] += ys[row].float()
        g.barrier.wait()
        return out.to(y.dtype), None, None


class _ToyExperts:
    """Expert ``e`` (GLOBAL id) maps a row to ``(e + 1) * x``; a row's output is the weighted sum
    over this rank's slots. An id outside the rank's range is an empty slot."""

    def __init__(self, offset, loc):
        self.offset, self.loc = offset, loc

    def _mix(self, x, gids, w, lo, hi):
        valid = (gids >= lo) & (gids < hi)
        factor = torch.where(valid, w.float() * (gids.float() + 1), torch.zeros_like(w.float()))
        live = valid.any(dim=1, keepdim=True)
        return torch.where(live, x.float() * factor.sum(dim=1, keepdim=True),
                           torch.zeros(1, dtype=torch.float32))

    def __call__(self, x, local_ids, w):           # Hopper route: LOCAL ids, sentinel >= loc
        return self._mix(x, local_ids + self.offset, w, self.offset, self.offset + self.loc)

    def forward_fi_local(self, xq, xsf, gids, w, num_experts, offset, out):   # Blackwell route
        self.fi_calls = getattr(self, "fi_calls", []) + [gids.clone()]
        self.fi_inputs = getattr(self, "fi_inputs", []) + [(xq, xsf)]
        out.copy_(self._mix(xq, gids, w, offset, offset + self.loc).to(out.dtype))
        return out


def _layer(rank, world, counts=None, fi_local=False, pad_rows=None, sms=0):
    loc = _E // world
    obj = types.SimpleNamespace(
        dim=_DIM, n_routed_experts=_E, n_routed_local=loc, ep_expert_offset=rank * loc,
        experts_stacked=_ToyExperts(rank * loc, loc), _ep_pad_rows=pad_rows,
        _ep_deepep_counts=counts, _ep_deepep_sms=sms)
    obj._deepep_fi_local = lambda device: fi_local
    return obj


def _routing(n, seed):
    g = torch.Generator().manual_seed(seed)
    ids = torch.rand(n, _E, generator=g).topk(_K, dim=1).indices
    w = torch.rand(n, _K, generator=g)
    x = torch.randn(n, _DIM, generator=g).bfloat16().float()
    return x, ids, w / w.sum(dim=1, keepdim=True)


def _reference(x, ids, w):
    return x * (w * (ids.float() + 1)).sum(dim=1, keepdim=True)


def _run(world, tokens, fi_local=False, with_counts=True, pad_rows=None, sms=0):
    group = _FakeGroup(world)
    loc = _E // world
    data = [_routing(n, 10 + r) for r, n in enumerate(tokens)]
    counts = [torch.zeros(loc, dtype=torch.int32) if with_counts else None for _ in range(world)]
    layers = [_layer(r, world, counts[r], fi_local, pad_rows, sms) for r in range(world)]
    bufs = [_FakeEPBuffer(group, r) for r in range(world)]
    for layer, buf in zip(layers, bufs):
        layer.buf = buf
    out, errors = [None] * world, [None] * world

    def run(r):
        try:
            x, ids, w = data[r]
            out[r] = V4MoE._forward_deepep(layers[r], bufs[r], x, ids, w)
        except Exception as exc:  # noqa: BLE001 - surfaced by the assertion below
            errors[r] = exc
            group.barrier.abort()

    threads = [threading.Thread(target=run, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    return data, out, counts, layers, errors


class TestExchange:
    @pytest.mark.parametrize("world", [2, 4])
    def test_every_rank_gets_the_full_layer(self, world):
        data, out, _, _, errors = _run(world, [5] * world, pad_rows=8)
        assert errors == [None] * world
        for (x, ids, w), y in zip(data, out):
            assert y.dtype == torch.float32 and y.shape == x.shape
            assert torch.isfinite(y).all(), "a stale capacity row leaked into the output"
            torch.testing.assert_close(y, _reference(x, ids, w), rtol=2e-2, atol=2e-2)

    @staticmethod
    def _fake_mxfp8(monkeypatch, fp8_values=False):
        """MXFP8 stand-in: the values pass through, as FP8 when ``fp8_values``. Each token gets one
        scale byte per 32 values, equal to 10 + its row index, so a scale row that travels with
        the wrong token shows."""
        rows_quantized = []

        def mxfp8_quantize(x, is_sf_swizzled_layout, alignment):
            assert is_sf_swizzled_layout is False
            rows_quantized.append(x.shape[0])
            sf = (10 + torch.arange(x.shape[0], dtype=torch.uint8)).repeat_interleave(x.shape[1] // 32)
            return (x.to(torch.float8_e4m3fn) if fp8_values else x.clone()), sf

        monkeypatch.setitem(sys.modules, "flashinfer", types.SimpleNamespace(mxfp8_quantize=mxfp8_quantize))
        return rows_quantized

    def test_blackwell_route_gets_global_ids_and_empty_slots(self, monkeypatch):
        self._fake_mxfp8(monkeypatch)
        data, out, _, layers, errors = _run(2, [4, 4], fi_local=True)
        assert errors == [None, None]
        for (x, ids, w), y in zip(data, out):
            torch.testing.assert_close(y, _reference(x, ids, w), rtol=2e-2, atol=2e-2)
        gids = layers[1].experts_stacked.fi_calls[0]
        assert gids.dtype == torch.int32
        own = (gids >= 4) & (gids < 8)
        assert bool(((gids == -1) | own).all()), "an empty slot must be -1, a full one a GLOBAL id"

    def test_blackwell_route_sends_fp8_and_quantizes_only_its_own_rows(self, monkeypatch):
        # BF16 on the wire doubled the bytes, and the receiver quantised every capacity row
        # (world x T_group) before the experts: step 3's gap on 4x B200, 2026-10-26.
        rows_quantized = self._fake_mxfp8(monkeypatch)
        data, out, _, layers, errors = _run(2, [3, 5], fi_local=True, pad_rows=6)
        assert errors == [None, None]
        assert sorted(rows_quantized) == [3, 5], "quantise once, the sender's own tokens"
        for layer, (x, ids, w), y in zip(layers, data, out):
            sent = layer.buf.calls[0]["x"]
            assert isinstance(sent, tuple), "the Blackwell route sends (FP8 data, scales)"
            assert sent[1].dtype == torch.int32 and sent[1].shape == (x.shape[0], _DIM // 128)
            xq, xsf = layer.experts_stacked.fi_inputs[0]
            assert xsf.dtype == torch.uint8 and xsf.shape == (xq.shape[0], _DIM // 32)
            torch.testing.assert_close(y, _reference(x, ids, w), rtol=2e-2, atol=2e-2)
        # Rank 0 receives rank 0's and rank 1's tokens: each received row carries its sender's
        # scale bytes (10 + the token's index on its sender).
        handle_origin = []
        for s, (x, ids, w) in enumerate(data):
            for t in range(x.shape[0]):
                if bool((ids[t] < 4).any()):
                    handle_origin.append(t)
        got = layers[0].experts_stacked.fi_inputs[0][1]
        want = torch.tensor(handle_origin, dtype=torch.uint8) + 10
        assert torch.equal(got[:len(want), 0], want)

    def test_hopper_route_sends_bf16(self):
        data, out, _, layers, errors = _run(2, [4, 4], fi_local=False)
        assert errors == [None, None]
        for layer in layers:
            sent = layer.buf.calls[0]["x"]
            assert not isinstance(sent, tuple) and sent.dtype == torch.bfloat16

    def test_an_empty_rank_sends_an_fp8_row_that_selects_nothing(self, monkeypatch):
        # Every rank sends the same format: the empty rank's dummy row is FP8 too.
        self._fake_mxfp8(monkeypatch, fp8_values=True)
        data, out, counts, layers, errors = _run(2, [0, 4], fi_local=True, pad_rows=4)
        assert errors == [None, None]
        sent = layers[0].buf.calls[0]["x"]
        assert isinstance(sent, tuple) and sent[0].dtype == torch.float8_e4m3fn
        assert sent[0].shape == (1, _DIM) and sent[1].shape == (1, _DIM // 128)
        x, ids, w = data[1]
        x8 = x.to(torch.float8_e4m3fn).float()
        torch.testing.assert_close(out[1], _reference(x8, ids, w), rtol=2e-2, atol=2e-2)
        per_expert = torch.bincount(ids.flatten(), minlength=_E).to(torch.int32)
        assert torch.equal(torch.cat(counts), per_expert)

    @pytest.mark.parametrize("sms", [0, 24])
    def test_the_dispatch_gets_the_attached_sm_count(self, sms):
        _, _, _, layers, errors = _run(2, [2, 2], sms=sms)
        assert errors == [None, None]
        assert [c["num_sms"] for layer in layers for c in layer.buf.calls] == [sms, sms]

    def test_counts_are_the_receive_side_of_the_gate_counter(self):
        # Ranks with different token counts pass the convoy's one agreed bound (T_group = 6).
        data, _, counts, _, errors = _run(2, [6, 3], pad_rows=6)
        assert errors == [None, None]
        allids = torch.cat([ids for _, ids, _ in data]).flatten()
        per_expert = torch.bincount(allids, minlength=_E).to(torch.int32)
        assert torch.equal(counts[0], per_expert[:4]) and torch.equal(counts[1], per_expert[4:])

    def test_a_rank_with_no_tokens_still_joins(self):
        data, out, counts, _, errors = _run(2, [0, 4], pad_rows=4)
        assert errors == [None, None]
        assert out[0].shape == (0, _DIM)
        x, ids, w = data[1]
        torch.testing.assert_close(out[1], _reference(x, ids, w), rtol=2e-2, atol=2e-2)
        per_expert = torch.bincount(ids.flatten(), minlength=_E).to(torch.int32)
        assert torch.equal(torch.cat(counts), per_expert), "the empty rank's -1 row must count nothing"

    def test_more_tokens_than_the_agreed_bound_is_refused(self):
        _, _, _, _, errors = _run(2, [5, 5], pad_rows=4)
        assert all(isinstance(e, (RuntimeError, threading.BrokenBarrierError)) for e in errors)
        assert any("T_group=4" in str(e) for e in errors)


class _Lockstep:
    def __init__(self, world):
        self.slots = [None] * world
        self.barrier = threading.Barrier(world)

    def exchange_for(self, rank):
        def exchange(ring):
            self.slots[rank] = ring.clone()
            self.barrier.wait()
            out = torch.stack(self.slots)
            self.barrier.wait()
            return out
        return exchange


class TestCounterFromTheDispatch:
    def test_moe_lb_equals_the_gate_counters(self):
        """Same routing, two ways: each rank records its own ids at the gate, or each rank gets
        its received slots from the dispatch. The group-wide numbers must agree."""
        world, steps, window = 2, 4, 2
        g = torch.Generator().manual_seed(3)
        script = [[torch.rand(int(torch.randint(1, 6, (), generator=g)), _E, generator=g).topk(_K, dim=1).indices
                   for _ in range(world)] for _ in range(steps)]
        loc = _E // world

        def run(mode):
            group, res = _Lockstep(world), [None] * world

            def rank_loop(r):
                s = ExpertLoadStats(n_layers=1, n_experts=_E, world=world, rank=r, window=window,
                                    max_slots=64, device="cpu", exchange=group.exchange_for(r))
                for step, ids_by_rank in enumerate(script):
                    s.begin_step(step % 2 == 1)
                    if mode == "gate":
                        s.record(0, ids_by_rank[r])
                    else:
                        got = torch.cat(ids_by_rank).flatten()
                        mine = got[(got >= r * loc) & (got < (r + 1) * loc)] - r * loc
                        s.recv_view(0).add_(torch.bincount(mine, minlength=loc).to(torch.int32))
                s.begin_step(False)
                res[r] = s.summary()

            threads = [threading.Thread(target=rank_loop, args=(r,)) for r in range(world)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=60)
            return res

        gate, dispatch = run("gate"), run("dispatch")
        for a, b in zip(gate, dispatch):
            assert a is not None and b is not None
            assert {k: v for k, v in a.items() if k != "rank"} == {k: v for k, v in b.items() if k != "rank"}
            assert a["steps"] == steps

    def test_recv_view_is_a_contiguous_slice_of_this_ranks_experts(self):
        s = ExpertLoadStats(n_layers=2, n_experts=_E, world=4, rank=2, window=1, max_slots=8,
                            device="cpu", exchange=lambda ring: ring.unsqueeze(0))
        v = s.recv_view(1)
        assert v.shape == (2,) and v.dtype == torch.int32 and v.is_contiguous()
        v += 7
        assert s.counts[1].tolist() == [0, 0, 0, 0, 7, 7, 0, 0]


class TestSelection:
    def test_off_unless_asked(self, monkeypatch):
        monkeypatch.delenv("TND_EP_A2A", raising=False)
        assert _ep_runner.deepep_requested(4) is False
        monkeypatch.setenv("TND_EP_A2A", "flashinfer")
        assert _ep_runner.deepep_requested(4) is False

    def test_one_rank_never_exchanges(self, monkeypatch):
        monkeypatch.setenv("TND_EP_A2A", "deepep")
        assert _ep_runner.deepep_requested(1) is False

    def test_asked_for_and_missing_is_an_error(self, monkeypatch):
        monkeypatch.setenv("TND_EP_A2A", "deepep")
        monkeypatch.setitem(sys.modules, "deep_ep", None)
        with pytest.raises(RuntimeError, match="TND_EP_A2A=deepep"):
            _ep_runner.deepep_requested(4)

    def test_flashinfer_is_not_chosen_when_deepep_is(self, monkeypatch):
        monkeypatch.setenv("TND_EP_A2A", "deepep")
        assert _ep_runner.a2a_requested(4) is False


def _make_moe(layer_id=0):
    return V4MoE(layer_id=layer_id, dim=_DIM, moe_inter_dim=_DIM, n_routed_experts=_E,
                 n_activated_experts=_K, vocab_size=32, num_hash_layers=0, dtype=torch.bfloat16,
                 packed_experts=True, stacked_experts=True)


class _ExpertStub(torch.nn.Module):
    def forward(self, x, ids, w):
        return x.float()


class TestNVLinkOnlyBuffer:
    """DeepEP refuses to build a buffer without NCCL GIN unless EP_DISABLE_GIN=1 (4x B200 vast container,
    2026-10-26). TND sets it when the whole group shares one NVLink domain, before the buffer is built."""

    def _build(self, monkeypatch, nvlink_domain, world=4, fp8=False):
        seen = {"order": []}

        class _EPBuffer:
            num_bytes = 1 << 30

            def __init__(self, group, **kw):
                seen["gin_off"] = os.environ.get("EP_DISABLE_GIN")
                seen["kw"] = kw
                seen["order"].append("buffer")

        def domain(group):
            seen["order"].append("domain")
            return (1, nvlink_domain)

        import torch.distributed as dist
        monkeypatch.setattr(dist, "all_reduce", lambda t, group=None: seen["order"].append("all_reduce"))
        fake = types.SimpleNamespace(EPBuffer=_EPBuffer, get_physical_domain_size=domain)
        monkeypatch.setitem(sys.modules, "deep_ep", fake)
        monkeypatch.setattr(_ep_runner, "_init_nccl_group", lambda world, rank: "group")
        monkeypatch.setattr(_ep_runner, "_DEEPEP_KEEP", [])
        _ep_runner.make_moe_deepep(world, 0, 6, 5120, 2176, fp8=fp8)
        return seen

    def test_the_communicator_exists_before_deepep_reads_it(self, monkeypatch):
        # Read before the first collective, the NCCL communicator is null and DeepEP segfaults
        # in ncclTeamWorld (4x B200, 2026-10-26).
        monkeypatch.delenv("EP_DISABLE_GIN", raising=False)
        order = self._build(monkeypatch, nvlink_domain=8)["order"]
        assert order.index("all_reduce") < order.index("domain") < order.index("buffer")

    def test_one_nvlink_domain_turns_gin_off(self, monkeypatch):
        monkeypatch.delenv("EP_DISABLE_GIN", raising=False)
        seen = self._build(monkeypatch, nvlink_domain=8, world=8)
        assert seen["gin_off"] == "1"
        # TND issues the exchange on the compute stream and waits for it: there is no compute to
        # overlap, so DeepEP may take every SM its bandwidth model asks for (at least 64).
        assert seen["kw"] == dict(num_max_tokens_per_rank=2176, hidden=5120, num_topk=6,
                                  use_fp8_dispatch=False, prefer_overlap_with_compute=False,
                                  explicitly_destroy=True)

    def test_the_fp8_route_sizes_the_buffer_for_fp8(self, monkeypatch):
        monkeypatch.delenv("EP_DISABLE_GIN", raising=False)
        assert self._build(monkeypatch, nvlink_domain=8, fp8=True)["kw"]["use_fp8_dispatch"] is True

    def test_a_group_across_machines_keeps_gin(self, monkeypatch):
        monkeypatch.delenv("EP_DISABLE_GIN", raising=False)
        assert self._build(monkeypatch, nvlink_domain=4, world=8)["gin_off"] is None

    def test_an_operators_setting_wins(self, monkeypatch):
        monkeypatch.setenv("EP_DISABLE_GIN", "0")
        assert self._build(monkeypatch, nvlink_domain=8, world=4)["gin_off"] == "0"


class TestAttachTheBuffer:
    def _attach(self, monkeypatch, routes, env=None):
        made = []
        self.buf = types.SimpleNamespace(get_theoretical_num_sms=lambda num_experts, num_topk: 64)
        monkeypatch.setattr(_ep_runner, "make_moe_deepep",
                            lambda world, rank, top_k, hidden, max_tokens, fp8=False:
                            made.append(fp8) or self.buf)
        if env is None:
            monkeypatch.delenv("TND_DEEPEP_SMS", raising=False)
        else:
            monkeypatch.setenv("TND_DEEPEP_SMS", env)
        layers = []
        for fi in routes:
            m = types.SimpleNamespace(_ep_deepep=None, _ep_deepep_sms=0, n_routed_experts=_E,
                                      gate=types.SimpleNamespace(weight=torch.zeros(1)))
            m._deepep_fi_local = lambda device, fi=fi: fi
            layers.append(m)
        _ep_runner.attach_moe_deepep(layers, 4, 0, 6, 5120, 2176)
        return made, layers

    def test_blackwell_layers_get_an_fp8_buffer(self, monkeypatch):
        made, layers = self._attach(monkeypatch, [True, True])
        assert made == [True]
        assert all(m._ep_deepep is self.buf and m._ep_deepep_sms == 0 for m in layers)

    def test_a_model_without_v4_moe_layers_is_refused(self, monkeypatch):
        with pytest.raises(RuntimeError, match="V4/V4.1 MoE layers only"):
            self._attach(monkeypatch, [])

    def test_hopper_layers_get_a_bf16_buffer(self, monkeypatch):
        assert self._attach(monkeypatch, [False, False])[0] == [False]

    def test_a_model_with_both_routes_is_refused(self, monkeypatch):
        with pytest.raises(RuntimeError, match="one format"):
            self._attach(monkeypatch, [True, False])

    def test_an_operators_sm_count_reaches_every_layer(self, monkeypatch):
        _, layers = self._attach(monkeypatch, [True, True], env="24")
        assert [m._ep_deepep_sms for m in layers] == [24, 24]

    @pytest.mark.parametrize("bad", ["-2", "7", "many"])
    def test_a_bad_sm_count_is_refused(self, monkeypatch, bad):
        with pytest.raises(ValueError, match="TND_DEEPEP_SMS"):
            self._attach(monkeypatch, [True], env=bad)


class TestAttachAndTeardown:
    def test_the_counter_hands_each_layer_its_slice(self, monkeypatch):
        monkeypatch.setenv("TND_EP_LOAD_STATS", "1")
        monkeypatch.delenv("TND_EP_LOAD_WINDOW", raising=False)
        stack = torch.nn.ModuleList([_make_moe(i) for i in range(2)])
        for m in stack:
            m._ep_deepep = object()
        dispatcher = types.SimpleNamespace(world_size=lambda: 2, rank=lambda: 1, capacity=lambda: 64)
        stats = _ep_runner.maybe_attach_expert_load(
            stack, dispatcher, exchange=lambda t: torch.stack([t, t]))
        assert stats is not None
        for i, m in enumerate(stack):
            assert m._expert_load is stats
            assert m._ep_deepep_counts.data_ptr() == stats.counts[i, 4:8].data_ptr()
            assert m._ep_deepep_counts.shape == (4,)

    def test_the_gate_does_not_record_when_the_dispatch_counts(self):
        moe = _make_moe()
        moe.experts_stacked = _ExpertStub()

        def refuse(layer, indices):
            raise AssertionError("the gate recorded although DeepEP's dispatch counts this layer")

        moe._expert_load = types.SimpleNamespace(record=refuse)
        moe._ep_deepep_counts = torch.zeros(_E, dtype=torch.int32)
        moe(torch.randn(2, _DIM, dtype=torch.bfloat16))

    def test_teardown_destroys_the_buffer_after_detaching(self, monkeypatch):
        destroyed = []
        buf = types.SimpleNamespace(destroy=lambda: destroyed.append(True))
        monkeypatch.setattr(_ep_runner, "_DEEPEP_KEEP", [buf])
        layer = types.SimpleNamespace(_ep_deepep=buf, _ep_deepep_counts=torch.zeros(2))
        model = types.SimpleNamespace()
        monkeypatch.setattr(_ep_runner, "_moe_modules", lambda m: [layer])
        runner = types.SimpleNamespace(_ep_dispatcher=object(), model=model)
        _ep_runner.teardown_ep_dispatcher(runner)
        assert destroyed == [True]
        assert layer._ep_deepep is None and layer._ep_deepep_counts is None
        assert _ep_runner._DEEPEP_KEEP == []
