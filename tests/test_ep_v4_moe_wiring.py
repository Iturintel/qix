"""EP on DeepSeek-V4's MoE layer — the wiring contract (CPU-only).

Step A1 of the multi-GPU H200 V4-Flash design:
``V4MoE`` gains the surface ``_ep_runner._moe_modules()`` probes for and routes
its routed-expert call through ``ep_dispatch``/``ep_combine``.

Everything here runs on CPU with a faithful EP=1 model of the two ops, because
the property that A1 can get wrong is a COMPOSITION, not a kernel:

  * the dispatcher's ids are LOCAL, the gate's are GLOBAL;
  * the packet is one expert per row (S=1), not top_k per row;
  * and the routing weight must be applied EXACTLY ONCE. ``ep_combine``'s
    reverse scatter-add applies it (``ep_dispatcher.cpp:374``), so the grouped
    GEMM must not -- ``fused_experts_slots`` states the same rule for the
    DeepSeek path: "applying it in both places would square the weights".

The squaring bug is the one that would survive a smoke test: output stays
finite, shaped right, and merely wrong. ``test_ep1_matches_the_non_ep_path``
is the test that catches it.

The real MXFP4 grouped kernel is covered by the V4 battery and by the GPU
parity gate; it is stubbed here so a composition failure cannot hide behind
kernel tolerance.
"""
from __future__ import annotations

import os
import sys

import pytest

_HERE = os.path.dirname(__file__)
_PYTHON_DIR = os.path.join(_HERE, "..", "python")
_BUILD_DIR = os.environ.get("TND_BUILD_DIR", os.path.join(_HERE, "..", "build"))
sys.path.insert(0, _PYTHON_DIR)
if os.path.isdir(_BUILD_DIR):
    sys.path.insert(0, _BUILD_DIR)

torch = pytest.importorskip("torch")

from tnd import _ep_runner  # noqa: E402

_DIM, _INTER, _E, _K = 64, 64, 8, 2


def _make_moe(**kw):
    """A stacked V4MoE with V4-Flash's shape at toy scale."""
    from tnd.models.deepseek_v4_moe import V4MoE
    params = dict(
        layer_id=5, dim=_DIM, moe_inter_dim=_INTER, n_routed_experts=_E,
        n_activated_experts=_K, vocab_size=32, num_hash_layers=0,
        dtype=torch.bfloat16, packed_experts=True, stacked_experts=True,
    )
    params.update(kw)
    return V4MoE(**params)


class _ExpertStub(torch.nn.Module):
    """Deterministic stand-in for ``V4StackedExperts``, same contract.

    ``forward(x[T,dim], ids[T,S], w[T,S]) -> [T,dim]``: a per-expert affine map
    summed over slots with the routing weight. Distinct per expert id, so a
    wrong id shows up as a wrong number rather than as noise.

    An ``nn.Module`` because ``experts_stacked`` is a registered submodule and
    torch refuses a plain object there.
    """

    def __init__(self, n_experts=_E):
        super().__init__()
        self.n_experts = n_experts
        self.calls = []

    def forward(self, x, ids, w):
        self.calls.append((x.clone(), ids.clone(), w.clone()))
        x32 = x.float()
        # [T, S, dim]: expert e scales by (e + 1); out-of-range ids (the
        # dispatcher's padding sentinel) contribute zero, as the real kernel
        # does for an id >= n_experts.
        per_slot = torch.stack([
            torch.where(
                (ids[:, s] < self.n_experts).unsqueeze(-1),
                x32 * (ids[:, s].float() + 1.0).unsqueeze(-1),
                torch.zeros_like(x32),
            )
            for s in range(ids.shape[1])
        ], dim=1)
        return (per_slot * w.unsqueeze(-1).float()).sum(dim=1)


class _Ep1Ops:
    """A faithful EP=1 model of ``ep_dispatch``/``ep_combine``.

    Mirrors the real contract from ``csrc/distributed/ep_dispatcher.h``:
    dispatch packs the (token, slot) pairs into one row each, STABLY SORTED BY
    EXPERT (so a combine that forgot the permutation is caught), hands back
    local ids and the per-slot weight; combine applies that weight once and
    scatter-adds back in original token order.
    """

    def __init__(self):
        self.perm = None
        self.n_tokens = None
        self.weights = None
        self.combine_inputs = []

    def ep_dispatch(self, dispatcher, hidden, topk_ids, topk_w):
        assert hidden.dtype == torch.bfloat16, "op contract: hidden is bf16"
        assert topk_ids.dtype == torch.int32, "op contract: ids are int32"
        assert topk_w.dtype == torch.float32, "op contract: weights are fp32"
        assert hidden.is_contiguous() and topk_ids.is_contiguous()
        T, k = topk_ids.shape
        self.n_tokens = T
        flat_ids = topk_ids.reshape(-1)
        flat_w = topk_w.reshape(-1)
        self.perm = torch.argsort(flat_ids.long(), stable=True)
        self.weights = flat_w[self.perm]
        rows = hidden.repeat_interleave(k, dim=0)[self.perm]
        return rows, self.weights.clone(), flat_ids[self.perm].to(torch.int32)

    def ep_combine(self, dispatcher, packet_out):
        assert packet_out.dtype == torch.bfloat16, "op contract: packet is bf16"
        assert packet_out.is_contiguous()
        self.combine_inputs.append(packet_out.clone())
        k = self.perm.numel() // self.n_tokens
        weighted = packet_out.float() * self.weights.unsqueeze(-1)
        unpermuted = torch.empty_like(weighted)
        unpermuted[self.perm] = weighted
        out = unpermuted.reshape(self.n_tokens, k, -1).sum(dim=1)
        return out.to(torch.bfloat16)


@pytest.fixture
def ep1(monkeypatch):
    from tnd import _ep_ops
    ops = _Ep1Ops()
    monkeypatch.setattr(_ep_ops, "ep_dispatch", ops.ep_dispatch)
    monkeypatch.setattr(_ep_ops, "ep_combine", ops.ep_combine)
    return ops


# ----------------------------------------------------------------------
# The probe surface
# ----------------------------------------------------------------------
class TestProbeSurface:
    def test_moe_modules_finds_a_v4_layer(self):
        """The whole point of A1: before it, ``_moe_modules`` returned [] on a
        V4 model and ``maybe_attach_ep_dispatcher`` raised 'no sparse MoE
        layers'."""
        moe = _make_moe()
        assert _ep_runner._moe_modules(moe) == [moe]

    def test_aliases_carry_the_real_dims(self):
        moe = _make_moe()
        assert moe.n_routed == moe.n_routed_experts == _E
        assert moe.top_k == moe.gate.topk == _K
        assert moe.hidden_size == moe.dim == _DIM

    def test_top_k_tracks_the_gate(self):
        """``ep_dispatch`` hard-checks ``topk_ids.size(1) == top_k``, so the
        alias must follow the gate rather than a stored copy."""
        moe = _make_moe(n_activated_experts=4)
        assert moe.top_k == 4

    def test_attach_is_the_only_writer(self):
        moe = _make_moe()
        assert moe._ep_dispatcher is None
        sentinel = object()
        moe.attach_ep_dispatcher(sentinel)
        assert moe._ep_dispatcher is sentinel

    def test_runner_attaches_to_every_layer(self, monkeypatch):
        monkeypatch.setenv("TND_EP_WORLD_SIZE", "1")
        monkeypatch.setenv("TND_EP_RANK", "0")
        import torch.nn as nn
        stack = nn.ModuleList([_make_moe(layer_id=i) for i in range(3)])
        sentinel = object()
        got = _ep_runner.maybe_attach_ep_dispatcher(
            stack, max_batch_size=8, max_num_batched_tokens=64,
            make_dispatcher=lambda **kw: sentinel,
        )
        assert got is sentinel
        assert [m._ep_dispatcher for m in stack] == [sentinel] * 3


# ----------------------------------------------------------------------
# The composition
# ----------------------------------------------------------------------
class TestEpComposition:
    def test_ep1_matches_the_non_ep_path(self, ep1):
        """EP=1 through the ops == the direct grouped call.

        This is the parity rig's CPU ancestor and the test that catches a
        squared routing weight: with the weight applied in both the GEMM and
        the combine, every routed contribution is scaled by w^2 and this
        assertion fails while the output stays finite and correctly shaped.
        """
        torch.manual_seed(0)
        moe = _make_moe()
        moe.experts_stacked = _ExpertStub()
        x = torch.randn(5, _DIM, dtype=torch.bfloat16)

        reference = moe(x)
        assert ep1.combine_inputs == []          # the non-EP path ran

        moe.attach_ep_dispatcher(object())
        moe._ep_force_exchange = True     # the loopback rig: run the exchange at EP=1
        got = moe(x)

        assert len(ep1.combine_inputs) == 1      # the EP path ran
        torch.testing.assert_close(got.float(), reference.float(),
                                   rtol=2e-2, atol=2e-2)

    def test_the_gemm_is_fed_ones_not_the_routing_weight(self, ep1):
        """``ep_combine`` owns the weight. If the GEMM is also handed
        ``recv_w`` the weights are squared -- the exact trap
        ``fused_experts_slots`` documents for the DeepSeek path."""
        torch.manual_seed(0)
        moe = _make_moe()
        stub = _ExpertStub()
        moe.experts_stacked = stub
        moe.attach_ep_dispatcher(object())
        moe._ep_force_exchange = True     # the loopback rig: run the exchange at EP=1
        moe(torch.randn(4, _DIM, dtype=torch.bfloat16))

        assert len(stub.calls) == 1
        _, ids, w = stub.calls[0]
        assert torch.equal(w, torch.ones_like(w)), \
            "the grouped GEMM must run unweighted; ep_combine applies recv_w"
        assert ids.shape[1] == 1, "the packet carries one expert per row (S=1)"

    def test_packet_rows_are_the_token_slot_pairs(self, ep1):
        torch.manual_seed(0)
        moe = _make_moe()
        stub = _ExpertStub()
        moe.experts_stacked = stub
        moe.attach_ep_dispatcher(object())
        moe._ep_force_exchange = True     # the loopback rig: run the exchange at EP=1
        n_tokens = 6
        moe(torch.randn(n_tokens, _DIM, dtype=torch.bfloat16))
        packet_x, ids, _ = stub.calls[0]
        assert packet_x.shape[0] == n_tokens * _K == ids.shape[0]

    def test_shared_expert_still_runs_on_the_ep_path(self, ep1):
        """The shared expert is replicated and unrouted; EP must not drop it."""
        torch.manual_seed(0)
        moe = _make_moe()
        moe.experts_stacked = _ExpertStub()
        moe.attach_ep_dispatcher(object())
        moe._ep_force_exchange = True     # the loopback rig: run the exchange at EP=1
        x = torch.randn(3, _DIM, dtype=torch.bfloat16)

        with_shared = moe(x)

        class _Zero(torch.nn.Module):
            def forward(self, _x):
                return torch.zeros_like(_x, dtype=torch.float32)

        moe.shared_experts = _Zero()
        without_shared = moe(x)
        assert not torch.equal(with_shared.float(), without_shared.float())


# ----------------------------------------------------------------------
# A partial shard never runs (EP rule 3)
# ----------------------------------------------------------------------

    def test_world_one_runs_the_experts_in_place(self, ep1):
        """At EP=1 the rank holds every expert, so serving never exchanges:
        no dispatch, no combine, and the grouped call is the non-EP call --
        the routing weights and all k slots per row, bit-identical output."""
        torch.manual_seed(0)
        moe = _make_moe()
        stub = _ExpertStub()
        moe.experts_stacked = stub
        x = torch.randn(5, _DIM, dtype=torch.bfloat16)
        reference = moe(x)
        moe.attach_ep_dispatcher(object())
        moe._ep_pad_rows = 16                    # the lockstep pad sizes only the exchange
        got = moe(x)
        assert ep1.combine_inputs == [] and ep1.perm is None, "no exchange at EP=1"
        _, ids, w = stub.calls[-1]
        assert ids.shape == (5, _K) and not torch.equal(w, torch.ones_like(w))
        assert torch.equal(got, reference)

    def test_world_one_dummy_forward_is_empty(self, ep1):
        """A dummy forward (zero rows) at EP=1 issues nothing and returns
        zero rows."""
        moe = _make_moe()
        moe.experts_stacked = _ExpertStub()
        moe.attach_ep_dispatcher(object())
        out = moe._forward_ep(object(), torch.zeros(0, _DIM, dtype=torch.bfloat16),
                              torch.zeros(0, _K, dtype=torch.int32),
                              torch.zeros(0, _K, dtype=torch.float32))
        assert out.shape == (0, _DIM) and ep1.perm is None


class TestPartialShardRefusal:
    def test_sharded_env_without_a_dispatcher_aborts(self, monkeypatch):
        monkeypatch.setenv("TND_EP_WORLD_SIZE", "2")
        monkeypatch.setenv("TND_EP_RANK", "0")
        moe = _make_moe()
        assert moe.ep_world == 2 and moe.n_routed_local == _E // 2
        with pytest.raises(RuntimeError, match="no EpDispatcher is attached"):
            moe(torch.randn(2, _DIM, dtype=torch.bfloat16))

    def test_buffers_are_sized_to_the_local_shard(self, monkeypatch):
        """A2: the stacked buffers hold E/N, and the gate still scores all E."""
        monkeypatch.setenv("TND_EP_WORLD_SIZE", "2")
        monkeypatch.setenv("TND_EP_RANK", "1")
        moe = _make_moe()
        assert moe.experts_stacked.n_experts == _E // 2
        assert moe.n_routed_experts == _E            # routing stays global
        assert moe.gate.weight.shape[0] == _E
        assert moe.ep_expert_offset == _E // 2

    def test_a_shard_mismatch_still_aborts(self, monkeypatch, ep1):
        """The guard A2 unlocked must still fire if the two ever disagree.

        A loader that filled globally-sized buffers while the env shards would
        hand global storage to local ids -- the 'fluent, wrong output' failure.
        Forced here, because A2 makes it unreachable by construction.
        """
        monkeypatch.setenv("TND_EP_WORLD_SIZE", "2")
        monkeypatch.setenv("TND_EP_RANK", "0")
        moe = _make_moe()
        moe.experts_stacked.n_experts = _E           # as if A2 had not run
        moe.attach_ep_dispatcher(object())
        with pytest.raises(RuntimeError, match="A2"):
            moe(torch.randn(2, _DIM, dtype=torch.bfloat16))

    def test_per_expert_path_refuses_a_shard(self, monkeypatch):
        """The ModuleList indexes by GLOBAL id and has no shard notion."""
        monkeypatch.setenv("TND_EP_WORLD_SIZE", "2")
        monkeypatch.setenv("TND_EP_RANK", "0")
        with pytest.raises(RuntimeError, match="requires the stacked expert path"):
            _make_moe(packed_experts=False, stacked_experts=False)

    def test_world_one_is_todays_behaviour(self, monkeypatch):
        monkeypatch.delenv("TND_EP_WORLD_SIZE", raising=False)
        moe = _make_moe()
        assert (moe.ep_world, moe.ep_rank, moe.n_routed_local) == (1, 0, _E)
        assert moe._ep_dispatcher is None
        moe(torch.randn(2, _DIM, dtype=torch.bfloat16))   # unchanged path
