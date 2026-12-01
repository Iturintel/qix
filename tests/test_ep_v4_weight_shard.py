"""A2 — ``load_v4_weights`` fills only the experts this rank owns (CPU-only).

Step A2 of the multi-GPU H200 V4-Flash design.

The property under test is not "it skipped some tensors". It is:

    the union of what the N ranks load == what one rank loads at world 1,
    with each global expert landing in exactly one rank at the right local slot.

That is `test_the_ranks_partition_the_checkpoint`, and it is the one that would
catch an off-by-one in the shard range -- the failure mode
``load_v4_weights_for_model``'s own docstring records, where unfilled experts
hold uninitialised memory and the model serves fluent nothing rather than
raising.

``safetensors`` is not installed on every dev box, so it is injected through
``monkeypatch.setitem(sys.modules, ...)`` -- restored after each test, so no
stub survives into a later module.
"""
from __future__ import annotations

import json
import os
import sys
import types

import pytest

_HERE = os.path.dirname(__file__)
_PYTHON_DIR = os.path.join(_HERE, "..", "python")
_BUILD_DIR = os.environ.get("TND_BUILD_DIR", os.path.join(_HERE, "..", "build"))
sys.path.insert(0, _PYTHON_DIR)
if os.path.isdir(_BUILD_DIR):
    sys.path.insert(0, _BUILD_DIR)

torch = pytest.importorskip("torch")

_DIM, _INTER, _E, _K = 64, 64, 8, 2
_WHICH = ("w1", "w2", "w3")


def _make_stack():
    """A one-block stand-in for ``V4LayerStack``: what the loader actually reads."""
    import torch.nn as nn
    from tnd.models.deepseek_v4_moe import V4MoE

    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.ffn = V4MoE(
                layer_id=0, dim=_DIM, moe_inter_dim=_INTER, n_routed_experts=_E,
                n_activated_experts=_K, vocab_size=32, num_hash_layers=0,
                dtype=torch.bfloat16, packed_experts=True, stacked_experts=True,
            )

    class _Stack(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([_Block()])

    return _Stack()


def _slot_shapes(se, which):
    """The (packed, scale) shapes one checkpoint expert weight must have."""
    buf, lo, hi = se.rows_for(which)
    return (tuple(getattr(se, f"{buf}_packed")[0, lo:hi].shape),
            tuple(getattr(se, f"{buf}_scale")[0, lo:hi].shape))


def _stamp(expert: int, which: str, shape) -> torch.Tensor:
    """Bytes that name their GLOBAL expert, so a mis-shard is a wrong value."""
    val = (expert * 8 + _WHICH.index(which) + 1) % 251
    return torch.full(shape, val, dtype=torch.uint8)


@pytest.fixture
def ckpt(tmp_path):
    """An index + a fake ``safe_open`` over E experts x 3 weights x {weight, scale}."""
    stack_probe = _make_stack()
    se = stack_probe.blocks[0].ffn.experts_stacked
    shapes = {w: _slot_shapes(se, w) for w in _WHICH}

    tensors = {}
    weight_map = {}
    for e in range(_E):
        for w in _WHICH:
            base = f"layers.0.ffn.experts.{e}.{w}"
            p_shape, s_shape = shapes[w]
            tensors[f"{base}.weight"] = _stamp(e, w, p_shape)
            tensors[f"{base}.scale"] = _stamp(e, w, s_shape)
            weight_map[f"{base}.weight"] = "shard-0.safetensors"
            weight_map[f"{base}.scale"] = "shard-0.safetensors"

    index_path = tmp_path / "model.safetensors.index.json"
    index_path.write_text(json.dumps({"weight_map": weight_map}))
    return {"index": str(index_path), "dir": str(tmp_path), "tensors": tensors,
            "shapes": shapes}


@pytest.fixture
def fake_safetensors(monkeypatch, ckpt):
    """Inject ``safetensors.safe_open``, counting every tensor actually read."""
    reads = []

    class _Reader:
        def get_tensor(self, key):
            reads.append(key)
            return ckpt["tensors"][key]

    mod = types.ModuleType("safetensors")
    mod.safe_open = lambda *a, **kw: _Reader()
    monkeypatch.setitem(sys.modules, "safetensors", mod)
    return reads


def _load(stack, ckpt):
    from tnd.models.deepseek_v4_weights import load_v4_weights
    return load_v4_weights(stack, ckpt["index"], ckpt["dir"],
                           dtype=torch.bfloat16)


def _shard_env(monkeypatch, world, rank):
    monkeypatch.setenv("TND_EP_WORLD_SIZE", str(world))
    monkeypatch.setenv("TND_EP_RANK", str(rank))


class TestWorldOneIsUnchanged:
    def test_every_expert_is_filled_and_nothing_is_skipped(
            self, monkeypatch, ckpt, fake_safetensors):
        monkeypatch.delenv("TND_EP_WORLD_SIZE", raising=False)
        stack = _make_stack()
        rep = _load(stack, ckpt)
        assert rep["ep_skipped_experts"] == 0
        assert rep["expert_slice_gaps"] == []
        assert not [k for k in rep["unfilled"] if "experts_stacked" in k]
        assert rep["errors"] == []


class TestShardedLoad:
    @pytest.mark.parametrize("rank", [0, 1])
    def test_only_this_rank_s_experts_are_read(
            self, monkeypatch, ckpt, fake_safetensors, rank):
        _shard_env(monkeypatch, 2, rank)
        stack = _make_stack()
        rep = _load(stack, ckpt)

        n_local = _E // 2
        owned = range(rank * n_local, (rank + 1) * n_local)
        # 3 weights x {weight, scale} per foreign expert, passed over.
        assert rep["ep_skipped_experts"] == (_E - n_local) * len(_WHICH)
        assert rep["expert_slice_gaps"] == []
        assert not [k for k in rep["unfilled"] if "experts_stacked" in k]

        # The skip happens BEFORE the read: no foreign tensor was materialised.
        read_experts = {
            int(k.split(".experts.")[1].split(".")[0]) for k in fake_safetensors
        }
        assert read_experts == set(owned)

    def test_the_ranks_partition_the_checkpoint(
            self, monkeypatch, ckpt, fake_safetensors):
        """Union of the shards == the world-1 load, slot for slot.

        An off-by-one in the range shows up here as either a missing expert
        (uninitialised memory at serve time) or a duplicated one.
        """
        monkeypatch.delenv("TND_EP_WORLD_SIZE", raising=False)
        whole = _make_stack()
        _load(whole, ckpt)
        ref = whole.blocks[0].ffn.experts_stacked

        n_local = _E // 2
        for rank in (0, 1):
            _shard_env(monkeypatch, 2, rank)
            part = _make_stack()
            _load(part, ckpt)
            se = part.blocks[0].ffn.experts_stacked
            assert se.n_experts == n_local
            for local in range(n_local):
                glob = rank * n_local + local
                for buf in ("w13_packed", "w13_scale", "w2_packed", "w2_scale"):
                    torch.testing.assert_close(
                        getattr(se, buf)[local], getattr(ref, buf)[glob],
                        rtol=0, atol=0,
                        msg=f"rank {rank} local {local} != global {glob} in {buf}",
                    )

    def test_a_rank_does_not_hold_another_rank_s_expert(
            self, monkeypatch, ckpt, fake_safetensors):
        """Rank 1's slot 0 is global expert 4, not global expert 0."""
        monkeypatch.delenv("TND_EP_WORLD_SIZE", raising=False)
        whole = _make_stack()
        _load(whole, ckpt)
        ref = whole.blocks[0].ffn.experts_stacked

        _shard_env(monkeypatch, 2, 1)
        part = _make_stack()
        _load(part, ckpt)
        se = part.blocks[0].ffn.experts_stacked
        assert not torch.equal(se.w13_packed[0], ref.w13_packed[0])
        assert torch.equal(se.w13_packed[0], ref.w13_packed[_E // 2])

    def test_four_ranks_also_partition(
            self, monkeypatch, ckpt, fake_safetensors):
        """EP4 is the plan's 4xH200 shape; E=8 over 4 ranks is 2 each."""
        seen = []
        for rank in range(4):
            _shard_env(monkeypatch, 4, rank)
            stack = _make_stack()
            rep = _load(stack, ckpt)
            assert stack.blocks[0].ffn.experts_stacked.n_experts == 2
            assert rep["expert_slice_gaps"] == []
            seen.extend(
                int(k.split(".experts.")[1].split(".")[0])
                for k in fake_safetensors
            )
            fake_safetensors.clear()
        assert sorted(set(seen)) == list(range(_E))
        assert len(seen) == _E * len(_WHICH) * 2   # weight + scale, once each
