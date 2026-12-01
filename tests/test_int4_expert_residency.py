"""int4 expert stacks are assembled packed, transcoded, and TP-sliced correctly.

The whole reason this class exists is that Kimi's routed experts do not fit as
bf16 — 472 GiB packed against 1.89 TiB dequantized, on a 1.13-1.44 TiB node. So
the first thing asserted here is the thing that would silently undo it: the
resident buffers are int32/bf16 of packed extent, and nothing in the path
materializes a dense expert.

The second is the encoding. compressed-tensors stores ``q + 8``; TND's W4A16
kernels read two's complement. Both are "a nibble", both load, and a checkpoint
read with the wrong one produces fluent, wrong tokens. ``_write`` transcodes, so
these tests read the stacks back with ``biased=False`` and compare against the
original signed values.

The third is TP. ``down`` shards the input dim, which is both packed 8-to-a-word
and grouped 32-to-a-scale, so the element extent has to become word and group
offsets. An extent that splits a group has no correct slice and must refuse.

Torch on CPU; the model is a duck-typed stand-in for ``DeepseekMoE`` built on
the meta device exactly as the loader sees it.
"""
from __future__ import annotations

import math
import os
import sys
import unittest

import torch
import torch.nn as nn

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "..", "python"))

from tnd.quant.compressed_tensors import (  # noqa: E402
    PackQuantizedConfig,
    dequantize_group_symmetric,
    unpack_int4_from_int32,
)
from tnd.kernels.int4_moe_quant import Int4ExpertResidency  # noqa: E402

GROUP = 32


def _qcfg(group_size: int = GROUP) -> PackQuantizedConfig:
    return PackQuantizedConfig(
        num_bits=4, group_size=group_size, symmetric=True,
        strategy="group", ignore=(),
    )


def _reference_pack(value: torch.Tensor, num_bits: int = 4, packed_dim: int = 1):
    """Literal transcription of upstream ``pack_to_int32``. Do not optimise."""
    offset = 1 << (num_bits - 1)
    value = value.to(torch.int32) + offset
    if packed_dim == 0:
        value = value.transpose(0, 1)
    rows, cols = value.shape
    packed_cols = math.ceil(cols * num_bits / 32)
    padded_cols = math.ceil(cols / 32) * 32
    if padded_cols > cols:
        value = torch.nn.functional.pad(value, (0, padded_cols - cols))
    num_groups = padded_cols // 32
    rows_g = rows * num_groups
    value_g = value.reshape(rows_g, 32)
    output_g = torch.zeros(rows_g, num_bits, dtype=torch.int32)
    elem_i = torch.arange(32, dtype=torch.int32)
    bit_starts = elem_i * num_bits
    word_idx = (bit_starts // 32).long()
    bit_offset = bit_starts % 32
    output_g.scatter_add_(
        1, word_idx.unsqueeze(0).expand(rows_g, -1),
        value_g << bit_offset.unsqueeze(0),
    )
    out = output_g.view(rows, num_groups * num_bits)[:, :packed_cols]
    return out.transpose(0, 1) if packed_dim == 0 else out


class _Expert(nn.Module):
    """Meta-device husk with the two fused projections the loader builds."""

    def __init__(self, two_i: int, k: int, i: int):
        super().__init__()
        with torch.device("meta"):
            self.gate_up_proj = nn.Linear(k, two_i, bias=False)
            self.down_proj = nn.Linear(i, k, bias=False)


class _Moe(nn.Module):
    def __init__(self, n_local: int, two_i: int, k: int, i: int):
        super().__init__()
        self.n_routed_local = n_local
        self.experts = nn.ModuleList(
            [_Expert(two_i, k, i) for _ in range(n_local)]
        )


class _Model(nn.Module):
    def __init__(self, moe: _Moe, name: str = "layers.0.mlp"):
        super().__init__()
        # named_modules() yields the MoE at "layers.0.mlp", reproducing the
        # real path shape the residency keys its records on.
        self.layers = nn.ModuleList([nn.Module()])
        self.layers[0].mlp = moe


class _TP:
    def __init__(self, rank: int, world: int):
        self.rank = rank
        self.world = world


def _fragment(rows: int, cols: int, seed: int, group: int = GROUP):
    """One expert projection: signed values, packed payload, scale grid."""
    g = torch.Generator().manual_seed(seed)
    q = torch.randint(-8, 8, (rows, cols), generator=g, dtype=torch.int8)
    packed = _reference_pack(q, 4, packed_dim=1)
    scale = (
        torch.rand(rows, cols // group, generator=g, dtype=torch.float32) + 0.5
    ).to(torch.bfloat16)
    return q, packed, scale


class TestBuild(unittest.TestCase):
    """Stacks are allocated packed. This is the memory argument, asserted."""

    def setUp(self):
        self.two_i, self.k, self.i, self.e = 128, 256, 64, 3
        self.moe = _Moe(self.e, self.two_i, self.k, self.i)
        self.res = Int4ExpertResidency(
            _Model(self.moe), "cpu", _qcfg(), tp=None
        )

    def test_packed_shapes_and_dtypes(self):
        self.assertEqual(
            tuple(self.moe.w1_packed.shape), (self.e, self.two_i, self.k // 8)
        )
        self.assertEqual(
            tuple(self.moe.w1_scale.shape), (self.e, self.two_i, self.k // GROUP)
        )
        self.assertEqual(
            tuple(self.moe.w2_packed.shape), (self.e, self.k, self.i // 8)
        )
        self.assertEqual(
            tuple(self.moe.w2_scale.shape), (self.e, self.k, self.i // GROUP)
        )
        self.assertIs(self.moe.w1_packed.dtype, torch.int32)
        self.assertIs(self.moe.w2_packed.dtype, torch.int32)
        self.assertIs(self.moe.w1_scale.dtype, torch.bfloat16)

    def test_resident_footprint_is_far_below_bf16(self):
        """The 4x that makes the model fit at all."""
        dense = 2 * self.e * (self.two_i * self.k + self.k * self.i)
        packed = (
            4 * (self.moe.w1_packed.numel() + self.moe.w2_packed.numel())
            + 2 * (self.moe.w1_scale.numel() + self.moe.w2_scale.numel())
        )
        self.assertLess(packed * 2, dense)

    def test_flags_for_the_stacking_early_out(self):
        self.assertTrue(self.moe._int4_resident)
        self.assertTrue(self.moe._stacked)
        self.assertEqual(self.moe._int4_group_size, GROUP)

    def test_refuses_width_not_a_whole_number_of_groups(self):
        moe = _Moe(1, 64, 100, 32)   # k=100 is not a multiple of 32
        with self.assertRaisesRegex(RuntimeError, "group_size"):
            Int4ExpertResidency(_Model(moe), "cpu", _qcfg(), tp=None)

    def test_refuses_group_size_smaller_than_a_word(self):
        moe = _Moe(1, 64, 256, 32)
        with self.assertRaisesRegex(RuntimeError, "multiple of the 8-value"):
            Int4ExpertResidency(_Model(moe), "cpu", _qcfg(group_size=4), tp=None)


class TestFillAndTranscode(unittest.TestCase):
    def setUp(self):
        self.two_i, self.k, self.i, self.e = 128, 256, 64, 2
        self.moe = _Moe(self.e, self.two_i, self.k, self.i)
        self.res = Int4ExpertResidency(
            _Model(self.moe), "cpu", _qcfg(), tp=None
        )

    def _put(self, e, frag, q, packed, scale):
        base = f"layers.0.mlp.experts.{e}."
        if frag == "down":
            hf = base + "down_proj.weight"
            tnd, role = hf, None
        else:
            hf = base + f"{frag}_proj.weight"
            tnd, role = base + "gate_up_proj.weight", frag
        store = {
            hf[: -len(".weight")] + ".weight_packed": packed,
            hf[: -len(".weight")] + ".weight_scale": scale,
        }
        slot = self.res.slot_for(tnd, role)
        self.assertIsNotNone(slot, f"no slot for {tnd} role={role}")
        self.res.fill(slot, store, hf, "test-shard")
        return slot

    def test_gate_and_up_land_in_their_row_halves(self):
        qg, pg, sg = _fragment(self.i, self.k, seed=1)
        qu, pu, su = _fragment(self.i, self.k, seed=2)
        self._put(0, "gate", qg, pg, sg)
        self._put(0, "up", qu, pu, su)

        back = unpack_int4_from_int32(
            self.moe.w1_packed[0], width=self.k, biased=False
        )
        self.assertTrue(torch.equal(back[: self.i], qg))
        self.assertTrue(torch.equal(back[self.i:], qu))

    def test_down_lands_whole(self):
        qd, pd, sd = _fragment(self.k, self.i, seed=3)
        self._put(0, "down", qd, pd, sd)
        back = unpack_int4_from_int32(
            self.moe.w2_packed[0], width=self.i, biased=False
        )
        self.assertTrue(torch.equal(back, qd))

    def test_reading_with_the_wrong_encoding_is_wrong(self):
        """Guards the transcode: biased=True on a TND-encoded stack must differ."""
        qg, pg, sg = _fragment(self.i, self.k, seed=4)
        self._put(0, "gate", qg, pg, sg)
        wrong = unpack_int4_from_int32(
            self.moe.w1_packed[0, : self.i], width=self.k, biased=True
        )
        self.assertFalse(torch.equal(wrong, qg))

    def test_scales_land_unmodified(self):
        qg, pg, sg = _fragment(self.i, self.k, seed=5)
        self._put(0, "gate", qg, pg, sg)
        self.assertTrue(torch.equal(self.moe.w1_scale[0, : self.i], sg))

    def test_dequantized_stack_matches_the_per_expert_reference(self):
        """End to end: what the kernel will decode equals the source weight."""
        qd, pd, sd = _fragment(self.k, self.i, seed=6)
        self._put(1, "down", qd, pd, sd)

        want = dequantize_group_symmetric(qd, sd, GROUP, dtype=torch.float32)
        got_q = unpack_int4_from_int32(
            self.moe.w2_packed[1], width=self.i, biased=False
        )
        got = dequantize_group_symmetric(
            got_q, self.moe.w2_scale[1], GROUP, dtype=torch.float32
        )
        self.assertTrue(torch.equal(got, want))

    def test_missing_scale_refuses(self):
        qg, pg, _ = _fragment(self.i, self.k, seed=7)
        base = "layers.0.mlp.experts.0.gate_proj"
        slot = self.res.slot_for(
            "layers.0.mlp.experts.0.gate_up_proj.weight", "gate"
        )
        with self.assertRaisesRegex(RuntimeError, "weight_scale"):
            self.res.fill(
                slot, {base + ".weight_packed": pg},
                base + ".weight", "test-shard",
            )

    def test_non_expert_keys_get_no_slot(self):
        for key in (
            "layers.0.mlp.shared_experts.gate_up_proj.weight",
            "layers.0.mlp.gate.weight",
            "layers.1.self_attn.o_proj.weight",
            "layers.0.mlp.gate_up_proj.weight",
        ):
            with self.subTest(key=key):
                self.assertIsNone(self.res.slot_for(key, None))

    def test_expert_index_outside_the_shard_refuses(self):
        with self.assertRaisesRegex(RuntimeError, "outside this rank"):
            self.res.slot_for(
                "layers.0.mlp.experts.99.down_proj.weight", None
            )


class TestTensorParallelSlicing(unittest.TestCase):
    """gate/up shard rows; down shards the packed, grouped input dim."""

    def _residency(self, rank, world, i=64, k=256, two_i=128):
        moe = _Moe(1, two_i, k, i)
        return moe, Int4ExpertResidency(
            _Model(moe), "cpu", _qcfg(), tp=_TP(rank, world)
        )

    def test_gate_rows_sliced_per_rank(self):
        """w1 rows are the output dim: not packed, not grouped."""
        world, local_i = 4, 32
        full_i = local_i * world
        q, packed, scale = _fragment(full_i, 256, seed=8)
        for rank in range(world):
            moe, res = self._residency(rank, world, i=local_i, two_i=2 * local_i)
            base = "layers.0.mlp.experts.0.gate_proj"
            slot = res.slot_for(
                "layers.0.mlp.experts.0.gate_up_proj.weight", "gate"
            )
            res.fill(
                slot,
                {base + ".weight_packed": packed, base + ".weight_scale": scale},
                base + ".weight", "test-shard",
            )
            back = unpack_int4_from_int32(
                moe.w1_packed[0, :local_i], width=256, biased=False
            )
            self.assertTrue(
                torch.equal(back, q[rank * local_i:(rank + 1) * local_i]),
                f"rank {rank} got the wrong rows",
            )

    def test_down_columns_sliced_on_group_boundaries(self):
        """w2 cols are packed 8-to-a-word and grouped 32-to-a-scale."""
        world, local_i = 4, 64
        full_i, k = local_i * world, 32
        q, packed, scale = _fragment(k, full_i, seed=9)
        for rank in range(world):
            moe, res = self._residency(rank, world, i=local_i, k=k, two_i=2 * local_i)
            base = "layers.0.mlp.experts.0.down_proj"
            slot = res.slot_for(
                "layers.0.mlp.experts.0.down_proj.weight", None
            )
            res.fill(
                slot,
                {base + ".weight_packed": packed, base + ".weight_scale": scale},
                base + ".weight", "test-shard",
            )
            back = unpack_int4_from_int32(
                moe.w2_packed[0], width=local_i, biased=False
            )
            want = q[:, rank * local_i:(rank + 1) * local_i]
            self.assertTrue(torch.equal(back, want), f"rank {rank} wrong cols")
            want_s = scale[
                :, rank * (local_i // GROUP):(rank + 1) * (local_i // GROUP)
            ]
            self.assertTrue(torch.equal(moe.w2_scale[0], want_s))

    def test_build_refuses_a_local_width_that_splits_a_group(self):
        """The reachable guard: a sharded width of 16 has no whole scale group.

        ``shard_for_tp`` runs before the weight walk, so the meta model already
        carries LOCAL dims and the build sees them. This is where an
        unshardable world size is caught.
        """
        moe = _Moe(1, 32, 256, 16)   # local moe_intermediate 16 < group 32
        with self.assertRaisesRegex(RuntimeError, "not a multiple of the group_size"):
            Int4ExpertResidency(_Model(moe), "cpu", _qcfg(), tp=_TP(0, 4))

    def test_slice_refuses_an_extent_that_splits_a_scale_group(self):
        """Defence in depth behind the build check, asserted directly.

        Reached only if a caller hands `_tp_slice` a fragment whose local
        extent is not a whole number of groups -- the build check above makes
        that unreachable through `fill`, and it stays here so a future caller
        that bypasses the build cannot silently floor the grid.
        """
        from tnd.kernels.int4_moe_quant import _MoeRec, _Slot

        moe, res = self._residency(1, 4, i=64, k=32, two_i=128)
        rec = next(iter(res._recs.values()))
        bad = _Slot(rec, 0, "down", 0, 32, 16)   # 16 cols: half a group
        _, packed, scale = _fragment(32, 64, seed=10)
        with self.assertRaisesRegex(RuntimeError, "splits a scale group"):
            res._tp_slice(bad, packed, scale)

    def test_kimi_tp8_extent_is_aligned(self):
        """2048 / 8 = 256 = 8 whole groups. The shape this actually ships on."""
        self.assertEqual(2048 % 8, 0)
        self.assertEqual((2048 // 8) % GROUP, 0)


class TestFinalize(unittest.TestCase):
    def test_refuses_a_partial_shard(self):
        moe = _Moe(2, 128, 256, 64)
        res = Int4ExpertResidency(_Model(moe), "cpu", _qcfg(), tp=None)
        with self.assertRaisesRegex(RuntimeError, "missing 6 expert fragments"):
            res.finalize()

    def test_complete_shard_drops_the_husks_and_reports(self):
        two_i, k, i, e = 128, 256, 64, 2
        moe = _Moe(e, two_i, k, i)
        res = Int4ExpertResidency(_Model(moe), "cpu", _qcfg(), tp=None)
        model = res._model
        for ex in range(e):
            for frag in ("gate", "up", "down"):
                rows, cols = (k, i) if frag == "down" else (i, k)
                _, packed, scale = _fragment(rows, cols, seed=100 + ex * 3)
                base = f"layers.0.mlp.experts.{ex}.{frag}_proj"
                tnd = (
                    f"layers.0.mlp.experts.{ex}.down_proj.weight"
                    if frag == "down"
                    else f"layers.0.mlp.experts.{ex}.gate_up_proj.weight"
                )
                role = None if frag == "down" else frag
                slot = res.slot_for(tnd, role)
                res.fill(
                    slot,
                    {
                        base + ".weight_packed": packed,
                        base + ".weight_scale": scale,
                    },
                    base + ".weight", "test-shard",
                )
        res.finalize()
        self.assertIsNone(moe.experts)
        rep = model._int4_resident_report
        self.assertEqual(rep["moe_layers"], 1)
        self.assertEqual(rep["group_size"], GROUP)
        self.assertLess(rep["resident_bytes"] * 2, rep["dequantized_bytes"])


if __name__ == "__main__":
    unittest.main()


class TestW4A16Oracle(unittest.TestCase):
    """The reference the GPU kernel's parity test will diff against.

    If this is wrong, a green kernel test means nothing. So it is checked
    against an independent construction: the same MoE computed from DENSE
    bf16 experts that were never packed at all.
    """

    def _case(self, T=3, K=64, I=32, E=4, top_k=2, seed=0):
        g = torch.Generator().manual_seed(seed)
        x = (torch.rand(T, K, generator=g, dtype=torch.float32) - 0.5)
        q1 = torch.randint(-8, 8, (E, 2 * I, K), generator=g, dtype=torch.int8)
        q2 = torch.randint(-8, 8, (E, K, I), generator=g, dtype=torch.int8)
        s1 = torch.rand(E, 2 * I, K // GROUP, generator=g) + 0.5
        s2 = torch.rand(E, K, I // GROUP, generator=g) + 0.5
        p1 = torch.stack([_reference_pack(q1[e]) for e in range(E)])
        p2 = torch.stack([_reference_pack(q2[e]) for e in range(E)])
        # the residency stores TND two's-complement nibbles
        from tnd.quant.compressed_tensors import to_tnd_nibbles

        p1 = torch.stack([to_tnd_nibbles(p1[e]) for e in range(E)])
        p2 = torch.stack([to_tnd_nibbles(p2[e]) for e in range(E)])
        ids = torch.randint(0, E, (T, top_k), generator=g)
        w = torch.rand(T, top_k, generator=g)
        return x, q1, q2, s1, s2, p1, p2, ids, w

    def test_matches_a_dense_bf16_moe(self):
        from tnd.kernels.int4_moe_quant import w4a16_moe_reference

        x, q1, q2, s1, s2, p1, p2, ids, w = self._case()
        got = w4a16_moe_reference(x, p1, s1, p2, s2, w, ids, GROUP)

        # Independent path: dequantize first, then a plain dense MoE.
        d1 = q1.to(torch.float32) * s1.repeat_interleave(GROUP, dim=-1)
        d2 = q2.to(torch.float32) * s2.repeat_interleave(GROUP, dim=-1)
        T, K = x.shape
        want = torch.zeros(T, K, dtype=torch.float32)
        I = q2.shape[-1]
        for t in range(T):
            for s in range(ids.shape[1]):
                e = int(ids[t, s])
                gu = d1[e] @ x[t]
                act = torch.nn.functional.silu(gu[:I]) * gu[I:]
                want[t] += float(w[t, s]) * (d2[e] @ act)
        self.assertTrue(torch.allclose(got, want, rtol=1e-5, atol=1e-5))

    def test_dequantize_stack_round_trips(self):
        from tnd.kernels.int4_moe_quant import dequantize_stack

        x, q1, _, s1, _, p1, _, _, _ = self._case(seed=3)
        got = dequantize_stack(p1[0], s1[0], GROUP, torch.float32)
        want = q1[0].to(torch.float32) * s1[0].repeat_interleave(GROUP, dim=-1)
        self.assertTrue(torch.equal(got, want))
