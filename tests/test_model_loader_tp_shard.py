"""TP Phase 0 — loader shard hook and deduced geometry.

Covers `tnd.config.tp_shard_dims` (the single source of shard geometry) and
`tnd.model_loader.shard_tensor` (the hook that slices each materialized host
tensor before fusion concat or any device copy).

CPU-only and weightless: every case builds a tensor whose values encode their
own global row/column index, so a wrong slice is caught by value, not just by
shape. Runs anywhere torch imports.

Reference: TP Phase 0's shard-spec table and its data-oriented rules 1-6.
"""

from __future__ import annotations

import os
import sys
import types
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from tnd.config import TpShard, tp_shard_dims, tp_wiring_requested  # noqa: E402
from tnd.model_loader import shard_tensor  # noqa: E402


def qwen25_7b_config(**overrides) -> types.SimpleNamespace:
    """Qwen2.5-7B dims — the Phase 0 target model (verified at plan T0)."""
    cfg = dict(
        hidden_size=3584,
        num_attention_heads=28,
        num_key_value_heads=4,
        head_dim=128,
        intermediate_size=18944,
        vocab_size=151936,
        num_hidden_layers=28,
    )
    cfg.update(overrides)
    return types.SimpleNamespace(**cfg)


def v4_flash_config(**overrides) -> types.SimpleNamespace:
    """DeepSeek-V4-Flash dims, trimmed to what `tp_shard_dims` reads.

    `compress_ratios` is the field `tnd.kv_cache.v4_ratios_sliced` keys on — the
    ONE canonical V4 marker — and its trailing entry is the MTP layer the slicer
    drops. `num_key_value_heads=1` is the real value, and the reason the generic
    divisibility check would fire first at any world > 1.
    """
    cfg = dict(
        architectures=["DeepseekV4ForCausalLM"],
        compress_ratios=[0, 0, 4, 128, 0],
        num_hidden_layers=4,
        hidden_size=4096,
        num_attention_heads=64,
        num_key_value_heads=1,
        head_dim=512,
        intermediate_size=18432,
        moe_intermediate_size=2048,
        n_shared_experts=1,
        n_routed_experts=256,
        o_groups=8,
        o_lora_rank=1024,
        vocab_size=129280,
    )
    cfg.update(overrides)
    return types.SimpleNamespace(**cfg)


class _TpEnv:
    """Set TND_TP_WORLD_SIZE / TND_TP_RANK for one block, restore after."""

    def __init__(self, world: int | None, rank: int | None = None) -> None:
        self.world, self.rank = world, rank

    def __enter__(self):
        self._saved = {
            k: os.environ.get(k)
            for k in ("TND_TP_WORLD_SIZE", "TND_TP_RANK")
        }
        os.environ.pop("TND_TP_WORLD_SIZE", None)
        os.environ.pop("TND_TP_RANK", None)
        if self.world is not None:
            os.environ["TND_TP_WORLD_SIZE"] = str(self.world)
        if self.rank is not None:
            os.environ["TND_TP_RANK"] = str(self.rank)
        return self

    def __exit__(self, *exc):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        return False


def indexed_rows(rows: int, cols: int) -> torch.Tensor:
    """`[rows, cols]` where element (i, j) == i * 1000 + j — a wrong slice
    changes the values, not only the shape."""
    return (
        torch.arange(rows, dtype=torch.float32).unsqueeze(1) * 1000
        + torch.arange(cols, dtype=torch.float32).unsqueeze(0)
    )


class TestTpShardDims(unittest.TestCase):
    def test_world1_reproduces_unsharded_dims(self):
        cfg = qwen25_7b_config()
        with _TpEnv(1, 0):
            tp = tp_shard_dims(cfg)
        self.assertEqual(tp.world, 1)
        self.assertEqual(tp.num_heads, 28)
        self.assertEqual(tp.num_kv_heads, 4)
        self.assertEqual(tp.intermediate_size, 18944)
        self.assertEqual(tp.vocab_size, 151936)
        self.assertEqual(tp.vocab_padded, tp.vocab_unpadded)

    def test_tp2_qwen_geometry(self):
        cfg = qwen25_7b_config()
        with _TpEnv(2, 1):
            tp = tp_shard_dims(cfg)
        self.assertEqual((tp.world, tp.rank), (2, 1))
        self.assertEqual(tp.num_heads, 14)
        self.assertEqual(tp.num_kv_heads, 2)
        self.assertEqual(tp.intermediate_size, 9472)
        self.assertEqual(tp.q_size, 14 * 128)
        self.assertEqual(tp.kv_size, 2 * 128)
        # 151936 = 2 * 75968 — no pad at N=2.
        self.assertEqual(tp.vocab_padded, 151936)
        self.assertEqual(tp.vocab_size, 75968)

    def test_tp4_divides_qwen(self):
        cfg = qwen25_7b_config()
        with _TpEnv(4, 3):
            tp = tp_shard_dims(cfg)
        self.assertEqual(tp.num_heads, 7)
        self.assertEqual(tp.num_kv_heads, 1)
        self.assertEqual(tp.intermediate_size, 4736)

    def test_tp8_aborts_on_query_heads(self):
        cfg = qwen25_7b_config()
        with _TpEnv(8, 0):
            with self.assertRaises(RuntimeError) as ctx:
                tp_shard_dims(cfg)
        self.assertIn("num_attention_heads", str(ctx.exception))

    def test_kv_head_indivisibility_aborts(self):
        # H divides, H_kv neither divides by the world nor divides it: 28 % 4 == 0, but
        # 6 % 4 != 0 and 4 % 6 != 0. (32 heads and 4 KV heads at 8 now replicate: see
        # TestKvHeadReplication.)
        cfg = qwen25_7b_config(num_key_value_heads=6)
        with _TpEnv(4, 0):
            with self.assertRaises(RuntimeError) as ctx:
                tp_shard_dims(cfg)
        self.assertIn("num_key_value_heads", str(ctx.exception))

    def test_v4_shards_heads_in_output_groups_not_kv_heads(self):
        """DeepSeek-V4 shards under TP since 2026-10-19 (`tnd.config.v4_tp_shard`):
        the latent KV has one head and is REPLICATED, so the generic
        `num_key_value_heads` divisibility rule must not fire. The query heads
        shard in whole output groups (64 heads, 8 groups -> 8 heads per rank at
        world 8), the shared expert by width (2048 -> 256) and the experts by
        index; the generic shard reports the rank-local heads and one KV head."""
        cfg = v4_flash_config()
        with _TpEnv(8, 3):
            tp = tp_shard_dims(cfg)
        self.assertIsInstance(tp, TpShard)
        self.assertEqual((8, 3, 8, 1, 256), (tp.world, tp.rank, tp.num_heads,
                                             tp.num_kv_heads, tp.intermediate_size))

    def test_v4_refuses_a_world_that_cuts_an_output_group(self):
        cfg = v4_flash_config()
        with _TpEnv(3, 0):
            with self.assertRaises(RuntimeError) as ctx:
                tp_shard_dims(cfg)
        msg = str(ctx.exception)
        self.assertIn("o_groups=8", msg)
        self.assertNotIn("num_key_value_heads", msg)

    def test_v4_single_gpu_still_resolves(self):
        # The refusal is about the world, not the architecture: V4-Flash serves
        # single-GPU, so world=1 must return geometry rather than raise.
        cfg = v4_flash_config()
        with _TpEnv(1, 0):
            tp = tp_shard_dims(cfg)
        self.assertIsInstance(tp, TpShard)
        self.assertEqual((tp.world, tp.num_heads, tp.num_kv_heads), (1, 64, 1))

    def test_intermediate_indivisibility_aborts(self):
        cfg = qwen25_7b_config(intermediate_size=18945)
        with _TpEnv(2, 0):
            with self.assertRaises(RuntimeError) as ctx:
                tp_shard_dims(cfg)
        self.assertIn("intermediate_size", str(ctx.exception))

    def test_bad_rank_aborts(self):
        cfg = qwen25_7b_config()
        with _TpEnv(2, 2):
            with self.assertRaises(RuntimeError) as ctx:
                tp_shard_dims(cfg)
        self.assertIn("TND_TP_RANK", str(ctx.exception))

    def test_vocab_pads_up_to_world_multiple(self):
        cfg = qwen25_7b_config(vocab_size=100, num_attention_heads=3,
                               num_key_value_heads=3, intermediate_size=9)
        with _TpEnv(3, 0):
            tp = tp_shard_dims(cfg)
        self.assertEqual(tp.vocab_unpadded, 100)
        self.assertEqual(tp.vocab_padded, 102)
        self.assertEqual(tp.vocab_size, 34)

    def test_wiring_trigger_is_env_presence(self):
        with _TpEnv(None):
            self.assertFalse(tp_wiring_requested())
        with _TpEnv(1):
            self.assertTrue(tp_wiring_requested())


def qwen25_3b_config(**overrides) -> types.SimpleNamespace:
    """Qwen2.5-3B dims: 16 query heads over 2 KV heads (audit MC-2 / RT-6)."""
    cfg = dict(hidden_size=2048, num_attention_heads=16, num_key_value_heads=2, head_dim=128,
               intermediate_size=11008, vocab_size=151936, num_hidden_layers=36)
    cfg.update(overrides)
    return types.SimpleNamespace(**cfg)


class TestKvHeadReplication(unittest.TestCase):
    """A world above the KV-head count gives each rank one whole KV head, head
    ``rank * H_kv // world`` (vLLM's scheme). Before 2026-12-16 the shard refused it, so
    Qwen2.5-3B at TP 4 never started."""

    def test_tp4_with_two_kv_heads_replicates(self):
        cfg = qwen25_3b_config()
        heads_per_group = cfg.num_attention_heads // cfg.num_key_value_heads
        for rank, want in enumerate((0, 0, 1, 1)):
            with self.subTest(rank=rank), _TpEnv(4, rank):
                tp = tp_shard_dims(cfg)
                self.assertEqual((tp.num_heads, tp.num_kv_heads), (4, 1))
                self.assertTrue(tp.kv_replicated)
                self.assertEqual(tp.kv_head_lo, want)
                # Every query head this rank holds groups with the KV head it holds.
                for h in range(rank * tp.num_heads, (rank + 1) * tp.num_heads):
                    self.assertEqual(h // heads_per_group, tp.kv_head_lo)

    def test_split_kv_heads_are_not_replicated(self):
        with _TpEnv(2, 1):
            tp = tp_shard_dims(qwen25_7b_config())
        self.assertFalse(tp.kv_replicated)
        self.assertEqual(tp.kv_head_lo, 2)

    def test_k_and_v_rows_take_the_replicated_head(self):
        cfg = qwen25_3b_config()
        w = indexed_rows(2 * 128, 8)
        b = torch.arange(2 * 128, dtype=torch.float32)
        for rank, head in enumerate((0, 0, 1, 1)):
            with self.subTest(rank=rank), _TpEnv(4, rank):
                tp = tp_shard_dims(cfg)
            for role in ("k", "v"):
                got = shard_tensor("layers.0.self_attn.qkv_proj.weight", role, w, tp)
                torch.testing.assert_close(got, w[head * 128:(head + 1) * 128])
            got_b = shard_tensor("layers.0.self_attn.qkv_proj.bias", "k", b, tp)
            torch.testing.assert_close(got_b, b[head * 128:(head + 1) * 128])
            # The query rows still split four ways.
            q = indexed_rows(16 * 128, 8)
            torch.testing.assert_close(
                shard_tensor("layers.0.self_attn.qkv_proj.weight", "q", q, tp),
                q[rank * 4 * 128:(rank + 1) * 4 * 128])

    def test_a_kv_tensor_of_the_wrong_extent_still_aborts(self):
        with _TpEnv(4, 0):
            tp = tp_shard_dims(qwen25_3b_config())
        with self.assertRaisesRegex(RuntimeError, "2 KV heads x head_dim 128"):
            shard_tensor("layers.0.self_attn.qkv_proj.weight", "k", indexed_rows(4 * 128, 8), tp)

    def test_tp3_is_refused_where_three_does_not_divide_the_heads(self):
        # vLLM refuses it too: 3 splits neither 16 query heads nor 2 KV heads.
        with _TpEnv(3, 0):
            with self.assertRaisesRegex(RuntimeError, "num_attention_heads"):
                tp_shard_dims(qwen25_3b_config())


class TestShardTensor(unittest.TestCase):
    def setUp(self):
        cfg = qwen25_7b_config()
        with _TpEnv(2, 1):
            self.tp = tp_shard_dims(cfg)
        with _TpEnv(2, 0):
            self.tp0 = tp_shard_dims(cfg)

    def test_no_tp_is_identity(self):
        w = indexed_rows(8, 4)
        self.assertIs(shard_tensor("layers.0.self_attn.o_proj.weight", None, w, None), w)

    def test_world1_is_identity(self):
        cfg = qwen25_7b_config()
        with _TpEnv(1, 0):
            tp1 = tp_shard_dims(cfg)
        w = indexed_rows(8, 4)
        self.assertIs(shard_tensor("layers.0.mlp.down_proj.weight", None, w, tp1), w)

    def test_q_rows_split_by_head_group(self):
        w = indexed_rows(28 * 128, 3584)
        r0 = shard_tensor("layers.0.self_attn.qkv_proj.weight", "q", w, self.tp0)
        r1 = shard_tensor("layers.0.self_attn.qkv_proj.weight", "q", w, self.tp)
        self.assertEqual(r0.shape, (14 * 128, 3584))
        torch.testing.assert_close(r0, w[: 14 * 128])
        torch.testing.assert_close(r1, w[14 * 128:])

    def test_kv_rows_split_by_kv_head(self):
        w = indexed_rows(4 * 128, 3584)
        r1 = shard_tensor("layers.0.self_attn.qkv_proj.weight", "k", w, self.tp)
        self.assertEqual(r1.shape, (2 * 128, 3584))
        torch.testing.assert_close(r1, w[2 * 128:])

    def test_qkv_bias_fragments_shard_like_their_weights(self):
        b = torch.arange(28 * 128, dtype=torch.float32)
        r1 = shard_tensor("layers.0.self_attn.qkv_proj.bias", "q", b, self.tp)
        self.assertEqual(r1.shape, (14 * 128,))
        torch.testing.assert_close(r1, b[14 * 128:])

    def test_gate_and_up_shard_independently(self):
        gate = indexed_rows(18944, 3584)
        up = indexed_rows(18944, 3584) + 0.5
        g1 = shard_tensor("layers.0.mlp.gate_up_proj.weight", "gate", gate, self.tp)
        u1 = shard_tensor("layers.0.mlp.gate_up_proj.weight", "up", up, self.tp)
        torch.testing.assert_close(g1, gate[9472:])
        torch.testing.assert_close(u1, up[9472:])

    def test_fused_concat_is_the_paired_range_not_a_contiguous_slice(self):
        """Rule 3: fragments slice per role, THEN concat.

        A contiguous row-range of the already-fused tensor is a different (and
        wrong) tensor — asserted explicitly so the rule cannot silently rot.
        """
        gate = indexed_rows(18944, 8)
        up = indexed_rows(18944, 8) + 100000
        fused_full = torch.cat([gate, up], dim=0)

        rank1_local = torch.cat([
            shard_tensor("layers.0.mlp.gate_up_proj.weight", "gate", gate, self.tp),
            shard_tensor("layers.0.mlp.gate_up_proj.weight", "up", up, self.tp),
        ], dim=0)
        paired = torch.cat([fused_full[9472:18944], fused_full[28416:37888]], dim=0)
        torch.testing.assert_close(rank1_local, paired)

        contiguous = fused_full[18944:37888]  # the bug this rule forbids
        self.assertEqual(contiguous.shape, rank1_local.shape)
        self.assertFalse(torch.equal(contiguous, rank1_local))

    def test_o_proj_shards_columns(self):
        w = indexed_rows(3584, 28 * 128)
        r1 = shard_tensor("layers.0.self_attn.o_proj.weight", None, w, self.tp)
        self.assertEqual(r1.shape, (3584, 14 * 128))
        torch.testing.assert_close(r1, w[:, 14 * 128:])

    def test_down_proj_shards_columns(self):
        w = indexed_rows(3584, 18944)
        r0 = shard_tensor("layers.0.mlp.down_proj.weight", None, w, self.tp0)
        self.assertEqual(r0.shape, (3584, 9472))
        torch.testing.assert_close(r0, w[:, :9472])

    def test_embed_and_lm_head_share_the_vocab_shard(self):
        w = indexed_rows(151936, 3584)
        e1 = shard_tensor("embed_tokens.weight", None, w, self.tp)
        l1 = shard_tensor("lm_head.weight", None, w, self.tp)
        self.assertEqual(e1.shape, (75968, 3584))
        torch.testing.assert_close(e1, w[75968:])
        torch.testing.assert_close(l1, e1)

    def test_vocab_pad_rows_are_zero(self):
        cfg = qwen25_7b_config(vocab_size=100, num_attention_heads=3,
                               num_key_value_heads=3, intermediate_size=9)
        with _TpEnv(3, 2):
            tp = tp_shard_dims(cfg)
        w = indexed_rows(100, 4)
        r2 = shard_tensor("embed_tokens.weight", None, w, tp)
        self.assertEqual(r2.shape, (34, 4))
        # rank 2 owns padded rows [68, 102); real rows stop at 100.
        torch.testing.assert_close(r2[:32], w[68:100])
        self.assertTrue(torch.all(r2[32:] == 0))

    def test_replicated_params_pass_through(self):
        for key in (
            "layers.0.input_layernorm.weight",
            "layers.0.post_attention_layernorm.weight",
            "norm.weight",
            "layers.0.self_attn.o_proj.bias",
        ):
            w = indexed_rows(3584, 1).squeeze(1)
            out = shard_tensor(key, None, w, self.tp)
            self.assertIs(out, w, f"{key} must be replicated, not sharded")

    def test_geometry_mismatch_aborts_loudly(self):
        # A checkpoint whose q_proj does not match the config's head geometry.
        w = indexed_rows(27 * 128, 3584)
        with self.assertRaises(RuntimeError) as ctx:
            shard_tensor("layers.0.self_attn.qkv_proj.weight", "q", w, self.tp)
        self.assertIn("Refusing to slice", str(ctx.exception))

    def test_column_mismatch_aborts_loudly(self):
        w = indexed_rows(3584, 18943)
        with self.assertRaises(RuntimeError) as ctx:
            shard_tensor("layers.0.mlp.down_proj.weight", None, w, self.tp)
        self.assertIn("columns", str(ctx.exception))

    def test_shards_tile_the_full_tensor_exactly(self):
        """Every rank's slices must partition the original with no overlap and
        no gap — the property that makes the all-reduce sum correct."""
        cfg = qwen25_7b_config()
        w = indexed_rows(18944, 16)
        pieces = []
        for r in range(4):
            with _TpEnv(4, r):
                tp = tp_shard_dims(cfg)
            pieces.append(
                shard_tensor("layers.0.mlp.gate_up_proj.weight", "gate", w, tp)
            )
        torch.testing.assert_close(torch.cat(pieces, dim=0), w)


if __name__ == "__main__":
    unittest.main()
