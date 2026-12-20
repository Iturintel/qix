"""TP Phase 0 — sharded `TndLlamaForCausalLM` construction and forward glue.

Covers the model side of TP Phase 0 tasks
T2/T3: the rank-local module dims
deduced from `tnd.config.tp_shard_dims`, the vocab-parallel embedding mask, the
four collective glue points, and the byte-identical un-attached path.

CPU-only and weightless. No `tnd._tp_ops` / `torch.ops.tnd_tp` import: the
tests attach a *counting stub* group exactly the way `attach_tp_group` would,
so the wiring is exercised on a build without the TP C++ extension. The real
NCCL legs are gated on the 2×A100 box (plan T5/T6).

Every case builds a tiny random-init model, so a wrong shard is caught by
value, not only by shape.
"""

from __future__ import annotations

import contextlib
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from tnd.config import tp_shard_dims  # noqa: E402
from tnd.models.llama import LlamaAttention, LlamaMLP, TndLlamaForCausalLM  # noqa: E402


def tiny_config(**overrides) -> types.SimpleNamespace:
    """Divisible-by-2 dims small enough to build and run on CPU in ms.

    `vocab_size=64` is even, so world=2 needs no vocab padding; the odd-vocab
    pad case gets its own config below.
    """
    cfg = dict(
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=48,
        vocab_size=64,
        num_hidden_layers=2,
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
    )
    cfg.update(overrides)
    return types.SimpleNamespace(**cfg)


def tp_env(world: int, rank: int = 0):
    return mock.patch.dict(
        os.environ,
        {"TND_TP_WORLD_SIZE": str(world), "TND_TP_RANK": str(rank)},
    )


@contextlib.contextmanager
def no_tp_env():
    with mock.patch.dict(os.environ):
        os.environ.pop("TND_TP_WORLD_SIZE", None)
        os.environ.pop("TND_TP_RANK", None)
        yield


def build(config) -> TndLlamaForCausalLM:
    torch.manual_seed(0)
    return TndLlamaForCausalLM(config).to(torch.float32).eval()


class _CountingGroup:
    """Stand-in for `torch.classes.tnd_tp.TpGroup` at world=1.

    Mirrors the contract `_tp_ops` exposes: at world=1 `all_reduce_sum` and
    `all_gather` are local no-ops, so the stub returns its input and only
    counts. `collective_counts()` matches the telemetry the real group carries.
    """

    def __init__(self):
        self.all_reduce_calls = 0
        self.all_gather_calls = 0

    def collective_counts(self):
        return self.all_reduce_calls, self.all_gather_calls


def attach_stub(model, group, *, all_reduce=None, all_gather=None) -> None:
    """`TndLlamaForCausalLM.attach_tp_group` minus the `_tp_ops` import."""

    def _ar(g, x):
        g.all_reduce_calls += 1
        return x if all_reduce is None else all_reduce(g, x)

    def _ag(g, x):
        g.all_gather_calls += 1
        return x if all_gather is None else all_gather(g, x)

    model._tp_group = group
    model._tp_all_reduce = _ar
    model._tp_all_gather = _ag
    for m in model.modules():
        if isinstance(m, (LlamaAttention, LlamaMLP)):
            m._tp_group = group
            m._tp_all_reduce = _ar


def forward_inputs(seq_len: int, vocab: int, num_layers: int, kv_heads: int,
                   head_dim: int):
    """One single-request prefill batch + a fresh CPU paged KV cache."""
    from tnd.kv_cache import PagedKVCache

    block_size = 16
    num_blocks = (seq_len + block_size - 1) // block_size + 1
    kv = PagedKVCache(
        num_layers=num_layers, num_kv_heads=kv_heads, head_dim=head_dim,
        num_blocks=num_blocks, block_size=block_size,
        dtype=torch.float32, device="cpu",
    )
    kv._flashinfer_runner = None
    torch.manual_seed(1)
    return dict(
        token_ids=torch.randint(0, vocab, (seq_len,), dtype=torch.long),
        positions=torch.arange(seq_len, dtype=torch.long),
        kv_cache=kv,
        slot_mapping=torch.arange(seq_len, dtype=torch.long),
        block_table=torch.arange(num_blocks, dtype=torch.long).unsqueeze(0),
        seq_lens=torch.as_tensor([seq_len], dtype=torch.long),
        query_start_loc=torch.as_tensor([0, seq_len], dtype=torch.long),
        num_decodes=0,
        num_prefills=1,
        max_seq_len=seq_len,
    )


class TestUnwiredPathUnchanged(unittest.TestCase):
    """Env absent -> no geometry, no collectives, pre-TP shapes."""

    def test_no_geometry_and_config_dims(self):
        cfg = tiny_config()
        with no_tp_env():
            model = build(cfg)
        self.assertIsNone(model.tp)
        self.assertIsNone(model._tp_group)
        self.assertEqual(model.embed_tokens.weight.shape,
                         (cfg.vocab_size, cfg.hidden_size))
        self.assertEqual(model.lm_head.weight.shape,
                         (cfg.vocab_size, cfg.hidden_size))
        attn = model.layers[0].self_attn
        self.assertEqual(attn.num_heads, cfg.num_attention_heads)
        self.assertEqual(attn.num_kv_heads, cfg.num_key_value_heads)
        self.assertEqual(model.layers[0].mlp.intermediate_size,
                         cfg.intermediate_size)

    def test_attach_refused_without_geometry(self):
        with no_tp_env():
            model = build(tiny_config())
        with self.assertRaisesRegex(RuntimeError, "without TP geometry"):
            model.attach_tp_group(_CountingGroup())


class TestWorldOneIsTheSameModel(unittest.TestCase):
    """`TND_TP_WORLD_SIZE=1` runs the TP path with identical dims and output."""

    def test_geometry_and_shapes_identical(self):
        cfg = tiny_config()
        with no_tp_env():
            plain = build(cfg)
        with tp_env(1):
            tp1 = build(cfg)
        self.assertIsNotNone(tp1.tp)
        self.assertEqual(tp1.tp.world, 1)
        for a, b in zip(plain.state_dict().values(), tp1.state_dict().values()):
            self.assertEqual(a.shape, b.shape)

    def test_forward_token_exact_vs_pre_tp(self):
        cfg = tiny_config()
        with no_tp_env():
            plain = build(cfg)
        with tp_env(1):
            tp1 = build(cfg)
        tp1.load_state_dict(plain.state_dict())

        args = forward_inputs(12, cfg.vocab_size, cfg.num_hidden_layers,
                              cfg.num_key_value_heads, cfg.head_dim)
        ref = plain(**dict(args, kv_cache=args["kv_cache"]))
        args2 = forward_inputs(12, cfg.vocab_size, cfg.num_hidden_layers,
                               cfg.num_key_value_heads, cfg.head_dim)
        got = tp1(**args2)
        # The world=1 path adds only a multiply by an all-true mask, which is
        # exact in fp — so this is equality, not a tolerance.
        self.assertTrue(torch.equal(ref, got))

    def test_collective_budget_is_two_per_layer_plus_two(self):
        cfg = tiny_config()
        with tp_env(1):
            model = build(cfg)
        group = _CountingGroup()
        attach_stub(model, group)
        args = forward_inputs(12, cfg.vocab_size, cfg.num_hidden_layers,
                              cfg.num_key_value_heads, cfg.head_dim)
        model(**args)
        self.assertEqual(group.all_reduce_calls, 2 * cfg.num_hidden_layers + 1)
        self.assertEqual(group.all_gather_calls, 1)


class TestKvHeadReplicationShapes(unittest.TestCase):
    """World 4 over 2 KV heads (audit MC-2): each rank builds one KV head beside its one query
    head, so its attention is the unsharded one restricted to that head."""

    def test_world_four_over_two_kv_heads_builds_one_kv_head_per_rank(self):
        cfg = tiny_config()  # 4 query heads, 2 KV heads
        for rank in range(4):
            with self.subTest(rank=rank), tp_env(4, rank):
                tp = tp_shard_dims(cfg)
                model = build(cfg)
                attn = model.layers[0].self_attn
                self.assertEqual((attn.num_heads, attn.num_kv_heads), (1, 1))
                self.assertEqual(attn.num_queries_per_kv, 1)
                self.assertEqual(attn.qkv_proj.weight.shape,
                                 (tp.q_size + 2 * tp.kv_size, cfg.hidden_size))
                self.assertEqual(tp.kv_head_lo, rank * 2 // 4)


class TestWorldTwoShapes(unittest.TestCase):
    """Constructed module shapes equal the `TpShard` geometry on every rank."""

    def test_shapes_match_tp_shard(self):
        cfg = tiny_config()
        for rank in (0, 1):
            with self.subTest(rank=rank), tp_env(2, rank):
                tp = tp_shard_dims(cfg)
                model = build(cfg)
                h = cfg.hidden_size
                self.assertEqual(model.tp, tp)
                self.assertEqual(model.embed_tokens.weight.shape,
                                 (tp.vocab_size, h))
                self.assertEqual(model.lm_head.weight.shape, (tp.vocab_size, h))
                # Output width stays the checkpoint's real vocab.
                self.assertEqual(model.vocab_size, cfg.vocab_size)

                attn = model.layers[0].self_attn
                self.assertEqual(attn.num_heads, tp.num_heads)
                self.assertEqual(attn.num_kv_heads, tp.num_kv_heads)
                self.assertEqual(attn.q_size, tp.q_size)
                self.assertEqual(attn.kv_size, tp.kv_size)
                self.assertEqual(attn.num_queries_per_kv,
                                 cfg.num_attention_heads
                                 // cfg.num_key_value_heads)
                self.assertEqual(attn.qkv_proj.weight.shape,
                                 (tp.q_size + 2 * tp.kv_size, h))
                self.assertEqual(attn.qkv_proj.bias.shape,
                                 (tp.q_size + 2 * tp.kv_size,))
                # o_proj is the ROW shard: local q inputs, full hidden out.
                self.assertEqual(attn.o_proj.weight.shape, (h, tp.q_size))

                mlp = model.layers[0].mlp
                self.assertEqual(mlp.intermediate_size, tp.intermediate_size)
                self.assertEqual(mlp.gate_up_proj.weight.shape,
                                 (2 * tp.intermediate_size, h))
                self.assertEqual(mlp.down_proj.weight.shape,
                                 (h, tp.intermediate_size))

                # Replicated: hidden, norms, rotary.
                self.assertEqual(model.norm.weight.shape, (h,))
                self.assertEqual(
                    model.layers[0].input_layernorm.weight.shape, (h,))

    def test_sharded_forward_without_group_aborts(self):
        cfg = tiny_config()
        with tp_env(2, 0):
            model = build(cfg)
        args = forward_inputs(8, cfg.vocab_size, cfg.num_hidden_layers,
                              cfg.num_key_value_heads // 2, cfg.head_dim)
        with self.assertRaisesRegex(RuntimeError, "without a TpGroup"):
            model(**args)

    def test_unfused_qkv_refused(self):
        with tp_env(2, 0), mock.patch.dict(
            os.environ, {"TND_DISABLE_QKV_FUSION": "1"}
        ):
            with self.assertRaisesRegex(RuntimeError, "QKV_FUSION"):
                build(tiny_config())


class TestVocabParallelEmbed(unittest.TestCase):
    """The mask zeroes exactly the non-local rows, and the ranks sum to the
    full-table lookup."""

    def test_mask_zeroes_non_local_rows_and_sums_to_full(self):
        cfg = tiny_config()
        # Row i of the full table is the constant i — a wrong row is caught by
        # value, and a zeroed row is unmistakable.
        full = (torch.arange(cfg.vocab_size, dtype=torch.float32)
                .unsqueeze(1).repeat(1, cfg.hidden_size))
        ids = torch.arange(cfg.vocab_size, dtype=torch.long)

        parts = []
        for rank in (0, 1):
            with tp_env(2, rank):
                model = build(cfg)
                tp = model.tp
            lo, hi = rank * tp.vocab_size, (rank + 1) * tp.vocab_size
            with torch.no_grad():
                model.embed_tokens.weight.copy_(full[lo:hi])
            with torch.inference_mode():
                out = model._embed(ids)          # no group -> local partial
            nonzero_rows = (out.abs().sum(-1) != 0).nonzero().flatten()
            # Row 0 of the table is all-zero, so exclude it from the "nonzero"
            # identity and check it separately by index membership.
            expected = [i for i in range(lo, hi) if i != 0]
            self.assertEqual(nonzero_rows.tolist(), expected)
            parts.append(out)

        self.assertTrue(torch.equal(parts[0] + parts[1], full[ids]))

    def test_pad_columns_are_trimmed_not_sampled(self):
        # Odd vocab: world=2 pads to V+1, so rank 1 owns one all-zero pad row
        # at the TAIL of the padded vocab.
        cfg = tiny_config(vocab_size=65)
        with tp_env(2, 1):
            model = build(cfg)
        tp = model.tp
        self.assertEqual(tp.vocab_padded, 66)
        self.assertEqual(tp.vocab_size, 33)
        self.assertEqual(model.lm_head.weight.shape, (33, cfg.hidden_size))

        group = _CountingGroup()
        # world=2 all_gather: rank order concat. Rank 1's shard is the second
        # half, so a faithful stub prepends a rank-0 block of the same width.
        attach_stub(
            model, group,
            all_gather=lambda g, x: torch.cat([torch.zeros_like(x), x], dim=1),
        )
        logits = model.compute_logits(torch.randn(3, cfg.hidden_size))
        # Gathered width 66 -> trimmed to the checkpoint's real 65.
        self.assertEqual(logits.shape, (3, cfg.vocab_size))
        self.assertEqual(group.all_gather_calls, 1)


class TestSampleIndicesSeam(unittest.TestCase):
    """`sample_indices` narrows the lm_head/all-gather rows without changing
    the default path."""

    def test_none_is_full_width_and_indices_select_rows(self):
        cfg = tiny_config()
        with no_tp_env():
            model = build(cfg)
        args = forward_inputs(10, cfg.vocab_size, cfg.num_hidden_layers,
                              cfg.num_key_value_heads, cfg.head_dim)
        full = model(**args)
        self.assertEqual(full.shape, (10, cfg.vocab_size))

        idx = torch.as_tensor([9], dtype=torch.long)
        args2 = forward_inputs(10, cfg.vocab_size, cfg.num_hidden_layers,
                               cfg.num_key_value_heads, cfg.head_dim)
        sampled = model(**args2, sample_indices=idx)
        self.assertEqual(sampled.shape, (1, cfg.vocab_size))
        # Not bitwise: a [1, h] lm_head GEMM tiles differently from [10, h],
        # so the rows agree to fp ULP. (Measured 6e-8 abs on fp32 CPU here —
        # the same class of residual the TP parity gate budgets for.)
        torch.testing.assert_close(sampled[0], full[9], rtol=0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
