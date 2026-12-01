"""DeepSeek-V4 tensor parallelism, CPU-verifiable half.

What TP means for V4 (`tnd.config.V4TpShard`): the latent KV has one head, so
the KV arenas, compressors, indexer, gate, mHC mixers, embedding and LM head are
replicated; the query heads shard in whole output groups (``wq_b``,
``attn_sink``, ``wo_a``, ``wo_b``), the routed experts shard by INDEX and the
shared expert by width. Two all-reduces per layer complete the partial sums:
after ``wo_b`` (`V4Attention._o_out`) and after the MoE (`V4MoE.forward`).

Checked here, no GPU:
  * the geometry on V4-Flash's real dims and its refusals;
  * the loader's slice rules (`tp_slice_spec`) on every sharded parameter;
  * a world-2 model, sharded from one full model with the loader's own rules
    (`tp_slice_state_dict`), reproduces the full model's logits on both ranks
    with exactly 2 all-reduces per layer, through an in-process two-thread
    group whose all-reduce really sums the two ranks' partials.
"""
from __future__ import annotations

import os
import sys
import threading
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from tnd.config import V4TpShard, tp_shard_dims, v4_tp_shard  # noqa: E402
from tnd.models.deepseek_v4_stack import V4LayerStack  # noqa: E402
from tnd.models.deepseek_v4_weights import (  # noqa: E402
    tp_local_expert_key, tp_slice, tp_slice_spec, tp_slice_state_dict)

# Every TP env var a test may set. `_Env` pops the whole list on entry and restores it on exit,
# so a var missing here is a var that leaks out of its `with` block and changes later tests:
# TND_V4_TP_DECODE_SP was missing, and the D1 A/B test left it set, which made every later
# `SeqPar.decode_ctx` hand back a `ShardCtx` (2026-10-27).
_ENV = ("TND_TP_WORLD_SIZE", "TND_TP_RANK", "WORLD_SIZE", "RANK", "TND_V4_TP_INDEX_HEADS",
        "TND_V4_TP_DPA", "TND_V4_TP_DECODE_SP")


class _Env:
    """Set the TP env for a block and restore it after."""

    def __init__(self, **kv):
        self.kv = kv
        self.saved = {}

    def __enter__(self):
        for k in _ENV:
            self.saved[k] = os.environ.pop(k, None)
        os.environ.update(self.kv)
        return self

    def __exit__(self, *a):
        for k in _ENV:
            os.environ.pop(k, None)
            if self.saved.get(k) is not None:
                os.environ[k] = self.saved[k]


def flash_config():
    """V4-Flash's config.json fields that decide the TP geometry."""
    return types.SimpleNamespace(
        compress_ratios=[0, 0] + [4, 128] * 20 + [4, 0], num_hidden_layers=43,
        num_attention_heads=64, head_dim=512, o_groups=8, o_lora_rank=1024,
        n_routed_experts=256, moe_intermediate_size=2048, n_shared_experts=1,
        hidden_size=4096, vocab_size=129280, index_n_heads=64, index_head_dim=128,
        quantization_config={"weight_block_size": [128, 128], "quant_method": "fp8"},
    )


class GeometryTest(unittest.TestCase):

    def test_flash_world4_rank1(self):
        with _Env(TND_TP_WORLD_SIZE="4", TND_TP_RANK="1"):
            tp = v4_tp_shard(flash_config())
        self.assertEqual((4, 1), (tp.world, tp.rank))
        self.assertEqual((16, 16), (tp.n_heads_local, tp.head_lo))
        self.assertEqual((2, 2), (tp.o_groups_local, tp.group_lo))
        self.assertEqual((64, 64), (tp.n_routed_local, tp.expert_lo))
        self.assertEqual((512, 512), (tp.shared_inter_local, tp.inter_lo))
        self.assertEqual(128, tp.quant_block)

    def test_world1_is_the_unsharded_model(self):
        with _Env(TND_TP_WORLD_SIZE="1"):
            tp = v4_tp_shard(flash_config())
        self.assertFalse(tp.active)
        self.assertEqual((64, 8, 256, 2048), (tp.n_heads_local, tp.o_groups_local,
                                              tp.n_routed_local, tp.shared_inter_local))

    def test_indexer_is_whole_on_every_rank_by_default(self):
        """P1 of plan-2026-10-26: the lightning indexer keeps all 64 heads on
        every rank and scores its own ROWS; nothing of it is sharded and no
        score crosses the group."""
        with _Env(TND_TP_WORLD_SIZE="4", TND_TP_RANK="3"):
            tp = v4_tp_shard(flash_config())
        self.assertEqual((64, 64, 0, 128), (tp.index_heads_global, tp.index_heads_local,
                                            tp.index_head_lo, tp.index_head_dim))
        self.assertFalse(tp.index_sharded)
        # a world that does not divide the heads is no longer a refusal:
        # nothing is cut
        cfg = flash_config()
        cfg.num_attention_heads, cfg.o_groups, cfg.n_routed_experts = 80, 5, 320
        cfg.moe_intermediate_size, cfg.index_n_heads = 2560, 48
        cfg.quantization_config = None
        with _Env(TND_TP_WORLD_SIZE="5", TND_TP_RANK="0"):
            tp5 = v4_tp_shard(cfg)
        self.assertEqual((48, 48, 0), (tp5.index_heads_global, tp5.index_heads_local, tp5.index_head_lo))
        cfg3 = flash_config()
        del cfg3.index_n_heads, cfg3.index_head_dim      # a config with no indexer fields
        with _Env(TND_TP_WORLD_SIZE="2", TND_TP_RANK="1"):
            tp3 = v4_tp_shard(cfg3)
        self.assertEqual((0, 0, 0), (tp3.index_heads_global, tp3.index_heads_local, tp3.index_head_lo))
        self.assertFalse(tp3.index_sharded)

    def test_indexer_heads_shard_with_the_attention_under_the_head_layout(self):
        """P4 of plan-2026-10-19, kept for the A/B (``TND_V4_TP_INDEX_HEADS=1``):
        the indexer's 64 heads split like the query heads; its score is a sum
        over heads, so a rank scores its share and the all-reduce before the
        top-k completes it."""
        with _Env(TND_TP_WORLD_SIZE="4", TND_TP_RANK="3", TND_V4_TP_INDEX_HEADS="1"):
            tp = v4_tp_shard(flash_config())
        self.assertEqual((64, 16, 48, 128), (tp.index_heads_global, tp.index_heads_local,
                                             tp.index_head_lo, tp.index_head_dim))
        self.assertTrue(tp.index_sharded)
        with _Env(TND_TP_WORLD_SIZE="5", TND_TP_RANK="0", TND_V4_TP_INDEX_HEADS="1"), \
                self.assertRaisesRegex(RuntimeError, "index_n_heads"):
            # 5 divides none of the widths; the message names the first refusal
            # only, so pin it on a config where only the indexer refuses
            cfg2 = flash_config()
            cfg2.num_attention_heads, cfg2.o_groups, cfg2.n_routed_experts = 80, 5, 320
            cfg2.moe_intermediate_size, cfg2.index_n_heads = 2560, 48
            cfg2.quantization_config = None
            v4_tp_shard(cfg2)

    def test_dp_attention_keeps_every_head_and_shards_only_the_experts(self):
        """A1 of (``TND_V4_TP_DPA=1``): the
        attention is whole on every rank (64 of 64 heads, 8 of 8 groups), the
        experts split as before, and the head/group divisibility rules do not
        apply (5 ranks is fine when the experts divide)."""
        with _Env(TND_TP_WORLD_SIZE="4", TND_TP_RANK="3", TND_V4_TP_DPA="1"):
            tp = v4_tp_shard(flash_config())
        self.assertTrue(tp.dp_attention)
        self.assertEqual((64, 64, 0), (tp.n_heads_global, tp.n_heads_local, tp.head_lo))
        self.assertEqual((8, 8, 0), (tp.o_groups_global, tp.o_groups_local, tp.group_lo))
        self.assertEqual((256, 64, 192), (tp.n_routed_global, tp.n_routed_local, tp.expert_lo))
        self.assertEqual((64, 64, 0), (tp.index_heads_global, tp.index_heads_local, tp.index_head_lo))
        with _Env(TND_TP_WORLD_SIZE="4", TND_TP_RANK="3"):
            self.assertFalse(v4_tp_shard(flash_config()).dp_attention)
        cfg = flash_config()
        cfg.num_attention_heads, cfg.o_groups, cfg.n_routed_experts = 80, 5, 320
        cfg.moe_intermediate_size, cfg.index_n_heads = 2560, 48
        cfg.quantization_config = None
        with _Env(TND_TP_WORLD_SIZE="5", TND_TP_RANK="2", TND_V4_TP_DPA="1"):
            tp5 = v4_tp_shard(cfg)
        self.assertEqual((80, 80, 5, 5, 64), (tp5.n_heads_global, tp5.n_heads_local,
                                              tp5.o_groups_global, tp5.o_groups_local,
                                              tp5.n_routed_local))

    def test_not_v4_is_none(self):
        cfg = types.SimpleNamespace(num_hidden_layers=2, hidden_size=8)
        with _Env(TND_TP_WORLD_SIZE="2", TND_TP_RANK="0"):
            self.assertIsNone(v4_tp_shard(cfg))

    def test_refuses_a_world_that_cuts_a_group_or_a_scale_block(self):
        with _Env(TND_TP_WORLD_SIZE="3", TND_TP_RANK="0"):
            with self.assertRaisesRegex(RuntimeError, "o_groups=8"):
                v4_tp_shard(flash_config())
        with _Env(TND_TP_WORLD_SIZE="16", TND_TP_RANK="0"):
            with self.assertRaisesRegex(RuntimeError, "does not divide o_groups"):
                v4_tp_shard(flash_config())
        # 8 divides every count; the shared expert at 256 wide still slices on
        # a 128 block, but a 64-block checkpoint at world 8 would not for wo_b
        # columns (8 * 1024 / 8 = 1024, fine) -- make one that fails: width 96.
        cfg = flash_config()
        cfg.moe_intermediate_size = 96 * 8          # 96 per rank at world 8
        with _Env(TND_TP_WORLD_SIZE="8", TND_TP_RANK="0"):
            with self.assertRaisesRegex(RuntimeError, "block-FP8 scale grid"):
                v4_tp_shard(cfg)

    def test_tp_shard_dims_no_longer_refuses_v4(self):
        with _Env(TND_TP_WORLD_SIZE="4", TND_TP_RANK="2"):
            tp = tp_shard_dims(flash_config())
        self.assertEqual((4, 2, 16, 1), (tp.world, tp.rank, tp.num_heads, tp.num_kv_heads))
        self.assertEqual(4096, tp.hidden_size)
        self.assertEqual(512, tp.intermediate_size)


class SliceRuleTest(unittest.TestCase):

    def setUp(self):
        with _Env(TND_TP_WORLD_SIZE="4", TND_TP_RANK="1"):
            self.tp = v4_tp_shard(flash_config())

    def test_every_sharded_parameter(self):
        tp = self.tp
        cases = {
            "blocks.3.attn.wq_b.weight": (0, 16 * 512, 16 * 512),
            "blocks.3.attn.wq_b.scale": (0, 64, 64),
            "blocks.3.attn.attn_sink": (0, 16, 16),
            "blocks.3.attn.wo_a.weight": (0, 2 * 1024, 2 * 1024),
            "blocks.3.attn.wo_b.weight": (1, 2048, 2048),
            "blocks.3.attn.wo_b.scale": (1, 16, 16),
            "blocks.3.ffn.shared_experts.w1.weight": (0, 512, 512),
            "blocks.3.ffn.shared_experts.w3.scale": (0, 4, 4),
            "blocks.3.ffn.shared_experts.w2.weight": (1, 512, 512),
            "mtp.attn.wq_b.weight": (0, 16 * 512, 16 * 512),
        }
        for key, want in cases.items():
            self.assertEqual(want, tp_slice_spec(key, tp), key)
        # P1 of plan-2026-10-26: the indexer is whole on every rank
        for key in ("blocks.3.attn.indexer.wq_b.weight", "blocks.3.attn.indexer.wq_b.scale",
                    "blocks.3.attn.indexer.weights_proj.weight"):
            self.assertIsNone(tp_slice_spec(key, tp), key)

    def test_dp_attention_slices_no_attention_parameter(self):
        """Under ``TND_V4_TP_DPA=1`` the attention's rules return None (whole
        tensors); the experts' and the shared expert's still slice."""
        with _Env(TND_TP_WORLD_SIZE="4", TND_TP_RANK="1", TND_V4_TP_DPA="1"):
            tp = v4_tp_shard(flash_config())
        for key in ("blocks.3.attn.wq_b.weight", "blocks.3.attn.wq_b.scale",
                    "blocks.3.attn.attn_sink", "blocks.3.attn.wo_a.weight",
                    "blocks.3.attn.wo_b.weight", "blocks.3.attn.wo_b.scale",
                    "mtp.attn.wq_b.weight", "blocks.3.attn.indexer.wq_b.weight"):
            self.assertIsNone(tp_slice_spec(key, tp), key)
        self.assertEqual((0, 512, 512), tp_slice_spec("blocks.3.ffn.shared_experts.w1.weight", tp))
        self.assertEqual((1, 512, 512), tp_slice_spec("blocks.3.ffn.shared_experts.w2.weight", tp))

    def test_the_head_layout_slices_the_indexer(self):
        """``TND_V4_TP_INDEX_HEADS=1`` (P4 of plan-2026-10-19): the indexer's
        heads, 16 of 64 on rank 1."""
        with _Env(TND_TP_WORLD_SIZE="4", TND_TP_RANK="1", TND_V4_TP_INDEX_HEADS="1"):
            tp = v4_tp_shard(flash_config())
        cases = {
            "blocks.3.attn.indexer.wq_b.weight": (0, 16 * 128, 16 * 128),
            "blocks.3.attn.indexer.wq_b.scale": (0, 16, 16),
            "blocks.3.attn.indexer.weights_proj.weight": (0, 16, 16),
        }
        for key, want in cases.items():
            self.assertEqual(want, tp_slice_spec(key, tp), key)

    def test_replicated_parameters_are_untouched(self):
        for key in ("blocks.3.attn.wq_a.weight", "blocks.3.attn.wkv.weight",
                    "blocks.3.attn.indexer.compressor.wkv.weight", "blocks.3.ffn.gate.weight",
                    "blocks.3.attn.compressor.wkv.weight", "embed.weight",
                    "lm_head.weight", "blocks.3.hc_attn_fn"):
            self.assertIsNone(tp_slice_spec(key, self.tp), key)
        # a model with no indexer fields: the indexer rules slice nothing
        cfg = flash_config()
        del cfg.index_n_heads, cfg.index_head_dim
        with _Env(TND_TP_WORLD_SIZE="4", TND_TP_RANK="1"):
            tp0 = v4_tp_shard(cfg)
        self.assertIsNone(tp_slice_spec("blocks.3.attn.indexer.wq_b.weight", tp0))
        t = torch.arange(6.0)
        self.assertIs(t, tp_slice(t, "embed.weight", self.tp))

    def test_world1_slices_nothing(self):
        with _Env(TND_TP_WORLD_SIZE="1"):
            tp = v4_tp_shard(flash_config())
        self.assertIsNone(tp_slice_spec("blocks.3.attn.wq_b.weight", tp))

    def test_slice_is_a_view_of_the_right_rows(self):
        w = torch.arange(64 * 512 * 2, dtype=torch.float32).reshape(64 * 512, 2)
        got = tp_slice(w, "blocks.0.attn.wq_b.weight", self.tp)
        self.assertTrue(torch.equal(got, w[16 * 512:32 * 512]))
        with self.assertRaisesRegex(RuntimeError, "no slice"):
            tp_slice(torch.zeros(8, 2), "blocks.0.attn.wq_b.weight", self.tp)

    def test_expert_renumbering(self):
        self.assertEqual("blocks.5.ffn.experts.3.w1.weight",
                         tp_local_expert_key("blocks.5.ffn.experts.67.w1.weight", self.tp))
        self.assertEqual("blocks.5.ffn.gate.weight",
                         tp_local_expert_key("blocks.5.ffn.gate.weight", self.tp))


# ---- the parity rig: one full tiny stack vs a world-2 pair on CPU ------------

D, NH, HD, RD, WIN, VOCAB, HC = 32, 4, 32, 8, 8, 100, 4
RATIOS = [0, 4, 128, 4, 0]            # 4 layers + the MTP entry; both CSA kinds


def tiny_kwargs():
    return dict(compress_ratios=RATIOS, num_layers=4, dim=D, n_heads=NH,
                head_dim=HD, rope_head_dim=RD, q_lora_rank=16, o_lora_rank=8,
                o_groups=2, window_size=WIN, max_seq_len=256, vocab_size=VOCAB,
                hc_mult=HC, n_routed_experts=4, n_activated_experts=2,
                moe_inter_dim=8, num_hash_layers=1)


def tiny_shard(world: int, rank: int, index_heads: bool = False, dpa: bool = False) -> V4TpShard:
    """``index_heads``: the head layout of the indexer (P4, the A/B); the
    default is the rows layout (P1 of plan-2026-10-26), the indexer whole.
    ``dpa``: data-parallel attention (A1 of)
    the attention whole on every rank."""
    return V4TpShard(
        world=world, rank=rank, hidden_size=D, head_dim=HD, o_lora_rank=8,
        n_heads_global=NH, n_heads_local=NH if dpa else NH // world,
        head_lo=0 if dpa else rank * (NH // world),
        o_groups_global=2, o_groups_local=2 if dpa else 2 // world,
        group_lo=0 if dpa else rank * (2 // world),
        n_routed_global=4, n_routed_local=4 // world, expert_lo=rank * (4 // world),
        shared_inter_global=8, shared_inter_local=8 // world, inter_lo=rank * (8 // world),
        quant_block=None,
        index_heads_global=64,
        index_heads_local=64 // world if index_heads else 64,
        index_head_lo=rank * (64 // world) if index_heads else 0,
        index_head_dim=128)


class _PairGroup:
    """A two-rank group in one process: each rank's forward runs on its own
    thread, and `all_reduce` really sums both ranks' tensors (a rank that
    returned its own partial would fail the parity below)."""

    def __init__(self, world: int):
        self.world = world
        self.slots = [None] * world
        self.sums = [None] * world
        self.barrier = threading.Barrier(world, timeout=120)
        self.lock = threading.Lock()
        self.calls = [0] * world
        self.sp_calls = {}

    def all_reduce(self, rank: int, x: torch.Tensor) -> torch.Tensor:
        self.slots[rank] = x
        self.calls[rank] += 1
        self.barrier.wait()
        if rank == 0:
            total = sum(s.float() for s in self.slots).to(x.dtype)
            for r in range(self.world):
                self.sums[r] = total.clone()
        self.barrier.wait()
        out = self.sums[rank]
        self.barrier.wait()          # nobody overwrites `sums` before all read
        return out

    # T1 of the two collectives the
    # sequence-parallel block uses, with the same thread rendezvous. Counted
    # apart from the all-reduce so a test can say which kind a layer issued.
    def _exchange(self, rank, x, combine):
        self.slots[rank] = x
        self.barrier.wait()
        if rank == 0:
            for r in range(self.world):
                self.sums[r] = combine(r)
        self.barrier.wait()
        out = self.sums[rank]
        self.barrier.wait()
        return out

    def reduce_scatter_sum(self, rank: int, x: torch.Tensor) -> torch.Tensor:
        from tnd._tp_ops import reduce_scatter_rows_ref
        self.sp_calls[rank] = self.sp_calls.get(rank, [0, 0])
        self.sp_calls[rank][0] += 1
        return self._exchange(rank, x, lambda r: reduce_scatter_rows_ref(self.slots, r))

    def all_gather_rows(self, rank: int, x: torch.Tensor) -> torch.Tensor:
        from tnd._tp_ops import all_gather_rows_ref
        self.sp_calls[rank] = self.sp_calls.get(rank, [0, 0])
        self.sp_calls[rank][1] += 1
        return self._exchange(rank, x, lambda r: all_gather_rows_ref(self.slots).clone())


def _reduce_via(group_and_rank, x):
    group, rank = group_and_rank
    return group.all_reduce(rank, x)


def _rs_via(group_and_rank, x):
    group, rank = group_and_rank
    return group.reduce_scatter_sum(rank, x)


def _ag_via(group_and_rank, x):
    group, rank = group_and_rank
    return group.all_gather_rows(rank, x)


class _Callable:
    """A stand-in `experts_stacked` with no local route: callable, nothing else."""

    trtllm_layout = False
    n_experts = 2

    def __init__(self, fn):
        self.fn = fn

    def local_route_ok(self, pairs, cuda=True):
        return False

    def __call__(self, *a, **kw):
        return self.fn(*a, **kw)


class IndexerReduceTest(unittest.TestCase):
    """P4: every selection route takes ``reduce=`` between its score and its
    top-k. A rank's heads give a partial score; with ``reduce`` adding the
    other rank's partial, each route selects exactly what the whole-head
    model selects. CPU, torch twins; the kernels take the same argument."""

    def setUp(self):
        torch.manual_seed(1)
        from tnd import dsa_index as di
        self.di = di
        self.H, self.d, self.K = 8, 16, 24

    def _split(self, q, hw):
        h = self.H // 2
        return (q[..., :h, :], hw[..., :h]), (q[..., h:, :], hw[..., h:])

    def test_the_indexer_hook_is_identity_without_a_group(self):
        from tnd.models.deepseek_v4_compressor import V4Indexer
        ix = V4Indexer(D, 16, 8, 16, RD, 4, 4, n_heads_global=16)
        self.assertEqual((8, 16), (ix.n_heads, ix.n_heads_global))
        self.assertIsNone(ix.reduce)
        s = torch.randn(2, 5)
        self.assertIs(s, ix.tp_reduce(s))
        seen = []
        ix._tp_group, ix._tp_all_reduce = "G", lambda g, x: seen.append((g, x)) or x * 2
        self.assertTrue(torch.equal(s * 2, ix.reduce(s)))
        self.assertEqual("G", seen[0][0])

    def test_the_reduce_receives_the_score_not_a_hidden_sized_tensor(self):
        """What `tnd_tp.all_reduce_sum` must accept for P4: the indexer's
        ``[rows, Kc]`` fp32 score, whose last dim is the entry count in view
        (512 .. 16k), not the model's hidden size. The op's former
        ``last dim == hidden`` rule failed every graph capture of the first
        TP=4 run (autobench 39574328063); it is a payload-shape record now."""
        di = self.di
        seen = []
        q = torch.randn(1, 6, self.H, self.d); kv = torch.randn(1, self.K, self.d)
        hw = torch.rand(1, 6, self.H)
        di.build_dsa_index(q, kv, hw, 5, 4, reduce=lambda s: seen.append((tuple(s.shape), s.dtype, s.is_contiguous())) or s)
        self.assertEqual([((1, 6, self.K), torch.float32, True)], seen)
        seen.clear()
        valid = torch.ones(3, self.K, dtype=torch.bool)
        di.select_blocks_decode_chunked(torch.randn(3, 1, self.H, self.d), torch.randn(3, self.K, self.d),
                                        torch.rand(3, 1, self.H), valid, 7,
                                        reduce=lambda s: seen.append(tuple(s.shape)) or s)
        self.assertEqual([(3, self.K)], seen)

    def test_prefill_route(self):
        di = self.di
        q = torch.randn(1, 6, self.H, self.d); kv = torch.randn(1, self.K, self.d)
        hw = torch.rand(1, 6, self.H)
        want = di.build_dsa_index(q, kv, hw, 5, 4)
        (q0, h0), (q1, h1) = self._split(q, hw)
        other = di.index_scores(q1, kv, h1)
        got = di.build_dsa_index(q0, kv, h0, 5, 4, reduce=lambda s: s + other)
        self.assertTrue(torch.equal(want, got))
        # chunked over queries: the reduce sees each chunk, in order
        chunks = []

        def reduce_chunk(s):
            lo = sum(chunks)
            chunks.append(s.shape[1])
            return s + other[:, lo:lo + s.shape[1]]

        got2 = di.build_dsa_index(q0, kv, h0, 5, 4, max_score_elems=self.H // 2 * self.K * 2,
                                  reduce=reduce_chunk)
        self.assertEqual([2, 2, 2], chunks)
        self.assertTrue(torch.equal(want, got2))

    def test_decode_routes(self):
        di = self.di
        B = 3
        q = torch.randn(B, 1, self.H, self.d); kv = torch.randn(B, self.K, self.d)
        hw = torch.rand(B, 1, self.H)
        valid = torch.rand(B, self.K) < 0.8
        want = di.select_blocks_decode_chunked(q, kv, hw, valid, 7)
        (q0, h0), (q1, h1) = self._split(q, hw)
        other = di.index_scores(q1, kv, h1)[:, 0]
        got = di.select_blocks_decode_chunked(q0, kv, h0, valid, 7, reduce=lambda s: s + other)
        self.assertTrue(torch.equal(want, got))
        # shared keys: one key set for every row
        keys = torch.randn(self.K, self.d)
        want = di.select_blocks_shared_keys(q, keys, hw, valid, 7)
        other = di._shared_scores(q1, keys.t(), h1)
        got = di.select_blocks_shared_keys(q0, keys, h0, valid, 7, reduce=lambda s: s + other)
        self.assertTrue(torch.equal(want, got))
        flat = torch.arange(self.K) * 3
        sel, ent = di.select_blocks_shared_keys(q0, keys, h0, valid, 7, flat=flat,
                                                reduce=lambda s: s + other)
        self.assertTrue(torch.equal(want, sel))
        self.assertTrue(torch.equal(torch.where(sel >= 0, flat[sel.clamp(min=0)], sel), ent))
        # gathered: entries by flat id
        ents = torch.randn(40, self.d)
        ids = torch.randint(0, 40, (B, self.K))
        want = di.select_blocks_decode_gathered(q, ents, ids, valid, hw, 7)
        ids_m = torch.where(valid, ids, torch.full_like(ids, -1))
        other = di.index_score_gathered_ref(q1.reshape(B, -1, self.d), ents, ids_m, h1.reshape(B, -1))
        got = di.select_blocks_decode_gathered(q0, ents, ids, valid, h0, 7, reduce=lambda s: s + other)
        self.assertTrue(torch.equal(want, got))


class PairGroupCollectivesTest(unittest.TestCase):
    """T1: the rig's reduce_scatter_sum / all_gather_rows have the real
    two-rank semantics, so the sequence-parallel block (T2) can be checked
    against the full model on CPU."""

    def test_reduce_scatter_then_gather_is_the_all_reduce(self):
        world = 2
        g = _PairGroup(world)
        parts = [torch.randn(4, 3) for _ in range(world)]
        got = [None] * world

        def run(r):
            piece = g.reduce_scatter_sum(r, parts[r])
            self.assertEqual((2, 3), tuple(piece.shape))
            got[r] = g.all_gather_rows(r, piece)
        ts = [threading.Thread(target=run, args=(r,)) for r in range(world)]
        for t in ts: t.start()
        for t in ts: t.join()
        for r in range(world):
            torch.testing.assert_close(got[r], parts[0] + parts[1])
        self.assertEqual({0: [1, 1], 1: [1, 1]}, g.sp_calls)
        self.assertEqual([0, 0], g.calls, "no all-reduce was issued")


class ParityTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        with _Env():                       # no TP env: the plain full model
            cls.full = V4LayerStack(**tiny_kwargs())
        for p in cls.full.parameters():
            p.data.normal_(0.0, 0.2)
        cls.full.eval()
        cls.ids = torch.randint(0, VOCAB, (2, 12))
        with torch.no_grad():
            cls.want = cls.full(cls.ids)

    def _rank_stack(self, world, rank, index_heads: bool = False, dpa: bool = False):
        tp = tiny_shard(world, rank, index_heads=index_heads, dpa=dpa)
        st = V4LayerStack(**tiny_kwargs(), tp=tp)
        local = tp_slice_state_dict(self.full.state_dict(), tp)
        missing, unexpected = st.load_state_dict(local, strict=True), None
        st.eval()
        return st, tp

    def test_rank_stacks_are_built_at_local_dims(self):
        st, tp = self._rank_stack(2, 1)
        a = st.blocks[1].attn
        self.assertEqual((2, 1), (a.n_heads, a.n_groups))
        self.assertEqual((2 * HD, 16), tuple(a.wq_b.weight.shape))
        self.assertEqual((D, 1 * 8), tuple(a.wo_b.weight.shape))
        self.assertEqual(2, a.attn_sink.numel())
        f = st.blocks[1].ffn
        self.assertEqual((2, 2), (f.n_routed_local, f.ep_expert_offset))
        self.assertEqual(2, len(f.experts))
        self.assertEqual(4, f.shared_experts.w1.weight.shape[0])
        # P1 of plan-2026-10-26: the indexer is whole (64 of 64 heads), like
        # its compressor
        ix, full_ix = st.blocks[1].attn.indexer, self.full.blocks[1].attn.indexer
        self.assertEqual((64, 64), (ix.n_heads, ix.n_heads_global))
        self.assertFalse(ix.head_sharded)
        self.assertEqual(tuple(full_ix.wq_b.weight.shape), tuple(ix.wq_b.weight.shape))
        self.assertEqual((64, D), tuple(ix.weights_proj.weight.shape))
        self.assertEqual(ix.compressor.wkv.weight.shape, full_ix.compressor.wkv.weight.shape)
        self.assertIsNone(ix.reduce, "no group attached: no reduce call")
        self.assertIsNone(ix.row_local, "no group attached: no rows split")
        # the head layout (P4, the A/B): 32 of 64 heads on the rank
        st_h, _ = self._rank_stack(2, 1, index_heads=True)
        ix_h = st_h.blocks[1].attn.indexer
        self.assertEqual((32, 64), (ix_h.n_heads, ix_h.n_heads_global))
        self.assertTrue(ix_h.head_sharded)
        self.assertEqual((32 * 128, 16), tuple(ix_h.wq_b.weight.shape))
        self.assertEqual((32, D), tuple(ix_h.weights_proj.weight.shape))

    def test_local_ids(self):
        st, _ = self._rank_stack(2, 1)
        f = st.blocks[1].ffn
        ids = torch.tensor([[0, 1, 2, 3]])
        w = torch.tensor([[0.1, 0.2, 0.3, 0.4]])
        lid, lw = f._tp_local_ids(ids, w)
        self.assertEqual([[4, 4, 0, 1]], lid.tolist(), "sentinel = global count")
        self.assertTrue(torch.equal(w, lw), "grouped routes keep the weights")
        f.experts_stacked = types.SimpleNamespace(trtllm_layout=True)
        lid, lw = f._tp_local_ids(ids, w)
        self.assertEqual([[0, 0, 0, 1]], lid.tolist(), "trtllm: expert 0 ...")
        self.assertEqual([[0.0, 0.0, 0.3, 0.4]], [[round(v, 3) for v in lw[0].tolist()]],
                         "... at weight 0")

    def test_world2_matches_the_full_model_on_both_ranks(self):
        world = 2
        stacks = [self._rank_stack(world, r)[0] for r in range(world)]
        group = _PairGroup(world)
        for r, st in enumerate(stacks):
            st.attach_tp_group((group, r), _reduce_via)
        outs, errs = [None] * world, [None] * world

        def run(r):
            try:
                with torch.no_grad():
                    outs[r] = stacks[r](self.ids)
            except BaseException as e:            # noqa: BLE001 — surfaced below
                errs[r] = e
                group.barrier.abort()

        threads = [threading.Thread(target=run, args=(r,)) for r in range(world)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual([None, None], errs, f"a rank failed: {errs}")
        for r in range(world):
            torch.testing.assert_close(outs[r], self.want, atol=2e-4, rtol=2e-4,
                                       msg=f"rank {r} differs from the full model")
        self.assertTrue(torch.equal(outs[0], outs[1]), "ranks disagree")
        # two collectives per layer (after wo_b, after the MoE), nothing for
        # the indexer: whole on each rank, and with no row collective bound
        # it scores every row itself (P1 of plan-2026-10-26)
        self.assertEqual([2 * 4, 2 * 4], group.calls)
        for st in stacks:
            self.assertIsNone(st.blocks[1].attn.indexer.row_local)

    def test_world2_head_layout_reduces_the_score_once_per_csa_layer(self):
        """P4 of plan-2026-10-19 under ``TND_V4_TP_INDEX_HEADS=1``: a rank's
        heads give a partial score and one all-reduce per CSA layer completes
        it before the top-k; RATIOS has 2 CSA layers."""
        world = 2
        stacks = [self._rank_stack(world, r, index_heads=True)[0] for r in range(world)]
        group = _PairGroup(world)
        for r, st in enumerate(stacks):
            st.attach_tp_group((group, r), _reduce_via)
            self.assertTrue(st.blocks[1].attn.indexer.head_sharded)
            self.assertIsNotNone(st.blocks[1].attn.indexer.reduce)
        outs = self._run_pair(stacks, group, self.ids)
        for r in range(world):
            torch.testing.assert_close(outs[r], self.want, atol=2e-4, rtol=2e-4,
                                       msg=f"rank {r} differs from the full model")
        self.assertEqual([2 * 4 + 2, 2 * 4 + 2], group.calls)

    def test_world2_rows_layout_gathers_ids_once_per_csa_layer(self):
        """P1 of plan-2026-10-26 without sequence parallelism: the row gather
        alone is enough for the indexer to split its rows. Each rank scores
        its half of the 24 rows with every head; one all-gather of int32 ids
        per CSA layer, no score on the wire, the same logits."""
        world = 2
        stacks = [self._rank_stack(world, r)[0] for r in range(world)]
        group = _PairGroup(world)
        for r, st in enumerate(stacks):
            st.attach_tp_group((group, r), _reduce_via, reduce_scatter_sum=_rs_via,
                               all_gather_rows=_ag_via, world=world, rank=r)
            ix = st.blocks[1].attn.indexer
            self.assertIsNotNone(ix.row_local)
            self.assertIsNone(ix.reduce, "all the heads are here: nothing to sum")
            self.assertIsNone(st._sp, "no sequence parallelism was asked for")
        outs = self._run_pair(stacks, group, self.ids)
        for r in range(world):
            torch.testing.assert_close(outs[r], self.want, atol=2e-4, rtol=2e-4,
                                       msg=f"rank {r} differs from the full model")
        self.assertTrue(torch.equal(outs[0], outs[1]), "ranks disagree")
        self.assertEqual([2 * 4, 2 * 4], group.calls)
        # one all-gather per CSA layer (2 in RATIOS), no reduce-scatter
        self.assertEqual({0: [0, 2], 1: [0, 2]}, group.sp_calls)

    def test_the_local_expert_route_gets_global_ids_and_this_ranks_range(self):
        """P2: with a stacked-expert route that computes only local experts
        (`V4StackedExperts.forward_local`: trtllm, fi), the MoE hands it the
        gate's GLOBAL ids and this rank's (count, offset); every other route
        gets the sentinel ids of `_tp_local_ids`."""
        st, _ = self._rank_stack(2, 1)
        f = st.blocks[1].ffn
        xf = torch.zeros(3, D)
        ids = torch.tensor([[0, 3], [2, 1], [3, 3]])
        w = torch.full((3, 2), 0.5)
        seen = {}

        def forward_local(x, i, ww, num_experts, offset, out_dtype=torch.float32):
            seen.update(ids=i.clone(), E=num_experts, off=offset, dtype=out_dtype)
            return torch.zeros(x.shape[0], D)

        f.experts_stacked = types.SimpleNamespace(
            trtllm_layout=False, n_experts=2,
            local_route_ok=lambda pairs, cuda: seen.setdefault("pairs", (pairs, cuda)) and True,
            forward_local=forward_local)
        f._routed_in_place(xf, ids, w)
        self.assertEqual((6, False), seen["pairs"])
        self.assertTrue(torch.equal(ids, seen["ids"]), "global ids, untouched")
        self.assertEqual((4, 2, torch.float32), (seen["E"], seen["off"], seen["dtype"]))
        calls = []
        f.experts_stacked = types.SimpleNamespace(
            trtllm_layout=False, n_experts=2,
            local_route_ok=lambda pairs, cuda: False,
            __call__=lambda self_, x, i, ww, out_dtype=torch.float32: calls.append(i.clone())
            or torch.zeros(x.shape[0], D))
        f.experts_stacked = _Callable(lambda x, i, ww, **kw: calls.append(i.clone())
                                      or torch.zeros(x.shape[0], D))
        f._routed_in_place(xf, ids, w)
        self.assertEqual([[4, 1], [0, 4], [1, 1]], calls[0].tolist(),
                         "the sentinel route: local ids, another rank's expert -> E")

    def test_the_compaction_knob_hands_the_local_route_only_rows_with_a_local_pair(self):
        """P3 of plan-2026-10-26 (``TND_V4_TP_MOE_COMPACT=1``, eager): rows
        with no pair on this rank never reach `forward_local`; their partial
        is zero; the kept rows come back in place."""
        st, _ = self._rank_stack(2, 1)                    # rank 1 holds experts 2, 3
        f = st.blocks[1].ffn
        xf = torch.arange(4, dtype=torch.float32).view(4, 1).expand(4, D).contiguous()
        ids = torch.tensor([[0, 1], [2, 1], [3, 3], [0, 0]])
        w = torch.full((4, 2), 0.5)
        seen = {}

        def forward_local(x, i, ww, num_experts, offset, out_dtype=torch.float32):
            seen.update(rows=x[:, 0].clone(), ids=i.clone(), E=num_experts, off=offset)
            return x * 10.0

        f.experts_stacked = types.SimpleNamespace(
            trtllm_layout=False, n_experts=2, local_route_ok=lambda pairs, cuda: True,
            forward_local=forward_local)
        os.environ["TND_V4_TP_MOE_COMPACT"] = "1"
        try:
            out = f._routed_in_place(xf, ids, w)
        finally:
            os.environ.pop("TND_V4_TP_MOE_COMPACT", None)
        self.assertEqual([1.0, 2.0], seen["rows"].tolist(), "rows 1 and 2 hold a local pair")
        self.assertEqual([[2, 1], [3, 3]], seen["ids"].tolist(), "global ids, untouched")
        self.assertEqual((4, 2), (seen["E"], seen["off"]))
        self.assertEqual([0.0, 10.0, 20.0, 0.0], out[:, 0].tolist())
        self.assertEqual([0.0, 10.0, 20.0, 0.0], out[:, D - 1].tolist())
        # off (the default): every row goes to the kernel
        seen.clear()
        f._routed_in_place(xf, ids, w)
        self.assertEqual([0.0, 1.0, 2.0, 3.0], seen["rows"].tolist())

    def _run_pair(self, stacks, group, ids):
        world = len(stacks)
        outs, errs = [None] * world, [None] * world

        def run(r):
            try:
                with torch.no_grad():
                    outs[r] = stacks[r](ids)
            except BaseException as e:            # noqa: BLE001 — surfaced below
                errs[r] = e
                group.barrier.abort()
        threads = [threading.Thread(target=run, args=(r,)) for r in range(world)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        self.assertEqual([None, None], errs, f"a rank failed: {errs}")
        return outs

    def test_world2_sequence_parallel_matches_the_full_model(self):
        """T2 of the mHC mixing and the
        norms run on each rank's half of the rows; reduce-scatter after the
        attention and after the MoE, all-gather before them, one gather of the
        stream at the end. No all-reduce is left in the blocks (the indexer's
        score keeps its one per CSA layer)."""
        world = 2
        stacks = [self._rank_stack(world, r)[0] for r in range(world)]
        group = _PairGroup(world)
        for r, st in enumerate(stacks):
            st.attach_tp_group((group, r), _reduce_via, reduce_scatter_sum=_rs_via,
                               all_gather_rows=_ag_via, sequence_parallel=True,
                               world=world, rank=r)
            self.assertIsNone(st.blocks[1].attn._tp_all_reduce, "the attention emits its partial")
            self.assertIsNone(st.blocks[1].ffn._tp_all_reduce, "the MoE emits its partial")
            self.assertIsNone(st.blocks[1].attn.indexer._tp_all_reduce,
                              "every head is here: the score is never summed")
            self.assertIsNotNone(st.blocks[1].attn.indexer.row_local)
        outs = self._run_pair(stacks, group, self.ids)
        for r in range(world):
            torch.testing.assert_close(outs[r], self.want, atol=2e-4, rtol=2e-4,
                                       msg=f"rank {r} differs from the full model")
        self.assertTrue(torch.equal(outs[0], outs[1]), "ranks disagree")
        # no all-reduce anywhere
        self.assertEqual([0, 0], group.calls)
        # 2 reduce-scatters per layer; 2 all-gathers per layer + the stream once
        # + the indexer's ids once per CSA layer (2 in RATIOS)
        self.assertEqual({0: [2 * 4, 2 * 4 + 1 + 2], 1: [2 * 4, 2 * 4 + 1 + 2]}, group.sp_calls)

    def test_world2_sequence_parallel_head_layout_keeps_the_score_reduce(self):
        """The A/B layout (``TND_V4_TP_INDEX_HEADS=1``) under sequence
        parallelism: the torch route sums the partial score with one
        all-reduce per CSA layer, as T4's CPU form always did."""
        world = 2
        stacks = [self._rank_stack(world, r, index_heads=True)[0] for r in range(world)]
        group = _PairGroup(world)
        for r, st in enumerate(stacks):
            st.attach_tp_group((group, r), _reduce_via, reduce_scatter_sum=_rs_via,
                               all_gather_rows=_ag_via, sequence_parallel=True,
                               world=world, rank=r)
            self.assertIsNotNone(st.blocks[1].attn.indexer._tp_all_reduce, "the score still reduces")
            self.assertIsNone(st.blocks[1].attn.indexer.row_local)
        outs = self._run_pair(stacks, group, self.ids)
        for r in range(world):
            torch.testing.assert_close(outs[r], self.want, atol=2e-4, rtol=2e-4,
                                       msg=f"rank {r} differs from the full model")
        self.assertEqual([2, 2], group.calls)
        self.assertEqual({0: [2 * 4, 2 * 4 + 1], 1: [2 * 4, 2 * 4 + 1]}, group.sp_calls)

    def _decode_pair(self, env_sp: str | None, dpa: bool = False, b: int = 2):
        """World-2 sequence-parallel stacks and the full model, one
        `decode_step` each at pos 0 on fresh states; returns (outs, want, group)."""
        from tnd.models.deepseek_v4_decode import V4DecodeState
        world = 2
        if env_sp is None:
            os.environ.pop("TND_V4_TP_DECODE_SP", None)
        else:
            os.environ["TND_V4_TP_DECODE_SP"] = env_sp
        try:
            stacks = [self._rank_stack(world, r, dpa=dpa)[0] for r in range(world)]
            group = _PairGroup(world)
            for r, st in enumerate(stacks):
                st.attach_tp_group((group, r), _reduce_via, reduce_scatter_sum=_rs_via,
                                   all_gather_rows=_ag_via, sequence_parallel=True,
                                   world=world, rank=r)
            ids = self.ids[:b, :1]
            with torch.no_grad():
                want = self.full.decode_step(ids, V4DecodeState(self.full, b, 256, device="cpu"), 0)
            states = [V4DecodeState(st, b, 256, device="cpu") for st in stacks]
            outs, errs = [None] * world, [None] * world

            def run(r):
                try:
                    with torch.no_grad():
                        outs[r] = stacks[r].decode_step(ids, states[r], 0)
                except BaseException as e:            # noqa: BLE001 — surfaced below
                    errs[r] = e
                    group.barrier.abort()
            threads = [threading.Thread(target=run, args=(r,)) for r in range(world)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
            self.assertEqual([None, None], errs, f"a rank failed: {errs}")
        finally:
            os.environ.pop("TND_V4_TP_DECODE_SP", None)
        return outs, want, group

    def test_decode_loops_take_the_all_reduce_form_under_sequence_parallel(self):
        """D1 of plan-2026-10-26: under sequence parallelism a DECODE step
        keeps the stream whole and completes each sub-layer with one
        all-reduce: 2 collectives per layer, no reduce-scatter, no all-gather.
        v114 measured SP's four per layer as +0.9 ms on the decode intercept."""
        outs, want, group = self._decode_pair(None)
        for r, o in enumerate(outs):
            torch.testing.assert_close(o, want, atol=2e-4, rtol=2e-4,
                                       msg=f"rank {r} differs from the full model")
        self.assertTrue(torch.equal(outs[0], outs[1]), "ranks disagree")
        self.assertEqual([2 * 4, 2 * 4], group.calls)
        self.assertEqual({}, group.sp_calls, "no reduce-scatter and no all-gather in decode")

    def test_decode_sequence_parallel_is_the_a_b(self):
        """``TND_V4_TP_DECODE_SP=1`` restores the v114 form for an A/B: the
        rows split, 2 reduce-scatters + 2 all-gathers per layer + the stream
        gather, and no all-reduce."""
        outs, want, group = self._decode_pair("1")
        for r, o in enumerate(outs):
            torch.testing.assert_close(o, want, atol=2e-4, rtol=2e-4,
                                       msg=f"rank {r} differs from the full model")
        self.assertEqual([0, 0], group.calls)
        self.assertEqual({0: [2 * 4, 2 * 4 + 1], 1: [2 * 4, 2 * 4 + 1]}, group.sp_calls)

    def test_sequence_parallel_pads_rows_that_do_not_divide(self):
        """11 rows on 2 ranks: the stream is padded to 12 inside the step; the
        attention and the MoE see exactly the 11 real rows; the logits match."""
        world = 2
        ids = torch.randint(0, VOCAB, (1, 11))
        with torch.no_grad():
            want = self.full(ids)
        stacks = [self._rank_stack(world, r)[0] for r in range(world)]
        group = _PairGroup(world)
        for r, st in enumerate(stacks):
            st.attach_tp_group((group, r), _reduce_via, reduce_scatter_sum=_rs_via,
                               all_gather_rows=_ag_via, sequence_parallel=True,
                               world=world, rank=r)
        outs = self._run_pair(stacks, group, ids)
        for r in range(world):
            torch.testing.assert_close(outs[r], want, atol=2e-4, rtol=2e-4,
                                       msg=f"rank {r} differs from the full model")

    def test_world2_sequence_parallel_decode_uses_two_all_reduces_per_layer(self):
        """D1 of plan-2026-10-26: under sequence_parallel=True, decode steps
        keep the mHC stream full on every rank and complete each sub-layer with
        one all-reduce (2 collectives per layer, 0 SP collectives), while
        prefill and chunk steps keep ShardCtx. TND_V4_TP_DECODE_SP=1 restores
        ShardCtx on decode for A/B."""
        from tnd.models.deepseek_v4_decode import V4DecodeState
        world = 2
        tok = torch.randint(0, VOCAB, (2, 1))
        with torch.no_grad():
            full_state = V4DecodeState(self.full, 2, 16, device="cpu", dtype=torch.float32)
            want = self.full.decode_step(tok, full_state, pos=0)
        stacks = [self._rank_stack(world, r)[0] for r in range(world)]
        group = _PairGroup(world)
        for r, st in enumerate(stacks):
            st.attach_tp_group((group, r), _reduce_via, reduce_scatter_sum=_rs_via,
                               all_gather_rows=_ag_via, sequence_parallel=True,
                               world=world, rank=r)
        outs, errs = [None] * world, [None] * world

        def run_dec(r):
            try:
                with torch.no_grad():
                    st_state = V4DecodeState(stacks[r], 2, 16, device="cpu", dtype=torch.float32)
                    outs[r] = stacks[r].decode_step(tok, st_state, pos=0)
            except BaseException as e:            # noqa: BLE001
                errs[r] = e
                group.barrier.abort()

        threads = [threading.Thread(target=run_dec, args=(r,)) for r in range(world)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        self.assertEqual([None, None], errs, f"a rank failed: {errs}")
        for r in range(world):
            torch.testing.assert_close(outs[r], want, atol=2e-4, rtol=2e-4,
                                       msg=f"rank {r} differs from the full model")
        self.assertTrue(torch.equal(outs[0], outs[1]), "ranks disagree")
        self.assertEqual([2 * 4, 2 * 4], group.calls, "2 all-reduces per layer on decode")
        self.assertEqual({}, group.sp_calls, "no SP collectives on decode")

        # TND_V4_TP_DECODE_SP=1 restores ShardCtx on decode for A/B measurement
        group_sp = _PairGroup(world)
        for r, st in enumerate(stacks):
            st.attach_tp_group((group_sp, r), _reduce_via, reduce_scatter_sum=_rs_via,
                               all_gather_rows=_ag_via, sequence_parallel=True,
                               world=world, rank=r)
        with _Env(TND_V4_TP_DECODE_SP="1"):
            def run_dec_sp(r):
                try:
                    with torch.no_grad():
                        st_state = V4DecodeState(stacks[r], 2, 16, device="cpu", dtype=torch.float32)
                        outs[r] = stacks[r].decode_step(tok, st_state, pos=0)
                except BaseException as e:        # noqa: BLE001
                    errs[r] = e
                    group_sp.barrier.abort()
            threads = [threading.Thread(target=run_dec_sp, args=(r,)) for r in range(world)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
        self.assertEqual([None, None], errs)
        self.assertEqual([0, 0], group_sp.calls)
        self.assertEqual({0: [2 * 4, 2 * 4 + 1], 1: [2 * 4, 2 * 4 + 1]}, group_sp.sp_calls)
    # ---- A1 of data-parallel attention ----

    def _dpa_pair(self, ids, world=2):
        stacks = [self._rank_stack(world, r, dpa=True)[0] for r in range(world)]
        group = _PairGroup(world)
        for r, st in enumerate(stacks):
            st.attach_tp_group((group, r), _reduce_via, reduce_scatter_sum=_rs_via,
                               all_gather_rows=_ag_via, sequence_parallel=True,
                               world=world, rank=r)
        return stacks, group, self._run_pair(stacks, group, ids)

    def test_dp_attention_stacks_are_built_whole_and_never_sum_the_attention(self):
        st, tp = self._rank_stack(2, 1, dpa=True)
        self.assertTrue(tp.dp_attention)
        a = st.blocks[1].attn
        self.assertEqual((NH, 2), (a.n_heads, a.n_groups))
        self.assertEqual(tuple(self.full.blocks[1].attn.wq_b.weight.shape), tuple(a.wq_b.weight.shape))
        self.assertEqual(tuple(self.full.blocks[1].attn.wo_b.weight.shape), tuple(a.wo_b.weight.shape))
        self.assertEqual(2, len(st.blocks[1].ffn.experts), "the experts still split")
        group = _PairGroup(2)
        st.attach_tp_group((group, 1), _reduce_via, reduce_scatter_sum=_rs_via,
                           all_gather_rows=_ag_via, sequence_parallel=True, world=2, rank=1)
        self.assertIsNone(a._tp_all_reduce, "complete on this rank: nothing to sum")
        self.assertTrue(st._sp.dp_attention)
        self.assertIsNone(st.mtp.attn._tp_all_reduce if getattr(st, "mtp", None) is not None
                          else None)

    def test_world2_dp_attention_matches_the_full_model(self):
        """Each rank attends its half of the 24 rows with every head: one
        all-gather of x before the attention and NO collective after it (the
        rank's rows are complete and padded into the stream); the MoE keeps
        its all-gather + reduce-scatter. Per layer 3 collectives instead of 4."""
        stacks, group, outs = self._dpa_pair(self.ids)
        for r in range(2):
            torch.testing.assert_close(outs[r], self.want, atol=2e-4, rtol=2e-4,
                                       msg=f"rank {r} differs from the full model")
        self.assertTrue(torch.equal(outs[0], outs[1]), "ranks disagree")
        self.assertEqual([0, 0], group.calls, "no all-reduce anywhere")
        # 1 reduce-scatter per layer (the MoE); 2 all-gathers per layer + the
        # stream once + the indexer's ids once per CSA layer (2 in RATIOS)
        self.assertEqual({0: [4, 2 * 4 + 1 + 2], 1: [4, 2 * 4 + 1 + 2]}, group.sp_calls)

    def test_dp_attention_pads_rows_that_do_not_divide(self):
        """11 rows on 2 ranks: rank 0 attends rows 0..5, rank 1 rows 6..10;
        the pad row never reaches the attention; the logits match."""
        ids = torch.randint(0, VOCAB, (1, 11))
        with torch.no_grad():
            want = self.full(ids)
        _, _, outs = self._dpa_pair(ids)
        for r in range(2):
            torch.testing.assert_close(outs[r], want, atol=2e-4, rtol=2e-4,
                                       msg=f"rank {r} differs from the full model")

    def test_dp_attention_with_fewer_rows_than_ranks(self):
        """1 row on 2 ranks: rank 1's span is empty. It still runs every
        kernel (on row 0) and contributes nothing; the logits match."""
        ids = torch.randint(0, VOCAB, (1, 1))
        with torch.no_grad():
            want = self.full(ids)
        _, _, outs = self._dpa_pair(ids)
        for r in range(2):
            torch.testing.assert_close(outs[r], want, atol=2e-4, rtol=2e-4,
                                       msg=f"rank {r} differs from the full model")

    def test_dp_attention_decode_all_gathers_the_rows_and_all_reduces_the_moe(self):
        """A decode step under DPA keeps the all-reduce form (D1): the stream
        whole, each rank attends its rows, ONE all-gather of the attention's
        rows and ONE all-reduce of the MoE per layer. 2 rows on 2 ranks and
        1 row on 2 ranks (an empty span on rank 1) both match."""
        for b in (2, 1):
            outs, want, group = self._decode_pair(None, dpa=True, b=b)
            for r, o in enumerate(outs):
                torch.testing.assert_close(o, want, atol=2e-4, rtol=2e-4,
                                           msg=f"b={b}: rank {r} differs from the full model")
            self.assertTrue(torch.equal(outs[0], outs[1]), "ranks disagree")
            self.assertEqual([4, 4], group.calls, "one all-reduce per layer: the MoE")
            self.assertEqual({0: [0, 4], 1: [0, 4]}, group.sp_calls,
                             "one all-gather per layer: the attention's rows")

    def test_dp_attention_decode_sequence_parallel_a_b(self):
        """``TND_V4_TP_DECODE_SP=1`` under DPA: the rows split for the whole
        decode step; the attention is padded in, the MoE reduce-scattered."""
        outs, want, group = self._decode_pair("1", dpa=True)
        for r, o in enumerate(outs):
            torch.testing.assert_close(o, want, atol=2e-4, rtol=2e-4,
                                       msg=f"rank {r} differs from the full model")
        self.assertEqual([0, 0], group.calls)
        self.assertEqual({0: [4, 2 * 4 + 1], 1: [4, 2 * 4 + 1]}, group.sp_calls)

    def test_without_a_group_a_shard_is_a_partial_model(self):
        """Rule 2 of the TP plan: no runtime branch -- a sharded stack with no
        group attached simply emits its partial sums, so parity above is the
        collectives' doing, not a coincidence of the shard."""
        st, _ = self._rank_stack(2, 0)
        with torch.no_grad():
            out = st(self.ids)
        self.assertFalse(torch.allclose(out, self.want, atol=1e-3))


if __name__ == "__main__":
    unittest.main()


class ShardCtxTest(unittest.TestCase):
    """`deepseek_v4_seqpar.ShardCtx` on its own: rows, padding, the gathered and
    scattered shapes, with a stand-in group that holds every rank's tensor."""

    def test_shapes_and_padding(self):
        from tnd.models.deepseek_v4_seqpar import SeqPar, ctx_for
        from tnd._tp_ops import all_gather_rows_ref, reduce_scatter_rows_ref
        world = 2
        box = {}

        def rs(group, x):
            box.setdefault("rs", []).append(x)
            return reduce_scatter_rows_ref([x, x], group)        # both ranks send the same here
        def ag(group, x):
            return all_gather_rows_ref([x, x])
        sp = SeqPar(group=0, reduce_scatter_sum=rs, all_gather_rows=ag, world=world, rank=0)
        stream = torch.randn(1, 5, 4, 8)                          # 5 rows -> pad 6 -> 3 per rank
        c = sp.ctx(stream)
        self.assertEqual((5, 6), (c.rows, c.rows_pad))
        self.assertEqual((3, 4, 8), tuple(c.local.shape))
        self.assertTrue(torch.equal(c.local, stream.reshape(5, 4, 8)[:3]))
        x = torch.randn(3, 8)
        self.assertEqual((1, 5, 8), tuple(c.gather_x(x).shape))
        y = torch.randn(1, 5, 8)
        self.assertEqual((3, 8), tuple(c.scatter_y(y).shape))
        self.assertEqual((6, 8), tuple(box["rs"][0].shape), "padded before the reduce-scatter")
        self.assertEqual(0.0, float(box["rs"][0][5].abs().sum()), "the pad row is zero")
        self.assertEqual((1, 5, 4, 8), tuple(c.gather_stream(c.local).shape))
        ident = ctx_for(None, stream)
        self.assertIs(ident.local, stream)
        self.assertFalse(ident.active)
        self.assertIs(ident.gather_x(x), x)
        self.assertIsNone(ident.span())
        self.assertIs(ident.attn_y(x), x)
        # not DPA: no span, attn_y is the reduce-scatter
        self.assertIsNone(c.span())
        self.assertEqual((3, 8), tuple(c.attn_y(y).shape))

    def test_dp_attention_span_and_pad(self):
        """Under DPA the shard context names the rank's rows and pads the
        attention's complete rows into the stream without a collective; the
        all-reduce (decode) context all-gathers them instead."""
        from tnd.models.deepseek_v4_seqpar import SeqPar
        from tnd._tp_ops import all_gather_rows_ref
        sent = []

        def ag(group, x):
            sent.append(x)
            return all_gather_rows_ref([x, x])
        stream = torch.randn(1, 5, 4, 8)                          # 5 rows -> pad 6 -> 3 per rank
        for rank, want in ((0, (0, 3)), (1, (3, 5))):
            sp = SeqPar(group=0, reduce_scatter_sum=None, all_gather_rows=ag, world=2, rank=rank,
                        all_reduce=lambda g, x: x, dp_attention=True)
            c = sp.ctx(stream)
            self.assertTrue(c.dpa)
            self.assertEqual(want, c.span())
            n = want[1] - want[0]
            y = torch.randn(1, n, 8)
            out = c.attn_y(y)
            self.assertEqual((3, 8), tuple(out.shape))
            self.assertTrue(torch.equal(out[:n], y[0]))
            self.assertEqual(0.0, float(out[n:].abs().sum()), "pad rows are zero")
            d = sp.decode_ctx(stream)
            self.assertEqual(want, d.span())
            self.assertFalse(d.active)
            full = d.attn_y(y)
            self.assertEqual((1, 5, 8), tuple(full.shape))
            self.assertEqual((3, 8), tuple(sent[-1].shape), "padded to T/N before the gather")
        # one row on two ranks: rank 1's span is empty, its pad is all zeros
        sp = SeqPar(group=0, reduce_scatter_sum=None, all_gather_rows=ag, world=2, rank=1,
                    dp_attention=True)
        c = sp.ctx(torch.randn(1, 1, 4, 8))
        self.assertEqual((1, 1), c.span())
        self.assertEqual((1, 8), tuple(c.attn_y(torch.zeros(1, 0, 8)).shape))
