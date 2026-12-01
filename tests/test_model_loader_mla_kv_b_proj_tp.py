"""MLA's `kv_b_proj` is the one attention weight the loader had no rule for.

Every other attention weight is covered by something:

    q_b_proj        fuse_role "q"        -> `_TP_ROW_ROLES`, tp.q_size
    o_proj          suffix               -> `_TP_COL_SUFFIXES`, tp.q_size
    embed/lm_head   suffix               -> `_TP_VOCAB_SUFFIXES`

`kv_b_proj` is `nn.Linear(kv_lora_rank, H * (P + V))` (models/deepseek.py), so
its per-head OUTPUT width is the non-RoPE key width plus the value width. That
is neither `head_dim` nor `kv_size`, and MLA builds no fused qkv, so the key
carries no fuse_role either. It matched no rule and `shard_tensor` returned the
full checkpoint tensor -- while `DeepseekV2Model.shard_for_tp` had already
narrowed the module through `_shard_linear_out`. Loader and model could not
both be right:

    RuntimeError: Shape mismatch for layers.0.self_attn.kv_b_proj.weight:
      expected (3584, 512), got (28672, 512). ... dim 0 differs by exactly the
      TP world (28672 == 3584 x 8): the MODEL sharded this parameter but the
      LOADER did not slice the checkpoint tensor.

Geometry here is zai-org/GLM-5.2-FP8's actual config, read from the hub:
64 heads, qk_nope 192, qk_rope 64, v_head_dim 256, kv_lora_rank 512. Those
numbers reproduce the observed shapes exactly -- 64 x (192+256) = 28672, and at
TP=8 one rank owns 8 x 448 = 3584 -- which is the check that the formula in
`shard_tensor` is the model's formula and not a plausible-looking substitute.
"""

from __future__ import annotations

import os
import sys
import types
import unittest

# Same import setup as the sibling loader tests: build/ FIRST so python/ ends up
# ahead of it, because build/ holds a cmake-staged copy of the whole package.
_HERE = os.path.dirname(os.path.abspath(__file__))
_PYTHON_DIR = os.path.join(os.path.dirname(_HERE), "python")
_BUILD_DIR = os.environ.get("TND_BUILD_DIR", os.path.join(os.path.dirname(_HERE), "build"))
if os.path.isdir(_BUILD_DIR):
    sys.path.insert(0, _BUILD_DIR)
sys.path.insert(0, _PYTHON_DIR)

import torch  # noqa: E402

# zai-org/GLM-5.2-FP8, config.json, read from the hub on 2026-08-24.
GLM52_MLA = dict(
    hidden_size=6144, num_attention_heads=64, num_key_value_heads=64,
    head_dim=192, qk_nope_head_dim=192, qk_rope_head_dim=64, v_head_dim=256,
    kv_lora_rank=512, intermediate_size=12288, moe_intermediate_size=2048,
    n_routed_experts=256, n_shared_experts=1, vocab_size=154880,
)

# The two shapes from the failing run, spelled out so a reader can check the
# arithmetic without running anything.
GLOBAL_KV_B_ROWS = 64 * (192 + 256)      # 28672
LOCAL_KV_B_ROWS_TP8 = 8 * (192 + 256)    # 3584
KV_LORA_RANK = 512


def _env_tp(world, rank, fn):
    old = (os.environ.get("TND_TP_WORLD_SIZE"), os.environ.get("TND_TP_RANK"))
    os.environ["TND_TP_WORLD_SIZE"] = str(world)
    os.environ["TND_TP_RANK"] = str(rank)
    try:
        return fn()
    finally:
        for k, v in zip(("TND_TP_WORLD_SIZE", "TND_TP_RANK"), old):
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _loader_tp(world, rank=0, **over):
    """The shard the LOADER builds -- `_tp_shard_for_loader`, not
    `tp_shard_dims`. The MLA fields are set by that function's MLA branch, so
    going through the generic deducer would test a shard the loader never
    uses."""
    from tnd.model_loader import _tp_shard_for_loader
    cfg = types.SimpleNamespace(**{**GLM52_MLA, **over})
    return _env_tp(world, rank, lambda: _tp_shard_for_loader(cfg))


class TheShardCarriesTheMlaHeadWidthsTest(unittest.TestCase):
    def test_both_widths_are_present_and_are_the_config_values(self):
        tp = _loader_tp(8)
        self.assertEqual(192, tp.qk_nope_head_dim)
        self.assertEqual(256, tp.v_head_dim)

    def test_they_are_not_divided_by_the_world(self):
        """Per-HEAD widths. `num_heads` shards; the head's own dimensions do
        not, and dividing them would silently change the model."""
        for world in (1, 2, 8):
            with self.subTest(world=world):
                tp = _loader_tp(world)
                self.assertEqual(192, tp.qk_nope_head_dim)
                self.assertEqual(256, tp.v_head_dim)

    def test_v_head_dim_is_stored_independently_of_the_head_dim_override(self):
        """`_tp_shard_for_loader` also overwrites `head_dim` with `v_head_dim`,
        a targeted hack whose comment says it is for `o_proj` and runner
        geometry. `kv_b_proj` must not quietly become a second consumer of it,
        so the value is carried in its own field."""
        tp = _loader_tp(8)
        self.assertEqual(tp.v_head_dim, tp.head_dim)   # true today...
        # ...and the rule still holds when they are made to differ.
        import dataclasses
        moved = dataclasses.replace(tp, head_dim=999)
        self.assertEqual(256, moved.v_head_dim)

    def test_a_dense_model_leaves_them_unset(self):
        """A Llama has no MLA. None means "this model has no such dimension",
        not a number that happens to work."""
        from tnd.config import tp_shard_dims
        cfg = types.SimpleNamespace(
            hidden_size=4096, num_attention_heads=32, num_key_value_heads=8,
            head_dim=128, intermediate_size=11008, vocab_size=32000)
        tp = _env_tp(8, 0, lambda: tp_shard_dims(cfg))
        self.assertIsNone(tp.qk_nope_head_dim)
        self.assertIsNone(tp.v_head_dim)

    def test_the_new_fields_are_optional(self):
        """Adding them as REQUIRED would break every hand-listed TpShard(...)
        call site -- the exact failure the MoE-width change hit."""
        from tnd.config import TpShard
        tp = TpShard(world=1, rank=0, hidden_size=64, head_dim=8, num_heads=8,
                     num_kv_heads=8, intermediate_size=128, vocab_size=32,
                     vocab_padded=32, vocab_unpadded=32)
        self.assertIsNone(tp.qk_nope_head_dim)
        self.assertIsNone(tp.v_head_dim)


class KvBProjIsSlicedOnDimZeroTest(unittest.TestCase):
    def _weight(self):
        return torch.zeros(GLOBAL_KV_B_ROWS, KV_LORA_RANK)

    def test_the_failing_shape_now_slices_to_what_the_model_expects(self):
        """The regression, in the numbers from."""
        from tnd.model_loader import shard_tensor
        out = shard_tensor("layers.0.self_attn.kv_b_proj.weight", None,
                           self._weight(), _loader_tp(8))
        self.assertEqual((LOCAL_KV_B_ROWS_TP8, KV_LORA_RANK), tuple(out.shape))

    def test_every_rank_gets_a_distinct_contiguous_band(self):
        """A slice that is the right SHAPE but the wrong OFFSET is a wrong
        model that loads cleanly, so pin the offsets, not just the size."""
        from tnd.model_loader import shard_tensor
        w = torch.arange(
            GLOBAL_KV_B_ROWS * KV_LORA_RANK, dtype=torch.float32
        ).reshape(GLOBAL_KV_B_ROWS, KV_LORA_RANK)
        seen = []
        for rank in range(8):
            out = shard_tensor("layers.0.self_attn.kv_b_proj.weight", None, w,
                               _loader_tp(8, rank=rank))
            self.assertEqual((LOCAL_KV_B_ROWS_TP8, KV_LORA_RANK),
                             tuple(out.shape))
            seen.append(out)
            expected_first_row = rank * LOCAL_KV_B_ROWS_TP8 * KV_LORA_RANK
            self.assertEqual(float(expected_first_row), float(out[0, 0]))
        self.assertTrue(torch.equal(torch.cat(seen, dim=0), w),
                        "the eight shards must reassemble into the original")

    def test_world_one_is_the_identity(self):
        from tnd.model_loader import shard_tensor
        w = self._weight()
        out = shard_tensor("layers.0.self_attn.kv_b_proj.weight", None, w,
                           _loader_tp(1))
        self.assertEqual(tuple(w.shape), tuple(out.shape))

    def test_a_tensor_the_config_does_not_describe_is_refused(self):
        """Law 1: a silently mis-sliced weight is a wrong model, not a degraded
        one. The message must name both the expectation and the arithmetic."""
        from tnd.model_loader import shard_tensor
        bad = torch.zeros(GLOBAL_KV_B_ROWS + 448, KV_LORA_RANK)
        with self.assertRaises(RuntimeError) as ctx:
            shard_tensor("layers.0.self_attn.kv_b_proj.weight", None, bad,
                         _loader_tp(8))
        msg = str(ctx.exception)
        self.assertIn(str(GLOBAL_KV_B_ROWS), msg)
        self.assertIn("qk_nope", msg)

    def test_it_is_not_confused_for_kv_a_proj(self):
        """`kv_a_proj_with_mqa` is the MQA latent and is REPLICATED on every
        rank. A suffix rule that caught it would shard a tensor that must not
        be sharded."""
        from tnd.model_loader import shard_tensor
        w = torch.zeros(576, 6144)
        out = shard_tensor("layers.0.self_attn.kv_a_proj_with_mqa.weight",
                           None, w, _loader_tp(8))
        self.assertEqual(tuple(w.shape), tuple(out.shape))

    def test_the_width_is_not_q_size_and_not_kv_size(self):
        """The whole point: this weight's per-head width is a THIRD number.
        If it ever coincides with one of the other two, this test stops being
        able to tell a correct rule from a lucky one -- so assert it does not."""
        tp = _loader_tp(8)
        self.assertNotEqual(LOCAL_KV_B_ROWS_TP8, tp.q_size)
        self.assertNotEqual(LOCAL_KV_B_ROWS_TP8, tp.kv_size)


class MlaGeometryMissingIsRefusedTest(unittest.TestCase):
    def test_an_mla_key_with_no_mla_geometry_raises_rather_than_guesses(self):
        """Reaching the kv_b_proj branch with the fields unset means
        `_tp_shard_for_loader` did not recognise the config as MLA. Guessing a
        width there would load a wrong model silently."""
        from tnd.config import tp_shard_dims
        from tnd.model_loader import shard_tensor
        cfg = types.SimpleNamespace(
            hidden_size=6144, num_attention_heads=64, num_key_value_heads=64,
            head_dim=192, intermediate_size=12288, vocab_size=154880)
        tp = _env_tp(8, 0, lambda: tp_shard_dims(cfg))
        with self.assertRaises(RuntimeError) as ctx:
            shard_tensor("layers.0.self_attn.kv_b_proj.weight", None,
                         torch.zeros(GLOBAL_KV_B_ROWS, KV_LORA_RANK), tp)
        self.assertIn("qk_nope_head_dim", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()


class TheHeadCountIsOnlyDividedOnceTest(unittest.TestCase):
    """Run 32682539770 logged both derivations, two lines apart:

        TP dense sharding: world=8 rank=0 -- heads 8 ...   (64 // 8, right)
        TP dense sharding: world=8 rank=0 -- heads 1 ...   (8 // 8,  wrong)

    `DeepseekV2Model.shard_for_tp` writes `config.num_attention_heads =
    local_H` so runners size with the rank-local count. On a TP load it runs
    BEFORE the weight walk ("sharding model geometry ... BEFORE weight load"),
    and the walk calls `_tp_shard_for_loader` again -- dividing the
    already-local number a second time. The weight walk used the second, so
    every head-width check was 8x too small and `kv_b_proj` was rejected
    against `1 local heads x world 8`.

    This is a LATENT bug the kv_b_proj rule merely exposed: `o_proj` reads
    `tp.q_size = num_heads * head_dim` and would have been checked against
    2048 columns instead of 16384. It dies on kv_b_proj first only because
    that key is walked earlier.
    """

    def test_a_second_derivation_gives_the_same_local_count(self):
        from tnd.config import tp_shard_dims
        cfg = types.SimpleNamespace(**GLM52_MLA)
        first = _env_tp(8, 0, lambda: tp_shard_dims(cfg))
        self.assertEqual(8, first.num_heads)          # 64 // 8
        # what shard_for_tp does to the config:
        # `tp_shard_dims` already stamped via `global_num_attention_heads`;
        # this is only the write-back `shard_for_tp` performs.
        cfg.num_attention_heads = first.num_heads
        second = _env_tp(8, 0, lambda: tp_shard_dims(cfg))
        self.assertEqual(8, second.num_heads,
                         "the second derivation divided the local count again")

    def test_without_the_stamp_the_bug_reproduces(self):
        """Pins the mechanism, so the fix cannot be mistaken for a coincidence
        and a revert cannot pass quietly."""
        from tnd.config import tp_shard_dims
        cfg = types.SimpleNamespace(**GLM52_MLA)
        cfg.num_attention_heads = 8          # already localized, no stamp
        self.assertEqual(1, _env_tp(8, 0, lambda: tp_shard_dims(cfg)).num_heads)

    def test_the_kv_b_proj_width_survives_the_second_derivation(self):
        """The end-to-end property: the shape that failed in production."""
        from tnd.config import tp_shard_dims
        from tnd.model_loader import shard_tensor, _tp_shard_for_loader
        cfg = types.SimpleNamespace(**GLM52_MLA)
        first = _env_tp(8, 0, lambda: tp_shard_dims(cfg))
        cfg.num_attention_heads = first.num_heads      # the mutation
        tp = _env_tp(8, 0, lambda: _tp_shard_for_loader(cfg))
        out = shard_tensor("layers.0.self_attn.kv_b_proj.weight", None,
                           torch.zeros(GLOBAL_KV_B_ROWS, KV_LORA_RANK), tp)
        self.assertEqual((LOCAL_KV_B_ROWS_TP8, KV_LORA_RANK), tuple(out.shape))

    def test_o_proj_has_the_same_latent_exposure(self):
        """Named so the next reader knows kv_b_proj was not special."""
        from tnd.config import tp_shard_dims
        cfg = types.SimpleNamespace(**GLM52_MLA)
        first = _env_tp(8, 0, lambda: tp_shard_dims(cfg))
        cfg.num_attention_heads = first.num_heads
        second = _env_tp(8, 0, lambda: tp_shard_dims(cfg))
        self.assertEqual(first.q_size, second.q_size)

    def test_a_config_that_was_never_sharded_is_unaffected(self):
        from tnd.config import tp_shard_dims
        cfg = types.SimpleNamespace(**GLM52_MLA)
        self.assertEqual(8, _env_tp(8, 0, lambda: tp_shard_dims(cfg)).num_heads)
        self.assertEqual(64, _env_tp(1, 0, lambda: tp_shard_dims(cfg)).num_heads)


class TheStampIsOwnedByOneFunctionTest(unittest.TestCase):
    """Two call sites each remembering to preserve the value is the shape that
    produced the bug. `global_num_attention_heads` stamps on first READ, so
    whichever of `tp_shard_dims` and `shard_for_tp` runs first preserves it for
    the other, and neither has to know about the other."""

    def test_first_read_stamps_and_later_reads_are_stable(self):
        from tnd.config import global_num_attention_heads as g
        cfg = types.SimpleNamespace(num_attention_heads=64)
        self.assertEqual(64, g(cfg))
        cfg.num_attention_heads = 8          # the shard_for_tp write-back
        self.assertEqual(64, g(cfg), "the stamp did not survive the mutation")

    def test_it_stamps_the_attribute_the_model_side_also_reads(self):
        from tnd.config import global_num_attention_heads as g
        cfg = types.SimpleNamespace(num_attention_heads=64)
        g(cfg)
        self.assertEqual(64, cfg._tnd_global_num_attention_heads)

    def test_a_config_that_cannot_be_stamped_still_answers(self):
        """A frozen/slotted config must degrade to the old behaviour, not
        raise -- losing idempotency is survivable, an exception at model load
        is not."""
        class Frozen:
            __slots__ = ("num_attention_heads",)
            def __init__(self): self.num_attention_heads = 64
        from tnd.config import global_num_attention_heads as g
        self.assertEqual(64, g(Frozen()))

    def test_the_model_reads_the_head_count_through_the_helper(self):
        """`shard_for_tp` must not keep its own copy of the rule. Asserted on
        the source because constructing a DeepseekV2Model here would need a
        real weight-bearing module tree -- and a hand-simulated `shard_for_tp`
        is exactly what let three mutants survive in this file's first pass."""
        import pathlib as _p
        src = (_p.Path(__file__).resolve().parents[1]
               / "python" / "tnd" / "models" / "deepseek.py").read_text()
        body = src.split("def shard_for_tp", 1)[1].split("\n    def ", 1)[0]
        self.assertIn("global_num_attention_heads(config)", body)
        self.assertNotIn("H = config.num_attention_heads", body,
                         "shard_for_tp is deriving H itself again")
