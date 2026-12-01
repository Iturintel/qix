"""2e gate: the lightning indexer's selected block set must match the reference.

WHY THIS IS A CORRECTNESS TEST AND NOT A TUNING TEST. CSA attends only the blocks
this indexer picks. A wrong set is wrong attention with NO error raised anywhere
-- the model reads the wrong context and produces fluent, wrong output. There is
no downstream assertion that would catch it.

The oracle below is transcribed from DeepSeek's ``inference/model.py:Indexer.forward``
independently of ``tnd.dsa_index``.

THE FOUR THINGS THAT CHANGE THE SELECTED SET, each pinned:

  1. ReLU BEFORE the head sum. Clamping after the sum lets negative per-head
     affinities cancel positive ones -- a different function, same shapes.
  2. Learned per-head weights applied AFTER the ReLU, not a uniform mean.
  3. Causality is per BLOCK: query s sees block t only when t < (s+1)//ratio,
     because a block is not formed until all `ratio` of its tokens exist.
  4. The ``-1`` sentinel. topk always returns k ids even when fewer than k blocks
     are visible -- the surplus are -inf ties. Read as block 0 they point at real
     memory holding another sequence's context.

The module this replaces was a 40-line stub doing ``q @ w.T``: no compressor, no
ReLU, no head weights, no causal mask, no sentinel. It could not have been right.
"""
from __future__ import annotations

import inspect
import os
import sys
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

import tnd.dsa_index as dsa_index  # noqa: E402
from tnd.dsa_index import (  # noqa: E402
    build_dsa_index,
    compress_slot_idxs,
    causal_block_mask,
    index_scores,
    select_blocks,
)

NH, HD = 8, 128        # heads kept small; head_dim is V4's real 128


# ---------------------------------------------------------------- the oracle
def ref_index(q, kv, weights, index_topk, ratio, seqlen, offset=0, prefill=True):
    """Transcribed from Indexer.forward (scoring + mask + topk + sentinel)."""
    score = torch.einsum("bshd,btd->bsht", q, kv)
    score = (score.relu() * weights.unsqueeze(-1)).sum(dim=2)
    nb = kv.shape[1]
    if prefill:
        mask = (torch.arange(nb).repeat(seqlen, 1)
                >= torch.arange(1, seqlen + 1).unsqueeze(1) // ratio)
        score = score + torch.where(mask, float("-inf"), 0.0)
    idxs = score.topk(min(index_topk, nb), dim=-1)[1]
    if prefill:
        m = idxs >= torch.arange(1, seqlen + 1).unsqueeze(1) // ratio
        idxs = torch.where(m, -1, idxs + offset)
    else:
        idxs = idxs + offset
    return score, idxs


def _inputs(b=2, s=16, nb=4, ratio=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(b, s, NH, HD, generator=g)
    kv = torch.randn(b, nb, HD, generator=g)
    w = torch.randn(b, s, NH, generator=g) * (HD ** -0.5) * (NH ** -0.5)
    return q, kv, w


class ScoringTest(unittest.TestCase):

    def test_scores_match_the_reference_bitwise(self):
        q, kv, w = _inputs(seed=1)
        want, _ = ref_index(q, kv, w, 512, 4, q.shape[1], prefill=False)
        got = index_scores(q, kv, w)
        self.assertTrue(torch.equal(got, want),
                        f"max diff {(got-want).abs().max().item():.3e}")

    def test_relu_comes_before_the_head_sum(self):
        """Construct a case where the two orders differ: one head strongly
        negative, another positive. ReLU-first keeps only the positive."""
        q = torch.zeros(1, 1, 2, HD)
        kv = torch.zeros(1, 1, HD)
        kv[0, 0, 0] = 1.0
        q[0, 0, 0, 0] = 3.0        # head 0 -> +3
        q[0, 0, 1, 0] = -5.0       # head 1 -> -5
        w = torch.ones(1, 1, 2)
        relu_first = index_scores(q, kv, w)
        sum_first = (torch.einsum("bshd,btd->bsht", q, kv)
                     * w.unsqueeze(-1)).sum(dim=2).relu()
        self.assertAlmostEqual(3.0, relu_first.item(), places=5)
        self.assertAlmostEqual(0.0, sum_first.item(), places=5)
        self.assertNotAlmostEqual(relu_first.item(), sum_first.item())

    def test_head_weights_are_per_head_not_a_mean(self):
        q = torch.zeros(1, 1, 2, HD)
        kv = torch.zeros(1, 1, HD); kv[0, 0, 0] = 1.0
        q[0, 0, 0, 0] = 1.0
        q[0, 0, 1, 0] = 1.0
        w = torch.tensor([[[10.0, 0.0]]])     # head 1 silenced
        self.assertAlmostEqual(10.0, index_scores(q, kv, w).item(), places=5)

    def test_shape_errors_are_explicit(self):
        q, kv, w = _inputs()
        with self.assertRaises(ValueError):
            index_scores(q[:, :, 0], kv, w)                  # q not 4-D
        with self.assertRaises(ValueError) as cm:
            index_scores(q, kv.unsqueeze(1), w)              # kv not 3-D
        self.assertIn("indexer's own compressed", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            index_scores(q, kv[..., :64], w)                 # head_dim mismatch
        self.assertIn("head_dim mismatch", str(cm.exception))
        with self.assertRaises(ValueError):
            index_scores(q, kv, w[:, :, :1])                 # weights shape


class CausalBlockMaskTest(unittest.TestCase):

    def test_block_is_visible_only_once_all_its_tokens_exist(self):
        m = causal_block_mask(seqlen=9, num_blocks=3, ratio=4)
        # query s sees block t iff t < (s+1)//4
        for s in range(9):
            visible = (s + 1) // 4
            for t in range(3):
                self.assertEqual(t >= visible, bool(m[s, t]),
                                 f"query {s}, block {t}")

    def test_early_queries_see_nothing(self):
        """s < ratio-1 has no complete block: the whole row is masked."""
        m = causal_block_mask(seqlen=8, num_blocks=2, ratio=4)
        self.assertTrue(bool(m[0].all()) and bool(m[1].all()) and bool(m[2].all()))
        self.assertFalse(bool(m[3].all()), "query 3 completes block 0")

    def test_matches_the_reference_expression(self):
        s, nb, r = 20, 5, 4
        want = (torch.arange(nb).repeat(s, 1)
                >= torch.arange(1, s + 1).unsqueeze(1) // r)
        self.assertTrue(torch.equal(causal_block_mask(s, nb, r), want))

    def test_ratio_128_mask(self):
        m = causal_block_mask(seqlen=300, num_blocks=2, ratio=128)
        self.assertTrue(bool(m[126].all()), "no block until 128 tokens")
        self.assertFalse(bool(m[127, 0]), "block 0 exists at token 128")
        self.assertTrue(bool(m[127, 1]), "block 1 does not yet")


class SelectionTest(unittest.TestCase):

    def test_selected_set_matches_the_reference_exactly(self):
        """THE 2e GATE."""
        for seed, (b, s, nb, ratio, topk) in enumerate([
            (2, 16, 4, 4, 2), (2, 16, 4, 4, 512), (1, 300, 2, 128, 1),
            (2, 32, 8, 4, 4),
        ]):
            q, kv, w = _inputs(b, s, nb, ratio, seed=seed + 10)
            _, want = ref_index(q, kv, w, topk, ratio, s)
            got = build_dsa_index(q, kv, w, topk, ratio)
            self.assertTrue(torch.equal(got, want),
                            f"case {seed}: index sets differ")

    def test_the_minus_one_sentinel_is_used_not_block_zero(self):
        q, kv, w = _inputs(1, 8, 2, 4, seed=20)
        idx = build_dsa_index(q, kv, w, 2, 4)
        # queries 0..2 complete no block -> every id must be -1
        self.assertTrue(bool((idx[0, :3] == -1).all()),
                        "early queries must select nothing, not block 0")
        self.assertTrue(bool((idx[0, 3:] >= 0).any()),
                        "later queries must select something")

    def test_offset_applies_to_valid_ids_only(self):
        q, kv, w = _inputs(1, 8, 2, 4, seed=21)
        a = build_dsa_index(q, kv, w, 2, 4, offset=0)
        b = build_dsa_index(q, kv, w, 2, 4, offset=100)
        self.assertTrue(bool((b[a == -1] == -1).all()),
                        "the sentinel must not be shifted into a real id")
        self.assertTrue(torch.equal(b[a >= 0], a[a >= 0] + 100))

    def test_decode_has_no_mask_and_no_sentinel(self):
        """During decode every existing block is visible."""
        q, kv, w = _inputs(1, 1, 4, 4, seed=22)
        idx = build_dsa_index(q, kv, w, 2, 4, prefill=False)
        self.assertTrue(bool((idx >= 0).all()))

    def test_k_is_clamped_to_the_blocks_that_exist(self):
        q, kv, w = _inputs(1, 16, 3, 4, seed=23)
        idx = build_dsa_index(q, kv, w, 512, 4)
        self.assertEqual(3, idx.shape[-1], "cannot select more blocks than exist")

    def test_flash_and_pro_topk_both_work(self):
        for topk in (512, 1024):
            q, kv, w = _inputs(1, 8, 4, 4, seed=24)
            self.assertEqual(4, build_dsa_index(q, kv, w, topk, 4).shape[-1])

    def test_zero_blocks_returns_an_empty_selection(self):
        q = torch.randn(1, 4, NH, HD)
        kv = torch.zeros(1, 0, HD)
        w = torch.randn(1, 4, NH)
        self.assertEqual(0, select_blocks(index_scores(q, kv, w), 512, 4).shape[-1])


class HcaAttendsEveryBlockTest(unittest.TestCase):
    """HCA (ratio 128) does NOT use the indexer.

    The reference builds an `Indexer` only under `compress_ratio == 4`. A
    ratio-128 layer attends every compressed block it has. Getting this backwards
    is costly in both directions: running the indexer on an HCA layer selects a
    subset of an already 128x-compressed history, and skipping it on a CSA layer
    leaves 21 of Flash's 43 layers attending blocks they were meant to filter.
    """

    @staticmethod
    def ref(ratio, seqlen, start_pos, offset):
        if start_pos > 0:
            return torch.arange(0, (start_pos + 1) // ratio) + offset
        m = torch.arange(seqlen // ratio).repeat(seqlen, 1)
        mask = m >= torch.arange(1, seqlen + 1).unsqueeze(1) // ratio
        return torch.where(mask, -1, m + offset)

    def test_matches_the_reference_in_every_regime(self):
        for ratio in (4, 128):
            for sp in (0, 1, 5, 200, 999):
                for sl in (1, 16, 300):
                    self.assertTrue(
                        torch.equal(compress_slot_idxs(ratio, sl, sp, 7),
                                    self.ref(ratio, sl, sp, 7)),
                        f"ratio={ratio} start_pos={sp} seqlen={sl}")

    def test_prefill_masks_blocks_that_do_not_exist_yet(self):
        idx = compress_slot_idxs(4, 16, 0, 0)
        self.assertTrue(bool((idx[0] == -1).all()), "token 0 completes no block")
        self.assertEqual(0, int(idx[3, 0]), "token 3 completes block 0")

    def test_offset_shifts_only_valid_ids(self):
        idx = compress_slot_idxs(4, 16, 0, 100)
        self.assertTrue(bool((idx[idx >= 0] >= 100).all()))
        self.assertTrue(bool((idx == -1).any()), "sentinels must survive the shift")

    def test_ratio_zero_is_refused(self):
        with self.assertRaises(ValueError):
            compress_slot_idxs(0, 16, 0, 0)


class DeadStubIsGoneTest(unittest.TestCase):

    def test_the_module_no_longer_does_a_bare_matmul_selection(self):
        import inspect

        import tnd.dsa_index as m
        src = inspect.getsource(m)
        self.assertIn("relu", src)
        self.assertIn("causal_block_mask", src)
        self.assertIn("einsum", src)

    def test_it_loads_from_the_source_tree_not_a_stale_build_copy(self):
        """tests/ can resolve `tnd` to build/tnd, which on this checkout is a
        six-week-old COPY (that is why test_dsa_parity.py fails importing a
        function the source has). Assert we are testing the real file."""
        import tnd.dsa_index as m
        self.assertIn(os.path.join("python", "tnd"), m.__file__,
                      f"imported {m.__file__} -- that is not the source tree")


class ScoreTilingTest(unittest.TestCase):
    """`index_scores` materialises `[b, s, n_heads, n_blocks]` before it
    collapses heads, and at long context that is the prefill step's largest
    allocation (7.9 GB per layer at 60k, plan-2026-10-10 §2.5).
    `TND_V4_INDEX_SCORE_MAX_MB` makes it walk the block axis in tiles instead.

    The collapse sums over HEADS and block t reads only `indexer_kv[:, t]`, so
    a tile computes the same FUNCTION the whole tensor would. It is not the
    same BITS: the head_dim contraction is a matmul whose reduction order
    follows the operand shape, so a narrower tile rounds differently in the
    last place (measured 1.2e-06 here). These tests therefore pin fp32-rounding
    closeness plus the property that actually matters downstream -- that
    `select_blocks` ranks out the same block ids."""

    def setUp(self):
        dsa_index._LOGGED_SCORE.clear()
        self.addCleanup(dsa_index._LOGGED_SCORE.clear)

    def _clean_env(self, **over):
        env = {k: v for k, v in os.environ.items() if k != dsa_index.ENV_SCORE_MAX_MB}
        env.update(over)
        return mock.patch.dict(os.environ, env, clear=True)

    def test_tiling_computes_the_same_function_to_fp32_rounding(self):
        """Not bit-for-bit, and the docstring says why: the head_dim
        contraction is a matmul whose reduction order follows the operand
        shape, so a narrower tile rounds differently in the last bits. What is
        pinned is that the difference stays at fp32 noise for every tile
        width, including one block per tile."""
        q, kv, w = _inputs(b=2, s=16, nb=64, seed=7)
        with self._clean_env():
            want = index_scores(q, kv, w)
        for mb, note in ((0.0005, "~1 block per tile"), (0.01, "a few blocks"),
                         (0.05, "most blocks")):
            with self._clean_env(**{dsa_index.ENV_SCORE_MAX_MB: str(mb)}):
                got = index_scores(q, kv, w)
            self.assertEqual(got.shape, want.shape, note)
            torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5, msg=note)
        # no tiling at all must be the untouched path, so that one IS exact
        with self._clean_env(**{dsa_index.ENV_SCORE_MAX_MB: "1000"}):
            self.assertTrue(torch.equal(index_scores(q, kv, w), want))

    def test_the_blocks_selected_are_the_same_ones(self):
        """The scores exist to be ranked, so this is the property that has to
        survive tiling: `select_blocks` must choose the same block ids."""
        q, kv, w = _inputs(b=2, s=16, nb=64, seed=11)
        with self._clean_env():
            base = select_blocks(index_scores(q, kv, w), 8, 4, prefill=False)
        for mb in (0.0005, 0.01, 0.05):
            with self._clean_env(**{dsa_index.ENV_SCORE_MAX_MB: str(mb)}):
                got = select_blocks(index_scores(q, kv, w), 8, 4, prefill=False)
            self.assertEqual(
                [sorted(r.tolist()) for r in base.reshape(-1, base.shape[-1])],
                [sorted(r.tolist()) for r in got.reshape(-1, got.shape[-1])],
                f"{mb} MB: a different set of blocks was selected")

    def test_a_tile_covers_the_whole_axis_when_the_tensor_already_fits(self):
        q, kv, w = _inputs(b=1, s=4, nb=8)
        with self._clean_env(**{dsa_index.ENV_SCORE_MAX_MB: "1000"}):
            self.assertEqual(dsa_index.score_tile_blocks(q, kv), kv.shape[1],
                             "under the ceiling nothing is tiled")

    def test_the_tile_is_derived_from_the_per_block_cost(self):
        q, kv, w = _inputs(b=2, s=16, nb=64)
        per_block = q.shape[0] * q.shape[1] * q.shape[2] * q.element_size()
        with self._clean_env(**{dsa_index.ENV_SCORE_MAX_MB: str(10 * per_block / (1 << 20))}):
            self.assertEqual(dsa_index.score_tile_blocks(q, kv), 10)
        # a ceiling smaller than one block still makes progress, never 0
        with self._clean_env(**{dsa_index.ENV_SCORE_MAX_MB: "0.0000001"}):
            self.assertEqual(dsa_index.score_tile_blocks(q, kv), 1)

    def test_unset_leaves_the_untiled_path_exactly_as_it_was(self):
        q, kv, w = _inputs(b=2, s=16, nb=64)
        with self._clean_env():
            self.assertEqual(dsa_index.score_max_bytes(), 0)
            self.assertEqual(dsa_index.score_tile_blocks(q, kv), kv.shape[1])

    def test_a_typo_is_ignored_with_a_warning_not_a_silent_change(self):
        q, kv, w = _inputs(b=1, s=4, nb=8)
        for raw in ("sixteen", "-1", "nan"):
            dsa_index._LOGGED_SCORE.clear()
            with self._clean_env(**{dsa_index.ENV_SCORE_MAX_MB: raw}), \
                    self.assertLogs("tnd.dsa_index", level="WARNING") as logs:
                self.assertEqual(dsa_index.score_max_bytes(), 0, raw)
            self.assertIn(dsa_index.ENV_SCORE_MAX_MB,
                          " ".join(r.getMessage() for r in logs.records))

    def test_an_infinite_ceiling_is_no_ceiling(self):
        """`inf` is an unlimited ceiling, so it must read as "no ceiling" (0),
        not crash converting infinity to bytes. The same holds for a
        finite value so large that its byte count overflows float64."""
        q, kv, w = _inputs(b=2, s=16, nb=64, seed=5)
        with self._clean_env():
            want = index_scores(q, kv, w)
        for raw in ("inf", "+inf", "Infinity", "1e308"):
            with self._clean_env(**{dsa_index.ENV_SCORE_MAX_MB: raw}), \
                    self.assertNoLogs("tnd.dsa_index", level="WARNING"):
                self.assertEqual(dsa_index.score_max_bytes(), 0, raw)
                self.assertEqual(dsa_index.score_tile_blocks(q, kv), kv.shape[1], raw)
                self.assertTrue(torch.equal(index_scores(q, kv, w), want), raw)

    def test_an_invalid_ceiling_is_ignored_and_the_warning_names_value_and_rule(self):
        """NaN, a negative number (`-inf` included) and non-numbers stay
        invalid: they are ignored with a warning that names the value and the
        rule, so the new `inf` case does not widen what is accepted."""
        for raw in ("nan", "-inf", "-5", "lots"):
            dsa_index._LOGGED_SCORE.clear()
            with self._clean_env(**{dsa_index.ENV_SCORE_MAX_MB: raw}), \
                    self.assertLogs("tnd.dsa_index", level="WARNING") as logs:
                self.assertEqual(dsa_index.score_max_bytes(), 0, raw)
            msg = " ".join(r.getMessage() for r in logs.records)
            self.assertIn(repr(raw), msg)
            self.assertIn("non-negative number of megabytes", msg)

    def test_the_tile_decision_reads_only_shapes(self):
        """It must stay capturable: a tile count that depended on device data
        would make a replayed graph disagree with the one captured."""
        src = inspect.getsource(dsa_index.score_tile_blocks)
        for forbidden in (".item()", ".tolist()", ".cpu()", "torch.equal"):
            self.assertNotIn(forbidden, src, forbidden)

    def test_the_tiled_output_keeps_the_untiled_dtype(self):
        """The untiled result's dtype is the promotion of q's and the head
        weights': a bf16 q with fp32 weights scores in fp32. An `out` buffer
        allocated in q's dtype would round every tile down to bf16 and lose
        precision only when the ceiling is set -- the worst kind of bug,
        because the default path would stay correct."""
        q, kv, w = _inputs(b=1, s=8, nb=32, seed=3)
        q, kv, w = q.bfloat16(), kv.bfloat16(), w.float()
        with self._clean_env():
            want = index_scores(q, kv, w)
        self.assertEqual(want.dtype, torch.float32, "the premise of this test")
        with self._clean_env(**{dsa_index.ENV_SCORE_MAX_MB: "0.001"}):
            got = index_scores(q, kv, w)
        self.assertEqual(got.dtype, want.dtype, "tiling changed the dtype")
        torch.testing.assert_close(got, want, rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
