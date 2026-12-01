"""2c: per-layer compressed KV pools for DeepSeek-V4.

WHAT THIS GUARDS. V4 compresses KV by a different ratio on every layer
(`compress_ratios`: 0 uncompressed, 4 CSA, 128 HCA). `MLAPagedKVCache` holds one
tensor with a uniform stride and cannot express that. Two ways to get it wrong,
both silent:

  1. Keep the uniform stride. Costs ~8x the memory on V4-Flash -- 43.0 KiB/token
     against 5.41 -- so a 1M-token sequence needs 43 GiB instead of 5.4.
  2. Keep block_size=16 (TND's default). A ratio-128 layer then gets 16/128 =
     0.125 entries per logical block, which is not a layout; it is a wrong stride
     that reads whatever is next in memory.

The second is why the constructor refuses rather than rounds.

THE OFF-BY-ONE THIS PINS. `compress_ratios` carries one entry per layer PLUS one
for the MTP head. V4-Flash: 44 entries, 43 layers, trailing 0. The scope plan's
own §2 table counted all 44 -- AND priced every entry at width 576 -- landing
on 9.46 KiB/token. The true allocated cost is 5.41 KiB/token ({4:21, 128:20}
at width 512): three stacked errors -- the MTP head counted as a layer, the
ratio-0 pools that turned out to be dead, and the 64 rope dims added on top of
a head_dim that already contains them. The ±5% memory gate fails on a CORRECT
implementation if it is stated against 9.46, so the number matters.

RATIO-0 POOLS WERE REMOVED (2026-09-11). `ratio_layer_counts` still reports
{0:2, ...} -- the layers exist -- but `pools[0]` had ZERO readers: ratio-0
layers are served by the RUNNER's `V4PagedWindow` (the live window arena), so
the pool was dead storage. The cache no longer allocates it, `latent_cache()`
raises for a ratio-0 layer, and `bytes_per_token()` skips ratio-0.

WIDTH WAS CORRECTED 576 -> 512 (2026-09-11). The KV entry width is head_dim
itself -- the 64 rope dims are INSIDE the 512 (448 nope + 64 rope), not added
on top -- so the old 512+64=576 priced every entry ~12.5% high. The two
corrections COMPOUND: the pinned Flash figure went 8.33 -> 6.08 KiB/token
when the dead ratio-0 pools were dropped, then 6.08 -> 5.41 when the width
was fixed. 5.41 is the value derived at import time below (and exactly
`tnd.kv_cache.v4_per_token_budget` over the sliced ratios;
tests/test_v4_cache_binding.py pins that parity).

No GPU: every pool is allocated on CPU or not at all (`allocate=False`).
"""
from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_REPO, "python"))

import torch  # noqa: E402

from tnd.kv_cache import V4PagedKVCache  # noqa: E402

# The real DeepSeek-V4-Flash values, from config.json.
FLASH_RATIOS = ([0, 0] + [4, 128] * 20 + [4] + [0])   # 44 entries
FLASH_LAYERS = 43
WIDTH = 512   # config.json head_dim: the rope dims are INSIDE it (448 nope +
              # 64 rope), not additive. docs/models/reference/
              # deepseek-v4-flash/README.md:42-43; tnd/kernels/v4_compress.py
              # "head_dim: the cache entry width (512 on both V4 variants)".
              # The old 512+64=576 priced every entry ~12.5% high.
# DERIVED, not copied: the per-token cost of the ALLOCATED pools only
# (ratio-0 removed 2026-09-11 -- dead storage, zero readers; the runner's
# V4PagedWindow serves ratio-0 layers). {4:21, 128:20} at WIDTH, bf16:
# 21*512*2//4 + 20*512*2//128 = 5,536 B/token.
FLASH_COUNTS: dict = {}
for _r in FLASH_RATIOS[:FLASH_LAYERS]:
    FLASH_COUNTS[_r] = FLASH_COUNTS.get(_r, 0) + 1
FLASH_BPT = sum(n * WIDTH * 2 // r for r, n in FLASH_COUNTS.items() if r)
FLASH_KIB_PER_TOKEN = FLASH_BPT / 1024               # 5.41 KiB/token
FLASH_GIB_PER_MTOK = FLASH_BPT * 2 ** 20 / 2 ** 30   # 5.41 GiB per 1M tokens
FLASH_UNIFORM_MULTIPLE = (FLASH_LAYERS * WIDTH * 2) / FLASH_BPT   # ~7.95x


def _cache(**kw):
    d = dict(compress_ratios=FLASH_RATIOS, num_layers=FLASH_LAYERS, num_blocks=8,
             block_size=128, entry_width=WIDTH, sliding_window=128, max_num_seqs=2,
             dtype=torch.bfloat16, device="cpu", allocate=True)
    d.update(kw)
    return V4PagedKVCache(**d)


class FlashConfigIsWhatWeThinkTest(unittest.TestCase):
    """If the constants above drift from the checkpoint, every other test lies."""

    def test_the_fixture_matches_the_real_shape(self):
        self.assertEqual(44, len(FLASH_RATIOS))
        self.assertEqual({0, 4, 128}, set(FLASH_RATIOS))

    def test_trailing_entry_is_the_mtp_layer_and_is_excluded(self):
        c = _cache(allocate=False)
        self.assertEqual([0], c.trailing_ratios,
                         "the 44th entry is the MTP head, not a real layer")
        self.assertEqual(FLASH_LAYERS, len(c.ratios))

    def test_ratio_distribution_over_real_layers(self):
        """{0:2, 4:21, 128:20} -- NOT the plan's {0:3, ...}. The COUNTS stay
        after the ratio-0 removal: the layers exist and `ratio_of` still maps
        them; only the ALLOCATION is gone (the runner's V4PagedWindow serves
        ratio-0 layers, so pools[0] had zero readers)."""
        c = _cache(allocate=False)
        self.assertEqual({0: 2, 4: 21, 128: 20}, c.ratio_layer_counts)
        self.assertEqual(FLASH_LAYERS, sum(c.ratio_layer_counts.values()))

    def test_ratio_zero_layers_have_no_pool_and_refuse_latent_cache(self):
        """The removal, pinned: ratio-0 layers are counted but not allocated,
        and asking for their (nonexistent) latent view must raise -- the same
        fail-loud contract as the rest of the file -- not hand back a phantom
        view into some other pool."""
        c = _cache(num_blocks=4, block_size=128)
        self.assertNotIn(0, c.pools)
        for li in (0, 1):            # the two ratio-0 layers on Flash
            with self.assertRaises(ValueError) as cm:
                c.latent_cache(li)
            self.assertIn("ratio", str(cm.exception).lower())


class BlockSizeConstraintTest(unittest.TestCase):
    """Gate 1: a block must hold a whole number of compressed entries."""

    def test_default_block_size_16_is_refused(self):
        with self.assertRaises(ValueError) as cm:
            _cache(block_size=16, allocate=False)
        msg = str(cm.exception)
        self.assertIn("0.125", msg, "the message must name the fractional entry count")
        self.assertIn("128", msg)

    def test_64_is_refused_too(self):
        with self.assertRaises(ValueError):
            _cache(block_size=64, allocate=False)

    def test_128_and_256_are_accepted(self):
        for bs in (128, 256):
            c = _cache(block_size=bs, allocate=False)
            self.assertEqual(bs, c.block_size)

    def test_entries_per_block_is_exact_at_every_ratio(self):
        c = _cache(block_size=128, allocate=False)
        self.assertEqual(128, c.entries_per_block(0))
        self.assertEqual(32, c.entries_per_block(4))
        self.assertEqual(1, c.entries_per_block(128))

    def test_an_all_uncompressed_config_does_not_trip_the_constraint(self):
        """max_ratio degenerates to 1; block_size 16 is then legal."""
        c = V4PagedKVCache(compress_ratios=[0] * 5, num_layers=4, num_blocks=2,
                           block_size=16, entry_width=WIDTH, device="cpu",
                           allocate=False)
        self.assertEqual(16, c.entries_per_block(0))


class MemoryGateTest(unittest.TestCase):
    """Gate 2: the number 2c exists to move."""

    def test_flash_costs_5_41_kib_per_token(self):
        c = _cache(allocate=False)
        kib = c.bytes_per_token() / 1024
        self.assertAlmostEqual(FLASH_KIB_PER_TOKEN, kib, delta=0.05,
                               msg=f"expected ~{FLASH_KIB_PER_TOKEN:.2f} KiB/token, "
                                   f"got {kib:.2f}")

    def test_one_million_token_sequence_is_flash_gib_within_5_percent(self):
        c = _cache(allocate=False)
        gib = 1_048_576 * c.bytes_per_token() / 2 ** 30
        self.assertLess(abs(gib - FLASH_GIB_PER_MTOK) / FLASH_GIB_PER_MTOK, 0.05,
                        f"1M-token sequence should be ~{FLASH_GIB_PER_MTOK:.2f} GiB, "
                        f"got {gib:.2f}")

    def test_the_plans_9_46_figure_would_fail_this_gate(self):
        """Pins the correction: the plan's 9.46 KiB/token (MTP head counted as
        a real layer, ratio-0 pools included, priced at width 576) is far
        outside the ±5% band around the true figure, so the two numbers are
        not interchangeable and the plan's table is wrong.

        Retained through both corrections because both sides moved: the true
        figure dropped 8.33 -> 6.08 when pools[0] was deleted, and 6.08 -> 5.41
        when the width was corrected 576 -> 512, but 9.46 was never a
        statement about allocation -- it is the counting error this test
        exists to keep unforgotten."""
        self.assertGreater(abs(9.46 - FLASH_KIB_PER_TOKEN) / FLASH_KIB_PER_TOKEN,
                           0.05)

    def test_uniform_layout_would_cost_roughly_8x_more(self):
        """Recomputed against the post-correction denominator: the old 5.8x
        figure was stated against 8.33, which included the now-dead ratio-0
        term at the wrong width. The uniform layout itself is unchanged --
        only what it is compared against shrank (43.0 KiB/token against
        5.41, ~7.95x)."""
        c = _cache(allocate=False)
        uniform = FLASH_LAYERS * WIDTH * 2
        self.assertAlmostEqual(FLASH_UNIFORM_MULTIPLE,
                                uniform / c.bytes_per_token(), delta=0.01)

    def test_pool_bytes_match_the_per_token_cost(self):
        """The allocation and the arithmetic must agree -- otherwise one of
        them is a guess. num_blocks * block_size tokens are covered. After the
        ratio-0 removal this ALSO proves pools[0] is excluded: a cache that
        still allocated it would be exactly two full-width rows per block too
        big."""
        c = _cache(num_blocks=4, block_size=128)
        tokens = 4 * 128
        self.assertEqual(int(tokens * c.bytes_per_token()), c.pool_bytes())
        self.assertNotIn(0, c.pools, "ratio-0 pool must not be allocated")


    def test_window_pool_is_5_4_mib_per_sequence_on_flash(self):
        # DERIVED: 43 layers x 128 window x WIDTH 512 x 2 B = 5.375 MiB.
        c = _cache(allocate=False)
        self.assertEqual(FLASH_LAYERS * 128 * WIDTH * 2,
                         c.window_bytes_per_seq())
        self.assertAlmostEqual(5.4, c.window_bytes_per_seq() / 2 ** 20,
                               delta=0.05)


class PoolLayoutTest(unittest.TestCase):
    """Gate 2/3: one pool per ALLOCATED ratio, plus the window arena."""

    def test_one_pool_per_distinct_allocated_ratio(self):
        """Ratio 0 is deliberately absent: its pool was dead storage (zero
        readers -- the runner's V4PagedWindow serves those layers) and was
        removed 2026-09-11."""
        c = _cache()
        self.assertEqual({4, 128}, set(c.pools.keys()))

    def test_each_pool_holds_only_its_own_layers(self):
        """`ratio_layer_counts` still counts ratio-0 layers, but no pool
        exists for them -- so the shape check runs over the ALLOCATED ratios
        only."""
        c = _cache()
        self.assertEqual(set(c.pools), {r for r in c.ratio_layer_counts if r})
        for r, p in c.pools.items():
            self.assertEqual(c.ratio_layer_counts[r], p.shape[0])
            self.assertEqual(c.entries_per_block(r), p.shape[2])
            self.assertEqual(WIDTH, p.shape[3])

    def test_all_pools_share_one_block_id_space(self):
        """The property that keeps the C++ BlockManager untouched: every pool has
        the SAME num_blocks and only the depth differs."""
        c = _cache(num_blocks=8)
        for r, p in c.pools.items():
            self.assertEqual(8, p.shape[1], f"pool {r} disagrees on num_blocks")

    def test_window_pool_shape(self):
        c = _cache(sliding_window=128, max_num_seqs=2)
        self.assertEqual((FLASH_LAYERS, 2, 128, WIDTH), tuple(c.window.shape))

    def test_no_window_when_not_requested(self):
        c = _cache(sliding_window=0, max_num_seqs=0)
        self.assertIsNone(c.window)
        self.assertIsNone(c.window_cache(0))
        self.assertEqual(0, c.window_bytes_per_seq())


class HeterogeneousLayerLoopTest(unittest.TestCase):
    """Gate 4: both ends of the stack, not just the middle.

    Flash is ratio 0 at layers 0 and 1, ratio 0 again at 42, and alternates 4/128
    in between. A test that only touches the middle misses the ends -- risk 4 in
    the scope plan.
    """

    def test_the_ends_are_uncompressed_and_the_middle_alternates(self):
        """The FRONT is uncompressed, the back is not.

        Corrects an assumption in this item's own plan: layers 0 and 1 are ratio
        0, then 4/128 alternate, and the LAST REAL LAYER (42) is ratio 4. The
        trailing 0 sits at index 43 and belongs to the MTP head. So there is no
        uncompressed layer at the end of the stack to test against -- the
        heterogeneity is front-loaded.
        """
        c = _cache(allocate=False)
        self.assertEqual(0, c.ratio_of(0))
        self.assertEqual(0, c.ratio_of(1))
        self.assertEqual(4, c.ratio_of(2))
        self.assertEqual(128, c.ratio_of(3))
        self.assertEqual(4, c.ratio_of(42))
        self.assertEqual([0], c.trailing_ratios)

    def test_every_layer_has_exactly_one_slot(self):
        c = _cache(allocate=False)
        self.assertEqual(FLASH_LAYERS, len(c.layer_slot))
        self.assertEqual(set(range(FLASH_LAYERS)), set(c.layer_slot.keys()))

    def test_rows_are_dense_and_unique_within_each_pool(self):
        """Two layers sharing a row would alias -- one silently overwriting the
        other's KV, with no error anywhere."""
        c = _cache(allocate=False)
        seen: dict[int, list[int]] = {}
        for li, (r, row) in c.layer_slot.items():
            seen.setdefault(r, []).append(row)
        for r, rows in seen.items():
            self.assertEqual(sorted(rows), list(range(len(rows))),
                             f"pool {r} rows are not dense/unique: {sorted(rows)}")

    def test_latent_cache_round_trips_at_both_ratios_and_refuses_ratio_0(self):
        """The compressed layers still round-trip at both ends of the stack.
        The ratio-0 layers (0 and 1) no longer do -- their pool was removed
        (2026-09-11) and `latent_cache` must raise rather than hand back a
        view into storage nothing reads."""
        c = _cache(num_blocks=4, block_size=128)
        for li in (2, 3, 41, 42):
            v = c.latent_cache(li)
            self.assertEqual(c.entries_per_block(c.ratio_of(li)), v.shape[1])
            v[0, 0, 0] = 1.5
            self.assertEqual(1.5, float(c.latent_cache(li)[0, 0, 0]))
        for li in (0, 1):
            with self.assertRaises(ValueError):
                c.latent_cache(li)

    def test_writing_one_layer_does_not_disturb_another_at_the_same_ratio(self):
        c = _cache(num_blocks=2, block_size=128)
        c.latent_cache(2)[0, 0, 0] = 3.0       # ratio 4, row 0
        self.assertEqual(0.0, float(c.latent_cache(4)[0, 0, 0]))  # ratio 4, row 1

    def test_views_are_zero_copy(self):
        """A copy here would double the memory 2c exists to save."""
        c = _cache(num_blocks=2, block_size=128)
        r, row = c.layer_slot[2]
        self.assertEqual(c.pools[r][row].data_ptr(), c.latent_cache(2).data_ptr())


class ProVariantTest(unittest.TestCase):
    """Risk 3 of the scope plan: two variants, one code path.

    Pro is 61 layers / 384 experts / o_groups 16 / index_topk 1024; Flash is
    43 / 256 / 8 / 512. Everything must be config-driven. The sharpest difference
    for 2c is that **Pro has no uncompressed layer at all** -- {4:30, 128:31} --
    so any code that assumes a ratio-0 pool exists breaks on Pro and passes on
    Flash. That is exactly the "first hardcoded 8 or 512" failure the risk names.
    """

    # Real pattern from config.json: TWO 128s, then 4/128 alternating, last
    # real layer is 4, trailing 0 is the MTP head. Guessing the phase gives
    # {4:31, 128:30} -- the mirror image -- so this is read, not inferred.
    PRO_RATIOS = [128, 128] + [4, 128] * 29 + [4] + [0]   # 62 entries, 61 layers
    PRO_LAYERS = 61
    # DERIVED like Flash, from WIDTH and the layer counts: {4:30, 128:31} at
    # WIDTH 512, bf16: 30*512*2//4 + 31*512*2//128 = 7,928 B/token.
    PRO_COUNTS: dict = {}
    for _r in PRO_RATIOS[:PRO_LAYERS]:
        PRO_COUNTS[_r] = PRO_COUNTS.get(_r, 0) + 1
    PRO_BPT = sum(n * WIDTH * 2 // r for r, n in PRO_COUNTS.items() if r)
    PRO_KIB_PER_TOKEN = PRO_BPT / 1024               # 7.74 KiB/token
    PRO_GIB_PER_MTOK = PRO_BPT * 2 ** 20 / 2 ** 30   # 7.74 GiB per 1M tokens

    def _pro(self, **kw):
        d = dict(compress_ratios=self.PRO_RATIOS, num_layers=self.PRO_LAYERS,
                 num_blocks=4, block_size=128, entry_width=WIDTH,
                 sliding_window=128, max_num_seqs=2, dtype=torch.bfloat16,
                 device="cpu", allocate=False)
        d.update(kw)
        return V4PagedKVCache(**d)

    def test_the_fixture_matches_the_real_pro_shape(self):
        self.assertEqual(62, len(self.PRO_RATIOS))

    def test_pro_has_no_uncompressed_layers(self):
        c = self._pro()
        self.assertEqual({4: 30, 128: 31}, c.ratio_layer_counts)
        self.assertNotIn(0, c.ratio_layer_counts)
        self.assertEqual([0], c.trailing_ratios, "the 62nd entry is the MTP head")

    def test_no_ratio_zero_pool_is_allocated_for_pro(self):
        c = self._pro(allocate=True)
        self.assertEqual({4, 128}, set(c.pools.keys()))

    def test_pro_costs_7_74_kib_per_token(self):
        c = self._pro()
        self.assertAlmostEqual(self.PRO_KIB_PER_TOKEN,
                               c.bytes_per_token() / 1024, delta=0.05)

    def test_pro_one_million_tokens_within_5_percent_of_7_74_gib(self):
        c = self._pro()
        gib = 1_048_576 * c.bytes_per_token() / 2 ** 30
        self.assertLess(abs(gib - self.PRO_GIB_PER_MTOK)
                        / self.PRO_GIB_PER_MTOK, 0.05)

    def test_the_plans_9_83_pro_figure_would_also_fail_its_gate(self):
        """Same MTP off-by-one as Flash (and the same width-576 pricing):
        9.83 is far outside +/-5% of the derived 7.74."""
        self.assertGreater(abs(9.83 - self.PRO_KIB_PER_TOKEN)
                           / self.PRO_KIB_PER_TOKEN, 0.05)

    def test_pro_window_is_7_6_mib_per_seq(self):
        # DERIVED: 61 layers x 128 window x WIDTH 512 x 2 B = 7.63 MiB.
        c = self._pro()
        self.assertEqual(self.PRO_LAYERS * 128 * WIDTH * 2,
                         c.window_bytes_per_seq())
        self.assertAlmostEqual(7.6, c.window_bytes_per_seq() / 2 ** 20,
                               delta=0.05)

    def test_pro_last_real_layer_is_compressed(self):
        c = self._pro()
        self.assertEqual(4, c.ratio_of(60))

    def test_pro_round_trips_at_both_ratios(self):
        c = self._pro(allocate=True)
        for li in (0, 1, 59, 60):
            v = c.latent_cache(li)
            self.assertEqual(c.entries_per_block(c.ratio_of(li)), v.shape[1])
            v[0, 0, 0] = 2.5
            self.assertEqual(2.5, float(c.latent_cache(li)[0, 0, 0]))


class RefusalTest(unittest.TestCase):
    """A config we cannot represent must raise, not approximate."""

    def test_too_few_ratios_raises(self):
        with self.assertRaises(ValueError) as cm:
            V4PagedKVCache(compress_ratios=[0, 4], num_layers=43, num_blocks=1,
                           block_size=128, entry_width=WIDTH, device="cpu",
                           allocate=False)
        self.assertIn("cannot decide a ratio", str(cm.exception))

    def test_negative_ratio_raises(self):
        with self.assertRaises(ValueError):
            V4PagedKVCache(compress_ratios=[0, -4, 4], num_layers=3, num_blocks=1,
                           block_size=128, entry_width=WIDTH, device="cpu",
                           allocate=False)

    def test_zero_layers_raises(self):
        with self.assertRaises(ValueError):
            V4PagedKVCache(compress_ratios=[0], num_layers=0, num_blocks=1,
                           block_size=128, entry_width=WIDTH, device="cpu",
                           allocate=False)

    def test_standard_flashinfer_dispatch_can_never_fire(self):
        """Same fail-loud contract as MLAPagedKVCache: a V4 cache must not be
        mistakable for a standard paged cache."""
        c = _cache(allocate=False)
        for attr in ("_flashinfer_runner", "_flashinfer_prefill_runner",
                     "_mla_runner", "_attn_backend"):
            self.assertIsNone(getattr(c, attr))
        for attr in ("key_cache", "value_cache", "num_kv_heads"):
            self.assertFalse(hasattr(c, attr), f"V4 cache must not expose {attr}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
