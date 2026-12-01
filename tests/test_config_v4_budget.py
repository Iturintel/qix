"""V4-aware KV-pool budget arithmetic in ``tnd.config``.

DeepSeek-V4 stores per-layer CSA/HCA pools instead of a uniform latent (MLA)
or K/V-pair (GQA) cache, and the serving path allocates two more
capacity-scaled storages per logical block: the block-addressed
``V4PagedWindow`` arena (per block ``num_layers * block_size * head_dim *
dtype_size``) and the fp32 compressor m/l/acc rings. ``_per_block_kv_bytes``
must price all three, and ``compute_auto_num_gpu_blocks`` must derive the
block count purely from that honest per-block figure — the old per-sequence
window reserve modeled a ring the serving path never allocates (the live
window IS the block-addressed arena) and is gone.

Every expectation is computed independently from the shape constants below,
never by calling the production formula under test (no tautology).

CPU-only: no torch device is touched; the dtype is a plain string.
"""

from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

from tnd.config import (  # noqa: E402
    _auto_safety_headroom_bytes,
    _per_block_kv_bytes,
    _v4_ratios,
    compute_auto_num_gpu_blocks,
)

# DeepSeek-V4-Flash shape: 43 hidden layers (one MTP entry trails the ratios),
# head_dim 512, indexer head_dim 128, sliding window 128, bf16 (dtype_size 2).
V4_HEAD_DIM = 512
V4_INDEX_HEAD_DIM = 128
V4_LAYERS = 43
V4_WINDOW = 128
V4_DTYPE_SIZE = 2
V4_RATIOS = [0, 0] + [4, 128] * 20 + [4, 0]  # 44 entries; trailing MTP 0
assert len(V4_RATIOS) == V4_LAYERS + 1

# Sliced to the real layers, Flash runs 21 CSA (ratio 4) + 20 HCA (ratio 128)
# layers. The trailing MTP 0 and the two leading 0s own no pool, no window
# row is charged for them (the arena is sized by num_hidden_layers), and no
# accumulator ring exists at ratio 0.
FLASH_R4_COUNT = V4_RATIOS[:V4_LAYERS].count(4)
FLASH_R128_COUNT = V4_RATIOS[:V4_LAYERS].count(128)
assert FLASH_R4_COUNT == 21 and FLASH_R128_COUNT == 20

# Per-token pools + indexer arena, from the constants: a CSA layer stores
# head_dim/4 compressed KV plus a head_dim//4-wide slice of the indexer arena
# at index_head_dim (21 * (256 + 64) = 6720); an HCA layer stores head_dim/128
# (20 * 8 = 160). 6880 B/token — matches tnd.kv_cache.v4_per_token_budget,
# which prices exactly these two per-token terms.
FLASH_POOLS_IDX_PER_TOKEN = (
    FLASH_R4_COUNT * (V4_HEAD_DIM * V4_DTYPE_SIZE // 4
                      + V4_INDEX_HEAD_DIM * V4_DTYPE_SIZE // 4)
    + FLASH_R128_COUNT * (V4_HEAD_DIM * V4_DTYPE_SIZE // 128)
)
assert FLASH_POOLS_IDX_PER_TOKEN == 6880

# V4PagedWindow allocates [n_layers, num_blocks*block_size + 1, head_dim]:
# every token position's window KV, addressed by flat slot — per block that
# is num_layers * block_size * head_dim * dtype_size, scaling with pool
# capacity, never with the number of live sequences.
FLASH_WINDOW_ARENA_PER_BLOCK = (
    V4_LAYERS * 128 * V4_HEAD_DIM * V4_DTYPE_SIZE
)
assert FLASH_WINDOW_ARENA_PER_BLOCK == 5_636_096

# fp32 (m, l, acc) compressor rings: 3 buffers x 4 B per open entry, ``coff``
# deep (2 where windows overlap — CSA/ratio 4 — 1 otherwise), per layer at
# head_dim width; plus the indexer lane's own ring at index_head_dim for
# every CSA layer (21*2*512*12 + 20*1*512*12 + 21*2*128*12).
FLASH_ACCUM_PER_BLOCK = (
    FLASH_R4_COUNT * 2 * V4_HEAD_DIM * 3 * 4
    + FLASH_R128_COUNT * 1 * V4_HEAD_DIM * 3 * 4
    + FLASH_R4_COUNT * 2 * V4_INDEX_HEAD_DIM * 3 * 4
)
assert FLASH_ACCUM_PER_BLOCK == 445_440

# The honest Flash per-block total (6880*128 + 5,636,096 + 445,440).
FLASH_HONEST_PER_BLOCK = (
    FLASH_POOLS_IDX_PER_TOKEN * 128
    + FLASH_WINDOW_ARENA_PER_BLOCK
    + FLASH_ACCUM_PER_BLOCK
)
assert FLASH_HONEST_PER_BLOCK == 6_962_176


def _v4_flash_cfg():
    return SimpleNamespace(
        compress_ratios=list(V4_RATIOS),
        num_hidden_layers=V4_LAYERS,
        head_dim=V4_HEAD_DIM,
        index_head_dim=V4_INDEX_HEAD_DIM,
        sliding_window=V4_WINDOW,
        hidden_size=V4_HEAD_DIM * 16,
        num_attention_heads=16,
    )


def _qwen25_1_5b_cfg():
    # GQA 12:2, head_dim=128, 28 layers — no compress_ratios, the generic path.
    return SimpleNamespace(
        num_hidden_layers=28,
        hidden_size=1536,
        num_attention_heads=12,
        num_key_value_heads=2,
        head_dim=128,
    )


def setUpModule():
    """These pin the DEFAULT (bf16) per-block budget. `TND_V4_WINDOW_FP8` changes
    it on purpose, so clear it rather than let an exported flag silently rewrite
    what the numbers below mean; the fp8 budget is pinned in
    tests/test_v4_fp8_window.py::AccountingTest."""
    global _SAVED_FP8
    _SAVED_FP8 = os.environ.pop("TND_V4_WINDOW_FP8", None)


def tearDownModule():
    if _SAVED_FP8 is not None:
        os.environ["TND_V4_WINDOW_FP8"] = _SAVED_FP8


_SAVED_FP8 = None


class V4PerBlockBudgetTest(unittest.TestCase):
    def test_v4_slices_trailing_mtp_entry(self):
        ratios = _v4_ratios(_v4_flash_cfg())
        self.assertEqual(ratios, list(V4_RATIOS)[:V4_LAYERS])
        self.assertEqual(len(ratios), V4_LAYERS)

    def test_v4_per_block_is_honest_total(self):
        """Pools+indexer per-token x block_size + window arena + accumulators.

        Expected value is built from the constants above, independently of
        the production formula.
        """
        cfg = _v4_flash_cfg()
        self.assertEqual(
            _per_block_kv_bytes(
                cfg, block_size=128, dtype_size=V4_DTYPE_SIZE,
            ),
            FLASH_HONEST_PER_BLOCK,
        )

    def test_flash_per_block_total_pinned_exactly(self):
        """The canonical Flash shape costs exactly 6,962,176 B per block.

        6880 * 128 + 5,636,096 + 445,440 — the window arena dominates at
        ~6.4x the per-token pools. Exact integer equality, no tolerance.
        """
        cfg = _v4_flash_cfg()
        got = _per_block_kv_bytes(
            cfg, block_size=128, dtype_size=V4_DTYPE_SIZE,
        )
        self.assertEqual(got, 6_962_176)
        self.assertEqual(
            got,
            FLASH_POOLS_IDX_PER_TOKEN * 128
            + FLASH_WINDOW_ARENA_PER_BLOCK
            + FLASH_ACCUM_PER_BLOCK,
        )

    def test_non_v4_config_uses_generic_formula(self):
        """Regression: a config without compress_ratios keeps the GQA formula."""
        cfg = _qwen25_1_5b_cfg()
        block_size = 16
        dtype_size = 2

        expected = 28 * 2 * 2 * 128 * block_size * dtype_size
        self.assertIsNone(_v4_ratios(cfg))
        self.assertEqual(
            _per_block_kv_bytes(cfg, block_size=block_size, dtype_size=dtype_size),
            expected,
        )
        assert expected == 448 * 1024


class V4AutoBlockBudgetTest(unittest.TestCase):
    def test_auto_derives_purely_from_honest_per_block(self):
        """No per-sequence window reserve: the count is for_kv // per_block.

        The reserve (num_layers * window * head_dim * dtype_size *
        max_batch_size) modeled a per-sequence ring the serving path never
        allocates; with it gone the V4 result must not depend on
        max_batch_size at all.
        """
        cfg = _v4_flash_cfg()
        block_size = 128
        gpu_memory_utilization = 0.85
        max_batch_size = 64
        max_blocks_per_seq = 128
        total_bytes = 80 * 1024 ** 3
        used_bytes = 20 * 1024 ** 3

        headroom = _auto_safety_headroom_bytes(
            max_batch_size, max_blocks_per_seq, 0,
        )
        budget = int(total_bytes * gpu_memory_utilization)
        expected = (budget - used_bytes - headroom) // FLASH_HONEST_PER_BLOCK

        n = compute_auto_num_gpu_blocks(
            cfg,
            block_size=block_size,
            dtype="bfloat16",
            free_bytes=total_bytes - used_bytes,
            total_bytes=total_bytes,
            used_bytes=used_bytes,
            gpu_memory_utilization=gpu_memory_utilization,
            max_batch_size=max_batch_size,
            max_blocks_per_seq=max_blocks_per_seq,
            max_num_batched_tokens=0,
        )
        self.assertEqual(n, expected)

        # The window reserve was the ONLY max_batch_size-dependent term in
        # the V4 path; with it gone, a 16x larger batch changes nothing.
        n_big_batch = compute_auto_num_gpu_blocks(
            cfg,
            block_size=block_size,
            dtype="bfloat16",
            free_bytes=total_bytes - used_bytes,
            total_bytes=total_bytes,
            used_bytes=used_bytes,
            gpu_memory_utilization=gpu_memory_utilization,
            max_batch_size=1024,
            max_blocks_per_seq=max_blocks_per_seq,
            max_num_batched_tokens=0,
        )
        self.assertEqual(n_big_batch, n)


if __name__ == "__main__":
    unittest.main()
