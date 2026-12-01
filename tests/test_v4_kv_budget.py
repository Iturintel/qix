"""DeepSeek-V4 KV pool budget + ring/alloc smoke tests (GPU-free).

Asserts the pool shape arithmetic reproduces the config-derived memory budget
EXACTLY for both Flash and Pro configs, then exercises ring-wrap and per-ratio
alloc/free on the Python pool classes.

Reference: docs/models/reference/deepseek-v4-flash/model.py:473-474
    kv_cache_size = window_size + (max_seq_len // ratio if ratio else 0)
Reference: docs/models/reference/deepseek-v4-flash/model.py:518-533
    Window ring: prefill split-rotate, decode write at start_pos % win.

Run:  python -m pytest tests/test_v4_kv_budget.py -x
"""

import json
from pathlib import Path

import os
import sys

import pytest
import torch

# The other 31 V4 test files do this; this one relied on `tnd` being installed,
# so it errored at collection with ModuleNotFoundError in a source checkout.
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))

from tnd.kv_cache import (  # noqa: E402
    V4WindowPool,
    V4CompressedPool,
    build_v4_pool_map,
    v4_per_token_budget,
    v4_window_budget,
)

# ---------------------------------------------------------------------------
# Configs — loaded from the vendored reference configs.
# ---------------------------------------------------------------------------

_REF = Path(__file__).resolve().parent.parent / "docs" / "models" / "reference"

with open(_REF / "deepseek-v4-flash" / "config.json") as f:
    FLASH_CFG = json.load(f)

with open(_REF / "deepseek-v4-pro" / "config.json") as f:
    PRO_CFG = json.load(f)

HEAD_DIM = 512
INDEX_HEAD_DIM = 128
WINDOW = 128
BLOCK_SIZE = 128
DTYPE = torch.bfloat16
MAX_SEQ_LEN = 1_048_576  # 2^20 = max_position_embeddings for both configs

ELEM = torch.tensor([], dtype=DTYPE).element_size()  # 2 bytes for bf16


# ---------------------------------------------------------------------------
# Budget arithmetic — the core acceptance test.
# ---------------------------------------------------------------------------

class TestFlashBudget:
    """Flash: 43 hidden + 1 MTP = 44 layers.

    Per-token: 6,880 B = compressed 5,536 + indexer 1,344.
    Window: 43 × 128 × 1024 B fixed.
    1M-token seq ≈ 6.72 GiB.
    """

    ratios = FLASH_CFG["compress_ratios"]
    n_hidden = FLASH_CFG["num_hidden_layers"]  # 43

    def test_per_token_total(self):
        pt = v4_per_token_budget(self.ratios, HEAD_DIM, INDEX_HEAD_DIM, DTYPE)
        assert pt == 6880, f"Flash per-token = {pt}, expected 6880"

    def test_per_token_compressed(self):
        """Compressed KV only (no indexer): 5,536 B."""
        elem = ELEM
        r4 = self.ratios.count(4)    # 21
        r128 = self.ratios.count(128)  # 20
        compressed = r4 * (HEAD_DIM * elem // 4) + r128 * (HEAD_DIM * elem // 128)
        assert compressed == 5536, f"Flash compressed = {compressed}, expected 5536"

    def test_per_token_indexer(self):
        """Indexer (ratio-4 layers only): 1,344 B."""
        r4 = self.ratios.count(4)  # 21
        indexer = r4 * (INDEX_HEAD_DIM * ELEM // 4)
        assert indexer == 1344, f"Flash indexer = {indexer}, expected 1344"

    def test_window_budget(self):
        wb = v4_window_budget(self.ratios, WINDOW, HEAD_DIM, DTYPE)
        expected = 43 * 128 * 1024
        assert wb == expected, f"Flash window = {wb}, expected {expected}"

    def test_1m_token_total(self):
        pt = v4_per_token_budget(self.ratios, HEAD_DIM, INDEX_HEAD_DIM, DTYPE)
        wb = v4_window_budget(self.ratios, WINDOW, HEAD_DIM, DTYPE)
        total = pt * MAX_SEQ_LEN + wb
        gib = total / (1024 ** 3)
        assert abs(gib - 6.72) < 0.01, f"Flash 1M = {gib:.4f} GiB, expected ≈ 6.72 GiB"

    def test_layer_counts(self):
        assert len(self.ratios) == 44
        assert self.ratios.count(0) == 3     # 2 head layers + 1 MTP
        assert self.ratios.count(4) == 21
        assert self.ratios.count(128) == 20


class TestProBudget:
    """Pro: 61 hidden + 1 MTP = 62 layers.

    Per-token: 9,848 B.
    Window: 61 × 128 × 1024 B fixed.
    """

    ratios = PRO_CFG["compress_ratios"]
    n_hidden = PRO_CFG["num_hidden_layers"]  # 61

    def test_per_token_total(self):
        pt = v4_per_token_budget(self.ratios, HEAD_DIM, INDEX_HEAD_DIM, DTYPE)
        assert pt == 9848, f"Pro per-token = {pt}, expected 9848"

    def test_per_token_compressed(self):
        r4 = self.ratios.count(4)      # 30
        r128 = self.ratios.count(128)  # 31
        compressed = r4 * (HEAD_DIM * ELEM // 4) + r128 * (HEAD_DIM * ELEM // 128)
        assert compressed == 7928, f"Pro compressed = {compressed}, expected 7928"

    def test_per_token_indexer(self):
        r4 = self.ratios.count(4)  # 30
        indexer = r4 * (INDEX_HEAD_DIM * ELEM // 4)
        assert indexer == 1920, f"Pro indexer = {indexer}, expected 1920"

    def test_window_budget(self):
        wb = v4_window_budget(self.ratios, WINDOW, HEAD_DIM, DTYPE)
        expected = 61 * 128 * 1024
        assert wb == expected, f"Pro window = {wb}, expected {expected}"

    def test_layer_counts(self):
        assert len(self.ratios) == 62
        assert self.ratios.count(0) == 1     # MTP only
        assert self.ratios.count(4) == 30
        assert self.ratios.count(128) == 31


# ---------------------------------------------------------------------------
# Pool allocation: shapes match the budget arithmetic.
# ---------------------------------------------------------------------------

class TestPoolShapes:
    def test_flash_pool_shapes(self):
        ratios = FLASH_CFG["compress_ratios"]
        wp, cp, lm = build_v4_pool_map(
            ratios, head_dim=HEAD_DIM, index_head_dim=INDEX_HEAD_DIM,
            window=WINDOW, block_size=BLOCK_SIZE, dtype=DTYPE,
            max_seqs=1, max_seq_len=MAX_SEQ_LEN,
        )
        # Window pool: [44, 1, 128, 512]
        assert wp.cache.shape == (44, 1, 128, 512)
        assert wp.memory_bytes() == 43 * 128 * 1024 + 1 * 128 * 1024  # 44 layers incl MTP

        # Compressed pool ratio 4: [21, 1, 262144, 512]
        r4_pool = cp[4]
        assert r4_pool.cache.shape == (21, 1, MAX_SEQ_LEN // 4, 512)

        # Compressed pool ratio 128: [20, 1, 8192, 512]
        r128_pool = cp[128]
        assert r128_pool.cache.shape == (20, 1, MAX_SEQ_LEN // 128, 512)

        # Indexer pool (ratio 4, index_head_dim=128): [21, 1, 262144, 128]
        idx_pool = cp[("index", 4)]
        assert idx_pool.cache.shape == (21, 1, MAX_SEQ_LEN // 4, 128)

        # Per-token budget from pool memory
        pt = r4_pool.per_token_bytes() + r128_pool.per_token_bytes() + idx_pool.per_token_bytes()
        assert pt == 6880

    def test_pro_pool_shapes(self):
        ratios = PRO_CFG["compress_ratios"]
        wp, cp, lm = build_v4_pool_map(
            ratios, head_dim=HEAD_DIM, index_head_dim=INDEX_HEAD_DIM,
            window=WINDOW, block_size=BLOCK_SIZE, dtype=DTYPE,
            max_seqs=1, max_seq_len=MAX_SEQ_LEN,
        )
        # Window pool: [62, 1, 128, 512]
        assert wp.cache.shape == (62, 1, 128, 512)

        r4_pool = cp[4]
        assert r4_pool.cache.shape == (30, 1, MAX_SEQ_LEN // 4, 512)

        r128_pool = cp[128]
        assert r128_pool.cache.shape == (31, 1, MAX_SEQ_LEN // 128, 512)

        idx_pool = cp[("index", 4)]
        assert idx_pool.cache.shape == (30, 1, MAX_SEQ_LEN // 4, 128)

        pt = r4_pool.per_token_bytes() + r128_pool.per_token_bytes() + idx_pool.per_token_bytes()
        assert pt == 9848


# ---------------------------------------------------------------------------
# Per-layer map correctness.
# ---------------------------------------------------------------------------

class TestLayerMap:
    def test_flash_map(self):
        ratios = FLASH_CFG["compress_ratios"]
        wp, cp, lm = build_v4_pool_map(
            ratios, head_dim=HEAD_DIM, index_head_dim=INDEX_HEAD_DIM,
            window=WINDOW, block_size=BLOCK_SIZE, dtype=DTYPE, max_seqs=1,
        )
        assert len(lm) == 44

        # First two layers are ratio 0 → window-only
        assert lm[0] == ("window", 0)
        assert lm[1] == ("window", 1)

        # Layer 2 is ratio 4 → compress at offset 0
        assert lm[2] == ("compress", 0)

        # Layer 3 is ratio 128 → compress at offset 0
        assert lm[3] == ("compress", 0)

        # Last entry (MTP) is ratio 0 → window-only
        assert lm[43] == ("window", 43)

        # Index map: ratio-4 layers have non-None index offsets
        idx_map = cp["_index_map"]
        assert len(idx_map) == 44
        assert idx_map[0] is None   # ratio 0
        assert idx_map[2] == 0      # first ratio-4 layer
        assert idx_map[3] is None   # ratio 128
        assert idx_map[4] == 1      # second ratio-4 layer
        assert idx_map[43] is None  # MTP

    def test_pro_map(self):
        ratios = PRO_CFG["compress_ratios"]
        wp, cp, lm = build_v4_pool_map(
            ratios, head_dim=HEAD_DIM, index_head_dim=INDEX_HEAD_DIM,
            window=WINDOW, block_size=BLOCK_SIZE, dtype=DTYPE, max_seqs=1,
        )
        assert len(lm) == 62

        # Pro starts with two ratio-128 layers
        assert lm[0] == ("compress", 0)
        assert lm[1] == ("compress", 1)

        # Layer 2 is ratio 4
        assert lm[2] == ("compress", 0)

        # Last entry (MTP) is ratio 0
        assert lm[61] == ("window", 61)

        idx_map = cp["_index_map"]
        assert idx_map[0] is None   # ratio 128
        assert idx_map[2] == 0      # first ratio-4 layer
        assert idx_map[61] is None  # MTP

    def test_compress_offsets_contiguous(self):
        """Each ratio's compress offsets are 0..count-1."""
        ratios = FLASH_CFG["compress_ratios"]
        _, _, lm = build_v4_pool_map(ratios, max_seqs=1)

        r4_offsets = []
        r128_offsets = []
        for layer_id, (kind, off) in enumerate(lm):
            if kind == "compress":
                if ratios[layer_id] == 4:
                    r4_offsets.append(off)
                elif ratios[layer_id] == 128:
                    r128_offsets.append(off)
        assert r4_offsets == list(range(21))
        assert r128_offsets == list(range(20))


# ---------------------------------------------------------------------------
# Ring-wrap smoke: window pool prefill split-rotate + decode ring.
# ---------------------------------------------------------------------------

class TestRingWrap:
    def test_prefill_short(self):
        """seqlen <= window: tokens land at the front."""
        pool = V4WindowPool(num_layers=1, window=128, entry_width=512,
                            block_size=128, dtype=torch.float32, max_seqs=1)
        kv = torch.arange(50 * 512, dtype=torch.float32).reshape(50, 512)
        pool.write_prefill(0, 0, kv)
        ring = pool.cache[0, 0]
        assert torch.equal(ring[:50], kv)
        assert ring[50:].abs().sum() == 0  # rest is zero

    def test_prefill_exact_window(self):
        """seqlen == window: fills the entire ring."""
        pool = V4WindowPool(num_layers=1, window=128, entry_width=512,
                            block_size=128, dtype=torch.float32, max_seqs=1)
        kv = torch.arange(128 * 512, dtype=torch.float32).reshape(128, 512)
        pool.write_prefill(0, 0, kv)
        assert torch.equal(pool.cache[0, 0], kv)

    def test_prefill_wrap(self):
        """seqlen > window: only last `window` tokens kept, split-rotated."""
        pool = V4WindowPool(num_layers=1, window=8, entry_width=4,
                            block_size=128, dtype=torch.float32, max_seqs=1)
        # 20 tokens, window=8 → keep tokens [12..19], cutoff = 20 % 8 = 4
        kv = torch.arange(20 * 4, dtype=torch.float32).reshape(20, 4)
        pool.write_prefill(0, 0, kv)
        ring = pool.cache[0, 0]

        # cutoff = 4, tail = kv[-8:] = kv[12:20]
        tail = kv[-8:]
        # ring[4:8] = tail[:4]  (tokens 12-15)
        # ring[0:4] = tail[4:]  (tokens 16-19)
        assert torch.equal(ring[4:8], tail[:4])
        assert torch.equal(ring[0:4], tail[4:])

        # Verify the ring reconstructs the in-window token order starting at cutoff
        # Position cutoff=4 → token 12, 5→13, 6→14, 7→15, 0→16, 1→17, 2→18, 3→19
        expected_order = torch.stack([ring[4], ring[5], ring[6], ring[7],
                                      ring[0], ring[1], ring[2], ring[3]])
        assert torch.equal(expected_order, kv[12:20])

    def test_prefill_wrap_exact_multiple(self):
        """seqlen is an exact multiple of window: no rotation needed."""
        pool = V4WindowPool(num_layers=1, window=8, entry_width=4,
                            block_size=128, dtype=torch.float32, max_seqs=1)
        kv = torch.arange(16 * 4, dtype=torch.float32).reshape(16, 4)
        pool.write_prefill(0, 0, kv)
        # cutoff = 16 % 8 = 0 → ring[:] = kv[-8:]
        assert torch.equal(pool.cache[0, 0], kv[-8:])

    def test_decode_ring_write(self):
        """Decode writes at start_pos % window."""
        pool = V4WindowPool(num_layers=1, window=128, entry_width=512,
                            block_size=128, dtype=torch.float32, max_seqs=1)
        kv = torch.ones(512, dtype=torch.float32)
        pool.write_decode(0, 0, 130, kv)
        # 130 % 128 = 2
        assert torch.equal(pool.cache[0, 0, 2], kv)
        assert pool.cache[0, 0, 0].abs().sum() == 0  # untouched

    def test_decode_ring_wraparound(self):
        """Verify decode wraps around after window boundary."""
        pool = V4WindowPool(num_layers=1, window=8, entry_width=4,
                            block_size=128, dtype=torch.float32, max_seqs=1)
        # Write at positions 0..15 (2 full rings of window=8)
        for pos in range(16):
            kv = torch.full((4,), float(pos), dtype=torch.float32)
            pool.write_decode(0, 0, pos, kv)
        ring = pool.cache[0, 0]
        # Position 15 % 8 = 7 → value 15
        # Position 8 % 8 = 0 → value 8 (overwrote initial 0)
        assert ring[7, 0].item() == 15.0
        assert ring[0, 0].item() == 8.0
        assert ring[1, 0].item() == 9.0


# ---------------------------------------------------------------------------
# Per-ratio alloc/free smoke on V4CompressedPool.
# ---------------------------------------------------------------------------

class TestCompressedPoolAlloc:
    def test_construct(self):
        pool = V4CompressedPool(ratio=4, num_layers_at_ratio=3, entry_width=512,
                                block_size=128, dtype=torch.bfloat16,
                                max_seqs=2, max_seq_len=1024)
        assert pool.cache.shape == (3, 2, 256, 512)  # 1024 // 4 = 256
        assert pool.num_entries == 256
        assert pool.ratio == 4

    def test_write_read(self):
        pool = V4CompressedPool(ratio=128, num_layers_at_ratio=1, entry_width=512,
                                block_size=128, dtype=torch.float32,
                                max_seqs=1, max_seq_len=1024)
        entry = torch.full((512,), 42.0, dtype=torch.float32)
        pool.write(0, 0, 5, entry)
        assert torch.equal(pool.read(0, 0, 5), entry)

    def test_per_token_bytes(self):
        pool = V4CompressedPool(ratio=4, num_layers_at_ratio=21, entry_width=512,
                                block_size=128, dtype=torch.bfloat16,
                                max_seqs=1, max_seq_len=1024)
        # 21 layers * (512 * 2 / 4) = 21 * 256 = 5376
        assert pool.per_token_bytes() == 5376

    def test_invalid_ratio(self):
        with pytest.raises(ValueError):
            V4CompressedPool(ratio=0, num_layers_at_ratio=1)

    def test_invalid_num_layers(self):
        with pytest.raises(ValueError):
            V4CompressedPool(ratio=4, num_layers_at_ratio=0)


# ---------------------------------------------------------------------------
# V4WindowPool construction edge cases.
# ---------------------------------------------------------------------------

class TestWindowPoolConstruct:
    def test_blocks_per_seq_per_layer(self):
        pool = V4WindowPool(num_layers=44, window=128, entry_width=512,
                            block_size=128, dtype=torch.bfloat16, max_seqs=1)
        assert pool.blocks_per_seq_per_layer == 1  # ceil(128/128) = 1

    def test_blocks_per_seq_sub_block_window(self):
        pool = V4WindowPool(num_layers=1, window=128, entry_width=512,
                            block_size=64, dtype=torch.bfloat16, max_seqs=1)
        assert pool.blocks_per_seq_per_layer == 2  # ceil(128/64) = 2

    def test_memory_bytes(self):
        pool = V4WindowPool(num_layers=44, window=128, entry_width=512,
                            block_size=128, dtype=torch.bfloat16, max_seqs=1)
        assert pool.memory_bytes() == 44 * 128 * 512 * 2

    def test_invalid_window(self):
        with pytest.raises(ValueError):
            V4WindowPool(num_layers=1, window=0)
