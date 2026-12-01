"""The production wiring no other test drives: the runner's arenas ARE the
KV cache's tensors.

WHAT THIS GUARDS. `build_v4_kv_cache` (tnd.kv_cache) builds the V4 paged
cache for a serving rig: `sliding_window=0` (the cache owns NO window -- the
runner's `V4PagedWindow` is the live window arena), `entry_width=head_dim`,
and no `pools[0]` (ratio-0 layers are window-only; that pool was dead
storage with zero readers, removed 2026-09-11). `V4ForCausalLM._compressors`
then binds, for a V4 paged cache, `entries=kv_cache.pools[r]` for every
ratio r>0 and `indexer_entries=kv_cache.index_pool` for the indexed ratio --
IDENTITY, the compressor's `entries` IS the cache's tensor, enforced by the
compressor's shape check.

Why identity and not shape-equality: two same-shaped tensors would mean the
runner computes into a PRIVATE arena and the cache's budgeted storage is
never written -- every gate that says "the pool is budgeted" would be a
lie. `is` is the only assertion that can tell.

THE REAL FORWARD. No other test drives the runner's stack with cache-owned
pools. Here a prefill closes 64 ratio-4 entries (16x over index_topk=4) and
a decode step past the threshold runs the selection path over the persisted
indexer keys: it must NOT raise the unkeyed-coverage NotImplementedError
(the write path keyed the blocks through the bound lane) and its logits
must be finite.

BUDGET PARITY. `bytes_per_token()` skips ratio-0, so it is EXACTLY
`tnd.kv_cache.v4_per_token_budget(ratios_sliced, head_dim=entry_width,
index_head_dim=..., dtype=...)` when the indexer pool is owned, and the
same sum minus the indexer term when it is not. Pinned at this small shape
AND the canonical Flash shape, both exactly (both sides are exact sums of
integers).

CONFIG NOTE. The item's draft said index_head_dim=16, but the indexer
pipeline fp4-quantises AT index_head_dim (`fp4_act_quant` requires the last
dim to be a multiple of FP4_BLOCK=32, and the Hadamard rotation needs a
power of two), so 16 is not a legal model -- 32, the value
tests/test_v4_indexer_paged.py uses, is the minimum.

Written against the contract of the parallel production change (dead-storage
removal + `build_v4_kv_cache` + `_compressors(kv_cache=)` binding): until
it lands, this file fails at import by design.
"""
from __future__ import annotations

import os
import sys
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch                                                              # noqa: E402

from tnd.kv_cache import (                                                # noqa: E402
    V4PagedKVCache, build_v4_kv_cache, v4_per_token_budget)
from tnd.models.deepseek_v4_runner import V4ForCausalLM                   # noqa: E402

# Same small config as tests/test_v4_indexer_paged.py (see the CONFIG NOTE
# above for why index_head_dim is 32, not the draft's 16).
RATIOS = [0, 0, 4, 128, 0]
NL, DIM, HD, VOCAB, WIN, BS = 4, 64, 32, 64, 8, 128
TOPK = 4
IDX_DIM = 32
MAX_SEQ = 1024
N_BLOCKS = 16
COLS = 4                                  # block-table row length
BATCH = 2
N_PROMPT = 256
CSA = 2                                   # the only ratio-4 layer

# The canonical DeepSeek-V4-Flash shape, for the parity block.
FLASH_RATIOS = ([0, 0] + [4, 128] * 20 + [4] + [0])   # 44 entries, 43 layers
FLASH_LAYERS = 43
FLASH_HEAD_DIM = 512
FLASH_IDX_DIM = 128

CFG = dict(
    compress_ratios=RATIOS, num_hidden_layers=NL, hidden_size=DIM,
    num_attention_heads=4, head_dim=HD, qk_rope_head_dim=8, q_lora_rank=32,
    o_lora_rank=8, o_groups=2, sliding_window=WIN, vocab_size=VOCAB,
    rope_theta=10000, compress_rope_theta=160000,
    rope_scaling={"original_max_position_embeddings": 65536, "factor": 16,
                  "beta_fast": 32, "beta_slow": 1},
    index_n_heads=4, index_head_dim=IDX_DIM, index_topk=TOPK, n_routed_experts=4,
    num_experts_per_tok=2, moe_intermediate_size=64, num_hash_layers=0,
    n_shared_experts=1, scoring_func="sqrtsoftplus", routed_scaling_factor=1.5,
    swiglu_limit=10.0, hc_mult=4, hc_sinkhorn_iters=20, rms_norm_eps=1e-6,
    hc_eps=1e-6,
)


def _cfg():
    return types.SimpleNamespace(**CFG)


def _rig():
    """Runner + cache-built arenas -- the production pairing.

    The runner's `_window` builds `V4PagedWindow` from the CACHE's
    num_blocks/block_size and `_compressors(kv_cache=cache)` binds the
    compressors onto the cache's pools. Returns `(runner, cache, win)`;
    the arenas to drive the stack with are `runner._win`/`runner._comps`.
    """
    torch.manual_seed(0)
    runner = V4ForCausalLM(_cfg(), max_seq_len=MAX_SEQ, dtype=torch.float32)
    cache = build_v4_kv_cache(_cfg(), num_layers=NL, num_gpu_blocks=N_BLOCKS,
                              block_size=BS, head_dim=HD, max_batch_size=BATCH,
                              dtype=torch.float32, device="cpu")
    win = runner._window(cache, "cpu", torch.float32)
    return runner, cache, win


def _slot(row, pos):
    return int(row[pos // BS]) * BS + pos % BS


def _slots(row, positions):
    return torch.tensor([_slot(row, p) for p in positions], dtype=torch.long)


def _ids(n):
    return [(i * 7 + 3) % VOCAB for i in range(n)]


def _decode_one(stack, win, comps, row, token, pos):
    """One decode step at absolute position ``pos``; returns its logits."""
    lg = stack.decode_step_paged(
        torch.tensor([[token]]), win, row.view(1, -1),
        torch.tensor([pos]), torch.tensor([_slot(row, pos)]),
        comps=comps)
    return lg[0, -1].clone()


def _flash_cache(index_head_dim):
    """The canonical Flash shape, arithmetic-only (nothing allocated)."""
    return V4PagedKVCache(
        compress_ratios=FLASH_RATIOS, num_layers=FLASH_LAYERS,
        num_blocks=8, block_size=128, entry_width=FLASH_HEAD_DIM,
        sliding_window=0, max_num_seqs=0, dtype=torch.bfloat16,
        device="cpu", allocate=False, index_head_dim=index_head_dim)


def _indexer_term(ratios, index_head_dim, dtype):
    """The budget's indexer term, from first principles: one
    ``index_head_dim * elem / 4`` per ratio-4 (CSA) layer."""
    elem = torch.empty((), dtype=dtype).element_size()
    return ratios.count(4) * index_head_dim * elem // 4


class RunnerBindsCacheTensorsTest(unittest.TestCase):
    """Identity, not shape-equality: the compressors compute INTO the cache."""

    def test_compressor_entries_are_the_cache_pools(self):
        runner, cache, _ = _rig()
        comps = runner._comps
        self.assertIs(comps[4].entries, cache.pools[4],
                      "the ratio-4 compressor must write the cache's pool, "
                      "not a same-shaped private tensor")
        self.assertIs(comps[128].entries, cache.pools[128],
                      "the ratio-128 compressor must write the cache's pool")

    def test_no_ratio_zero_compressor(self):
        runner, _, _ = _rig()
        self.assertNotIn(0, runner._comps,
                         "ratio-0 layers are window-only; a compressor for "
                         "them is dead code")

    def test_indexer_lane_is_the_cache_index_pool(self):
        runner, cache, _ = _rig()
        comps = runner._comps
        self.assertIsNotNone(cache.index_pool,
                             "build_v4_kv_cache plumbs index_head_dim, so "
                             "the cache owns the budgeted indexer pool")
        self.assertIs(comps[4].indexer_entries, cache.index_pool,
                      "the indexer lane must persist into the cache's "
                      "budgeted pool, not a lazily-grown tensor")
        self.assertIsNone(comps[128].indexer_entries,
                          "an HCA (ratio-128) layer has no lightning "
                          "indexer, so no lane over its pool")

    def test_cache_owns_no_window_and_no_ratio_zero_pool(self):
        _, cache, _ = _rig()
        self.assertIsNone(cache.window,
                          "build_v4_kv_cache passes sliding_window=0: the "
                          "runner's V4PagedWindow is the live window arena")
        self.assertNotIn(0, cache.pools,
                         "ratio-0 pools were dead storage (zero readers) "
                         "and must not be allocated")
        self.assertEqual(RATIOS[:NL], cache.ratios)
        self.assertEqual({0: 2, 4: 1, 128: 1}, cache.ratio_layer_counts)


class RealForwardThroughBoundArenasTest(unittest.TestCase):
    """A real prefill + decode past index_topk, sourcing every arena from
    the cache-built rig. This is the integration no other test drives."""

    def test_prefill_then_decode_past_topk_through_the_cache(self):
        runner, cache, win = _rig()
        stack = runner.stack
        comps = runner._comps
        row = torch.tensor([c + 1 for c in range(COLS)], dtype=torch.int32)
        ids = _ids(N_PROMPT)
        with torch.no_grad():
            logits = stack.prefill_paged(torch.tensor([ids]), win, row,
                                         _slots(row, range(N_PROMPT)),
                                         comps=comps)
            nxt = int(logits[0, -1].argmax())

            # The forward wrote THROUGH the identity binding: the cache's
            # own tensors hold the closed entries and indexer keys, not a
            # private arena the cache never sees.
            for r in (4, 128):
                self.assertTrue(bool(cache.pools[r].abs().sum() > 0),
                                f"the prefill left cache.pools[{r}] empty -- "
                                f"the compressor is not bound to it")
            self.assertTrue(bool(cache.index_pool.abs().sum() > 0),
                            "the prefill left the cache's indexer pool "
                            "empty -- the lane is not bound to it")

            # At decode position N_PROMPT the sequence has (N_PROMPT + 1)
            # // 4 = 64 closed ratio-4 entries > TOPK = 4, and this step
            # closes none, so every selectable key must have come from the
            # prefill's writes through the bound lane.
            n = (N_PROMPT + 1) // 4
            self.assertGreater(n, TOPK)
            self.assertEqual((N_PROMPT + 1) % 4, 1)
            self.assertTrue(
                bool(comps[4].indexer_coverage(row[:2].long()).all()),
                "the prefill's write path must key the sequence's closed "
                "blocks in the bound indexer lane")

            # The headline: decode past index_topk SELECTS over the
            # persisted keys instead of raising the unkeyed-coverage
            # NotImplementedError, and produces finite logits.
            dec = _decode_one(stack, win, comps, row, nxt, N_PROMPT)
            self.assertTrue(bool(torch.isfinite(dec).all()),
                            f"decode past index_topk produced non-finite "
                            f"logits: {dec}")


class BudgetParityTest(unittest.TestCase):
    """`bytes_per_token()` is exactly `v4_per_token_budget` over the sliced
    ratios -- indexer-on AND indexer-off, small shape AND canonical Flash.

    Float equality is deliberate: both sides are exact sums of integers, so
    any difference is a real disagreement, not rounding."""

    def test_small_shape_with_indexer_pool(self):
        cache = build_v4_kv_cache(_cfg(), num_layers=NL,
                                  num_gpu_blocks=N_BLOCKS, block_size=BS,
                                  head_dim=HD, max_batch_size=BATCH,
                                  dtype=torch.float32, device="cpu")
        self.assertEqual(
            v4_per_token_budget(RATIOS[:NL], head_dim=HD,
                                index_head_dim=IDX_DIM,
                                dtype=torch.float32),
            cache.bytes_per_token())

    def test_small_shape_without_the_indexer_term(self):
        cache = V4PagedKVCache(
            compress_ratios=RATIOS, num_layers=NL, num_blocks=N_BLOCKS,
            block_size=BS, entry_width=HD, sliding_window=0, max_num_seqs=0,
            dtype=torch.float32, device="cpu", allocate=False)
        self.assertIsNone(cache.index_pool)
        self.assertEqual(
            v4_per_token_budget(RATIOS[:NL], head_dim=HD,
                                index_head_dim=IDX_DIM,
                                dtype=torch.float32)
            - _indexer_term(RATIOS[:NL], IDX_DIM, torch.float32),
            cache.bytes_per_token())

    def test_flash_shape_with_indexer_pool(self):
        c = _flash_cache(FLASH_IDX_DIM)
        self.assertEqual(
            v4_per_token_budget(FLASH_RATIOS[:FLASH_LAYERS],
                                head_dim=FLASH_HEAD_DIM,
                                index_head_dim=FLASH_IDX_DIM,
                                dtype=torch.bfloat16),
            c.bytes_per_token())

    def test_flash_shape_without_the_indexer_term(self):
        c = _flash_cache(None)
        self.assertEqual(
            v4_per_token_budget(FLASH_RATIOS[:FLASH_LAYERS],
                                head_dim=FLASH_HEAD_DIM,
                                index_head_dim=FLASH_IDX_DIM,
                                dtype=torch.bfloat16)
            - _indexer_term(FLASH_RATIOS[:FLASH_LAYERS], FLASH_IDX_DIM,
                            torch.bfloat16),
            c.bytes_per_token())


if __name__ == "__main__":
    unittest.main(verbosity=2)
