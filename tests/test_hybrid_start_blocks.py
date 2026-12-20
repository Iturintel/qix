"""Hybrid (linear + full attention) start-up KV pool: the request state is not priced by util.

Qwen3.6-35B-A3B on one 80 GB H100 (build 48673281227, BF16): 65.39 GiB of weights plus 6.47 GiB
of linear state is in `used_bytes`, which is above the 0.89 x 85.0e9 B util budget, so the pool
started at the floor of 512 blocks (8,192 tokens) while 7.8e9 B were free. These tests call
`compute_auto_num_gpu_blocks` and `start_pool_utilization` directly on CPU with those bytes.

    PYTHONPATH=python python3 -m pytest tests/test_hybrid_start_blocks.py -q
"""
from __future__ import annotations

import os
import sys
import types

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

from tnd.config import (_AUTO_BLOCKS_FLOOR, compute_auto_num_gpu_blocks,  # noqa: E402
                        default_gpu_memory_utilization, first_map_keeps_captures,
                        start_pool_utilization)
from tnd.kv_growth import first_map_blocks  # noqa: E402

GIB = 1024 ** 3
TOTAL = 85_000_000_000                     # the 80 GB card of the run
USED = int(65.39 * GIB) + int(6.47 * GIB)  # weights + linear state, as `total - free` reads them
PER_BLOCK = 20_480 * 16                    # 10 full-attention layers, 2 KV heads x 256, bf16, 16 tokens
RESERVE = 3 * GIB                          # UNMEASURED stand-in for the probe's setup + prefill bytes
CFG = types.SimpleNamespace(num_hidden_layers=10, num_attention_heads=16, num_key_value_heads=2,
                            head_dim=256, hidden_size=2048)


def _pool(util, **kw):
    return compute_auto_num_gpu_blocks(
        CFG, block_size=16, dtype="bfloat16", free_bytes=TOTAL - USED, total_bytes=TOTAL,
        used_bytes=USED, gpu_memory_utilization=util, per_block_bytes=PER_BLOCK,
        reserve_bytes=RESERVE, **kw)


def test_the_run_reproduces_a_zero_block_budget_at_the_default_util():
    util = default_gpu_memory_utilization(TOTAL)
    assert 0.88 < util < 0.90
    assert int(TOTAL * util) - USED < 0          # the util budget is already spent
    assert _pool(util) == _AUTO_BLOCKS_FLOOR


def test_a_hybrid_start_pool_is_above_the_floor_and_inside_free_memory():
    util = start_pool_utilization(0.89, holds_request_state=True, keeps_util_share=False)
    assert util == 1.0
    n = _pool(util)
    assert n > 10 * _AUTO_BLOCKS_FLOOR
    assert n * PER_BLOCK <= (TOTAL - USED) - RESERVE       # never beyond free memory less the reserve


def test_a_reserve_larger_than_free_memory_still_gives_the_floor_not_a_bigger_pool():
    assert compute_auto_num_gpu_blocks(
        CFG, block_size=16, dtype="bfloat16", free_bytes=TOTAL - USED, total_bytes=TOTAL,
        used_bytes=USED, gpu_memory_utilization=1.0, per_block_bytes=PER_BLOCK,
        reserve_bytes=TOTAL - USED + 1) == _AUTO_BLOCKS_FLOOR


def test_other_models_and_kept_shares_keep_the_util_they_had():
    assert start_pool_utilization(0.89, holds_request_state=False, keeps_util_share=False) == 0.89
    assert start_pool_utilization(0.89, holds_request_state=True, keeps_util_share=True) == 0.89
    assert start_pool_utilization(0.91, holds_request_state=False, keeps_util_share=True) == 0.91


def test_a_lifted_pool_leaves_the_captures_price_unmapped():
    """The 2026-12-11 H100 start (build commit 1abb5a0b2): 13,396 blocks (4.09 GiB) mapped
    left 1.43 GiB free, under the 1.99 GiB the captures were priced at, and start-up failed.
    The first map now leaves that price free."""
    priced, setup = 13_396, int(1.99 * GIB)
    lifted = first_map_keeps_captures(0.89, 1.0, False)
    assert lifted is True
    first = first_map_blocks(priced, setup, PER_BLOCK, lifted)
    assert (priced - first) * PER_BLOCK >= setup
    assert first_map_blocks(priced, setup, PER_BLOCK, False) == priced   # the crashed behaviour


def test_the_first_map_rule_changes_nothing_for_other_starts():
    assert first_map_keeps_captures(0.89, 0.89, False) is False        # no request state
    assert first_map_keeps_captures(0.89, 0.89, True) is True          # a kept share, as before
