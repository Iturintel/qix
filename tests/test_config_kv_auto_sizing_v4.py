"""`compute_auto_num_gpu_blocks(per_block_bytes=)`: a model that owns its KV
arenas (DeepSeek-V4) reports bytes per block itself, and the sizer must use
that number instead of the HF-config formula for a cache the model never
reads. Split out of ``tests/test_kv_auto_sizing.py`` on 2026-09-16 so the V4
case lives under the python_engine ownership glob (``tests/*config*``).

Run: ``PYTHONPATH=python python -m pytest tests/test_config_kv_auto_sizing_v4.py -q``
"""
from __future__ import annotations

import logging
import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))
sys.path.insert(0, _HERE)

from test_kv_auto_sizing import _qwen25_1_5b_cfg       # noqa: E402  (the shared config fixture)
from tnd.config import _AUTO_BLOCKS_FLOOR, compute_auto_num_gpu_blocks  # noqa: E402


def test_per_block_bytes_override_replaces_the_config_formula():
    """A model that owns its KV arenas (DeepSeek-V4) reports bytes per block
    itself; the HF-config formula would size a cache it never reads."""
    cfg = _qwen25_1_5b_cfg()
    kw = dict(block_size=128, dtype="bfloat16", free_bytes=100 * 2**30,
              total_bytes=200 * 2**30, used_bytes=100 * 2**30,
              gpu_memory_utilization=0.9, max_batch_size=1, max_blocks_per_seq=1,
              max_num_batched_tokens=0)
    generic = compute_auto_num_gpu_blocks(cfg, **kw)
    six_mib = compute_auto_num_gpu_blocks(cfg, per_block_bytes=6 * 2**20, **kw)
    twelve_mib = compute_auto_num_gpu_blocks(cfg, per_block_bytes=12 * 2**20, **kw)
    assert six_mib != generic
    assert six_mib == 2 * twelve_mib or abs(six_mib - 2 * twelve_mib) <= 1
    for_kv = int(200 * 2**30 * 0.9) - 100 * 2**30
    assert abs(six_mib - for_kv // (6 * 2**20)) <= for_kv // (6 * 2**20) // 4   # headroom only


GiB = 2**30


def _swebench_b300_probe():
    """The probe of one SWE-bench benchmark run (DeepSeek-V4-Flash, 1x B300,
    2026-10-11): 267.69 GiB total, 183.7 GiB used after the weights and the
    model's graph + prefill reserves. 6,962,176 B per block is V4-Flash's
    arena cost (docs/python_engine/STATUS.md, review 2026-09-11)."""
    return dict(
        block_size=128, dtype="bfloat16",
        free_bytes=int(83.99 * GiB), total_bytes=int(267.69 * GiB),
        used_bytes=int(183.7 * GiB), max_batch_size=128,
        max_blocks_per_seq=256, max_num_batched_tokens=2048,
        per_block_bytes=6_962_176,
    )


@pytest.mark.parametrize("util", [0.50, 0.70])
def test_the_floor_logs_one_warning_with_the_budget(caplog, util):
    """That run sat at the floor (512 blocks, 65,536 tokens) for its whole
    matrix with 94.6 GiB of the GPU free, and nothing said so. 0.50 leaves no
    budget at all; 0.70 leaves room for 143 blocks. Both must be loud."""
    with caplog.at_level(logging.WARNING, logger="tnd.config"):
        n = compute_auto_num_gpu_blocks(
            None, gpu_memory_utilization=util, **_swebench_b300_probe())
    assert n == _AUTO_BLOCKS_FLOOR
    warnings = [r.getMessage() for r in caplog.records
                if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "KV pool at the floor" in warnings[0]
    assert f"util {util:.2f}" in warnings[0]
    # The warning names the cause, never a flag to set: auto-config owns the budget
    # (CLAUDE.md, "Nothing is pinned"). It used to say "Raise --gpu-memory-utilization".
    assert "engine defect, not a setting" in warnings[0]
    assert "Raise --gpu-memory-utilization" not in warnings[0]


def test_no_warning_when_the_pool_fits(caplog):
    """The same probe at 0.90, the other arms' setting: 8,400 blocks."""
    with caplog.at_level(logging.WARNING, logger="tnd.config"):
        n = compute_auto_num_gpu_blocks(
            None, gpu_memory_utilization=0.90, **_swebench_b300_probe())
    assert n > 8_000
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_require_pool_turns_the_floor_into_an_error(monkeypatch):
    """The contract's arm fails on the floor instead of measuring a 65k-token queue.
    Both floor branches raise: 0.50 (no budget at all) and 0.70 (143 blocks fit)."""
    from tnd.config import KVPoolStarved
    monkeypatch.setenv("TND_REQUIRE_KV_POOL", "1")
    for util in (0.50, 0.70):
        with pytest.raises(KVPoolStarved, match="below the floor of 512"):
            compute_auto_num_gpu_blocks(
                None, gpu_memory_utilization=util, **_swebench_b300_probe())
    # 0.90 pays for 8,400 blocks: no error.
    assert compute_auto_num_gpu_blocks(
        None, gpu_memory_utilization=0.90, **_swebench_b300_probe()) > 8_000


def test_the_floor_still_boots_without_the_switch(monkeypatch):
    """Default behaviour is unchanged: a warning, and the floor."""
    monkeypatch.delenv("TND_REQUIRE_KV_POOL", raising=False)
    monkeypatch.delenv("TND_MIN_KV_POOL_TOKENS", raising=False)
    assert compute_auto_num_gpu_blocks(
        None, gpu_memory_utilization=0.70, **_swebench_b300_probe()) == _AUTO_BLOCKS_FLOOR


def test_min_pool_tokens_checks_the_final_pool(monkeypatch):
    """4 SWE-bench prompts of 13.9k tokens fit the 65,536-token floor. A contract that
    needs 64 of them asks for 900k tokens; 0.70 (floor) and 0.85 (~810k) fail, 0.90 passes."""
    from tnd.config import KVPoolStarved
    monkeypatch.delenv("TND_REQUIRE_KV_POOL", raising=False)
    monkeypatch.setenv("TND_MIN_KV_POOL_TOKENS", "900000")
    for util in (0.70, 0.85):
        with pytest.raises(KVPoolStarved, match="TND_MIN_KV_POOL_TOKENS=900000"):
            compute_auto_num_gpu_blocks(
                None, gpu_memory_utilization=util, **_swebench_b300_probe())
    assert compute_auto_num_gpu_blocks(
        None, gpu_memory_utilization=0.90, **_swebench_b300_probe()) * 128 >= 900_000


def test_min_pool_tokens_must_be_a_number(monkeypatch):
    monkeypatch.setenv("TND_MIN_KV_POOL_TOKENS", "lots")
    with pytest.raises(ValueError, match="TND_MIN_KV_POOL_TOKENS"):
        compute_auto_num_gpu_blocks(
            None, gpu_memory_utilization=0.90, **_swebench_b300_probe())
