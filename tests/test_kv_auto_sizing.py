"""Unit tests for the vLLM/SGLang-style KV-pool auto-sizer.

Covers ``compute_auto_num_gpu_blocks`` (the pure-arithmetic core that
``BaseModelRunner._resolve_num_gpu_blocks`` calls after the post-weight-load
memory probe) plus the per-block byte formula for GQA and MLA. GPU-free:
every case feeds synthetic (free/total/used) probe values, so it runs on the
CPU-only CI path identically to the A100.

Run: ``PYTHONPATH=build python -m pytest tests/test_kv_auto_sizing.py -q``
"""

from types import SimpleNamespace

import pytest

from tnd.config import (
    compute_auto_num_gpu_blocks,
    _per_block_kv_bytes,
    _resolve_compute_dtype_size,
    _AUTO_BLOCKS_FLOOR,
)

GiB = 1024 ** 3


def _qwen25_1_5b_cfg():
    # Qwen2.5-1.5B-Instruct shape (GQA 12:2, head_dim=128, 28 layers).
    return SimpleNamespace(
        num_hidden_layers=28,
        num_attention_heads=12,
        num_key_value_heads=2,
        head_dim=128,
        hidden_size=1536,
    )


def test_per_block_bytes_gqa_qwen25_1_5b():
    cfg = _qwen25_1_5b_cfg()
    # 28 * 2(K&V) * 2(kv heads) * 128(head_dim) * 16(block) * 2(bf16) bytes.
    expected = 28 * 2 * 2 * 128 * 16 * 2
    assert _per_block_kv_bytes(cfg, block_size=16, dtype_size=2) == expected
    # 448 KiB per block.
    assert expected == 448 * 1024


def test_resolve_dtype_size():
    assert _resolve_compute_dtype_size("bfloat16") == 2
    assert _resolve_compute_dtype_size("float16") == 2
    assert _resolve_compute_dtype_size("float32") == 4
    assert _resolve_compute_dtype_size("fp32") == 4


def test_auto_a100_qwen25_1_5b_is_large_pool():
    """The headline case: A100-40GB, Qwen2.5-1.5B bf16, ~3.5 GB weights
    resident. Must produce a large pool (~50k-70k blocks / ~25-30 GB), NOT the
    4096 static fallback."""
    cfg = _qwen25_1_5b_cfg()
    total = 39.4 * GiB          # A100-40GB usable as the live probe reports
    used = 3.5 * GiB            # weights resident after load
    free = total - used
    n = compute_auto_num_gpu_blocks(
        cfg, block_size=16, dtype="bfloat16",
        free_bytes=int(free), total_bytes=int(total), used_bytes=int(used),
        gpu_memory_utilization=0.85,
        max_batch_size=256, max_blocks_per_seq=2048,
        max_num_batched_tokens=8192,
    )
    assert 50_000 <= n <= 70_000, n
    # KV pool GB at 448 KiB/block lands in the 25-30 GB target band.
    pool_gb = n * (448 * 1024) / GiB
    assert 25.0 <= pool_gb <= 30.0, pool_gb
    assert n != 4096


def test_auto_floor_when_budget_exhausted():
    """A huge model that leaves no room returns the floor, not a negative or a
    crash."""
    cfg = _qwen25_1_5b_cfg()
    total = 40 * GiB
    used = 39 * GiB             # weights already eat almost everything
    free = total - used
    n = compute_auto_num_gpu_blocks(
        cfg, block_size=16, dtype="bfloat16",
        free_bytes=int(free), total_bytes=int(total), used_bytes=int(used),
        gpu_memory_utilization=0.85,
    )
    assert n == _AUTO_BLOCKS_FLOOR


def test_auto_ceiling_clamps():
    cfg = _qwen25_1_5b_cfg()
    total = 39.4 * GiB
    used = 3.5 * GiB
    free = total - used
    n = compute_auto_num_gpu_blocks(
        cfg, block_size=16, dtype="bfloat16",
        free_bytes=int(free), total_bytes=int(total), used_bytes=int(used),
        gpu_memory_utilization=0.85, ceiling=10_000,
    )
    assert n == 10_000


def test_auto_higher_util_yields_more_blocks():
    cfg = _qwen25_1_5b_cfg()
    total = 39.4 * GiB
    used = 3.5 * GiB
    free = total - used
    kw = dict(
        block_size=16, dtype="bfloat16",
        free_bytes=int(free), total_bytes=int(total), used_bytes=int(used),
        max_batch_size=256, max_blocks_per_seq=2048,
        max_num_batched_tokens=8192,
    )
    n85 = compute_auto_num_gpu_blocks(cfg, gpu_memory_utilization=0.85, **kw)
    n90 = compute_auto_num_gpu_blocks(cfg, gpu_memory_utilization=0.90, **kw)
    assert n90 > n85


def test_mla_uses_latent_per_block():
    """A config carrying kv_lora_rank>0 sizes the single latent cache, not a
    2x K/V GQA cache."""
    cfg = SimpleNamespace(
        num_hidden_layers=4,
        num_attention_heads=16,
        num_key_value_heads=16,
        hidden_size=2048,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
    )
    # 4 * (512 + 64) * 16 * 2 — single latent, no 2x.
    expected = 4 * (512 + 64) * 16 * 2
    assert _per_block_kv_bytes(cfg, block_size=16, dtype_size=2) == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


def test_default_utilization_grows_with_card_size():
    """A bigger card keeps a smaller share free: 0.85 on a 24 GB card, 0.92 on a B300."""
    from tnd.config import default_gpu_memory_utilization as f
    gib = 2**30
    assert f(int(22.49 * gib)) == pytest.approx(0.851, abs=1e-3)
    assert f(int(79.2 * gib)) == pytest.approx(0.891, abs=1e-3)
    assert f(int(268.6 * gib)) == pytest.approx(0.920, abs=1e-3)
    sizes = [16, 24, 40, 80, 141, 180, 268, 1024]
    utils = [f(s * gib) for s in sizes]
    assert utils == sorted(utils) and len(set(utils)) == len(utils)
    assert f(0) == 0.85  # unknown size: the fixed fallback
