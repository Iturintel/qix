"""CPU tests of the no-flag host-tier rule for a dense KV pool
(`tnd.serve.dense_host_tier_rule`, `measure_dense_host_tier`; F4 of the Hopper
gpt-oss work). No GPU needed: the
two start-time measurements are injected."""
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

# Qwen3-30B-A3B on 1x H200, measured: 98,304 KV bytes per token (48 layers x K,V x
# 4 heads x 128 x bf16); host to device 49.2 GB/s (a benchmark calibration on an
# H100 node, 2026-11-22); decode graph prices 4.99 ms at 1 row and 33.9 ms at
# 665 rows (same node).
QWEN3_B = 98_304
LINK = 49.2
PRICES = {1: 4.99, 665: 33.9}
SLOPE_US = 1e3 * (33.9 - 4.99) / 664


def test_dense_rule_prices_restore_against_recompute():
    serve = pytest.importorskip("tnd.serve")
    on, why = serve.dense_host_tier_rule(QWEN3_B, LINK, SLOPE_US, 32_768)
    # out and back: 2 x 32,768 x 98,304 B / 49.2 GB/s = 130.9 ms; recompute 1,426.7 ms
    assert on and "130.9 ms" in why and "1,426.7 ms" in why and "4.8 %" in why
    # a slow link loses: 2 x 3,221 ms against 1,426.7 ms
    on, why = serve.dense_host_tier_rule(QWEN3_B, 1.0, SLOPE_US, 32_768)
    assert not on and "recompute beats restore" in why
    # a session no longer than the ring refill saves nothing (gpt-oss: 2,288 tokens)
    assert not serve.dense_host_tier_rule(36_864, LINK, SLOPE_US, 2_288, refill_tokens=2_288)[0]
    on, why = serve.dense_host_tier_rule(QWEN3_B, None, SLOPE_US, 32_768)
    assert not on and "not measured" in why


def test_attach_turns_a_dense_tier_on_only_from_start_measurements(monkeypatch):
    serve = pytest.importorskip("tnd.serve")
    import torch
    from tnd.kv_cache import PagedKVCache
    monkeypatch.setattr(serve, "DENSE_HOST_TIER_DEFAULT", True)   # the rule under test; off by default until its A/B
    for name in ("TND_EP_WORLD_SIZE", "TND_TP_WORLD_SIZE"):
        monkeypatch.delenv(name, raising=False)
    cache = PagedKVCache(num_layers=48, num_kv_heads=4, head_dim=128, num_blocks=2,
                         block_size=16, dtype=torch.bfloat16, device="cpu")

    class Tier:
        def host_slots(self, space="blocks"):
            return {"blocks": 100, "planes": 0}[space]

        def cap_of(self, space):
            return 4 if space == "blocks" else 0

        def reserved_bytes(self):
            return 1 << 30

        def pinned_bytes(self):
            return 0

        def staging_bytes(self):
            return 1 << 20

    class Runner:
        kv_cache = cache
        device = "cpu"
        asked = []

        def __init__(self, prices):
            self._graph_runner = types.SimpleNamespace(_replay_cost=prices)

        def enable_kv_host_tier(self, gib, min_pools=0.0, share=1, **kw):
            Runner.asked.append(gib)
            return Tier()

    args = types.SimpleNamespace(kv_host_tier_gib=None, prefix_caching=None,
                                 tensor_parallel_size=1, expert_parallel_size=1)
    links = []
    monkeypatch.setattr(serve, "measure_host_link_gbs", lambda dev=None: links.append(dev) or LINK)
    env = {}
    serve.attach_kv_host_tier(Runner(PRICES), args, env, session_len=32_768)
    assert Runner.asked == [None] and env["TND_KV_HOST_ARM"] == "gate" and links == ["cpu"]
    # no prices: the recompute side is unmeasured, so no tier and no link probe
    env = {"TND_KV_HOST_SLOTS": "7"}
    serve.attach_kv_host_tier(Runner({}), args, env, session_len=32_768)
    assert Runner.asked == [None] and links == ["cpu"] and "TND_KV_HOST_SLOTS" not in env
    # an explicit size still wins over the rule
    serve.attach_kv_host_tier(Runner({}), types.SimpleNamespace(**{**vars(args),
                              "kv_host_tier_gib": "0"}), {}, session_len=32_768)
    assert Runner.asked == [None]
