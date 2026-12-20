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


def test_a_window_ring_model_asks_the_measured_rule_with_no_flag():
    """gpt-oss keeps a sliding-window KV ring: `default_kv_host_tier(window_ring=True)` asks the
    measured rule with no flag, and a plain dense cache still stays off."""
    serve = pytest.importorskip("tnd.serve")
    import torch
    from tnd.kv_cache import PagedKVCache
    for name in ("TND_EP_WORLD_SIZE", "TND_TP_WORLD_SIZE"):
        os.environ.pop(name, None)
    cache = PagedKVCache(num_layers=1, num_kv_heads=1, head_dim=8, num_blocks=4,
                         block_size=4, dtype=torch.float16, device="cpu")
    args = types.SimpleNamespace(prefix_caching=True)
    gib, why = serve.default_kv_host_tier(args, cache, measure=lambda: (True, "restore wins"),
                                          window_ring=True)
    assert gib is None and "window KV ring" in why and "UNMEASURED" in why
    gib, why = serve.default_kv_host_tier(args, cache, measure=lambda: (False, "recompute wins"),
                                          window_ring=True)
    assert gib == 0.0 and why == "recompute wins"
    gib, why = serve.default_kv_host_tier(args, cache, measure=lambda: (True, "restore wins"))
    assert gib == 0.0 and "its A/B has not run" in why


def test_measure_host_tier_uses_host_tier_spec_for_mla_v41_and_window_ring(monkeypatch):
    """`measure_dense_host_tier` and `default_kv_host_tier` read bytes/token,
    plane policy, and ring refill declaratively from `HostTierSpec` across
    `MLAPagedKVCache`, `ArenaOwnedKVCache` + `V41ServeModel` (with and without
    window planes), and `WindowRingKV`-bearing dense caches."""
    serve = pytest.importorskip("tnd.serve")
    torch = pytest.importorskip("torch")
    from test_deepseek_v41_serve_wiring import _tiny
    from tnd.kv_cache import ArenaOwnedKVCache, MLAPagedKVCache, PagedKVCache, WindowRingKV
    from tnd.kv_host_tier import host_tier_spec_for
    from tnd.kv_spec import WindowRingLayout
    from tnd.models.deepseek_v41_model import V41Model
    from tnd.models.deepseek_v41_serve import V41ServeModel

    for name in ("TND_EP_WORLD_SIZE", "TND_TP_WORLD_SIZE"):
        monkeypatch.delenv(name, raising=False)
    prices = {1: 5.0, 101: 15.0}      # 100 us / token recompute floor
    session_len = 8_192

    # 1. MLAPagedKVCache: latent bytes/token priced declaratively, family labeled "mla"
    mla = MLAPagedKVCache(num_layers=4, num_blocks=8, block_size=16,
                          kv_lora_rank=64, qk_rope_head_dim=32,
                          dtype=torch.bfloat16, device="cpu")
    mla_runner = types.SimpleNamespace(
        kv_cache=mla, model=None, device="cpu",
        _graph_runner=types.SimpleNamespace(_replay_cost=prices),
    )
    on, why = serve.measure_dense_host_tier(mla_runner, session_len, link=lambda dev=None: LINK)
    mla_b_per_tok = 4 * (64 + 32) * 2
    assert on and why.startswith("mla cache, gated:")
    assert f"{mla_b_per_tok:,.0f} B/token" in why

    # 2. ArenaOwnedKVCache + V41ServeModel (wp=0 and wp=4): no AttributeError on WindowPlanePolicy
    _, cfg, hasher = _tiny()
    bs = int(cfg.window_size)
    for wp in (0, 4):
        inner = V41Model(cfg, hasher, max_batch_size=1, max_seq_len=256, eager_caches=False)
        model = V41ServeModel(inner)
        if wp:
            model.set_window_planes(wp)
        arena = ArenaOwnedKVCache(
            num_layers=cfg.n_layers, num_kv_heads=1, head_dim=cfg.head_dim,
            num_blocks=8, block_size=bs, dtype=torch.bfloat16, device="cpu",
            arena_bytes_per_block=model.kv_bytes_per_block(bs),
        )
        # Before first forward (_runner is None): returns unmeasured cleanly instead of raising.
        unready_runner = types.SimpleNamespace(
            kv_cache=arena, model=model, device="cpu",
            _graph_runner=types.SimpleNamespace(_replay_cost=prices),
        )
        ok_unready, why_unready = serve.measure_dense_host_tier(
            unready_runner, session_len, link=lambda dev=None: LINK,
        )
        assert not ok_unready and "not measured" in why_unready

        model._runner_for(arena)
        tspec = host_tier_spec_for(arena, model)
        want_b = tspec.bytes_per_block() / bs + (tspec.bytes_per_plane() / session_len if wp else 0.0)
        on, why = serve.measure_dense_host_tier(
            unready_runner, session_len, link=lambda dev=None: LINK,
        )
        assert on and why.startswith("v41 cache, gated:")
        assert f"{want_b:,.0f} B/token" in why

    # 3. WindowRingKV on PagedKVCache: refill_tokens and no-flag activation read from HostTierSpec
    dense = PagedKVCache(num_layers=2, num_kv_heads=2, head_dim=8, num_blocks=6,
                         block_size=16, dtype=torch.bfloat16, device="cpu")
    layout = WindowRingLayout(window=128, window_layers=(0, 2), full_layers=(1, 3))
    dense.window_ring = WindowRingKV(layout, max_seqs=2, block_size=16, num_kv_heads=2,
                                     head_dim=8, dtype=torch.bfloat16, device="cpu")
    refill = layout.refill_blocks(16) * 16
    ring_runner = types.SimpleNamespace(
        kv_cache=dense, model=None, device="cpu",
        _graph_runner=types.SimpleNamespace(_replay_cost=prices),
    )
    # Session equal to refill_tokens saves zero recompute -> rule refuses via HostTierSpec.refill_tokens
    on_short, why_short = serve.measure_dense_host_tier(
        ring_runner, refill, link=lambda dev=None: LINK,
    )
    assert not on_short and "recompute beats restore" in why_short
    # No-flag default_kv_host_tier infers window_ring=True directly from HostTierSpec.refill_tokens
    gib, why_default = serve.default_kv_host_tier(
        types.SimpleNamespace(prefix_caching=True, tensor_parallel_size=1, expert_parallel_size=1),
        dense,
        measure=lambda: serve.measure_dense_host_tier(
            ring_runner, session_len, link=lambda dev=None: LINK,
        ),
    )
    assert gib is None and "window KV ring" in why_default and f"{refill:,} tokens" in why_default
