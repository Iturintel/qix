"""CPU tests of the host tier's spill gate on the Python side: the arm the
server picks with no flag, the start-time costs it hands the C++ engine, the
spill cost the runner measures, and the engine call that turns the gate on.
The gate's decision itself is tested in C++ (tests/test_kv_host_tier.cpp,
KvHostTierGate.*). No GPU: the link probe and the decode prices are injected."""
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

# A DeepSeek-V4-Flash block (1.147 MiB of the tier's blocks space) over a
# 50 GB/s link: 1,202,716 B / 50e3 B per us = 24.05 us.
V4_BLOCK_BYTES = 1_202_716
LINK = 50.0


class _Tier:
    def host_slots(self, space="blocks"):
        return {"blocks": 100, "planes": 4}[space]

    def bytes_per_slot(self, space="blocks"):
        return V4_BLOCK_BYTES

    def cap_of(self, space):
        return 4

    def reserved_bytes(self):
        return 1 << 30

    def pinned_bytes(self):
        return 0

    def staging_bytes(self):
        return 1 << 20


def _args(**kw):
    base = dict(kv_host_tier_gib=None, kv_host_tier_arm=None, prefix_caching=None,
                tensor_parallel_size=1, expert_parallel_size=1)
    base.update(kw)
    return types.SimpleNamespace(**base)


def test_no_flag_v4_tier_is_gated_and_publishes_its_start_costs(monkeypatch):
    """The case the change makes true: with no flag a V4 tier is gated, not
    demand-armed, and the server gets the copy cost probed at start and the
    recompute floor from the decode prices. A tier that is turned off clears
    every name, so no stale cost reaches a later server."""
    serve = pytest.importorskip("tnd.serve")
    torch = pytest.importorskip("torch")
    from tnd.kv_cache import V4PagedKVCache
    from tnd.kv_host_tier import HostTierSpec, PoolTensor
    for name in ("TND_EP_WORLD_SIZE", "TND_TP_WORLD_SIZE"):
        monkeypatch.delenv(name, raising=False)
    v4 = object.__new__(V4PagedKVCache)
    v4.block_size = 128
    v4_buf = torch.empty((1, 4, 8), dtype=torch.bfloat16)

    class _V4Model:
        def host_tier_spec(self, kv_cache=None):
            return HostTierSpec(
                family="v4",
                spaces={"blocks": [PoolTensor("entries", lambda: v4_buf, axis=1)]},
                logical_gpu_blocks=4,
            )

    class Runner:
        kv_cache = v4
        model = _V4Model()
        device = "cpu"
        # decode-graph prices: 5 ms at 1 row, 15 ms at 101 rows -> 100 us per row
        _graph_runner = types.SimpleNamespace(_replay_cost={1: 5.0, 101: 15.0})

        def enable_kv_host_tier(self, gib, min_pools=0.0, share=1, **kw):
            Runner.kw = kw
            return _Tier()

    probes = []
    monkeypatch.setattr(serve, "measure_host_link_gbs", lambda dev=None: probes.append(dev) or LINK)
    env = {}
    serve.attach_kv_host_tier(Runner(), _args(), env)
    assert env["TND_KV_HOST_ARM"] == "gate"
    assert Runner.kw["pin_policy"] == "start"       # V4 pins before ready too (plan-2026-11-24)
    assert probes == ["cpu"]
    assert float(env["TND_KV_HOST_COPY_US"]) == pytest.approx(V4_BLOCK_BYTES / (LINK * 1e3), rel=1e-3)
    assert float(env["TND_KV_HOST_RECOMPUTE_US"]) == pytest.approx(100.0 * 128, rel=1e-3)
    # The start arm publishes no gate costs; the tier off clears every name.
    env2 = {}
    serve.attach_kv_host_tier(Runner(), _args(kv_host_tier_arm="start"), env2)
    assert env2["TND_KV_HOST_ARM"] == "start" and "TND_KV_HOST_COPY_US" not in env2
    serve.publish_kv_host_tier(None, env)
    assert not any(k in env for k in serve.KV_HOST_ENV)


def test_unmeasured_start_costs_are_not_published(monkeypatch):
    """The boundary: no link (the probe failed) and no decode prices (graphs off,
    or an EP forward). Nothing is published, so the C++ gate stays open until
    the run measures the costs (plan §3.3), and the arm is still the gate."""
    serve = pytest.importorskip("tnd.serve")
    monkeypatch.setattr(serve, "measure_host_link_gbs", lambda dev=None: None)
    runner = types.SimpleNamespace(kv_cache=types.SimpleNamespace(block_size=128), device="cpu")
    copy_us, rec_us, why = serve.host_tier_start_costs(runner, _Tier())
    assert copy_us == 0.0 and rec_us == 0.0
    assert "copy not measured" in why and "recompute floor not measured" in why
    env = {}
    serve.publish_kv_host_tier(_Tier(), env, arm="gate", costs=(copy_us, rec_us))
    assert env["TND_KV_HOST_ARM"] == "gate"
    assert "TND_KV_HOST_COPY_US" not in env and "TND_KV_HOST_RECOMPUTE_US" not in env


def test_spill_cost_is_per_spilled_block_and_pushed_when_it_moves():
    """The runner's spill cost: an EWMA of host us per spilled block, pushed to
    the engine after 4 samples and again only when it moves by more than 10 %;
    a sink that raises is dropped, and the step goes on."""
    kvh = pytest.importorskip("tnd.kv_host_tier")
    t = object.__new__(kvh.KVHostTier)
    t.spill_cost_us, t.spill_cost_samples, t._spill_cost_pushed = 0.0, 0, 0.0
    pushed = []
    t.spill_cost_sink = pushed.append
    for _ in range(3):
        t._note_spill_cost(80.0)
    assert pushed == []
    t._note_spill_cost(80.0)
    assert pushed == [pytest.approx(80.0)]
    t._note_spill_cost(82.0)                       # moved < 10 %: not pushed
    assert len(pushed) == 1
    for _ in range(16):
        t._note_spill_cost(200.0)
    assert len(pushed) >= 2 and pushed[-1] > 1.1 * 80.0

    def boom(_):
        raise RuntimeError("no binding")
    t.spill_cost_sink, t._spill_cost_pushed = boom, 1.0
    t._note_spill_cost(500.0)
    assert t.spill_cost_sink is None


def test_enable_on_engine_turns_the_gate_on():
    """`--kv-host-tier-arm gate` on the in-process engine: the tier is enabled
    at once and the gate is switched on; "start" leaves it off."""
    kvh = pytest.importorskip("tnd.kv_host_tier")
    calls = []
    core = types.SimpleNamespace(
        enable_host_tier=lambda *a: calls.append(("enable", a)),
        set_host_spill_gate=lambda on: calls.append(("gate", on)))
    assert kvh.enable_on_engine(core, _Tier(), arm="gate")
    assert calls[0][0] == "enable" and calls[-1] == ("gate", True)
    calls.clear()
    assert kvh.enable_on_engine(core, _Tier(), arm="start")
    assert [c[0] for c in calls] == ["enable"]


# The pin thread's tests (sliced fault-in, collapse on the background thread only, the bound
# on a concurrent mmap's wait) live in tests/test_model_runner_kv_host_tier_pin_stall.py,
# with the page-size chooser they now test.
