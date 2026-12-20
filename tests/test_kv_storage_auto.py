"""The per-lane storage decision at load. CPU.

Under ``TND_KV_STORAGE=auto`` (the default) a lane is stored in its declared compact
format only when (a) the model declares it, (b) the probe's values are exactly on its
grid, (c) every read path has a reader of it on the device, (d) it is measured safe.
Each check failing alone leaves that lane native with one log line naming it.
"""
from __future__ import annotations

import logging
import os
import sys
import types
from unittest import mock

import pytest
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

from tnd import kv_spec as KS  # noqa: E402
from tnd.kv_spec import (FP8_PAGE, MXFP4, NATIVE, CacheSpec, LaneSpec,  # noqa: E402
                         decide_lane_storage)
from tnd.kv_storage import round_trip_rows  # noqa: E402

W = 64


@pytest.fixture
def env(monkeypatch):
    """No storage flags, and a test read path ``t_read`` that runs on the CPU and is
    measured safe for MXFP4 (the real readers need CUDA)."""
    for k in ("TND_KV_STORAGE", "TND_KV_STORAGE_LANES"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setitem(KS._READERS, ("t_read", MXFP4), lambda dev: "")
    monkeypatch.setitem(KS.MEASURED_SAFE, ("t_read", MXFP4),
                        KS.MeasuredSafe("t_read", MXFP4, "test"))
    return monkeypatch


def _spec(declared=MXFP4, readers=("t_read",), name="index_keys", reason=KS.AWAITING_PROBE):
    return CacheSpec("t", (LaneSpec(name, 2, W, ratio=4, dtype=torch.bfloat16,
                                    declared=declared, readers=readers, reason=reason),
                           LaneSpec("state_r4", 2, W, format="fp32", ratio=0, fixed_entries=4)))


def _on_grid(n=64):
    g = torch.Generator().manual_seed(0)
    return round_trip_rows(MXFP4, torch.randn(n, W, generator=g).to(torch.bfloat16))


def _off_grid(n=64):
    g = torch.Generator().manual_seed(0)
    return (torch.randn(n, W, generator=g) * 1.37).to(torch.bfloat16)


def _one(spec, samples, device="cpu"):
    new, ds = decide_lane_storage(spec, samples, device)
    assert len(ds) == 1, ds                     # one line per candidate lane, none for state
    return new.lane(ds[0].lane), ds[0]


def test_all_four_hold_compact(env):
    lane, d = _one(_spec(), {"index_keys": (_on_grid(), 0)})
    assert lane.format == MXFP4 and lane.reason == "" and d.why == ""
    assert d.detected == MXFP4 and d.samples == 64
    assert "stored mxfp4" in d.line() and "measured safe" in d.line()


@pytest.mark.parametrize("case,check", [
    ("a", "(a)"), ("b_off", "(b)"), ("b_none", "(b)"), ("b_noprobe", "(b)"),
    ("c_missing", "(c)"), ("c_unavailable", "(c)"), ("c_no_paths", "(c)"), ("d", "(d)")])
def test_each_failing_check_keeps_the_lane_native(env, case, check):
    spec, samples = _spec(), {"index_keys": (_on_grid(), 0)}
    if case == "a":
        spec = _spec(declared="", reason="head-sharded indexer")
    elif case == "b_off":
        samples = {"index_keys": (_off_grid(), 0)}
    elif case == "b_none":
        samples = {}
    elif case == "b_noprobe":
        samples = None
    elif case == "c_missing":
        spec = _spec(readers=("t_read", "nobody_reads_this"))
    elif case == "c_unavailable":
        env.setitem(KS._READERS, ("t_read", MXFP4), lambda dev: "Triton is not importable")
    elif case == "c_no_paths":
        spec = _spec(readers=())
    elif case == "d":
        env.delitem(KS.MEASURED_SAFE, ("t_read", MXFP4))
    lane, d = _one(spec, samples)
    assert lane.format == NATIVE
    assert d.why.startswith(check), d.why
    assert lane.reason == d.why
    assert d.line().startswith(f"KV lane index_keys: stored native") and check in d.line()


def test_measured_safe_names_no_model():
    for (path, fmt), m in KS.MEASURED_SAFE.items():
        assert "deepseek" not in path.lower() and "v4" not in path.lower()
        assert m.path == path and m.format == fmt and m.evidence


def test_measured_safe_holds_only_on_the_gpu_family_it_was_measured_on(monkeypatch):
    """An entry that cites a B200 run holds on compute capability 10.x (B200 sm_100,
    B300 sm_103) and nowhere else until a run there is cited."""
    monkeypatch.setitem(KS.MEASURED_SAFE, ("t_read", MXFP4),
                        KS.MeasuredSafe("t_read", MXFP4, "a B200 run", archs=(10,)))
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (10, 3))
    assert KS.safe_reason("t_read", MXFP4, "cuda") == ""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (12, 0))
    why = KS.safe_reason("t_read", MXFP4, "cuda")
    assert "measured safe on" in why and "12" in why
    assert "measured safe only" in KS.safe_reason("t_read", MXFP4, "cpu")


def test_a_pair_that_was_measured_and_lost_is_not_safe_and_says_so(monkeypatch):
    """A pair in `MEASURED_UNSAFE` is not a default on any GPU, and the startup line
    carries the run that lost."""
    monkeypatch.setitem(KS.MEASURED_UNSAFE, ("t_read", MXFP4), "a synchronized run: 16 events against 0")
    why = KS.safe_reason("t_read", MXFP4, "cuda")
    assert "measured NOT safe" in why and "16 events against 0" in why
    # a pair nobody measured keeps the plain reason
    assert KS.safe_reason("t_other", MXFP4, "cuda") == "mxfp4 not measured safe for read path t_other"


def test_no_pair_ships_as_safe_or_unsafe_without_an_isolated_run():
    """2026-11-17: MXFP4 index keys are unmeasured, not unsafe. The run that showed them
    losing had the chunk-graph worth rule on in both arms, and that rule alone
    reproduces the loss with native keys."""
    assert KS.MEASURED_SAFE == {}
    assert KS.MEASURED_UNSAFE == {}
    assert KS.safe_reason("index_score", MXFP4, "cuda") == \
        "mxfp4 not measured safe for read path index_score"
    assert not set(KS.MEASURED_SAFE) & set(KS.MEASURED_UNSAFE)


def test_the_real_readers_need_cuda_so_cpu_stays_native(env):
    lane, d = _one(_spec(readers=("index_score", "index_gather")),
                   {"index_keys": (_on_grid(), 0)})
    assert lane.format == NATIVE and d.why.startswith("(c)") and "CUDA" in d.why


def test_overrides(env):
    samples = {"index_keys": (_on_grid(), 0)}
    env.setenv("TND_KV_STORAGE", "native")
    lane, d = _one(_spec(), samples)
    assert lane.format == NATIVE and d.why == "TND_KV_STORAGE=native"
    env.setenv("TND_KV_STORAGE", "model")
    # model: the declaration stands, checked or not (off-grid values, no reader)
    lane, d = _one(_spec(readers=()), {"index_keys": (_off_grid(), 0)})
    assert lane.format == MXFP4
    env.delenv("TND_KV_STORAGE")
    env.setenv("TND_KV_STORAGE_LANES", "entries")
    lane, d = _one(_spec(), samples)
    assert lane.format == NATIVE and "TND_KV_STORAGE_LANES" in d.why
    env.setenv("TND_KV_STORAGE_LANES", "index_keys")
    lane, d = _one(_spec(), samples)
    assert lane.format == MXFP4


def test_lanes_of_one_kind_share_a_format(env):
    env.setitem(KS._READERS, ("t_read", FP8_PAGE), lambda dev: "")
    env.setitem(KS.MEASURED_SAFE, ("t_read", FP8_PAGE), KS.MeasuredSafe("t_read", FP8_PAGE, "t"))
    lanes = tuple(LaneSpec(f"entries_r{r}", 1, 128, ratio=r, rope=64, dtype=torch.bfloat16,
                           declared=FP8_PAGE, readers=("t_read",)) for r in (4, 128))
    x = round_trip_rows(FP8_PAGE, torch.randn(8, 128).to(torch.bfloat16), rope=64)
    new, ds = decide_lane_storage(CacheSpec("t", lanes), {"entries_r4": (x, 64)}, "cpu")
    by = {d.lane: d for d in ds}
    assert by["entries_r128"].why.startswith("(b)")
    assert new.lane("entries_r4").format == NATIVE
    assert "entries_r128" in by["entries_r4"].why


# ---- DeepSeek-V4's declaration and the pool estimate -------------------------------

def _toy_v4():
    from test_v4_decode_indexer import CFG
    from tnd.models.deepseek_v4_runner import V4ForCausalLM
    torch.manual_seed(0)
    cfg = types.SimpleNamespace(**dict(CFG, index_n_heads=4, index_head_dim=64, index_topk=4))
    return cfg, V4ForCausalLM(cfg, max_seq_len=512, dtype=torch.float32)


def test_v4_declares_keys_mxfp4_entries_and_window_fp8_pages(env):
    _, m = _toy_v4()
    spec = m.kv_cache_spec(128)
    assert spec.lane("index_keys").declared == MXFP4
    assert spec.lane("index_keys").readers == ("index_score", "index_gather")
    assert spec.lane("window").declared == FP8_PAGE
    assert {ln.declared for ln in spec.lanes if ln.name.startswith("entries_r")} == {FP8_PAGE}
    # before the probe every candidate is native (the probe pool's layout)
    assert all(ln.format == NATIVE and ln.reason == KS.AWAITING_PROBE
               for ln in spec.lanes if KS.lane_kind(ln.name) in KS.MODEL_LANES)


@pytest.mark.parametrize("arm", ["native", "keys_compact"])
def test_pool_estimate_equals_the_built_spec(env, arm):
    """`v4_kv_bytes_per_block_from_config` (auto-config's estimate) prices the lanes
    the engine builds after the decision."""
    from tnd.models.deepseek_v4_runner import V4_LANE_READERS, v4_kv_bytes_per_block_from_config
    cfg, m = _toy_v4()
    m.set_spec_slot_space(4)
    with mock.patch.object(m, "index_mx4_on", lambda bs: False):
        if arm == "keys_compact":
            # the index readers available and safe on this (CPU) device
            for p in V4_LANE_READERS["index_keys"]:
                env.setitem(KS._READERS, (p, MXFP4), lambda dev: "")
                # ... and measured safe here (no pair ships as safe since 2026-11-17)
                env.setitem(KS.MEASURED_SAFE, (p, MXFP4), KS.MeasuredSafe(p, MXFP4, "t"))
        est = v4_kv_bytes_per_block_from_config(cfg, 128, device="cpu")
        spec = m.kv_cache_spec(128)
        _, ds = decide_lane_storage(spec, None, "cpu", assume_exact=True)
        m.set_kv_lane_formats(KS.decided_formats(ds))
        built = m.kv_cache_spec(128)
    assert built.lane("index_keys").format == (MXFP4 if arm == "keys_compact" else NATIVE)
    assert built.lane("entries_r4").format == NATIVE and built.lane("window").format == NATIVE
    assert est == built.bytes_per_block(128)
    if arm == "keys_compact":
        m.set_kv_lane_formats({})
        with mock.patch.object(m, "index_mx4_on", lambda bs: False):
            assert m.kv_cache_spec(128).bytes_per_block(128) > est


# ---- the runner's decision at load --------------------------------------------------

def test_runner_decides_rebuilds_and_logs(env, caplog):
    from tnd.model_runner import GenerationModelRunner
    spec = _spec()
    calls = []

    class Model:
        def kv_lane_samples(self):
            calls.append("samples")
            return {"index_keys": (_on_grid(), 0)}

        def set_kv_lane_formats(self, f):
            calls.append(("set", f))
            self.f = f

        def kv_cache_spec(self, bs):
            fmt = self.f["index_keys"][0]
            return spec.with_lane("index_keys", format=fmt, reason="")

    r = types.SimpleNamespace(
        kv_spec=spec, model=Model(), device="cpu", num_gpu_blocks=5,
        _kvb=types.SimpleNamespace(block_size=128, arena_bytes_per_block=1),
        _release_kv=lambda: calls.append("release"),
        _build_kv_cache=lambda n: calls.append(("build", n)))
    with caplog.at_level(logging.INFO):
        ds = GenerationModelRunner._decide_kv_lanes(r, lambda: calls.append("fill"),
                                                    lambda: calls.append("bind"))
    assert [c if isinstance(c, str) else c[0] for c in calls] == \
        ["fill", "samples", "set", "release", "build", "bind"]
    assert r.kv_spec.lane("index_keys").format == MXFP4
    assert r._kvb.arena_bytes_per_block == r.kv_spec.bytes_per_block(128)
    assert ds[0].format == MXFP4
    assert sum("KV lane index_keys: stored mxfp4" in m for m in caplog.messages) == 1


def test_runner_with_a_fixed_pool_keeps_native_and_says_why(env, caplog):
    from tnd.model_runner import GenerationModelRunner
    model = mock.MagicMock()
    r = types.SimpleNamespace(kv_spec=_spec(), model=model, device="cpu", num_gpu_blocks=5,
                              _kvb=types.SimpleNamespace(block_size=128, arena_bytes_per_block=1))
    with caplog.at_level(logging.INFO):
        ds = GenerationModelRunner._decide_kv_lanes(r, None, None)
    assert ds[0].format == NATIVE and "no load-time probe" in ds[0].why
    model.kv_lane_samples.assert_not_called()
    assert any("stored native" in m for m in caplog.messages)


# ---- the route table cached on disk --------------------------------------------------

def test_route_table_is_read_back_from_disk(tmp_path, monkeypatch):
    import tnd.kernels.v4_index_dg as dgm
    n = []

    def fake(B, ctx, H, D, epb, topk, dev, layers, ratio=4, keys_format="native"):
        n.append((B, ctx))
        return (2.0, 1.0) if B >= 16 else (1.0, 2.0)

    monkeypatch.setenv("TND_V4_INDEX_DG_TABLE_CACHE", str(tmp_path))
    patches = [mock.patch.object(dgm, "measure_cell", fake),
               mock.patch.object(torch.cuda, "is_current_stream_capturing", lambda: False),
               mock.patch.object(torch.cuda, "device", lambda d: mock.MagicMock()),
               mock.patch.object(torch.cuda, "empty_cache", lambda: None),
               mock.patch.object(torch.cuda, "get_device_name", lambda i: "NVIDIA B200")]
    for p in patches:
        p.start()
    try:
        dgm._TABLE.clear()
        t1 = dgm.calibrate(0, 64, 128, 32, 512, 21, keys_format="mxfp4")
        measured = len(n)
        assert measured > 0 and len(list(tmp_path.iterdir())) == 1
        dgm._TABLE.clear()
        t2 = dgm.calibrate(1, 64, 128, 32, 512, 21, keys_format="mxfp4")
        assert len(n) == measured, "the second start measured again"
        assert t1 == t2
        # another key format, another file
        dgm._TABLE.clear()
        dgm.calibrate(0, 64, 128, 32, 512, 21, keys_format="native")
        assert len(n) == 2 * measured and len(list(tmp_path.iterdir())) == 2
        # off
        monkeypatch.setenv("TND_V4_INDEX_DG_TABLE_CACHE", "0")
        dgm._TABLE.clear()
        dgm.calibrate(0, 64, 128, 32, 512, 21, keys_format="mxfp4")
        assert len(n) == 3 * measured
    finally:
        for p in patches:
            p.stop()
        dgm._TABLE.clear()


def test_route_table_path_carries_gpu_shape_format_and_source():
    import tnd.kernels.v4_index_dg as dgm
    env = {"XDG_CACHE_HOME": "/x"}
    a = dgm.route_table_cache_path(env, "NVIDIA B200", (64, 128, 32, 512, 21, "mxfp4"))
    b = dgm.route_table_cache_path(env, "NVIDIA B300", (64, 128, 32, 512, 21, "mxfp4"))
    c = dgm.route_table_cache_path(env, "NVIDIA B200", (64, 128, 32, 512, 21, "native"))
    assert a.startswith("/x/tnd/autotune/") and len({a, b, c}) == 3
    assert "src" in a and "B200" in a
    assert dgm.route_table_cache_path({"TND_V4_INDEX_DG_TABLE_CACHE": "0"}, "g",
                                      (1, 1, 1, 1, 1, "mxfp4")) is None


def test_a_lane_with_no_native_dtype_is_not_decided(env):
    # DeepSeek-V4.1's `window` lane (`v41_cache_spec`): FP8_B32, no declaration and no
    # native dtype. It was a candidate by its kind, check (a) sent it to NATIVE, and
    # the load died on "lane window: a native lane needs its dtype" (4x B200,
    # 2026-12-15). It keeps its format, under every storage mode.
    spec = CacheSpec("t", (LaneSpec("window", 2, W, format=KS.FP8_B32),
                           LaneSpec("entries_r4", 2, W, ratio=4, dtype=torch.bfloat16)))
    for mode in (None, "native", "model"):
        if mode is None:
            env.delenv("TND_KV_STORAGE", raising=False)
        else:
            env.setenv("TND_KV_STORAGE", mode)
        for assume_exact in (False, True):
            new, ds = decide_lane_storage(spec, None, "cpu", assume_exact=assume_exact)
            assert new.lane("window").format == KS.FP8_B32, (mode, assume_exact)
            assert [d.lane for d in ds] == ["entries_r4"], (mode, assume_exact)


def test_the_v41_cache_spec_decides(env):
    # The real V4.1 spec (a tiny config): the window lane keeps FP8_B32, and the
    # decision runs to the end instead of raising.
    from deepseek_v41_reference import tiny_hf_config
    from tnd.models.deepseek_v41 import V41Config
    from tnd.models.deepseek_v41_budget import v41_cache_spec
    spec = v41_cache_spec(V41Config.from_dict(tiny_hf_config()))
    for assume_exact in (False, True):
        new, ds = decide_lane_storage(spec, None, "cpu", assume_exact=assume_exact)
        assert new.lane("window").format == KS.FP8_B32
        assert "window" not in [d.lane for d in ds]
