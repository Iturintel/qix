"""The in-process path (LLM / PagedAttentionEngine / SchedulerConfig) gets the same
KV admission default as tnd.serve and the C++ ServeLoop: LPM + fit cap + linger 1
when prefix caching is on and one engine owns its KV; off otherwise; an explicit
value wins.

    CUDA_VISIBLE_DEVICES= PYTHONPATH=python python3 -m pytest tests/test_serve_kv_admission_defaults.py -q
"""
import inspect

import pytest

from tnd.config import CacheConfig, EngineConfig, SchedulerConfig, resolve_kv_admission


@pytest.fixture(autouse=True)
def _no_parallel_env(monkeypatch):
    monkeypatch.delenv("TND_TP_WORLD_SIZE", raising=False)
    monkeypatch.delenv("TND_EP_WORLD_SIZE", raising=False)


def test_scheduler_config_defaults_are_auto():
    sch = SchedulerConfig()
    assert sch.enable_lpm_scheduling is None
    assert sch.kv_fit_cap is None
    assert sch.kv_fit_cap_linger_steps is None


def test_auto_on_with_prefix_caching():
    assert resolve_kv_admission(SchedulerConfig(), True) == (True, True, 1)


def test_auto_off_without_prefix_caching():
    assert resolve_kv_admission(SchedulerConfig(), False) == (False, False, 0)


@pytest.mark.parametrize("name", ["TND_TP_WORLD_SIZE", "TND_EP_WORLD_SIZE"])
def test_auto_off_under_tp_or_ep(monkeypatch, name):
    monkeypatch.setenv(name, "2")
    assert resolve_kv_admission(SchedulerConfig(), True) == (False, False, 0)


def test_explicit_values_win():
    assert resolve_kv_admission(SchedulerConfig(enable_lpm_scheduling=False), True) == (False, True, 1)
    assert resolve_kv_admission(SchedulerConfig(kv_fit_cap=False), True) == (True, False, 0)
    assert resolve_kv_admission(SchedulerConfig(kv_fit_cap_linger_steps=0), True) == (True, True, 0)
    assert resolve_kv_admission(
        SchedulerConfig(enable_lpm_scheduling=True, kv_fit_cap=True, kv_fit_cap_linger_steps=8),
        False) == (True, True, 8)


def test_llm_default_is_auto():
    from tnd import llm
    sig = inspect.signature(llm.LLM.__init__)
    assert sig.parameters["enable_lpm_scheduling"].default is None


def test_engine_applies_the_default():
    engine_mod = pytest.importorskip("tnd.engine")
    try:
        eng = engine_mod.PagedAttentionEngine(EngineConfig())
    except Exception as e:  # no compiled _paged_core on this path
        pytest.skip(f"PagedAttentionEngine unavailable: {e}")
    core = eng._core
    assert core.lpm_scheduling_enabled()
    assert core.fit_cap()
    assert core.fit_cap_linger_steps() == 1
    off = engine_mod.PagedAttentionEngine(
        EngineConfig(cache=CacheConfig(enable_prefix_caching=False)))
    assert not off._core.lpm_scheduling_enabled()
    assert not off._core.fit_cap()
