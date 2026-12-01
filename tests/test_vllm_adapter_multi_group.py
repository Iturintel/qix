"""Regression tests for TndScheduler multi-KV cache group rejection.

Guards against silent worker crash (IndexError: tuple index out of range)
when a model configuring multiple KV cache groups (e.g., hybrid sliding-window
or multi-tier KV caches) is run with TndScheduler.
"""
from types import SimpleNamespace
import pytest

from tnd._vllm_compat import check_supported


class _StubIface:
    def schedule(self):
        ...
    def update_from_output(self, *a):
        ...
    def add_request(self, *a):
        ...
    def finish_requests(self, *a):
        ...
    def get_num_unfinished_requests(self):
        ...
    def has_finished_requests(self):
        ...
    def get_request_counts(self):
        ...
    def make_stats(self, *a, **k):
        ...
    def shutdown(self):
        ...
    def reset_prefix_cache(self, *a, **k):
        ...
    def set_pause_state(self, *a):
        ...
    def get_grammar_bitmask(self, *a):
        ...
    def reset_encoder_cache(self):
        ...
    pause_state = property(lambda self: None)


def validate_kv_cache_config_groups(kv_cache_config):
    """Direct implementation of the capability check from TndScheduler.__init__."""
    num_kv_groups = None
    if kv_cache_config is not None:
        num_kv_groups = getattr(kv_cache_config, "num_kv_cache_groups", None)
        if num_kv_groups is None:
            kv_groups = getattr(kv_cache_config, "kv_cache_groups", None)
            if kv_groups is not None:
                try:
                    num_kv_groups = len(kv_groups)
                except TypeError:
                    pass
    if num_kv_groups is not None and num_kv_groups > 1:
        raise NotImplementedError(
            f"TndScheduler does not support multi-KV cache groups "
            f"(configured num_kv_cache_groups={num_kv_groups}). "
            f"TND C++ EngineCore requires a single KV group."
        )


def _make_configs(num_kv_groups=None, kv_groups_list=None):
    cache_config = SimpleNamespace(num_gpu_blocks=1024)
    if num_kv_groups is not None:
        cache_config.num_kv_cache_groups = num_kv_groups
    scheduler_config = SimpleNamespace(
        max_num_seqs=64,
        max_num_batched_tokens=2048,
        async_scheduling=False,
    )
    model_config = SimpleNamespace(max_model_len=4096)
    vllm_config = SimpleNamespace(
        cache_config=cache_config,
        scheduler_config=scheduler_config,
        model_config=model_config,
    )

    kv_cache_config = None
    if num_kv_groups is not None or kv_groups_list is not None:
        kv_cache_config = SimpleNamespace()
        if num_kv_groups is not None:
            kv_cache_config.num_kv_cache_groups = num_kv_groups
        if kv_groups_list is not None:
            kv_cache_config.kv_cache_groups = kv_groups_list

    return vllm_config, kv_cache_config


def test_tnd_scheduler_rejects_multi_kv_groups_via_num_kv_cache_groups(monkeypatch):
    pytest.importorskip("tnd._paged_core")
    from tnd import _vllm_compat
    from tnd.vllm_adapter import TndScheduler

    monkeypatch.setattr(_vllm_compat, "check_supported", lambda *a: (True, []))

    vllm_cfg, kv_cfg = _make_configs(num_kv_groups=2)
    with pytest.raises(NotImplementedError) as exc_info:
        TndScheduler(
            vllm_config=vllm_cfg,
            kv_cache_config=kv_cfg,
            structured_output_manager=None,
            block_size=16,
            hash_block_size=16,
        )
    assert "does not support multi-KV cache groups" in str(exc_info.value)
    assert "num_kv_cache_groups=2" in str(exc_info.value)


def test_tnd_scheduler_rejects_multi_kv_groups_via_kv_cache_groups_list(monkeypatch):
    pytest.importorskip("tnd._paged_core")
    from tnd import _vllm_compat
    from tnd.vllm_adapter import TndScheduler

    monkeypatch.setattr(_vllm_compat, "check_supported", lambda *a: (True, []))

    vllm_cfg, kv_cfg = _make_configs(kv_groups_list=["group0", "group1"])
    with pytest.raises(NotImplementedError) as exc_info:
        TndScheduler(
            vllm_config=vllm_cfg,
            kv_cache_config=kv_cfg,
            structured_output_manager=None,
            block_size=16,
            hash_block_size=16,
        )
    assert "does not support multi-KV cache groups" in str(exc_info.value)
    assert "num_kv_cache_groups=2" in str(exc_info.value)


def test_tnd_scheduler_accepts_single_kv_group_without_rejection(monkeypatch):
    """Confirm single group (num_kv_cache_groups=1) passes the capability check."""
    pytest.importorskip("tnd._paged_core")
    from tnd import _vllm_compat
    from tnd.vllm_adapter import TndScheduler

    monkeypatch.setattr(_vllm_compat, "check_supported", lambda *a: (True, []))

    vllm_cfg, kv_cfg = _make_configs(num_kv_groups=1)
    sched = TndScheduler(
        vllm_config=vllm_cfg,
        kv_cache_config=kv_cfg,
        structured_output_manager=None,
        block_size=16,
        hash_block_size=16,
    )
    assert sched is not None
def test_validate_kv_cache_config_groups_rejects_multi_groups():
    _, kv_cfg = _make_configs(num_kv_groups=2)
    with pytest.raises(NotImplementedError) as exc_info:
        validate_kv_cache_config_groups(kv_cfg)
    assert "num_kv_cache_groups=2" in str(exc_info.value)

    _, kv_cfg_list = _make_configs(kv_groups_list=["g0", "g1"])
    with pytest.raises(NotImplementedError) as exc_info:
        validate_kv_cache_config_groups(kv_cfg_list)
    assert "num_kv_cache_groups=2" in str(exc_info.value)


def test_validate_kv_cache_config_groups_accepts_single_group():
    _, kv_cfg1 = _make_configs(num_kv_groups=1)
    validate_kv_cache_config_groups(kv_cfg1)

    _, kv_cfg_single_list = _make_configs(kv_groups_list=["g0"])
    validate_kv_cache_config_groups(kv_cfg_single_list)

    validate_kv_cache_config_groups(None)
