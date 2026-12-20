"""CUDAGraphRunner.measure_replay_costs keeps the decode graphs' replay prices in the start-up
cache (`tnd.startup_cache`), keyed on the GPU, software, checkpoint and bucket list.

CPU only: the runner is built without its constructor, the timing is a stub that counts its
calls, and the key's machine facts are passed in.
"""
from __future__ import annotations

import pytest

from tnd import startup_cache as sc
from tnd.cuda_graph import CUDAGraphRunner

FACTS = {"gpu": {"name": "NVIDIA H100 80GB HBM3", "sms": 132}, "driver": "580.1"}
CKPT = {"checkpoint": {"id": "openai/gpt-oss-120b", "revision": "abc"}, "dtype": "bf16"}


@pytest.fixture(autouse=True)
def _cache_on(monkeypatch, tmp_path):
    from tnd import gpu_timing
    monkeypatch.delenv(sc.ENV_MODE, raising=False)
    monkeypatch.setenv(sc.ENV_DIR, str(tmp_path / "cache"))
    monkeypatch.setattr(gpu_timing, "throttled_count", lambda: 0)
    monkeypatch.setattr(sc, "environment_facts", lambda device=None: dict(FACTS))
    monkeypatch.setattr(sc, "tnd_package_files", lambda: [sc.__file__])
    sc.reset_outcomes()
    yield
    sc.reset_outcomes()


class _Model:
    config = {"hidden_size": 2880, "num_hidden_layers": 36}


def _runner(buckets, prices, calls):
    r = object.__new__(CUDAGraphRunner)
    r._mla_template = r._fi_template = None
    r._graphs, r._graphs_fi, r._graphs_mla = {b: object() for b in buckets}, {}, {}
    r.model = _Model()
    r.max_batch_size, r.max_blocks_per_seq, r.vocab_size = max(buckets), 64, 201088
    r.device = "cpu"
    r._replay_cost = r._replay_cost_family = None

    def timed(got, fi, mla):
        calls.append(tuple(got))
        return {b: prices[b] for b in got}
    r._time_bucket_replays = timed
    return r


def test_a_second_start_reads_the_prices_and_replays_nothing():
    calls = []
    prices = {1: 9.3, 4: 9.6, 16: 11.1}
    a = _runner([1, 4, 16], prices, calls)
    a.measure_replay_costs(CKPT)
    sc._FILE_DIGESTS.clear()                      # a new process reads the files again
    b = _runner([1, 4, 16], {1: 99.0, 4: 99.0, 16: 99.0}, calls)
    b.measure_replay_costs(CKPT)
    assert calls == [(1, 4, 16)]
    assert a._replay_cost == b._replay_cost == prices
    assert all(isinstance(k, int) for k in b._replay_cost)
    assert b._replay_cost_family == (False, False)


def test_a_different_bucket_list_or_checkpoint_measures_again():
    calls = []
    prices = {1: 9.3, 4: 9.6, 8: 10.0, 16: 11.1}
    _runner([1, 4, 16], prices, calls).measure_replay_costs(CKPT)
    _runner([1, 4, 8, 16], prices, calls).measure_replay_costs(CKPT)
    other = dict(CKPT, checkpoint={"id": "openai/gpt-oss-20b", "revision": "abc"})
    _runner([1, 4, 16], prices, calls).measure_replay_costs(other)
    assert calls == [(1, 4, 16), (1, 4, 8, 16), (1, 4, 16)]
