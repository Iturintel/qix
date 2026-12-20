"""a cold start with the dual-stream overlap on crashed on 1x B200.

The memory probe captured prefill graphs on the probe pool and `_release_kv` freed that runner;
the served pool's 128 bucket then faulted in FlashInfer paged prefill ("illegal memory access").
Kept alive until the served graphs are captured, 2 of 2 cold starts served (2026-12-07). And a
device fault in a capture now stops the start at once instead of surfacing at a later step.
CPU only: the GPU parts are faked.
"""
from __future__ import annotations

import os
import sys
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
torch = pytest.importorskip("torch")

from tnd import prefill_cuda_graph as pcg  # noqa: E402


def test_only_a_context_killing_cuda_error_is_a_sticky_fault():
    assert pcg._sticky_fault(RuntimeError(
        "Triton Error [CUDA]: an illegal memory access was encountered")) == "illegal memory access"
    assert pcg._sticky_fault(RuntimeError("CUDA error: unspecified launch failure"))
    # a bucket that does not fit still falls back to eager prefill
    assert pcg._sticky_fault(RuntimeError("CUDA out of memory. Tried to allocate 2.00 MiB")) == ""
    assert pcg._sticky_fault(ValueError("shape mismatch")) == ""


def _runner(fail):
    r = object.__new__(pcg.PrefillCUDAGraphRunner)
    r._all_buckets, r._buckets = (128, 256), []

    def cap(bucket):
        if bucket in fail:
            raise fail[bucket]
    r._capture_bucket = cap
    return r


def test_capture_all_stops_on_a_device_fault():
    r = _runner({128: RuntimeError("an illegal memory access was encountered")})
    with pytest.raises(RuntimeError, match="device fault.*illegal memory access"):
        r.capture_all()


def test_capture_all_still_falls_back_on_an_ordinary_error():
    r = _runner({128: RuntimeError("CUDA out of memory")})
    r.capture_all()
    assert r.buckets == (256,)


def test_footprint_counts_the_private_pool_and_the_workspace(monkeypatch):
    r = object.__new__(pcg.PrefillCUDAGraphRunner)
    r._pool = (0, 7)
    r._fi_shared_workspace = torch.zeros(1000, dtype=torch.uint8)
    # the static input block of the prompt graph (plan W2.5): 10 int64 = 80 bytes
    r._inputs = types.SimpleNamespace(device_block=torch.zeros(10, dtype=torch.int64))
    monkeypatch.setattr(torch.cuda, "memory_snapshot", lambda: [
        {"segment_pool_id": (0, 7), "total_size": 4 << 20, "allocated_size": 3 << 20},
        {"segment_pool_id": (0, 7), "total_size": 2 << 20, "allocated_size": 0},
        {"segment_pool_id": (0, 0), "total_size": 64 << 20, "allocated_size": 64 << 20},
    ])
    assert r.footprint() == ((6 << 20) + 1080, (3 << 20) + 1080)


def test_the_hold_is_dropped_and_its_memory_returned(monkeypatch):
    from tnd.model_runner import GenerationModelRunner as R
    emptied = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(1))
    held = types.SimpleNamespace(_probe_prefill_hold=object())
    R._drop_probe_prefill_hold(held)
    assert held._probe_prefill_hold is None and emptied == [1]
    R._drop_probe_prefill_hold(held)          # nothing held: nothing to do
    assert emptied == [1]


def test_the_probe_keeps_its_prefill_runner_and_counts_it_back():
    # The measured branch of `_measure_memory`: the hold is taken before `_release_kv`, its
    # footprint is added to `setup` and taken out of `held_at_pool`; `_setup_graphs` drops it
    # after the served captures. Read from the source: the method needs a GPU to run.
    import inspect
    from tnd.model_runner import GenerationModelRunner as R
    src = inspect.getsource(R._measure_memory)
    i_hold, i_rel = src.index("hold = self._prefill_graph_runner"), src.index("self._release_kv()\n            self._probe_prefill_hold = hold")
    assert i_hold < i_rel
    assert "u1 - u2 - probe_bytes + hold_res" in src
    assert "held0 - hold_alloc" in src
    assert "self._drop_probe_prefill_hold()" in inspect.getsource(R._setup_graphs)
