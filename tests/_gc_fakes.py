"""Stand-ins for torch and for the capture benchmark's graph set, used by
tests/test_gc_kv.py and tests/test_gc_capture.py to check GPU-path logic without a GPU."""
from __future__ import annotations

import contextlib


class FakeEvent:
    def record(self):
        pass

    def synchronize(self):
        pass

    def elapsed_time(self, other):
        return 1.5


class FakeStream:
    def wait_stream(self, other):
        pass


class FakeGraph:
    def __init__(self):
        self.replays = 0

    def replay(self):
        self.replays += 1


class FakeCuda:
    """The torch.cuda calls the jobs make, recorded. ``reserved`` is a number, or a list the
    successive `memory_reserved` calls return in turn."""

    def __init__(self, free=0, total=0, reserved=0, allocated=0):
        self.free, self.total, self.reserved, self.allocated = free, total, reserved, allocated
        self.calls = []

    def graph_pool_handle(self):
        self.calls.append("graph_pool_handle")
        return ("pool", len(self.calls))

    def Stream(self):  # noqa: N802 -- torch's name
        return FakeStream()

    def current_stream(self):
        return FakeStream()

    def stream(self, s):
        return contextlib.nullcontext()

    def graph(self, g, pool=None, stream=None):
        self.calls.append("graph")
        return contextlib.nullcontext()

    def CUDAGraph(self):  # noqa: N802 -- torch's name
        return FakeGraph()

    def Event(self, enable_timing=False):  # noqa: N802 -- torch's name
        return FakeEvent()

    def mem_get_info(self):
        self.calls.append("mem_get_info")
        return self.free, self.total

    def memory_reserved(self):
        if isinstance(self.reserved, list):
            return self.reserved.pop(0)
        return self.reserved

    def memory_allocated(self):
        return self.allocated

    def synchronize(self):
        self.calls.append("synchronize")

    def empty_cache(self):
        self.calls.append("empty_cache")


class FakeTorch:
    """`torch.empty` records the sizes it was asked for; `torch.randn` returns `FakeT`s and
    counts them; `torch.cuda` is a `FakeCuda`."""
    uint8 = "uint8"
    bfloat16 = "bfloat16"

    def __init__(self, **kw):
        self.cuda, self.allocs, self.randn_calls = FakeCuda(**kw), [], 0

    def randn(self, *shape, device=None, dtype=None):
        self.randn_calls += 1
        return FakeT(shape)

    def randperm(self, n, device=None):
        return ("idx", n)

    def device(self, kind, index=0):
        return (kind, index)

    def empty(self, n, dtype=None, device=None):
        self.allocs.append(int(n))
        return ("tensor", n)


class FakeGraphSet:
    """The capture benchmark's `GraphSet` interface, recording drops."""

    def __init__(self):
        self.pool, self.recordings, self.dropped = None, {}, []

    def capture(self, slot, kernels, graph_mib, warmups, keep_all=False):
        self.recordings[slot] = (FakeGraph(), "fwd", "out")
        return {"record_ms": 1.0, "capture_ms": 2.0, "warm_ms": 1.0, "pool_mib": 0.0}

    def price(self, slot, points):
        return []

    def drop(self, slot):
        self.dropped.append(slot)
        self.recordings.pop(slot, None)


class FakeT:
    """A stand-in tensor: counts the outputs a forward makes."""
    made = 0

    def __init__(self, shape=(1, 1)):
        FakeT.made += 1
        self.shape = tuple(shape)

    def clone(self):
        return FakeT(self.shape)

    def __matmul__(self, other):
        return FakeT(self.shape)

    def __mul__(self, k):
        return FakeT(self.shape)

    def index_select(self, dim, idx):
        return FakeT(self.shape)


class FakeClock:
    """A monotonic clock that moves only when told to, plus 1 us per read (so a spin ends). Its
    `module()` stands in for the `time` module of the code under test."""

    def __init__(self):
        self.t = 1_000_000_000

    def monotonic_ns(self):
        self.t += 1000
        return self.t

    def perf_counter(self):
        return self.t / 1e9

    def sleep(self, seconds):
        self.t += int(seconds * 1e9)

    def advance_ms(self, ms):
        self.t += int(ms * 1_000_000)

    def module(self):
        import types
        m = types.SimpleNamespace(monotonic_ns=self.monotonic_ns, perf_counter=self.perf_counter, sleep=self.sleep)
        return m
