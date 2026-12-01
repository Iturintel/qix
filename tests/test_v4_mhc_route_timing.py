"""How a load-time kernel choice of the V4 mHC step is timed and decided
(`tnd.kernels.v4_mhc_fused`: `_time_ms`, `_time_pair_ms`, `_range_upto`, `_range_from`).

2026-11-17, 4x B200, one server per GPU: of 18 identical starts `calibrate_dg` chose 1,024 rows
13 times, 2,048 twice, 256, 128 and "no rows" once each, on the median of five back-to-back
samples per route. The start with no rows replayed every decode graph of 16+ rows 0.9-1.0 ms
slower. These tests pin the three rules that replaced it: the fastest sample, the two routes
sampled in turns, and a second look at a size that loses.
"""
import pytest

torch = pytest.importorskip("torch")
M = pytest.importorskip("tnd.kernels.v4_mhc_fused")

# the node's own numbers (ms per step, first route / mega_mhc), a quiet start
QUIET = {16: (0.062, 0.043), 32: (0.060, 0.041), 64: (0.061, 0.040), 128: (0.063, 0.041),
         256: (0.062, 0.046), 512: (0.062, 0.046), 1024: (0.065, 0.054), 2048: (0.080, 0.078),
         4096: (0.131, 0.122), 8192: (0.220, 0.210)}


def test_a_quiet_start_takes_the_second_route_up_to_1024_rows():
    assert M._range_upto(dict(QUIET), 0.10) == 1024


def test_one_slow_sample_at_the_smallest_size_does_not_turn_the_route_off():
    # the start that chose "no rows": 16 rows read 0.060 / 0.055
    out = dict(QUIET)
    out[16] = (0.060, 0.055)
    assert M._range_upto(dict(out), 0.10) == 0          # the old rule: one look
    looks = []

    def again(B):
        looks.append(B)
        return QUIET[B]

    assert M._range_upto(out, 0.10, again) == 1024
    assert looks == [16, 2048]                          # each losing size once, then the range ends
    assert out[16] == (0.060, 0.043)                    # the faster time of each route is kept


def test_a_size_that_loses_twice_ends_the_range():
    out = dict(QUIET)
    out[256] = (0.062, 0.058)
    assert M._range_upto(out, 0.10, lambda B: (0.063, 0.059)) == 128


def test_second_look_keeps_the_faster_time_of_each_route():
    out = {64: (0.070, 0.050)}
    M._second_look(out, 64, lambda B: (0.060, 0.055))
    assert out[64] == (0.060, 0.050)


def test_range_from_reads_from_the_largest_size_down():
    # (triton, cuda): the second route wins from 64 rows up
    out = {16: (1.0, 1.0), 32: (1.0, 0.95), 64: (1.0, 0.8), 128: (1.0, 0.7), 256: (1.0, 0.6)}
    assert M._range_from(dict(out), 0.10) == 64
    assert M._range_from({16: (1.0, 0.5), 32: (1.0, 0.99)}, 0.10) == 1 << 62   # not at the largest
    # a slow sample at the largest size, then a quiet second look
    noisy = dict(out)
    noisy[256] = (1.0, 0.97)
    assert M._range_from(dict(noisy), 0.10) == 1 << 62
    assert M._range_from(noisy, 0.10, lambda B: out[B]) == 64


def test_wins_needs_the_margin():
    assert M._wins((1.0, 0.90), 0.10)
    assert not M._wins((1.0, 0.91), 0.10)


def _fake_samples(monkeypatch, times):
    it = iter(times)
    monkeypatch.setattr(M, "_sample_ms", lambda fn: (fn(), next(it))[1])


def test_time_ms_is_the_fastest_sample_after_one_untimed_call(monkeypatch):
    _fake_samples(monkeypatch, [5.0, 2.0, 9.0])
    calls = []
    assert M._time_ms(lambda: calls.append(1), reps=3) == 2.0
    assert len(calls) == 4                              # one untimed + three timed


def test_time_pair_samples_the_two_routes_in_turns(monkeypatch):
    # a burst slows samples 3 and 4 (one of each route), not three of one route
    _fake_samples(monkeypatch, [1.0, 2.0, 50.0, 60.0, 1.5, 1.8])
    order = []
    a, b = M._time_pair_ms(lambda: order.append("a"), lambda: order.append("b"), reps=3)
    assert (a, b) == (1.0, 1.8)
    assert order == ["a", "b"] + ["a", "b"] * 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_time_pair_on_a_device_orders_a_small_and_a_large_matmul():
    x = torch.randn(64, 64, device="cuda")
    y = torch.randn(4096, 4096, device="cuda")
    a, b = M._time_pair_ms(lambda: x @ x, lambda: y @ y)
    assert 0.0 < a < b
