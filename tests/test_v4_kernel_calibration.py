"""V4's load-time kernel choices, on CPU with injected timings.

* `V4ForCausalLM._calibrate_kernels` measures once, whichever caller comes first:
  `prepare_for_graph_capture` or the first CUDA forward (`_window`). Eager serving
  and `TND_DISABLE_GRAPH_WARMUP=1` never reach the first one.
* `v4_fi_sparse_decode.calibrate` never turns FlashInfer on above the largest row
  count it timed.
"""
from __future__ import annotations

import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))


def test_kernel_timings_run_once_whoever_asks_first():
    from tnd.models.deepseek_v4_runner import V4ForCausalLM
    calls = []

    # The test pins two of the helpers _calibrate_kernels calls, mhc and attn.
    # Every other helper is a no-op from __getattr__, so a helper the method
    # grows does not fail the stub. A fixed list of names went stale three times:
    # _calibrate_prompt_score (on develop), _setup_pdl (896fc3a11, TND_PDL) and
    # _warm_dense_dg (2de0d473d) each raised AttributeError here.
    class _Stub:
        _kernels_calibrated = False
        _calibrate_mhc = staticmethod(lambda: calls.append("mhc"))
        _calibrate_attn = staticmethod(lambda: calls.append("attn"))

        def __getattr__(self, name):
            return lambda: None

    stub = _Stub()
    V4ForCausalLM._calibrate_kernels(stub)
    V4ForCausalLM._calibrate_kernels(stub)
    assert calls == ["mhc", "attn"]

    # the forward's arena hook asks on a CUDA device only, before its early return
    calls.clear()
    stub = types.SimpleNamespace(_kernels_calibrated=False, _win="W",
                                 _calibrate_kernels=lambda: calls.append("cal"))
    assert V4ForCausalLM._window(stub, None, "cpu", None) == "W"
    assert calls == []
    assert V4ForCausalLM._window(stub, None, "cuda", None) == "W"
    assert calls == ["cal"]


def test_flashinfer_stops_at_the_largest_measured_rows(monkeypatch):
    from tnd.kernels import v4_fi_sparse_decode as F
    rows = (1, 16, 64)
    monkeypatch.setattr(F, "_op", lambda: object())
    monkeypatch.setattr(F, "_buffers", lambda *a, **k: None)

    def run(fi_wins_up_to):
        t = iter([v for B in rows for v in ((10.0, 5.0) if B <= fi_wins_up_to else (5.0, 10.0))])
        monkeypatch.setattr(F, "_time_us", lambda fn, reps=20: next(t))
        F.calibrate(64, "cpu", rows=rows, topk=8)
        return F._FI_MAX_ROWS[64]

    try:
        assert run(64) == 64              # won everywhere: up to 64, not "any"
        assert not F.use_fi(65, 64)
        assert run(16) == 16
        assert run(0) == 0
        assert not F.use_fi(1, 64)
    finally:
        F._FI_MAX_ROWS.clear()
