"""TND_SYNC_TRACE (python/tnd/sync_trace.py): which steps it traces, how it groups
the syncs of a step by tnd source line, and that it swallows only torch's sync
warning. CPU only: torch's sync check is replaced by a stub."""
import sys
import types
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from tnd import sync_trace as st  # noqa: E402


def test_summarise_groups_by_innermost_tnd_frame():
    a = [("/x/site-packages/torch/_tensor.py", 1000, "tolist"),
         ("/w/build/tnd/models/deepseek_v4_runner.py", 5036, "covered"),
         ("/w/build/tnd/model_runner.py", 2190, "forward_launch")]
    b = [("/w/build/tnd/models/deepseek_v4_stack.py", 900, "prefill_ragged")]
    out = st.summarise([(1.5, a), (2.0, b), (7.25, a)])
    assert [e["site"] for e in out] == ["tnd/models/deepseek_v4_runner.py:5036 covered",
                                        "tnd/models/deepseek_v4_stack.py:900 prefill_ragged"]
    assert out[0]["count"] == 2 and out[0]["first_ms"] == 1.5
    assert out[0]["stack"][0] == "/x/site-packages/torch/_tensor.py:1000 tolist"
    assert out[0]["stack"][1] == "tnd/models/deepseek_v4_runner.py:5036 covered"
    assert st.site_of([("/usr/lib/python3.12/threading.py", 1, "run")]) == st.NO_TND_FRAME


def test_wants_skip_min_tokens_and_deep_budget():
    t = st.SyncTrace(count=1, min_tokens=8192, skip=1, deep=1, deep_from=65536)
    assert not t.wants(8191)                      # below the floor: no skip used
    assert not t.wants(8192)                      # the skip
    assert t.wants(16384, deepest_start=131072)   # deep budget, no skip
    assert t.deep == 0 and t.remaining == 2       # `step` takes the extra one back
    t.remaining -= 1
    assert t.wants(8192)                          # main budget
    t.remaining -= 1
    assert not t.armed and not t.wants(16384, 131072)


def test_step_catches_only_the_sync_warning(monkeypatch, capsys):
    mode = {"v": 0}
    fake_cuda = types.SimpleNamespace(
        is_current_stream_capturing=lambda: False,
        get_sync_debug_mode=lambda: mode["v"],
        set_sync_debug_mode=lambda m: mode.__setitem__("v", m))
    import torch
    monkeypatch.setattr(torch, "cuda", fake_cuda, raising=False)
    t = st.SyncTrace(count=1, skip=0)
    seen = []
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        with t.step({"prompt_tokens": 16384}):
            assert mode["v"] == "warn"
            warnings.warn(st.SYNC_MESSAGE)
            warnings.warn(st.SYNC_MESSAGE)
            warnings.warn("something else")
        seen = [str(x.message) for x in w]
    assert mode["v"] == 0                          # restored
    assert seen == ["something else"]              # the other warning still reaches its handler
    assert not t.armed
    line = [ln for ln in capsys.readouterr().out.splitlines()
            if ln.startswith("[TND_SYNC_TRACE] ")][0]
    assert "syncs=2" in line and "test_sync_trace.py" not in line.split("|")[0]


def test_step_cprofile_qualifier_and_output(tmp_path, capsys):
    """TND_STEP_CPROFILE: the q_nc shape only (rows, tokens, a start bound), after the
    skip; one profile prints the top functions and writes the pstats file."""
    p = st.StepCProfile(count=1, min_tokens=12000, min_rows=5, max_start=8192, skip=1,
                        out_dir=str(tmp_path))
    assert not p.wants(2, 16384, 100)            # too few rows: no skip used
    assert not p.wants(6, 16384, 10638)          # past the start bound
    assert not p.wants(6, 16384, 0)              # the skip
    assert p.wants(6, 16384, 8192)               # the bound itself
    with p.step({"prompt_tokens": 16384}):
        sum(i * i for i in range(1000))
    assert not p.armed
    assert "[TND_STEP_CPROFILE] step=1 prompt_tokens=16384" in capsys.readouterr().out
    assert len(list(tmp_path.glob("step_cprofile_*.pstats"))) == 1
