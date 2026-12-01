"""serve.py hands AutoTune rule 4 ( Amendment D7) the two facts only Python knows.

Rule 4 runs in the C++ ServeLoop (`csrc/server/autotune.cpp`) and proposes a `max_num_seqs` from the
prompt lengths it observed. It reads two environment variables that `_export_autotune_inputs` sets:

- `TND_DECODE_GRAPH_MAX_BUCKET`: the largest CUDA-graph decode bucket that captured (`0` = unknown).
- `TND_MAX_NUM_SEQS_PINNED=1`: the operator passed `--max-num-seqs`. Set only then.

CPU only: the function writes into a mapping, so the test passes a plain dict.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from tnd import serve  # noqa: E402


def test_captured_bucket_and_operator_pin_are_exported():
    env: dict[str, str] = {}
    serve._export_autotune_inputs(env, captured_max=256, explicit_max_num_seqs=True)
    assert env == {"TND_DECODE_GRAPH_MAX_BUCKET": "256", "TND_MAX_NUM_SEQS_PINNED": "1"}


def test_a_derived_cap_clears_an_inherited_pin():
    # serve.py derived the cap itself, so a pin left over from the parent environment must not make
    # the loop treat the derived value as the operator's.
    env = {"TND_MAX_NUM_SEQS_PINNED": "1"}
    serve._export_autotune_inputs(env, captured_max=1024, explicit_max_num_seqs=False)
    assert "TND_MAX_NUM_SEQS_PINNED" not in env
    assert env["TND_DECODE_GRAPH_MAX_BUCKET"] == "1024"


def test_no_graph_runner_exports_zero_not_a_negative_or_none():
    # No graph runner, or nothing captured: 0 means "bucket unknown", and the C++ rule then bounds by
    # the CSR row limit alone. A None or a negative must not reach std::atoi as garbage.
    for captured in (0, None, -8):
        env: dict[str, str] = {}
        serve._export_autotune_inputs(env, captured_max=captured, explicit_max_num_seqs=False)
        assert env == {"TND_DECODE_GRAPH_MAX_BUCKET": "0"}, (captured, env)
