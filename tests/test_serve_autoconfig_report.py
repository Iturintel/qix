"""The start-up report separates the operator's overrides from auto-config's choices.

`tnd.autoconfig_report` logs one `auto-config: override` line per variable or flag in force that
auto-config did not choose, then one `auto-config: resolved {json}` line. A benchmark reads them to
assert choices instead of pinning `--max-blocks-per-seq 2126`. CPU only, no torch.
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from tnd import autoconfig_report as acr  # noqa: E402


def test_overrides_skip_placement_and_plan_flags():
    # TND_EP_RANK places the process; --gpu-memory-utilization was added by the tnd-serve plan;
    # --model and --port name what to serve. The DEB launcher's two variables and the pinned cap
    # are the overrides.
    env = {"TND_EP_RANK": "0", "TND_STEP_PROFILE": "1", "FLASHINFER_DISABLE_VERSION_CHECK": "1",
           "TND_AUTOCONFIG_ARGS": "gpu-memory-utilization", "HOME": "/root"}
    snap = acr.snapshot(env)
    assert "HOME" not in snap
    argv = ["--model", "deepseek-ai/DeepSeek-V4-Flash", "--port=8000",
            "--max-blocks-per-seq", "2126", "--gpu-memory-utilization", "0.95"]
    ovr = acr.overrides(snap, argv)
    assert [(n, v, k) for n, v, k in ovr if k == "env"] == [
        ("FLASHINFER_DISABLE_VERSION_CHECK", "1", "env"), ("TND_STEP_PROFILE", "1", "env")]
    assert [(n, v, k) for n, v, k in ovr if k == "flag"] == [("--max-blocks-per-seq", "2126", "flag")]
    assert len(ovr) == 3


def test_resolved_line_is_json_with_sources():
    snap = {"TND_AUTOCONFIG_ARGS": "max-num-seqs"}
    argv = ["--max-blocks-per-seq", "2126", "--max-num-seqs", "128"]
    args = types.SimpleNamespace(max_blocks_per_seq=None, max_num_seqs=128, block_size=128,
                                 gpu_memory_utilization=float("inf"))
    line = acr.resolved_line(args, {"TND_AUTOCONFIG_ARGS": "max-num-seqs"},
                             acr.overrides(snap, argv), resolved={"max_blocks_per_seq": 2126})
    prefix = "auto-config: resolved "
    assert line.startswith(prefix)
    obj = json.loads(line[len(prefix):])
    assert obj["schema"] == 1
    assert obj["settings"]["max_blocks_per_seq"] == {"value": 2126, "source": "operator"}
    assert obj["settings"]["max_num_seqs"] == {"value": 128, "source": "auto"}
    assert obj["settings"]["gpu_memory_utilization"]["value"] == "inf"
    assert obj["overrides"] == [{"name": "--max-blocks-per-seq", "value": "2126", "kind": "flag"}]
    assert obj["placement"] == {"TND_AUTOCONFIG_ARGS": "max-num-seqs"}
