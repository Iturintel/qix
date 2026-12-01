"""No host-stalling host-to-device copy on the V4 step path (CPU).

``torch.tensor(list, device=cuda)`` copies from pageable memory. CUDA runs a
pageable host-to-device copy only after the stream has drained, so the host stops
queuing kernels until every kernel queued before the copy has run. nsys on a B300
(one 16,384-row chunk at 98,304 context,
2026-11-16): a plain
mixed step waited 83.9 ms behind a 200-byte copy that built the decode rows'
index after the chunk was queued.

The step path builds its index tensors with `deepseek_v4_runner._host_ints`
(pinned memory, non-blocking) or, for one int, ``torch.full`` on the device.
"""
from __future__ import annotations

import ast
import os
import sys
from pathlib import Path

import pytest

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "..", "python"))

torch = pytest.importorskip("torch")

PKG = Path(_HERE).resolve().parents[0] / "python" / "tnd" / "models"

# The files a V4 serving step runs through, per step or per layer.
STEP_FILES = ("deepseek_v4_runner.py", "deepseek_v4_attention.py",
              "deepseek_v4_paged_compressor.py", "deepseek_v4_stack.py")


def _device_tensor_calls(path: Path) -> list[int]:
    """Lines of every ``torch.tensor(..., device=...)`` call in ``path``."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "tensor"
                and isinstance(node.func.value, ast.Name) and node.func.value.id == "torch"
                and any(kw.arg == "device" for kw in node.keywords)):
            out.append(node.lineno)
    return out


@pytest.mark.parametrize("name", STEP_FILES)
def test_the_step_path_builds_no_tensor_from_pageable_memory(name):
    """The check that would have found the 83.9 ms stall on a CPU: no
    ``torch.tensor(..., device=...)`` in the files a V4 step runs through."""
    lines = _device_tensor_calls(PKG / name)
    assert not lines, (
        f"{name} lines {lines}: torch.tensor(..., device=...) is a pageable copy that "
        "waits for the stream to drain; use deepseek_v4_runner._host_ints (a list) "
        "or torch.full on the device (one int)")


def test_host_ints_gives_int64_values_in_order():
    """The case the change makes true: the replacement keeps the values and the
    int64 dtype the old ``torch.tensor(list, device=dev)`` produced."""
    from tnd.models.deepseek_v4_runner import _host_ints
    t = _host_ints([3, 0, 2**40], torch.device("cpu"))
    assert t.dtype == torch.long
    assert t.tolist() == [3, 0, 2**40]


def test_host_ints_of_an_empty_list_is_an_empty_index():
    """Boundary: no rows gives an empty int64 index that still indexes a tensor."""
    from tnd.models.deepseek_v4_runner import _host_ints
    t = _host_ints([], torch.device("cpu"))
    assert t.dtype == torch.long and t.numel() == 0
    assert torch.arange(5)[t].numel() == 0
