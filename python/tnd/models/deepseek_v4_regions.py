"""Named regions of the V4 decode step for the kernel census.

``TND_V4_REGIONS=1`` wraps each region in `torch.profiler.record_function`, so a
profile can charge every kernel to the region that launched it
(`benchmarks/bench_v4_decode_kernel_census.py`). Off (the default) each region is
a no-op context: nothing is added to the graphed step.
"""
from __future__ import annotations

import contextlib
import os

import torch

ENABLED = os.environ.get("TND_V4_REGIONS") == "1"


def region(name: str):
    if ENABLED:
        return torch.profiler.record_function(name)
    return contextlib.nullcontext()
