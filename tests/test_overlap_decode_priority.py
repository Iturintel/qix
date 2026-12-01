"""Unit tests for the L1-C decode-priority stream flag.

Covers ``overlap_decode_priority_enabled`` (the ``TND_OVERLAP_DECODE_PRIORITY``
reader that ``GenerationModelRunner.__init__`` resolves once into
``self._overlap_decode_priority``). GPU-free: only env-var parsing is exercised,
so it runs on the CPU-only path identically to the A100. The GPU behaviour
(decode stream created only when the flag is on, flag off ⇒ byte-identical
``_forward_overlap``) is covered by the server A/B in the plan doc, not here —
constructing a runner needs CUDA.

Run: ``PYTHONPATH=build python -m pytest tests/test_overlap_decode_priority.py -q``
"""

import os

import pytest

from tnd.config import overlap_decode_priority_enabled


@pytest.fixture(autouse=True)
def _clear_env():
    saved = os.environ.pop("TND_OVERLAP_DECODE_PRIORITY", None)
    try:
        yield
    finally:
        if saved is None:
            os.environ.pop("TND_OVERLAP_DECODE_PRIORITY", None)
        else:
            os.environ["TND_OVERLAP_DECODE_PRIORITY"] = saved


def test_default_off():
    # Unset ⇒ OFF (2026-07-09 A100 A/B: neutral ITL/throughput, +16% TTFT p50
    # at the R=12 knee — decode priority stays an opt-in A/B lever).
    assert overlap_decode_priority_enabled() is False


@pytest.mark.parametrize("val", ["1", "true", "True"])
def test_truthy(val):
    os.environ["TND_OVERLAP_DECODE_PRIORITY"] = val
    assert overlap_decode_priority_enabled() is True


@pytest.mark.parametrize("val", ["0", "false", "no", ""])
def test_falsy(val):
    os.environ["TND_OVERLAP_DECODE_PRIORITY"] = val
    assert overlap_decode_priority_enabled() is False
