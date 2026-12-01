"""The small-row mHC pair's route (`tnd.kernels.v4_mhc_fused`: `small_takes`, `_SMALL_TABLE`,
), CPU only.

The pair serves a size only where its load-time table says it was `SMALL_MARGIN` faster than the
route the step takes without it (`mega_mhc` where that won), a batch taking the choice of the
smallest calibrated size at or above it, and never above `SMALL_ROWS` (the kernel's own bound).

    python -m pytest tests/test_v4_mhc_small_route.py -q
"""
from __future__ import annotations

import os
import re

import pytest

torch = pytest.importorskip("torch")
M = pytest.importorskip("tnd.kernels.v4_mhc_fused")

D = 4096


@pytest.fixture
def table():
    saved = dict(M._SMALL_TABLE)
    yield
    M._SMALL_TABLE.clear()
    M._SMALL_TABLE.update(saved)


def test_a_4_row_step_takes_the_pair_where_its_size_won(table):
    # 1x B200 shape of the table: the pair wins at 1-16 rows, loses from 32
    M._SMALL_TABLE[D] = ((1, True), (4, True), (8, True), (16, True), (32, False), (64, False))
    assert M.small_takes(D, 4) and M.small_takes(D, 3) and M.small_takes(D, 16)
    assert not M.small_takes(D, 17) and not M.small_takes(D, 64)
    # the size's own measurement decides, not its neighbours: 8 lost, 4 and 16 won
    M._SMALL_TABLE[D] = ((1, True), (4, True), (8, False), (16, True), (32, False), (64, False))
    assert M.small_takes(D, 4) and not M.small_takes(D, 5) and not M.small_takes(D, 8)
    assert M.small_takes(D, 9)


def test_never_past_the_kernel_bound_nor_without_a_table(table):
    M._SMALL_TABLE[D] = ((1, True), (4, True), (64, True))
    assert M.small_takes(D, 64) and not M.small_takes(D, 65) and not M.small_takes(D, 128)
    assert not M.small_takes(D, 0)
    M._SMALL_TABLE.clear()
    assert not M.small_takes(D, 4)                      # never calibrated: the other routes
    # the table is part of what later calibrations are keyed on
    M._SMALL_TABLE[D] = ((4, True),)
    assert M._state_of(D)["small_table"] == [[4, True]]


def test_the_row_bound_matches_the_kernel_source():
    here = os.path.dirname(os.path.abspath(__file__))
    src = open(os.path.join(here, "..", "csrc", "models", "v4_mhc_step.cu")).read()
    m = re.search(r"constexpr int kSmallMaxRows = (\d+);", src)
    assert m and int(m.group(1)) == M.SMALL_ROWS
    assert max(M.SMALL_CALIBRATE_ROWS) == M.SMALL_ROWS and 4 in M.SMALL_CALIBRATE_ROWS
    assert 8 in M.SMALL_CALIBRATE_ROWS
