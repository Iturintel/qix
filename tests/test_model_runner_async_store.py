#!/usr/bin/env python3
"""The last-token store of the async serve loop (TND_ASYNC_SCHED=1).

The C++ loop launches step k+1 before it folds step k, so a decode row of step
k+1 can have an input token that only exists on the device. The assembler
marks it `row_token_in_flight`; the runner reads it from the store, a device
tensor indexed by the scheduler's request index. These tests pin the host-side
half on CPU: which rows are gathered, from which store slots, into which flat
token positions, and that the store grows without losing what it holds.
"""

import os
import sys
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))

from tnd.model_runner import GenerationModelRunner, PER_ROW_BATCH_KEYS  # noqa: E402


def _runner():
    r = types.SimpleNamespace(device=torch.device("cpu"))
    r._ensure_last_token_store = types.MethodType(
        GenerationModelRunner._ensure_last_token_store, r)
    r._in_flight_inputs = types.MethodType(GenerationModelRunner._in_flight_inputs, r)
    r._store_last_tokens = types.MethodType(GenerationModelRunner._store_last_tokens, r)
    return r


def test_no_store_means_the_synchronous_path_gathers_nothing():
    r = _runner()
    batch = {"row_token_in_flight": np.array([1, 0], np.uint8),
             "req_indices": np.array([3, 4], np.int32),
             "query_start_loc": np.array([0, 1, 5], np.int32)}
    assert r._in_flight_inputs(batch, 2) is None


def test_no_flagged_row_gathers_nothing():
    r = _runner()
    r._ensure_last_token_store(0)
    batch = {"row_token_in_flight": np.zeros(3, np.uint8),
             "req_indices": np.arange(3, dtype=np.int32),
             "query_start_loc": np.arange(4, dtype=np.int32)}
    assert r._in_flight_inputs(batch, 3) is None


def test_flagged_rows_read_their_request_slot_into_their_token_position():
    r = _runner()
    store = r._ensure_last_token_store(10)
    store[7] = 1234
    store[9] = 5678
    batch = {"row_token_in_flight": np.array([1, 0, 1], np.uint8),
             "req_indices": np.array([7, 2, 9], np.int32),
             "query_start_loc": np.array([0, 1, 2, 3], np.int32)}
    flat, slots, st = r._in_flight_inputs(batch, 3)
    assert flat.tolist() == [0, 2]
    assert slots.tolist() == [7, 9]
    token_ids = torch.zeros(3, dtype=torch.long)
    token_ids.index_copy_(0, flat, st.index_select(0, slots))
    assert token_ids.tolist() == [1234, 0, 5678]


def test_a_flagged_row_outside_the_step_raises_on_the_host():
    # a bad in-flight index was a device-side assert that killed the server.
    # Row 1 is flagged with no token (an empty row) and row 2 has request index -1.
    r = _runner()
    r._ensure_last_token_store(10)
    batch = {"row_token_in_flight": np.array([1, 1, 1], np.uint8),
             "req_indices": np.array([7, 2, -1], np.int32),
             "query_start_loc": np.array([0, 1, 1, 2], np.int32)}
    with pytest.raises(RuntimeError, match=r"in-flight rows \[1, 2\] would index outside"):
        r._in_flight_inputs(batch, 3)


def test_the_store_grows_and_keeps_its_tokens():
    r = _runner()
    store = r._ensure_last_token_store(5)
    store[5] = 42
    bigger = r._ensure_last_token_store(5000)
    assert bigger.numel() > 5000
    assert int(bigger[5]) == 42


def test_overlap_slices_carry_the_in_flight_flags():
    assert "row_token_in_flight" in PER_ROW_BATCH_KEYS


def test_convoy_pad_rows_are_not_stored():
    # An EP convoy pad row has req_index -1; storing it asserted on the device.
    r = _runner()
    r._store_last_tokens(np.array([3, -1, 5, -1], np.int64), torch.tensor([30, 99, 50, 98]), 4)
    store = r._last_token_store
    assert int(store[3]) == 30 and int(store[5]) == 50
    assert int((store == 99).sum()) == 0 and int((store == 98).sum()) == 0


def test_a_step_of_only_pad_rows_stores_nothing():
    r = _runner()
    r._store_last_tokens(np.array([-1, -1], np.int64), torch.tensor([7, 8]), 2)
    assert int(r._last_token_store.abs().sum()) == 0
