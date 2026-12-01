#!/usr/bin/env python3
"""The eager step's inputs in one copy (`GenerationModelRunner._h2d_packed`,
§4).

The runner used to copy each of seven int arrays to the device on its own and widen
it there: 14 small device ops between two decode graph replays. `_h2d_packed` widens
them into one int64 host buffer, copies it once, and hands out views. These tests pin,
on CPU:

1. the views equal the old per-array path, dtype and shape included, for a mixed step
   (a prompt row and decode rows, a 2-D block table), and each starts on a 512-byte boundary
   (packed back to back, the views were 8-byte aligned and Triton recompiled its kernels for
   them: one served step took 52.8 s);
2. an in-flight decode row (the async loop) reads its token from the last-token store
   exactly as the old gather did, and a row that is not in flight keeps the host's;
3. the switch: ``TND_RUNNER_PACKED_INPUTS=1`` turns it on; unset it is off (measured neutral).
"""

import os
import sys
import types
from unittest import mock

import numpy as np
import pytest

torch = pytest.importorskip("torch")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))

from tnd.model_runner import GenerationModelRunner, packed_inputs_on  # noqa: E402

KEYS = ("token_ids", "positions", "slot_mapping", "block_table", "seq_lens",
        "query_start_loc", "sample_indices")


def _runner():
    r = types.SimpleNamespace(device=torch.device("cpu"))
    for name in ("_ensure_last_token_store", "_in_flight_inputs", "_h2d_long", "_h2d_packed"):
        setattr(r, name, types.MethodType(getattr(GenerationModelRunner, name), r))
    return r


def _batch(in_flight=None):
    # row 0 a 3-token prompt, rows 1 and 2 decode rows; arrays as the C++ engine hands them
    b = {
        "token_ids": np.array([11, 12, 13, 14, 15], np.int32),
        "positions": np.array([0, 1, 2, 40, 7], np.int32),
        "slot_mapping": np.array([256, 257, 258, 3 * 128 + 40, 9 * 128 + 7], np.int64),
        "block_table": np.array([[2, -1, -1, -1], [3, 4, -1, -1], [9, -1, -1, -1]], np.int32),
        "seq_lens": np.array([3, 41, 8], np.int32),
        "query_start_loc": np.array([0, 3, 4, 5], np.int32),
        "sample_indices": np.array([2, 3, 4], np.int32),
        "req_indices": np.array([5, 6, 7], np.int32),
    }
    if in_flight is not None:
        b["row_token_in_flight"] = np.array(in_flight, np.uint8)
    return b


def _old(r, b, n_reqs, n_tok):
    out = [r._h2d_long(b["token_ids"][:n_tok])]
    inf = r._in_flight_inputs(b, n_reqs)
    if inf is not None:
        flat, slots, store = inf
        out[0].index_copy_(0, flat, store.index_select(0, slots))
    for k in KEYS[1:]:
        n = n_tok if k in ("positions", "slot_mapping") else (n_reqs + 1 if k == "query_start_loc" else n_reqs)
        out.append(r._h2d_long(b[k][:n]))
    return out


def _same(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert x.dtype == y.dtype == torch.long
        assert x.shape == y.shape
        assert torch.equal(x, y)


def test_one_copy_equals_seven():
    r = _runner()
    b = _batch()
    got = r._h2d_packed(b, 3, 5)
    _same(got, _old(r, b, 3, 5))
    assert got[3].shape == (3, 4)
    # every part starts on a 512-byte boundary of the one buffer: Triton specialises a
    # pointer on 16-byte alignment, and parts packed back to back recompiled kernels
    base = got[0].data_ptr()
    for t in got:
        assert (t.data_ptr() - base) % 512 == 0


def test_an_in_flight_row_reads_the_store():
    r = _runner()
    store = r._ensure_last_token_store(10)
    store[6] = 901                      # row 1's token, sampled by the step still in flight
    store[7] = 902
    b = _batch(in_flight=[0, 1, 0])     # row 2's token reached the host
    got = r._h2d_packed(b, 3, 5)
    _same(got, _old(r, b, 3, 5))
    assert got[0].tolist() == [11, 12, 13, 901, 15]


def test_the_switch():
    with mock.patch.dict(os.environ, {"TND_RUNNER_PACKED_INPUTS": "1"}):
        assert packed_inputs_on()
    env = {k: v for k, v in os.environ.items() if k != "TND_RUNNER_PACKED_INPUTS"}
    with mock.patch.dict(os.environ, env, clear=True):
        assert not packed_inputs_on()      # measured neutral: opt-in
