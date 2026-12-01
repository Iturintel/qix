#!/usr/bin/env python3
"""The window-plane bind covers the step's upper end (review-2026-11-20-a3 M1).

`GenerationModelRunner._bind_window_planes` (python/tnd/model_runner.py) hands
the model's `bind_window_planes` a ``max_seq_len``, and the bind keeps only
``ceil(max_seq_len / 128)`` columns of the block and plane tables. On an async
verify step the batch's ``max_seq_len`` is the largest row upper end, one past
``max(seq_lens)`` behind a verify frame (phase A3, `BatchAssembler::mark_async_row`).
The bind must get the larger of the two, or the block a row shifted by A4
writes into is cut out of the plane map.

Cases:
- the plan's §4.1 walk: c = 253, the row behind a verify frame is built at
  254, 255 (seq_len 256), its upper end is 257, the list holds b0 b1 b2; the
  bind must keep 3 columns;
- a sync-shaped batch (``max_seq_len == max(seq_lens)``): today's value;
- a batch without ``max_seq_len`` (a probe or hand-built dict): today's value,
  no exception;
- a sub-batch from the real decode slicer of a split step: it carries the
  parent's ``max_seq_len``, so the bind never gets less than the sub-batch's
  own seq_lens need. (The runner binds once per step, on the whole batch,
  before the split; this case guards a future call on a sub-batch.)

No GPU: the model is a stand-in that records what the bind receives.
``model_runner`` imports torch (CPU is enough). Runs under pytest or as a
plain script.
"""

import os
import sys
import types

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))

from tnd.model_runner import GenerationModelRunner  # noqa: E402


def _bind(batch):
    """What `_bind_window_planes` hands the model's bind, as a dict."""
    seen = {}

    def bind(block_table, plane_table, slot_mapping=None, max_seq_len=0):
        seen.update(block_table=block_table, plane_table=plane_table,
                    max_seq_len=max_seq_len)

    fake = types.SimpleNamespace(model=types.SimpleNamespace(
        bind_window_planes=bind, uses_window_planes=True))
    GenerationModelRunner._bind_window_planes(fake, batch)
    return seen


def _verify_step(**over):
    """One row behind a verify frame: seq_len 256, upper end 257 (§4.1)."""
    batch = {
        "num_reqs": 1, "num_tokens": 2,
        "block_table": np.array([[10, 11, 12, 9000]], np.int32),
        "window_plane_table": np.array([[0, 1, 2, -1]], np.int32),
        "slot_mapping": np.array([10 * 128 + 126, 10 * 128 + 127], np.int32),
        "seq_lens": np.array([256], np.int32),
        "max_seq_len": 257,
    }
    batch.update(over)
    return batch


def test_the_plane_bind_keeps_the_upper_end_block():
    seen = _bind(_verify_step())
    assert seen["max_seq_len"] == 257
    assert -(-seen["max_seq_len"] // 128) == 3  # b0 b1 b2 stay in the bind


def test_a_sync_shaped_batch_binds_what_it_bound_before():
    assert _bind(_verify_step(max_seq_len=256))["max_seq_len"] == 256


def test_a_batch_without_the_key_binds_by_seq_lens():
    batch = _verify_step()
    del batch["max_seq_len"]
    assert _bind(batch)["max_seq_len"] == 256
    assert _bind(_verify_step(max_seq_len=None))["max_seq_len"] == 256


def test_a_sub_batch_never_binds_less_than_its_seq_lens():
    # A split step: row 0 a 1-token decode row (seq_len 300), row 1 a prompt
    # chunk of 50 tokens (seq_len 600). The real decode slicer keeps the
    # parent's max_seq_len (600) for the decode sub-batch.
    parent = {
        "num_reqs": 2, "num_tokens": 51, "num_decodes": 1, "num_prefills": 1,
        "token_ids": np.zeros(51, np.int32),
        "positions": np.concatenate([[299], np.arange(550, 600)]).astype(np.int32),
        "slot_mapping": np.arange(51, dtype=np.int32),
        "block_table": np.array([[1, 2, 3, 0, 0], [4, 5, 6, 7, 8]], np.int32),
        "window_plane_table": np.array([[0, 1, 2, -1, -1], [3, 4, 5, 6, 7]], np.int32),
        "seq_lens": np.array([300, 600], np.int32),
        "query_start_loc": np.array([0, 1, 51], np.int32),
        "sample_indices": np.array([0, 50], np.int32),
        "req_ids": np.array([1, 2], np.uint64),
        "req_indices": np.array([0, 1], np.int32),
        "max_seq_len": 600,
    }
    sub = GenerationModelRunner._batch_slice_decode_only(None, parent)
    assert sub["max_seq_len"] == 600 and int(np.asarray(sub["seq_lens"]).max()) == 300
    sub["window_plane_table"] = parent["window_plane_table"][:1]
    assert _bind(sub)["max_seq_len"] >= 300
    assert _bind(parent)["max_seq_len"] == 600


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {name}: {e!r}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
