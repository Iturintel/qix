"""The model runner reads a decode region that holds verify rows.

, phase R build step 4. From
step 5 on, a verify row (one confirmed token plus `spec_k` drafts) is a decode
row, placed after the 1-token rows of the decode region. These tests hand the
runner such a batch now, while the scheduler still labels verify rows prefill:

- a model without `handles_spec_verify` receives the counts it gets today
  (`legacy_spec_view`); a model with it receives the real counts;
- a batch with no verify row in its decode region reaches every model untouched;
- a mixed step whose decode region holds verify rows is not split over two
  streams when the runner verifies in one forward;
- a step with drafts is not a 1-token decode step (`bridge_decode`).

Stub runners, no GPU, no pytest:
`PYTHONPATH=python python tests/test_spec_decode_region_readers.py`.
"""
import os
import sys
import threading
import types
import unittest
from unittest import mock

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_PY = os.path.join(_HERE, "..", "python")
if _PY not in sys.path:
    sys.path.insert(0, _PY)

import tnd.model_runner as mr  # noqa: E402
from tnd.model_runner import (  # noqa: E402
    GenerationModelRunner,
    legacy_spec_view,
    rows_past_one_token_decode,
)


def _post_flip_batch():
    """The layout after step 5, K = 1: one 1-token decode row, two verify rows
    (decode-labelled, 2 tokens each), one 5-token prompt row."""
    lens = [1, 2, 2, 5]
    qsl = np.concatenate([[0], np.cumsum(lens)]).astype(np.int32)
    return {
        "num_reqs": 4, "num_tokens": int(qsl[-1]),
        "num_decodes": 3, "num_prefills": 1,
        "num_decode_tokens": int(qsl[3]), "num_spec_rows": 2,
        "spec_k": np.array([0, 1, 1, 0], dtype=np.int32),
        "query_start_loc": qsl,
        "req_ids": np.array([10, 11, 12, 13], dtype=np.uint64),
        "token_ids": np.arange(int(qsl[-1]), dtype=np.int32),
    }


def _today_batch():
    """The same rows as today's assembler lays them out: verify rows labelled
    prefill, so the decode region holds the one 1-token row."""
    b = _post_flip_batch()
    b.update(num_decodes=1, num_prefills=3, num_decode_tokens=1, num_spec_rows=0)
    return b


class _Profile:
    """STEP_PROFILE stand-in that keeps what `forward` records."""

    def __init__(self):
        self.enabled = True
        self.trace_path = ""
        self.records = []

    def record(self, phase, rows, ms):
        self.records.append(phase)


def _runner(*, handles: bool, overlap: bool = False, fi_prefill: bool = False):
    """A GenerationModelRunner with only what `forward` touches. Its
    `_forward_impl` and `_forward_overlap` record the batch they get."""
    r = GenerationModelRunner.__new__(GenerationModelRunner)
    r.model = types.SimpleNamespace(handles_spec_verify=handles,
                                    merges_mixed_step=lambda batch: False)
    if not handles:
        del r.model.handles_spec_verify
    r.kv_cache = types.SimpleNamespace(
        _flashinfer_prefill_runner=object() if fi_prefill else None)
    r.device = "cpu"
    r._forward_lock = threading.Lock()
    r._kv_grower = None
    r._step_plan = None
    r._overlap_mode = overlap
    r._validate_batch_indices = lambda batch: None
    r._take_plan = lambda batch: None
    r._bind_window_planes = lambda batch: None
    r.got = []

    def _impl(batch, sampling_params, output_token_ids=None, materialize=True):
        r.got.append(("impl", batch))
        return {}

    def _overlap(batch, sampling_params, output_token_ids=None, materialize=True):
        r.got.append(("overlap", batch))
        return {}

    r._forward_impl = _impl
    r._forward_overlap = _overlap
    return r


class LegacyViewTest(unittest.TestCase):
    def test_a_model_without_handles_spec_verify_gets_todays_counts(self):
        r = _runner(handles=False)
        batch = _post_flip_batch()
        r.forward(batch, None)
        (path, got), = r.got
        self.assertEqual(path, "impl")
        today = _today_batch()
        for key in ("num_decodes", "num_prefills", "num_decode_tokens", "num_spec_rows"):
            self.assertEqual(got[key], today[key], key)
        # the arrays are the batch's own, and the caller's dict is untouched
        self.assertIs(got["query_start_loc"], batch["query_start_loc"])
        self.assertIs(got["spec_k"], batch["spec_k"])
        self.assertEqual(batch["num_decodes"], 3)
        self.assertEqual(batch["num_spec_rows"], 2)

    def test_a_model_with_handles_spec_verify_gets_the_real_counts(self):
        r = _runner(handles=True)
        batch = _post_flip_batch()
        r.forward(batch, None)
        self.assertIs(r.got[0][1], batch)
        self.assertEqual(r.got[0][1]["num_decodes"], 3)
        self.assertEqual(r.got[0][1]["num_prefills"], 1)

    def test_no_verify_row_in_the_decode_region_is_untouched(self):
        for handles in (False, True):
            for batch in (_today_batch(), {"num_decodes": 2, "num_prefills": 1}):
                r = _runner(handles=handles)
                r.forward(batch, None)
                self.assertIs(r.got[0][1], batch)
                self.assertIs(legacy_spec_view(batch, handles), batch)

    def test_a_verify_only_step_becomes_a_prefill_only_step(self):
        b = _post_flip_batch()
        b.update(num_decodes=2, num_prefills=0, num_spec_rows=2, num_decode_tokens=4,
                 num_reqs=2, num_tokens=4, spec_k=np.array([1, 1], dtype=np.int32))
        v = legacy_spec_view(b, False)
        self.assertEqual((v["num_decodes"], v["num_prefills"], v["num_decode_tokens"]),
                         (0, 2, 0))


class SplitGateTest(unittest.TestCase):
    """`_splits_mixed_step` in overlap mode, on a mixed step whose decode
    region holds verify rows."""

    def test_a_runner_that_verifies_in_one_forward_does_not_split(self):
        for handles, fi in ((True, False), (False, True)):
            r = _runner(handles=handles, overlap=True, fi_prefill=fi)
            r.forward(_post_flip_batch(), None)
            self.assertEqual(r.got[0][0], "impl", (handles, fi))

    def test_a_runner_without_one_forward_verify_splits_as_today(self):
        """No mask is taken from `spec_k` (the callers verify with sequential
        decodes), so the step splits as it does today, and the split slices
        the legacy counts: the decode half is the 1-token row only."""
        r = _runner(handles=False, overlap=True)
        r.forward(_post_flip_batch(), None)
        (path, got), = r.got
        self.assertEqual(path, "overlap")
        self.assertEqual((got["num_decodes"], got["num_prefills"]), (1, 3))
        r2 = _runner(handles=False, overlap=True)
        r2.forward(_today_batch(), None)
        self.assertEqual(r2.got[0][0], "overlap")


class StepClassTest(unittest.TestCase):
    def test_rows_past_one_token_decode(self):
        self.assertEqual(rows_past_one_token_decode({"num_decodes": 4, "num_prefills": 0}), 0)
        self.assertEqual(rows_past_one_token_decode(
            {"num_decodes": 4, "num_prefills": 0, "num_spec_rows": 0}), 0)
        self.assertEqual(rows_past_one_token_decode(
            {"num_decodes": 4, "num_prefills": 0, "num_spec_rows": 2}), 2)
        self.assertEqual(rows_past_one_token_decode(_today_batch()), 3)

    def _phases(self, handles, batch):
        prof = _Profile()
        with mock.patch.object(mr, "STEP_PROFILE", prof):
            _runner(handles=handles).forward(batch, None)
        return prof.records

    def test_a_verify_only_step_is_not_bridge_decode(self):
        b = _post_flip_batch()
        b.update(num_decodes=2, num_prefills=0, num_spec_rows=2, num_decode_tokens=4,
                 num_reqs=2, num_tokens=4, spec_k=np.array([1, 1], dtype=np.int32))
        for handles in (False, True):
            self.assertEqual(self._phases(handles, b), ["bridge_step"], handles)

    def test_a_one_token_decode_step_is_bridge_decode(self):
        b = {"num_reqs": 3, "num_decodes": 3, "num_prefills": 0, "num_tokens": 3,
             "num_decode_tokens": 3, "num_spec_rows": 0}
        for handles in (False, True):
            self.assertEqual(self._phases(handles, b), ["bridge_step", "bridge_decode"])


if __name__ == "__main__":
    unittest.main()
