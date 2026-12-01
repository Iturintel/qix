"""Under the L1-C overlap split a V4 captured replay on the prefill side waits for the decode half (CPU).

The split enqueues a mixed step's decode half (a captured decode graph) on one stream and its prefill
half on another. V4 replays its own captured prefill, chunk and P-bound select graphs on that prefill
half, and every captured V4 call shares one workspace set (`v4_fi_sparse_decode._buffers`), so two
replays at once can corrupt each other. `model_runner` records the decode half's stream in
`model._decode_join`; `V4ForCausalLM._replay_alone` makes the current stream wait on it on the GPU.
These tests pin that contract without a GPU.

Run: ``python -m pytest tests/test_v4_overlap_replay_alone.py -q``
"""
from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))

from tnd.models.deepseek_v4_runner import V4ForCausalLM  # noqa: E402


class ReplayAlone(unittest.TestCase):

    def test_waits_on_the_decode_stream_when_the_split_set_one(self):
        m = V4ForCausalLM.__new__(V4ForCausalLM)
        m._decode_join = decode_stream = object()
        current = mock.Mock()
        with mock.patch("torch.cuda.current_stream", return_value=current):
            m._replay_alone()
        current.wait_stream.assert_called_once_with(decode_stream)

    def test_outside_the_split_it_touches_no_stream(self):
        m = V4ForCausalLM.__new__(V4ForCausalLM)
        self.assertIsNone(m._decode_join)          # the class default: no split running
        with mock.patch("torch.cuda.current_stream") as cur:
            m._replay_alone()
        cur.assert_not_called()


if __name__ == "__main__":
    unittest.main()
