"""`deepseek_v4_attention._side_stream` hands each CALLING stream its own side streams (CPU).

The overlap split (`ModelRunner._forward_overlap`) runs a mixed step's decode half on the main stream
and its prefill half on a second stream, at the same time. Both halves fork work onto V4's side
streams (the decode indexer, the chunk road's lists). With one side stream per device, a block an
eager decode half freed on side stream 0 could be taken by the prefill half's lists on side stream 0
before the decode attention read it (found by reading
phase 1). These tests pin the contract without a GPU: two calling streams never share a side stream;
one calling stream keeps its own.

Run: ``python -m pytest tests/test_v4_side_stream_per_caller.py -q``
"""
from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))

import torch  # noqa: E402

from tnd.models import deepseek_v4_attention as A  # noqa: E402


class _Streams:
    """Stand-ins for `torch.cuda.current_stream` and `torch.cuda.Stream`."""

    def __init__(self):
        self.current = SimpleNamespace(cuda_stream=7)      # the main stream's handle
        self.made = []

    def current_stream(self, dev=None):
        return self.current

    def new_stream(self, device=None, priority=0):
        s = SimpleNamespace(cuda_stream=1000 + len(self.made), device=device)
        self.made.append(s)
        return s


class SideStreamPerCaller(unittest.TestCase):

    def setUp(self):
        self.s = _Streams()
        self.dev = torch.device("cuda", 0)
        patches = [
            mock.patch.dict(A._SIDE_STREAMS, {}, clear=True),
            mock.patch("torch.cuda.current_stream", side_effect=self.s.current_stream),
            mock.patch("torch.cuda.Stream", side_effect=self.s.new_stream),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def test_two_calling_streams_never_share_a_side_stream(self):
        # the decode half forks from the main stream, the prefill half from the split's stream
        decode_side = A._side_stream(self.dev, 0)
        self.s.current = SimpleNamespace(cuda_stream=8)      # the split's prefill stream
        prefill_side = A._side_stream(self.dev, 0)
        self.assertIsNot(decode_side, prefill_side)
        self.assertNotEqual(decode_side.cuda_stream, prefill_side.cuda_stream)
        # and no side stream is one of the calling streams
        self.assertNotIn(decode_side.cuda_stream, (7, 8))

    def test_one_calling_stream_reuses_its_set_and_k_still_separates(self):
        a0, a1, a2 = (A._side_stream(self.dev, k) for k in (0, 1, 2))
        self.assertEqual(len({id(a0), id(a1), id(a2)}), 3)
        # every later layer of the same forward gets the same streams back: no stream per call
        self.assertIs(A._side_stream(self.dev, 0), a0)
        self.assertIs(A._side_stream(self.dev, 2), a2)
        self.assertEqual(len(self.s.made), 3)


if __name__ == "__main__":
    unittest.main()
