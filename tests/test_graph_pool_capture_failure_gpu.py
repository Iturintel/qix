"""A failed capture leaves the shared CUDA-graph pool usable for the next family.

1x B200, 2026-11-17: the chunk family's capture failed, and the select family's
capture into the same shared pool then died with ``beginAllocateToPool: already
recording to mempool_id``: `torch.cuda.graph`'s `capture_end` raised before it ended
the allocator's recording into the pool. `tnd.graph_pool.capture` ends it on any
exception (`end_recording`).
"""
from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from tnd import graph_pool  # noqa: E402


@unittest.skipUnless(torch.cuda.is_available(), "captures real CUDA graphs")
class FailedCaptureTest(unittest.TestCase):

    def setUp(self):
        self._env = os.environ.get(graph_pool.ENV)
        os.environ[graph_pool.ENV] = "1"
        graph_pool.reset_shared_pools()

    def tearDown(self):
        graph_pool.reset_shared_pools()
        if self._env is None:
            os.environ.pop(graph_pool.ENV, None)
        else:
            os.environ[graph_pool.ENV] = self._env

    def _fail(self, pool, stream, x):
        g = torch.cuda.CUDAGraph()
        with self.assertRaises(Exception):
            with graph_pool.capture(g, pool=pool, stream=stream):
                x * 2
                torch.tensor([1.0, 2.0], device="cuda")    # a pageable copy: illegal in capture

    def test_the_next_family_captures_into_the_same_pool(self):
        x = torch.arange(8, device="cuda", dtype=torch.float32)
        pool, stream = graph_pool.shared_pool("chunk")
        self._fail(pool, stream, x)
        pool2, stream2 = graph_pool.shared_pool("select")
        self.assertEqual(pool2, pool)                     # one shared pool
        g = torch.cuda.CUDAGraph()
        with graph_pool.capture(g, pool=pool2, stream=stream2):
            y = x * 3
        x.add_(1)
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(y, (torch.arange(8, device="cuda") + 1) * 3.0))

    def test_a_bare_failed_capture_is_the_defect(self):
        """Without `graph_pool.capture`, the same failure blocks the next capture: the
        shape of the B200 failure, and why every shared family captures through it."""
        x = torch.ones(4, device="cuda")
        pool, stream = graph_pool.shared_pool("prefill")
        g = torch.cuda.CUDAGraph()
        with self.assertRaises(Exception):
            with torch.cuda.graph(g, pool=pool, stream=stream):
                x * 2
                torch.tensor([1.0], device="cuda")
        with self.assertRaisesRegex(RuntimeError, "already recording"):
            with torch.cuda.graph(torch.cuda.CUDAGraph(), pool=pool, stream=stream):
                x * 3
        self.assertTrue(graph_pool.end_recording(pool))
        g2 = torch.cuda.CUDAGraph()
        with graph_pool.capture(g2, pool=pool, stream=stream):
            x * 4

    def test_renew_ends_the_old_recording(self):
        x = torch.ones(4, device="cuda")
        pool, stream = graph_pool.shared_pool("prefill")
        with self.assertRaises(Exception):
            with torch.cuda.graph(torch.cuda.CUDAGraph(), pool=pool, stream=stream):
                x * 2
                torch.tensor([1.0], device="cuda")
        new, _ = graph_pool.renew_shared_pool("prefill")
        self.assertNotEqual(new, pool)
        self.assertFalse(graph_pool.end_recording(pool))  # renew already ended it


if __name__ == "__main__":
    unittest.main()
