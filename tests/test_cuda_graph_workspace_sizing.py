"""The decode-graph capture workspace must be sized for BOTH workspace demands.

`_fi_workspace_bytes` has two terms and returns the larger: a decode term
(`max_batch_size * max_blocks_per_seq * 128 B`) and a paged-prefill term for
FlashInfer's `batch_prefill_tmp_v` scratch (~49 KB per query token, floored at
256 MB). The prefill term applies ONLY when `max_num_batched_tokens` is passed.

`cuda_graph.py` used to call it with two arguments. The result, measured
2026-08-11 on H100 / Qwen2.5-14B / max_num_seqs=256:

    FlashInfer CUDA graph capture failed for bucket=256 (Buffer overflow when
    allocating memory for batch_prefill_tmp_v with size 109772800 ... but only
    67108864 bytes available)

so the bucket-256 graph was never captured, every decode batch above 128 ran
eager, and `dec_enqueue` went 1.80 ms -> 28.86 ms per mixed step.

These tests pin the arithmetic that produced those two numbers, and the
constructor kwarg that carries the fix.

GPU-free.
"""

from __future__ import annotations

import inspect
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from tnd.config import _fi_graph_plan_bytes, _fi_workspace_bytes  # noqa: E402


class FiGraphPlanBytesTest(unittest.TestCase):
    """Run 20261123205820 (Qwen3-30B-A3B, 1x H200, FlashInfer 0.6.18): the 1024-row decode graph asked
    for tmp_v 402,391,040 B and tmp_s 3,143,680 B from a 402,653,184 B workspace and never captured."""

    def test_reproduces_the_logged_plan_and_covers_it(self):
        need = 402_391_040 + 3_143_680
        self.assertEqual(_fi_graph_plan_bytes(1024, 32, 4, 128, num_sms=132), need)
        self.assertGreater(need, _fi_workspace_bytes(1024, 2560, 8192),
                           "the old two-term size is the one that overflowed")

    def test_small_buckets_are_bound_by_the_sm_term(self):
        # 2 CTAs per SM: 264 CTAs / 4 KV heads = 66 padded rows beat 1 row's 1 tile.
        self.assertEqual(_fi_graph_plan_bytes(1, 32, 4, 128, num_sms=132), 32 * 66 * 16 * 516)


class FiWorkspaceSizingTest(unittest.TestCase):
    # The exact configuration that overflowed in production.
    BATCH = 256
    BLOCKS = 2048
    OVERFLOWED_AT = 67_108_864      # what the runner allocated
    NEEDED = 109_772_800            # what FlashInfer asked for

    def test_decode_term_alone_is_what_overflowed(self):
        """Two-argument sizing reproduces the failing allocation exactly."""
        self.assertEqual(
            _fi_workspace_bytes(self.BATCH, self.BLOCKS),
            self.OVERFLOWED_AT,
            "the decode-only term no longer equals the size that overflowed; "
            "if the constants changed, re-derive this test from the new ones",
        )
        self.assertLess(
            _fi_workspace_bytes(self.BATCH, self.BLOCKS), self.NEEDED,
            "two-argument sizing must still be too small — that is the bug",
        )

    def test_passing_the_token_cap_covers_the_prefill_scratch(self):
        """Three-argument sizing clears what FlashInfer actually asked for."""
        for tokens in (512, 2048, 8192):
            with self.subTest(max_num_batched_tokens=tokens):
                self.assertGreater(
                    _fi_workspace_bytes(self.BATCH, self.BLOCKS, tokens),
                    self.NEEDED,
                )

    def test_prefill_term_has_a_floor_so_a_small_cap_cannot_underflow(self):
        """A tiny token cap must not size below the 256 MB prefill floor."""
        self.assertGreaterEqual(
            _fi_workspace_bytes(1, 16, 1), 256 * 1024 * 1024,
        )

    def test_zero_keeps_the_old_decode_only_behaviour(self):
        """0 means "not supplied" — callers that never sized for prefill keep
        their previous size rather than silently growing."""
        self.assertEqual(
            _fi_workspace_bytes(self.BATCH, self.BLOCKS, 0),
            _fi_workspace_bytes(self.BATCH, self.BLOCKS),
        )


class GraphRunnerCarriesTheTokenCapTest(unittest.TestCase):
    def test_constructor_accepts_max_num_batched_tokens(self):
        """The kwarg is the whole fix: without it the call site cannot reach
        the prefill term. Import is torch-dependent, so skip where torch is
        absent (darwin is AST/import-only per the project workflow)."""
        try:
            from tnd.cuda_graph import CUDAGraphRunner
        except Exception as e:  # pragma: no cover - torch-less environments
            self.skipTest(f"cuda_graph not importable: {e}")
        params = inspect.signature(CUDAGraphRunner.__init__).parameters
        self.assertIn("max_num_batched_tokens", params)
        self.assertEqual(params["max_num_batched_tokens"].default, 0)


if __name__ == "__main__":
    unittest.main()


class CapturedBucketsTest(unittest.TestCase):
    """`captured_buckets` must report what CAPTURED, not what was requested.

    The 2026-08-11 defect was invisible precisely because every consumer read
    the requested tuple. A property that returns `self.buckets` would pass a
    naive test and reproduce the bug.
    """

    def _runner(self):
        try:
            from tnd.cuda_graph import CUDAGraphRunner
        except Exception as e:  # pragma: no cover - torch-less environments
            self.skipTest(f"cuda_graph not importable: {e}")
        # __new__ skips the GPU-only __init__ (same pattern as
        # tests/test_prefill_cuda_graph_guard.py).
        r = CUDAGraphRunner.__new__(CUDAGraphRunner)
        r.buckets = (1, 2, 4, 8, 16, 32, 64, 128, 256)
        r._graphs, r._graphs_fi, r._graphs_mla = {}, {}, {}
        r._mla_template = None
        r._fi_template = None
        return r

    def test_reports_captured_not_requested(self):
        r = self._runner()
        # Requested nine buckets; 256 failed to capture.
        r._graphs = {b: object() for b in (1, 2, 4, 8, 16, 32, 64, 128)}
        self.assertEqual(r.captured_buckets[-1], 128)
        self.assertNotEqual(r.captured_buckets, r.buckets,
                            "must not simply echo the requested tuple")

    def test_reads_the_family_in_use(self):
        r = self._runner()
        r._fi_template = object()          # FlashInfer family active
        r._graphs = {b: object() for b in (1, 2, 4, 8, 16, 32, 64, 128, 256)}
        r._graphs_fi = {b: object() for b in (1, 2, 4, 8, 16, 32, 64, 128)}
        # v1 captured 256, FlashInfer did not — and FlashInfer is what serves.
        self.assertEqual(r.captured_buckets[-1], 128)

    def test_empty_when_nothing_captured(self):
        r = self._runner()
        self.assertEqual(r.captured_buckets, ())
