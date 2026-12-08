"""A sampling graph is never captured lazily when the forward holds a collective.

`CUDAGraphRunner.run()` captures a non-greedy sampling graph on first use: two
warmup forwards and one captured forward, on the calling rank only. Under
expert parallelism every forward enters the EP dispatch, which all ranks must
enter together. The other ranks are running their own steps, so the capturing
rank blocks in the collective and never returns.

DeepSeek-V4-Flash EP8 on Nebius, 2026-09-24 (benchmark harness run 1790294944, deb
4.8.1.run1016.73b7f6b): rank 5 logged "Capturing sampling CUDA graph for
bucket=16 T=1.0" at 00:27:59, and the convoy aborted all 8 ranks with "rank 5
did not report within 30000ms".

CPU: the runner is built with ``__new__`` because the sampling branch of
``run()`` is reached before any CUDA buffer is touched.
"""
import ast
import pathlib
import unittest

import numpy as np

try:
    import torch  # noqa: F401
    from tnd.cuda_graph import CUDAGraphRunner
except ImportError:  # pragma: no cover
    CUDAGraphRunner = None

REPO = pathlib.Path(__file__).resolve().parent.parent


class _Captured(Exception):
    pass


def _runner(collective):
    r = CUDAGraphRunner.__new__(CUDAGraphRunner)
    r.max_batch_size = 16
    r.buckets = [1, 2, 4, 8, 16]
    r._fi_is_fp8_kv = False
    r._collective_forward = collective
    r._sampling_cohort = None
    r._sampling_graphs, r._sampling_graphs_fi = {}, {}

    def capture(*a, **k):
        raise _Captured()
    r._capture_sampling = capture
    r._capture_sampling_fi = capture
    return r


def _run(r):
    B = 16
    z = np.zeros(B, dtype=np.int32)
    return r.run(token_ids_cpu=z, positions_cpu=z, slot_mapping_cpu=z,
                 block_table_cpu=np.zeros((B, 4), dtype=np.int32),
                 seq_lens_cpu=z + 1, query_start_loc_cpu=np.arange(B + 1, dtype=np.int32),
                 sample_indices_cpu=np.arange(B, dtype=np.int32),
                 sampling_cohort=(1.0, 1.0, -1, 0.0))


@unittest.skipIf(CUDAGraphRunner is None, "needs torch")
class LazySamplingCaptureTest(unittest.TestCase):
    def test_refused_when_the_forward_holds_a_collective(self):
        with self.assertRaisesRegex(RuntimeError, "refusing lazy sampling-graph capture"):
            _run(_runner(collective=True))

    def test_still_captured_without_a_collective(self):
        with self.assertRaises(_Captured):
            _run(_runner(collective=False))


class ModelRunnerPassesTheFlagTest(unittest.TestCase):
    """ModelRunner builds the CUDAGraphRunner with `collective_forward` derived
    from the EP dispatcher and the TP group it attached just before."""

    def test_the_graph_runner_is_told_about_ep_and_tp(self):
        tree = ast.parse((REPO / "python" / "tnd" / "model_runner.py").read_text())
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and getattr(n.func, "id", None) == "CUDAGraphRunner"]
        self.assertEqual(len(calls), 1, "expected one CUDAGraphRunner(...) in model_runner.py")
        kw = {k.arg: k.value for k in calls[0].keywords}
        self.assertIn("collective_forward", kw)
        names = {getattr(n, "attr", None) for n in ast.walk(kw["collective_forward"])}
        self.assertIn("_ep_dispatcher", names)
        self.assertIn("_tp_group", names)


if __name__ == "__main__":
    unittest.main()
