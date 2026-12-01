"""capture_all() must isolate per-family capture failures (the v1 shared-memory ceiling).

Regression test: the v1/built-in decode-graph path's shared-memory ceiling is
driven by max_num_blocks_per_seq (a static per-engine constant), not bucket
size, so on a long-max-context model it fails identically for every v1
bucket. Before this fix, that exception propagated straight out of
capture_all(), aborting the whole function -- including the FlashInfer/MLA
loops, which don't share the v1 failure mode. That left FlashInfer graphs
uncaptured even when FlashInfer was active, forcing every live request into
the lazy-capture-during-serving fallback (documented elsewhere in
cuda_graph.py as corrupting in-flight KV, and observed to segfault under
Python 3.12). This test exercises capture_all()'s bucket-isolation logic
directly against a minimal stand-in object -- no CUDA/GPU required.
"""
import types
import unittest

from tnd.cuda_graph import CUDAGraphRunner


def _make_fake_runner(buckets, v1_raises, fi_raises, mla_template=None):
    calls = {"v1": [], "fi": [], "mla": []}
    fake = types.SimpleNamespace(
        buckets=buckets,
        _mla_template=mla_template,
        _fi_template=object(),
        _graphs={},
        _graphs_fi={},
        _graphs_mla={},
        # capture_all also tracks whether a failure left the SHARED graph pool
        # recording. That is a different failure from the one this file
        # covers: the errors raised below unwind cleanly, so the pool stays
        # usable and every bucket is still attempted. The other case is
        # test_cuda_graph_capture_poison_containment.py.
        _capture_poisoned=False,
        _capture_root_error=None,
        _POOL_STILL_RECORDING=CUDAGraphRunner._POOL_STILL_RECORDING,
    )
    fake._note_capture_failure = (
        lambda b, f, e: CUDAGraphRunner._note_capture_failure(fake, b, f, e)
    )

    def _capture(bucket):
        calls["v1"].append(bucket)
        if v1_raises:
            raise RuntimeError(
                "paged_attention_v1: required dynamic shared memory 131584 B "
                "exceeds device opt-in max 101376 B"
            )
        fake._graphs[bucket] = object()

    def _capture_fi(bucket):
        calls["fi"].append(bucket)
        if fi_raises:
            raise RuntimeError("flashinfer capture failed")
        fake._graphs_fi[bucket] = object()

    def _capture_mla(bucket):
        calls["mla"].append(bucket)
        fake._graphs_mla[bucket] = object()

    fake._capture = _capture
    fake._capture_fi = _capture_fi
    fake._capture_mla = _capture_mla
    return fake, calls


class CaptureAllIsolationTest(unittest.TestCase):
    def test_v1_failure_does_not_block_flashinfer_capture(self):
        fake, calls = _make_fake_runner(
            buckets=[1, 2, 4], v1_raises=True, fi_raises=False,
        )

        CUDAGraphRunner.capture_all(fake)

        # v1 attempted every bucket and none captured (all raised).
        self.assertEqual(sorted(calls["v1"]), [1, 2, 4])
        self.assertEqual(fake._graphs, {})
        # FlashInfer was NOT blocked by the v1 failures -- every bucket
        # attempted and captured.
        self.assertEqual(sorted(calls["fi"]), [1, 2, 4])
        self.assertEqual(sorted(fake._graphs_fi.keys()), [1, 2, 4])

    def test_healthy_v1_and_fi_both_capture(self):
        fake, calls = _make_fake_runner(
            buckets=[1, 2], v1_raises=False, fi_raises=False,
        )

        CUDAGraphRunner.capture_all(fake)

        self.assertEqual(sorted(fake._graphs.keys()), [1, 2])
        self.assertEqual(sorted(fake._graphs_fi.keys()), [1, 2])

    def test_fi_failure_does_not_block_v1_capture(self):
        fake, calls = _make_fake_runner(
            buckets=[1, 2], v1_raises=False, fi_raises=True,
        )

        CUDAGraphRunner.capture_all(fake)

        self.assertEqual(sorted(fake._graphs.keys()), [1, 2])
        self.assertEqual(fake._graphs_fi, {})

    def test_barrier_only_called_on_successful_captures(self):
        fake, _ = _make_fake_runner(
            buckets=[1, 2], v1_raises=True, fi_raises=False,
        )
        barrier_calls = []

        CUDAGraphRunner.capture_all(fake, barrier=barrier_calls.append)

        # v1 never succeeds -> no barrier calls from that loop; fi succeeds
        # for both buckets -> one barrier call per bucket.
        self.assertEqual(sorted(barrier_calls), [1, 2])


if __name__ == "__main__":
    unittest.main()
