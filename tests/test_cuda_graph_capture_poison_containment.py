"""A failed capture that never released the shared pool must not be served.

`capture_all`'s per-bucket try/except isolates a capture failure
from the OTHER families. It cannot isolate the one failure mode that matters
here, because every family captures into one `torch.cuda.graph_pool_handle()`:
when a capture fails on the DEVICE, `capture_end()` never completes, the
allocator is left recording into the pool and the CUDA generator is left
flagged as capturing.

Measured on DeepSeek-V4-Flash EP8, H200x8, deb 4.8.1.run1019.38a1a2b
(the server log of one benchmark run):

    bucket=512 -> CUDA error: operation failed due to a previous error during capture
    bucket=128 -> beginAllocateToPool: already recording to mempool_id
    ... 64, 32, 16, 8, 4, 2, 1 -> the same unwind error ...
    NO decode CUDA graph captured. All decode runs eager.
    sampler.py:388 torch.multinomial -> RuntimeError: Offset increment
      outside graph capture encountered unexpectedly

Two behaviours are pinned here, and the distinction between them is the point:
a capture failure that unwinds CLEANLY must keep serving eager (unchanged),
and one that leaves the pool recording must stop and refuse.

CPU only -- the capture entry points are stubbed, as in
test_cuda_graph_capture_all_isolation.py.
"""
import types
import unittest

from tnd.cuda_graph import CUDAGraphRunner
from tnd.model_runner import _capture_refusal_reason

# The allocator's complaint when a previous capture never released the pool.
POOL_STUCK = (
    "Attempting to beginAllocateToPool: already recording to mempool_id"
)
# A capture failure that unwinds cleanly (the v1 kernel's shared-memory ceiling).
BENIGN = (
    "paged_attention_v1: required dynamic shared memory 131584 B "
    "exceeds device opt-in max 101376 B"
)


def _runner(buckets, failures, *, fi=True, mla=False):
    """A stand-in runner whose captures raise per `failures[family][bucket]`."""
    calls = {"v1": [], "fi": [], "mla": []}
    fake = types.SimpleNamespace(
        buckets=buckets,
        _mla_template=object() if mla else None,
        _fi_template=object() if fi else None,
        _graphs={}, _graphs_fi={}, _graphs_mla={},
        _capture_poisoned=False,
        _capture_root_error=None,
        _POOL_STILL_RECORDING=CUDAGraphRunner._POOL_STILL_RECORDING,
        _note_capture_failure=None,
    )
    fake._note_capture_failure = (
        lambda b, f, e: CUDAGraphRunner._note_capture_failure(fake, b, f, e)
    )

    def _mk(family, bank):
        def _capture(bucket):
            calls[family].append(bucket)
            err = failures.get(family, {}).get(bucket)
            if err:
                raise RuntimeError(err)
            bank[bucket] = object()
        return _capture

    fake._capture = _mk("v1", fake._graphs)
    fake._capture_fi = _mk("fi", fake._graphs_fi)
    fake._capture_mla = _mk("mla", fake._graphs_mla)
    return fake, calls


class PoisonedPoolContainmentTest(unittest.TestCase):
    def test_stuck_pool_abandons_capture_instead_of_grinding_every_bucket(self):
        # Largest first, as capture_all runs them: 512 is the real failure and
        # every bucket after it is the unwind error.
        buckets = [1, 2, 4, 8, 16, 32, 64, 128, 512]
        fail = {"v1": {512: "CUDA error: operation failed during capture"}}
        fail["v1"].update({b: POOL_STUCK for b in buckets if b != 512})
        fake, calls = _runner(buckets, fail)

        CUDAGraphRunner.capture_all(fake)

        # 512 fails for real, 128 reports the stuck pool, and that is the end.
        self.assertEqual(calls["v1"], [512, 128])
        # The other family is not attempted either: the pool is shared, so
        # those captures cannot succeed and each one costs warmup time.
        self.assertEqual(calls["fi"], [])
        self.assertTrue(fake._capture_poisoned)

    def test_root_error_is_the_first_failure_not_the_unwind(self):
        buckets = [1, 128, 512]
        fail = {"v1": {
            512: "CUDA error: operation failed during capture",
            128: POOL_STUCK, 1: POOL_STUCK,
        }}
        fake, _ = _runner(buckets, fail)

        CUDAGraphRunner.capture_all(fake)

        self.assertIn("bucket=512", fake._capture_root_error)
        self.assertIn("operation failed during capture", fake._capture_root_error)
        # The unwind error explains nothing and must not become the headline.
        self.assertNotIn("beginAllocateToPool", fake._capture_root_error)

    def test_clean_failure_still_tries_every_bucket_and_every_family(self):
        # The shared-memory-ceiling case must not regress: a benign failure is an eager fallback,
        # not a poisoned process.
        buckets = [1, 2, 4]
        fail = {"v1": {b: BENIGN for b in buckets}}
        fake, calls = _runner(buckets, fail)

        CUDAGraphRunner.capture_all(fake)

        self.assertEqual(sorted(calls["v1"]), [1, 2, 4])
        self.assertEqual(sorted(calls["fi"]), [1, 2, 4])
        self.assertEqual(sorted(fake._graphs_fi.keys()), [1, 2, 4])
        self.assertFalse(fake._capture_poisoned)

    def test_stuck_pool_in_the_flashinfer_family_also_stops(self):
        buckets = [1, 2, 4]
        fail = {"fi": {4: "CUDA error: operation failed during capture",
                       2: POOL_STUCK, 1: POOL_STUCK}}
        fake, calls = _runner(buckets, fail)

        CUDAGraphRunner.capture_all(fake)

        self.assertEqual(calls["fi"], [4, 2])
        self.assertTrue(fake._capture_poisoned)


class CaptureRefusalTest(unittest.TestCase):
    def test_healthy_runner_serves(self):
        self.assertIsNone(_capture_refusal_reason(
            types.SimpleNamespace(capture_poisoned=False, capture_root_error=None)))

    def test_runner_without_the_attributes_serves(self):
        # A runner built before this existed is treated as healthy.
        self.assertIsNone(_capture_refusal_reason(types.SimpleNamespace()))

    def test_eager_fallback_after_a_clean_failure_still_serves(self):
        # Captured nothing, but the pool unwound: eager decode works. This is
        # the case that must NOT be turned into a refusal.
        buckets = [1, 2]
        fake, _ = _runner(buckets, {"v1": {b: BENIGN for b in buckets},
                                    "fi": {b: BENIGN for b in buckets}})
        CUDAGraphRunner.capture_all(fake)
        self.assertEqual(fake._graphs, {})
        self.assertIsNone(_capture_refusal_reason(
            types.SimpleNamespace(
                capture_poisoned=fake._capture_poisoned,
                capture_root_error=fake._capture_root_error)))

    def test_poisoned_runner_refuses_and_names_the_root_cause(self):
        reason = _capture_refusal_reason(types.SimpleNamespace(
            capture_poisoned=True,
            capture_root_error="v1 bucket=512: CUDA error: operation failed"))
        self.assertIsNotNone(reason)
        self.assertIn("Refusing to serve", reason)
        self.assertIn("bucket=512", reason)


if __name__ == "__main__":
    unittest.main()
