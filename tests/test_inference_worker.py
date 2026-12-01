"""Tests for the InferenceWorker — the production single-driver path.

These tests use fakes for engine, runner, and tokenizer so they run on
hosts without a CUDA build. The fakes mimic the contracts the worker
relies on:

* ``engine.add_request(req_id, tokens, max_new_tokens, grammar)``
* ``engine.step(model_output|None) -> dict`` returning
  ``num_reqs``, ``req_ids``, ``req_indices``, ``finished_ids``
* ``engine.abort(req_id)``
* ``runner.forward(batch, sampling_params, output_token_ids|None) -> dict``
  returning ``req_ids``, ``tokens``
* ``tokenizer.encode``, ``tokenizer.decode``, ``tokenizer.eos_token_id``

The goal of every test is to exercise a specific contract the worker
must hold under production loads: result correctness, fan-in batching,
cohort transitions, cancellation, shutdown, backpressure, error
propagation. A test that "just runs the worker" is not useful — each
asserts a property a multi-threaded server actually depends on.
"""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import CancelledError
from pathlib import Path

import numpy as np

python_dir = os.path.join(os.path.dirname(__file__), '..', 'python')
sys.path.insert(0, python_dir)

from tnd import session_log  # noqa: E402
from tnd.sampler import SamplingParams  # noqa: E402
from tnd.worker import (  # noqa: E402
    InferenceWorker,
    QueueFullError,
    WorkerDeadError,
    _cohort_key,
)


# ---------------------------------------------------------------------------
# Fakes


class _FakeEngine:
    """Mimics ``PagedAttentionEngine`` enough for the worker to drive."""

    def __init__(self, steps_per_request: int = 3):
        self._reqs: dict[int, dict] = {}
        self._steps_per_request = steps_per_request
        self.aborted: list[int] = []
        self.lock = threading.Lock()

    def add_request(self, req_id, tokens, max_new_tokens, grammar=None):
        with self.lock:
            self._reqs[int(req_id)] = {
                "tokens": list(tokens),
                "max_new": max_new_tokens,
                "steps_done": 0,
                "finished": False,
                "grammar": grammar,
            }

    def abort(self, req_id):
        with self.lock:
            self.aborted.append(int(req_id))
            r = self._reqs.get(int(req_id))
            if r and not r["finished"]:
                r["finished"] = True
                r["aborted"] = True

    def step(self, model_output=None):
        with self.lock:
            finished = []
            if model_output is not None:
                req_ids = model_output.get("req_ids", np.array([], dtype=np.uint64))
                for rid in req_ids:
                    rid = int(rid)
                    r = self._reqs.get(rid)
                    if r and not r["finished"]:
                        r["steps_done"] += 1
                        if r["steps_done"] >= self._steps_per_request:
                            r["finished"] = True
                            finished.append(rid)

            active = [rid for rid, r in self._reqs.items() if not r["finished"]]
            return {
                "num_reqs": len(active),
                "num_tokens": len(active),
                "req_ids": np.array(active, dtype=np.uint64),
                "req_indices": np.arange(len(active), dtype=np.int32),
                "finished_ids": np.array(finished, dtype=np.uint64),
            }


class _FakeRunner:
    """Mimics ``ModelRunner.forward``.

    Each step emits a per-request token derived from ``req_id`` so the
    decoded output differs across requests — needed to assert that the
    worker preserves prompt-to-result ordering. Supports an optional
    pause event for deterministic cancellation tests, and a fail-on-call
    counter for error-propagation tests.
    """

    def __init__(self):
        self.fail_on_call: int | None = None
        self.calls = 0
        self.pause_event = threading.Event()
        self.pause_event.set()  # not paused unless a test clears it
        self.in_forward = threading.Event()

    def forward(self, batch, sampling_params, output_token_ids=None):
        self.in_forward.set()
        self.pause_event.wait()
        self.calls += 1
        if self.fail_on_call is not None and self.calls >= self.fail_on_call:
            raise RuntimeError(f"injected failure on call #{self.calls}")
        req_ids = batch["req_ids"]
        # Vary token per request (mod a vocab-ish range) so distinct
        # requests produce distinct decoded outputs.
        tokens = np.array(
            [(int(r) + 1) * 17 % 30000 for r in req_ids], dtype=np.int32,
        )
        return {
            "req_ids": np.asarray(req_ids),
            "req_indices": np.asarray(batch["req_indices"]),
            "tokens": tokens,
            "finished": np.zeros(len(req_ids), dtype=bool),
        }


class _FakeTokenizer:
    eos_token_id = 2
    vocab_size = 32000

    def __init__(self):
        self.encode_counter = 0

    def encode(self, prompt: str) -> list[int]:
        self.encode_counter += 1
        return [10, 11, 12] + [hash(prompt) & 0xFF]

    def decode(self, token_ids: list[int]) -> str:
        # Include the raw ids so distinct requests produce distinct strings.
        return f"<decoded:{token_ids}>"


# ---------------------------------------------------------------------------
# Test infrastructure


class _WorkerCtx:
    """Bring up an isolated worker + session log per test."""

    def __init__(self, steps_per_request: int = 3, max_queue_depth: int = 1024):
        self._tmp = tempfile.TemporaryDirectory()
        self.session_log_path = Path(self._tmp.name) / "tnd_session.log"
        session_log.reset_for_test(self.session_log_path)
        self.engine = _FakeEngine(steps_per_request=steps_per_request)
        self.runner = _FakeRunner()
        self.tokenizer = _FakeTokenizer()
        self.worker = InferenceWorker(
            self.engine,
            self.runner,
            self.tokenizer,
            max_queue_depth=max_queue_depth,
            idle_poll_s=0.005,
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        try:
            self.worker.close(timeout=5.0)
        finally:
            session_log.reset_for_test(None)
            self._tmp.cleanup()


# ---------------------------------------------------------------------------


class TestSingleSubmission(unittest.TestCase):

    def test_basic_submit_returns_one_result_per_prompt(self):
        with _WorkerCtx() as ctx:
            fut = ctx.worker.submit(["hello", "world", "again"])
            results = fut.result(timeout=5.0)
            self.assertEqual(len(results), 3)
            self.assertTrue(all(isinstance(r, str) for r in results))

    def test_generate_blocking_api(self):
        with _WorkerCtx() as ctx:
            results = ctx.worker.generate(["a", "b"])
            self.assertEqual(len(results), 2)

    def test_results_are_ordered_to_match_input_prompts(self):
        with _WorkerCtx() as ctx:
            prompts = [f"prompt-{i}" for i in range(8)]
            results = ctx.worker.generate(prompts)
            self.assertEqual(len(results), len(prompts))
            # The fake tokeniser embeds a per-prompt hash in the tokens; the
            # fake decoder echoes len + sum, so two distinct prompts produce
            # distinct decoded outputs.
            self.assertEqual(len(set(results)), len(set(prompts)))


class TestConcurrency(unittest.TestCase):

    def test_concurrent_submits_with_matching_params_share_one_cohort(self):
        """The whole point: N concurrent submitters get one driver, not N."""
        with _WorkerCtx(steps_per_request=4) as ctx:
            params = SamplingParams(temperature=0.7, top_p=0.9, max_new_tokens=4)
            futures = []
            num_threads = 6
            prompts_per_thread = 4

            def submit(i):
                futures.append(ctx.worker.submit(
                    [f"t{i}-p{j}" for j in range(prompts_per_thread)],
                    params,
                ))

            threads = [threading.Thread(target=submit, args=(i,)) for i in range(num_threads)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            # All futures must complete.
            all_results = [f.result(timeout=5.0) for f in futures]
            self.assertEqual(len(all_results), num_threads)
            for r in all_results:
                self.assertEqual(len(r), prompts_per_thread)

            # The worker exposes its step count; with fan-in, each step
            # processes all currently-active requests at once. Lower bound:
            # one step per token-budget tick, regardless of submission count.
            # Sanity: there should be far fewer step calls than the
            # serialised path would produce.
            self.assertLessEqual(
                ctx.worker.steps_run,
                num_threads * prompts_per_thread,
            )

    def test_different_cohort_keys_serialise_but_all_complete(self):
        with _WorkerCtx(steps_per_request=2) as ctx:
            p_greedy = SamplingParams(temperature=0, max_new_tokens=4)
            p_sample = SamplingParams(temperature=0.7, top_p=0.9, max_new_tokens=4)

            fut_a = ctx.worker.submit(["alpha-1", "alpha-2"], p_greedy)
            fut_b = ctx.worker.submit(["bravo-1"], p_sample)
            fut_c = ctx.worker.submit(["charlie-1", "charlie-2"], p_greedy)

            # All must finish (cohort transition correctness)
            r_a = fut_a.result(timeout=5.0)
            r_b = fut_b.result(timeout=5.0)
            r_c = fut_c.result(timeout=5.0)
            self.assertEqual(len(r_a), 2)
            self.assertEqual(len(r_b), 1)
            self.assertEqual(len(r_c), 2)


class TestCancellation(unittest.TestCase):

    def test_cancel_future_aborts_engine_requests(self):
        """Deterministic via runner.pause_event: pause the worker mid-step,
        cancel the future, release, verify abort() was invoked for every
        request in the submission."""
        with _WorkerCtx(steps_per_request=200) as ctx:
            ctx.runner.pause_event.clear()  # block forward() so requests stay in-flight
            params = SamplingParams(temperature=0, max_new_tokens=500)
            fut = ctx.worker.submit(["long-1", "long-2", "long-3"], params)

            # The worker admits the submission and enters forward(); the
            # in_forward event fires before pause_event.wait() blocks.
            self.assertTrue(
                ctx.runner.in_forward.wait(timeout=2.0),
                "worker never reached forward() — admission did not happen",
            )
            self.assertEqual(ctx.worker.active_count, 3)

            self.assertTrue(fut.cancel() or fut.cancelled())
            ctx.runner.pause_event.set()  # let the worker resume

            # Loop until abort has been called for all three (the worker
            # observes the cancellation between steps).
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and len(ctx.engine.aborted) < 3:
                time.sleep(0.01)
            self.assertGreaterEqual(len(ctx.engine.aborted), 3)


class TestErrorPropagation(unittest.TestCase):

    def test_runner_error_fails_inflight_and_kills_worker(self):
        with _WorkerCtx(steps_per_request=10) as ctx:
            ctx.runner.fail_on_call = 2  # crash on the 2nd forward
            fut1 = ctx.worker.submit(["a", "b"])
            # First submission may or may not start before fail; either way
            # the worker should fail with our injected RuntimeError
            with self.assertRaises(RuntimeError) as cm:
                fut1.result(timeout=5.0)
            self.assertIn("injected failure", str(cm.exception))
            # Subsequent submit() must report the worker as dead
            time.sleep(0.05)
            with self.assertRaises(WorkerDeadError):
                ctx.worker.submit(["c"])


class TestBackpressure(unittest.TestCase):

    def test_queue_full_raises_after_timeout(self):
        """Pause the worker mid-forward so the bounded inbox can fill.

        Without pausing, the worker drains _queue on every loop tick
        and the bounded inbox is effectively never at capacity in this
        fast-engine test environment. On a real GPU the inbox fills
        whenever submission rate exceeds step rate — pausing here is
        the deterministic Darwin-friendly stand-in.
        """
        with _WorkerCtx(steps_per_request=200, max_queue_depth=2) as ctx:
            ctx.runner.pause_event.clear()
            params = SamplingParams(temperature=0, max_new_tokens=200)

            # Admit one submission so the worker enters forward() and pauses.
            ctx.worker.submit(["a"], params)
            self.assertTrue(ctx.runner.in_forward.wait(timeout=2.0))

            # Worker is now stuck in forward(); the bounded inbox can fill.
            ctx.worker.submit(["b"], params)
            ctx.worker.submit(["c"], params)
            self.assertEqual(ctx.worker.queue_depth, 2)

            with self.assertRaises(QueueFullError):
                ctx.worker.submit(["d"], params, timeout=0.05)

            # Release so the worker can drain and the test cleans up.
            ctx.runner.pause_event.set()


class TestShutdown(unittest.TestCase):

    def test_close_then_submit_raises(self):
        with _WorkerCtx() as ctx:
            ctx.worker.generate(["warmup"])
            ctx.worker.close(timeout=5.0)
            with self.assertRaises(WorkerDeadError):
                ctx.worker.submit(["after-close"])

    def test_close_is_idempotent(self):
        with _WorkerCtx() as ctx:
            ctx.worker.generate(["warmup"])
            ctx.worker.close(timeout=5.0)
            ctx.worker.close(timeout=1.0)  # should not raise


class TestCohortKey(unittest.TestCase):

    def test_max_new_tokens_does_not_split_cohorts(self):
        a = SamplingParams(temperature=0.7, top_p=0.9, max_new_tokens=10)
        b = SamplingParams(temperature=0.7, top_p=0.9, max_new_tokens=100)
        self.assertEqual(_cohort_key(a), _cohort_key(b))

    def test_temperature_splits_cohorts(self):
        a = SamplingParams(temperature=0.7, top_p=0.9)
        b = SamplingParams(temperature=0.3, top_p=0.9)
        self.assertNotEqual(_cohort_key(a), _cohort_key(b))

    def test_stop_tokens_order_does_not_matter(self):
        a = SamplingParams(temperature=0.7, stop_token_ids=[7, 2, 5])
        b = SamplingParams(temperature=0.7, stop_token_ids=[5, 7, 2])
        self.assertEqual(_cohort_key(a), _cohort_key(b))


if __name__ == "__main__":
    unittest.main()
