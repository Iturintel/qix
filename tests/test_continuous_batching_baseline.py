"""PF2: continuous-batching baseline fingerprint.

Locks down today's behaviour so any future change to the C++ scheduler / loop
must preserve it. Continuous batching is the scheduler property that:

  - A request submitted *while another is in flight* joins the next batch
    without waiting for the in-flight one to finish.
  - Requests can finish at different steps without blocking the others.
  - Many requests can co-decode in one batch.

This test calls the C++ EngineCore directly (no model). It mocks the model
forward output so the scheduler's update_from_output can advance state.

If continuous batching ever regresses (e.g. someone introduces static-
batching semantics by accident), this test fires.
"""

from __future__ import annotations

import os
import sys
import time
import unittest

import numpy as np

build_dir = os.path.join(os.path.dirname(__file__), "..", "build")
python_dir = os.path.join(os.path.dirname(__file__), "..", "python")
sys.path.insert(0, python_dir)
if os.path.isdir(build_dir):
    sys.path.insert(0, build_dir)


def _import_engine_core():
    try:
        from tnd._paged_core import EngineCore
        return EngineCore
    except ImportError:
        return None


def _make_engine(EngineCore, **overrides):
    cfg = dict(
        num_blocks=512,
        block_size=16,
        max_num_seqs=32,
        max_num_tokens=4096,
        max_blocks_per_seq=128,
        enable_caching=True,
    )
    cfg.update(overrides)
    return EngineCore(**cfg)


def _fake_forward(batch: dict) -> dict:
    """Simulate one model forward pass — produce one new token per request,
    none finished. Returned in the format step() expects on the next call."""
    n = int(batch["num_reqs"])
    if n == 0:
        return {
            "req_ids": np.array([], dtype=np.uint64),
            "tokens": np.array([], dtype=np.int32),
            "finished": np.array([], dtype=bool),
        }
    return {
        "req_ids": np.asarray(batch["req_ids"][:n]).astype(np.uint64),
        "tokens": np.full(n, 42, dtype=np.int32),    # arbitrary token id
        "finished": np.zeros(n, dtype=bool),
    }


class TestContinuousBatchingBaseline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        EngineCore = _import_engine_core()
        if EngineCore is None:
            raise unittest.SkipTest("_paged_core module not built")
        cls.EngineCore = EngineCore

    # ------------------------------------------------------------------
    # Property 1: a late-arriving request joins the in-flight batch on
    # the very next step, not after the first request finishes.
    # ------------------------------------------------------------------

    def test_late_arrival_joins_next_step(self):
        engine = _make_engine(self.EngineCore)

        prompt = np.arange(64, dtype=np.int32)
        engine.add_request(1, prompt, 32)

        # Step 1: only req 1 is in the engine.
        batch_1 = engine.step_initial()
        self.assertEqual(int(batch_1["num_reqs"]), 1)
        self.assertEqual(int(np.asarray(batch_1["req_ids"])[0]), 1)

        out_1 = _fake_forward(batch_1)

        # Submit req 2 between steps — simulating a 2 ms-late arrival.
        time.sleep(0.002)
        engine.add_request(2, prompt, 32)

        # Step 2: both should be present in the SAME batch.
        batch_2 = engine.step(
            out_1["req_ids"], out_1["tokens"], out_1["finished"]
        )
        self.assertEqual(int(batch_2["num_reqs"]), 2,
                         "req 2 did not join the in-flight batch on the "
                         "next step — continuous batching regression")
        ids = sorted(int(x) for x in np.asarray(batch_2["req_ids"]))
        self.assertEqual(ids, [1, 2])

    # ------------------------------------------------------------------
    # Property 2: requests can finish at different steps without
    # blocking the others. After req 1 finishes at step N, req 2
    # continues alone at step N+1.
    # ------------------------------------------------------------------

    def test_independent_finish(self):
        engine = _make_engine(self.EngineCore)

        engine.add_request(1, np.arange(64, dtype=np.int32), 32)
        engine.add_request(2, np.arange(64, dtype=np.int32), 32)

        batch_1 = engine.step_initial()
        self.assertEqual(int(batch_1["num_reqs"]), 2)

        # Finish req 1 only.
        next_in = {
            "req_ids": np.asarray(batch_1["req_ids"][:2]).astype(np.uint64),
            "tokens": np.array([7, 8], dtype=np.int32),
            "finished": np.array([True, False], dtype=bool),
        }
        batch_2 = engine.step(next_in["req_ids"], next_in["tokens"],
                              next_in["finished"])

        # Only req 2 should be scheduled now.
        self.assertEqual(int(batch_2["num_reqs"]), 1)
        self.assertEqual(int(np.asarray(batch_2["req_ids"])[0]), 2)

    # ------------------------------------------------------------------
    # Property 3: many concurrent requests co-decode in one batch.
    # Submit 16, step once — all 16 must be in the batch.
    # ------------------------------------------------------------------

    def test_many_concurrent_requests_in_one_batch(self):
        engine = _make_engine(self.EngineCore, max_num_seqs=64,
                              max_num_tokens=8192, num_blocks=1024)

        for req_id in range(16):
            engine.add_request(req_id, np.arange(32, dtype=np.int32), 32)

        batch = engine.step_initial()
        self.assertEqual(int(batch["num_reqs"]), 16)
        self.assertEqual(set(int(x) for x in np.asarray(batch["req_ids"])),
                         set(range(16)))

    # ------------------------------------------------------------------
    # Property 4: a request added mid-decode does NOT cause already-
    # running requests to restart. Their num_computed_tokens carries
    # over (no re-prefill).
    # ------------------------------------------------------------------

    def test_running_request_state_persists_across_arrival(self):
        engine = _make_engine(self.EngineCore)

        engine.add_request(1, np.arange(32, dtype=np.int32), 16)

        # Run req 1 for several decode steps.
        prev = _fake_forward(engine.step_initial())
        for _ in range(5):
            batch = engine.step(prev["req_ids"], prev["tokens"], prev["finished"])
            prev = _fake_forward(batch)

        # Now req 1 is mid-decode. seq_len has grown past num_prompt_tokens.
        # Add a brand-new req 2.
        engine.add_request(2, np.arange(32, dtype=np.int32), 16)

        # Next step should include both. req 1 should still be in decode
        # (num_scheduled_tokens == 1), req 2 should be in prefill
        # (num_scheduled_tokens == prompt_len).
        batch = engine.step(prev["req_ids"], prev["tokens"], prev["finished"])
        self.assertEqual(int(batch["num_reqs"]), 2)
        # Decodes are placed before prefills by the assembler — req 1 should
        # be in the decode slot.
        self.assertEqual(int(batch["num_decodes"]), 1)
        self.assertEqual(int(batch["num_prefills"]), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
