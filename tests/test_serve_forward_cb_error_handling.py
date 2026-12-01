"""A model-forward exception must propagate out of forward_cb, not be absorbed.

paged_attention_v1's eager fallback (used when FlashInfer is unavailable for the
running interpreter) can raise a Python RuntimeError -- e.g. required dynamic
shared memory exceeds the device's opt-in max. The exception must leave
forward_cb: `forward_bridge.cpp` converts it under the GIL into a
`std::runtime_error`, and the serve loop then closes acceptance, drains every
in-flight request to failed{engine_unavailable}, releases the listening socket
and exits non-zero. Nothing calls std::terminate() on that path.

Absorbing it instead -- returning a synthetic batch with `finished=True` -- would
retire those rows through the ordinary end-of-generation path, so a CUDA OOM or a
reproducible configuration failure would answer HTTP 200 and be recorded as
success{finished_reason="stop"}. The speculative callback has always propagated;
these tests pin the non-speculative one to the same behaviour.
"""
import sys
import types
import unittest
from unittest import mock

import numpy as np

from tnd.serve import make_forward_cb


_FORWARD_ERROR = (
    "paged_attention_v1: required dynamic shared memory 131584 B "
    "exceeds device opt-in max 101376 B"
)


class _RaisingRunner:
    def forward(self, batch, sampling_params, output_token_ids):
        raise RuntimeError(_FORWARD_ERROR)


def _fake_speculative():
    """`tnd.speculative` with the accept rule stubbed and the real helpers the
    callback reads its verify rows with (`verify_rows_from_spec_k`,
    `proposer_needs_context`)."""
    import tnd.speculative as real

    fake = types.ModuleType("tnd.speculative")
    fake.verify_greedy = lambda *a, **k: None
    fake.verify_rows_from_spec_k = real.verify_rows_from_spec_k
    fake.proposer_needs_context = real.proposer_needs_context
    return fake


def _no_sampling_params(**_kwargs):
    """Stand in for make_sampling_params, which imports torch.

    Without this the only exception these tests could observe is the
    ModuleNotFoundError from that import -- which is itself instructive: an
    absorbing forward_cb turns even a missing dependency into a successful
    batch, so a test written against it passes without ever reaching the runner.
    """
    return None


def _batch(num_reqs: int) -> dict:
    return {
        "num_reqs": num_reqs,
        "num_decodes": num_reqs,
        "num_prefills": 0,
        "max_seq_len": 128,
        "req_ids": np.arange(num_reqs, dtype=np.uint64) + 1,
    }


class ForwardCbErrorHandlingTest(unittest.TestCase):
    def test_forward_exception_propagates(self):
        forward_cb = make_forward_cb(_RaisingRunner(), eos_token_ids=2)

        with mock.patch("tnd.serve.make_sampling_params", _no_sampling_params):
            with self.assertRaises(RuntimeError) as cm:
                forward_cb(_batch(3), {}, None)

        # The original error survives intact, so the C++ side reports the real
        # cause rather than a substituted one.
        self.assertIn("exceeds device opt-in max", str(cm.exception))

    def test_forward_exception_propagates_with_no_eos(self):
        forward_cb = make_forward_cb(_RaisingRunner(), eos_token_ids=None)

        with mock.patch("tnd.serve.make_sampling_params", _no_sampling_params):
            with self.assertRaises(RuntimeError):
                forward_cb(_batch(2), {}, None)

    def test_forward_exception_propagates_with_multiple_eos_ids(self):
        forward_cb = make_forward_cb(_RaisingRunner(), eos_token_ids=[7, 9])

        with mock.patch("tnd.serve.make_sampling_params", _no_sampling_params):
            with self.assertRaises(RuntimeError):
                forward_cb(_batch(1), {}, None)

    def test_no_synthetic_finished_batch_is_produced(self):
        """The failure must not be representable as a normal completion.

        This is the assertion that would have caught the absorbing behaviour: a
        returned batch with `finished=True` is indistinguishable from an ordinary
        end-of-generation and is recorded as a success.
        """
        forward_cb = make_forward_cb(_RaisingRunner(), eos_token_ids=2)

        result = None
        with mock.patch("tnd.serve.make_sampling_params", _no_sampling_params):
            try:
                result = forward_cb(_batch(3), {}, None)
            except RuntimeError:
                pass
        self.assertIsNone(result, "forward_cb returned a batch instead of raising")

    def test_healthy_forward_path_is_unaffected(self):
        class _OkRunner:
            def forward(self, batch, sampling_params, output_token_ids):
                return {
                    "req_ids": batch["req_ids"],
                    "tokens": np.array([5] * batch["num_reqs"], dtype=np.int32),
                    "finished": np.zeros(batch["num_reqs"], dtype=bool),
                }

        forward_cb = make_forward_cb(_OkRunner(), eos_token_ids=2)
        batch = _batch(2)
        with mock.patch("tnd.serve.make_sampling_params", _no_sampling_params):
            result = forward_cb(batch, {}, None)

        np.testing.assert_array_equal(result["tokens"], np.array([5, 5], dtype=np.int32))
        np.testing.assert_array_equal(result["finished"], np.array([False, False]))



class DegradedObservabilityTest(unittest.TestCase):
    """A forward crash must be IMPOSSIBLE to mistake for a clean run.

    The tests above pin the MECHANISM (the exception leaves forward_cb). These
    pin the SIGNATURE the harness reads back at shutdown: without a recorded
    count, `[TND-DEGRADED] degraded_batches=0` would be printed after a crash
    and scripts/bench-node.sh would not void the arm on that line.
    """

    def test_counters_start_at_zero_and_accumulate_rows_not_just_batches(self):
        forward_cb = make_forward_cb(_RaisingRunner(), eos_token_ids=2)
        self.assertEqual(forward_cb.degraded_stats()["batches"], 0)
        self.assertEqual(forward_cb.degraded_stats()["rows"], 0)

        with mock.patch("tnd.serve.make_sampling_params", _no_sampling_params):
            for n in (3, 5):
                with self.assertRaises(RuntimeError):
                    forward_cb(_batch(n), {}, None)

        stats = forward_cb.degraded_stats()
        # ROWS, not just batches: one exception at concurrency 256 fails 256
        # requests, and "2 batches" understates that by two orders of magnitude.
        self.assertEqual(stats["batches"], 2)
        self.assertEqual(stats["rows"], 8)

    def test_first_exception_type_is_recorded_for_triage(self):
        forward_cb = make_forward_cb(_RaisingRunner(), eos_token_ids=2)
        with mock.patch("tnd.serve.make_sampling_params", _no_sampling_params):
            with self.assertRaises(RuntimeError):
                forward_cb(_batch(1), {}, None)
        self.assertEqual(forward_cb.degraded_stats()["first_exc"], "RuntimeError")

    def test_stats_are_a_copy_so_a_caller_cannot_reset_them(self):
        forward_cb = make_forward_cb(_RaisingRunner(), eos_token_ids=2)
        with mock.patch("tnd.serve.make_sampling_params", _no_sampling_params):
            with self.assertRaises(RuntimeError):
                forward_cb(_batch(2), {}, None)
        forward_cb.degraded_stats()["rows"] = 0
        self.assertEqual(forward_cb.degraded_stats()["rows"], 2)

    def test_the_traceback_is_logged_before_the_exception_leaves(self):
        # The C++ bridge converts the exception to a std::runtime_error and the
        # Python traceback is gone by then, so it has to be written here.
        forward_cb = make_forward_cb(_RaisingRunner(), eos_token_ids=2)
        with mock.patch("tnd.serve.make_sampling_params", _no_sampling_params):
            with self.assertLogs("tnd.serve", level="ERROR") as captured:
                with self.assertRaises(RuntimeError):
                    forward_cb(_batch(1), {}, None)

        tracebacks = [r for r in captured.records if r.exc_info]
        self.assertEqual(len(tracebacks), 1)

    def test_the_speculative_callback_records_the_same_counters(self):
        """Both callbacks feed one counter set, so neither may skip it.

        The speculative callback has always propagated. What it did not do is
        record, and the shutdown line reads the counters rather than the
        exception -- so a speculative crash printed `degraded_batches=0`, the
        positive statement of health, after the engine had already died.
        """
        fake_speculative = _fake_speculative()

        class _Proposer:
            def propose(self, ctxs, rids):
                raise AssertionError("must not be reached: forward raises first")

        batch = _batch(3)
        batch.update({
            "query_start_loc": np.array([0, 1, 2, 3], dtype=np.int32),
            "seq_lens": np.array([4, 4, 4], dtype=np.int32),
            "num_tokens": 3,
            "token_ids": np.array([1, 2, 3], dtype=np.int32),
        })

        with mock.patch.dict(sys.modules, {"tnd.speculative": fake_speculative}):
            forward_cb = make_forward_cb(
                _RaisingRunner(), eos_token_ids=2,
                proposer=_Proposer(), num_spec_tokens=2,
            )
            with mock.patch("tnd.serve.make_sampling_params", _no_sampling_params):
                with self.assertRaises(RuntimeError):
                    forward_cb(batch, {}, None)

        stats = forward_cb.degraded_stats()
        self.assertEqual(stats["batches"], 1)
        self.assertEqual(stats["rows"], 3)
        self.assertEqual(stats["first_exc"], "RuntimeError")

    def test_healthy_forward_leaves_the_counters_clean(self):
        class _OkRunner:
            def forward(self, batch, sampling_params, output_token_ids):
                n = int(batch["num_reqs"])
                return {
                    "req_ids": np.asarray(batch["req_ids"], dtype=np.uint64)[:n],
                    "tokens": np.zeros(n, dtype=np.int32),
                    "finished": np.zeros(n, dtype=bool),
                }

        forward_cb = make_forward_cb(_OkRunner(), eos_token_ids=2)
        with mock.patch("tnd.serve.make_sampling_params", _no_sampling_params):
            for _ in range(10):
                forward_cb(_batch(4), {}, None)
        stats = forward_cb.degraded_stats()
        # degraded_batches=0 is the POSITIVE statement the harness needs: a
        # clean run says so, rather than being inferred from silence.
        self.assertEqual(stats["batches"], 0)
        self.assertEqual(stats["rows"], 0)
        self.assertIsNone(stats["first_exc"])


class SpeculativeStepsReadSpecKEveryStepTest(unittest.TestCase):
    """`forward_bridge.cpp` hands the SAME batch dict to every step. Until
    2026-09-16 the speculative callback wrote `is_spec_verify` only on steps
    that had verify rows; the next prefill-only batch then carried the previous
    step's mask, the model saw a ~64-token prompt row flagged as a two-token
    verify row and refused it, and every `tnd.serve --mtp-speculative` launch
    died on its first request wave.

    Since plan-2026-11-10 phase R the bridge writes `spec_k` every step, the
    model runner derives its mask from it, and the callback writes no mask at
    all, so no mask can go stale. The callback's verify rows (drafts written)
    follow each step's `spec_k`."""

    def _runner(self, seen):
        class _Model:
            handles_spec_verify = True

        class _Runner:
            model = _Model()
            kv_cache = None

            def forward(self, batch, sampling_params, output_token_ids):
                mask = batch.get("is_spec_verify")
                seen.append((None if mask is None else np.asarray(mask, dtype=bool).tolist(),
                             np.asarray(batch["token_ids"]).tolist()))
                if any(int(batch["query_start_loc"][i + 1] - batch["query_start_loc"][i]) == 2
                       for i in range(int(batch["num_reqs"]))):
                    raise RuntimeError("verify step: stop before the post-forward path")
                n = int(batch["num_reqs"])
                return {
                    "req_ids": np.asarray(batch["req_ids"], dtype=np.uint64)[:n],
                    "tokens": np.zeros(n, dtype=np.int32),
                    "finished": np.zeros(n, dtype=bool),
                }
        return _Runner()

    @staticmethod
    def _step(batch, rids, tokens_per_row, seq_len):
        n = len(rids)
        # No clear(): the bridge overwrites the standard keys in place and leaves
        # every other key -- which is exactly how a per-step key goes stale.
        batch.update({
            "num_reqs": n, "num_decodes": n, "num_prefills": 0, "max_seq_len": 128,
            "req_ids": np.asarray(rids, dtype=np.uint64),
            "query_start_loc": np.arange(0, n * tokens_per_row + 1, tokens_per_row, dtype=np.int32),
            "seq_lens": np.full(n, seq_len, dtype=np.int32),
            "num_tokens": n * tokens_per_row,
            "token_ids": np.ones(n * tokens_per_row, dtype=np.int32),
            # Here a 2-token row is a verify row (K = 1); the bridge says so in spec_k.
            "spec_k": np.full(n, int(tokens_per_row == 2), dtype=np.int32),
        })
        return batch

    def test_a_prefill_step_after_a_verify_step_gets_no_drafts(self):
        fake_speculative = _fake_speculative()
        seen: list = []
        batch: dict = {}          # ONE dict for the whole run, as the C++ bridge does
        with mock.patch.dict(sys.modules, {"tnd.speculative": fake_speculative}):
            forward_cb = make_forward_cb(
                self._runner(seen), eos_token_ids=2,
                proposer=types.SimpleNamespace(propose=lambda ctxs, rids: [[7]] * len(rids)),
                num_spec_tokens=1,
            )
            with mock.patch("tnd.serve.make_sampling_params", _no_sampling_params):
                forward_cb(self._step(batch, [1, 2], 5, 5), {}, None)      # prefill
                with self.assertRaises(RuntimeError):
                    forward_cb(self._step(batch, [1, 2], 2, 7), {}, None)  # verify: 2 tokens per row
                forward_cb(self._step(batch, [3], 64, 64), {}, None)       # a NEW prompt, same dict
        self.assertEqual([m for m, _ in seen], [None, None, None], "the callback writes no mask")
        self.assertEqual(seen[0][1], [1] * 10, "a prefill-only first step gets no draft")
        self.assertEqual(seen[1][1], [1, 7, 1, 7], "the verify step drafts into both rows")
        self.assertEqual(seen[2][1], [1] * 64, "the next prefill-only step gets no draft")


if __name__ == "__main__":
    unittest.main()
